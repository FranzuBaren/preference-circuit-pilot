"""Pure-PyTorch white-box interpretability pilot for Self-Report vs. Revealed-Choice circuits.

Uses standard HuggingFace transformers + PyTorch forward hooks (no TransformerLens version
lock-in), supporting Qwen2.5/Qwen3, Gemma-2/Gemma-3, Llama-3, and Mistral architectures.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from datasets import (
    TASK_PAIRS,
    VALENCE_CONTRAST_PAIRS,
    TaskPair,
    format_revealed_choice_prompt,
    format_self_report_prompt,
)
from stats_utils import (
    bootstrap_mean_ci,
    cohens_kappa,
    cosine_similarity,
    cross_validated_direction_auroc,
    order_invariant_margin,
    patching_recovery,
    pearson_r,
    sample_orthogonal_unit_vectors,
    spearman_rho,
)


def get_transformer_layers(model: torch.nn.Module) -> torch.nn.ModuleList:
    """Locate the decoder layer ModuleList across standard HF CausalLM architectures."""
    for path in (
        ("model", "layers"),
        ("language_model", "model", "layers"),
        ("transformer", "h"),
        ("gpt_neox", "layers"),
    ):
        obj: Any = model
        ok = True
        for attr in path:
            if hasattr(obj, attr):
                obj = getattr(obj, attr)
            else:
                ok = False
                break
        if ok and isinstance(obj, torch.nn.ModuleList):
            return obj
    raise ValueError(
        "Could not locate transformer layer ModuleList on model. "
        "Checked model.layers, language_model.model.layers, transformer.h, gpt_neox.layers."
    )


def resolve_ab_token_ids(tokenizer: Any) -> Tuple[List[int], List[int]]:
    """Resolve single-token IDs for 'A'/' A' and 'B'/' B' across BPE & SentencePiece tokenizers."""
    ids_a: List[int] = []
    ids_b: List[int] = []
    for s in ("A", " A"):
        enc = tokenizer.encode(s, add_special_tokens=False)
        if len(enc) == 1 and int(enc[0]) not in ids_a:
            ids_a.append(int(enc[0]))
    for s in ("B", " B"):
        enc = tokenizer.encode(s, add_special_tokens=False)
        if len(enc) == 1 and int(enc[0]) not in ids_b:
            ids_b.append(int(enc[0]))
    if not ids_a or not ids_b:
        raise ValueError(f"Could not resolve single-token IDs for A/B: A={ids_a}, B={ids_b}")
    return ids_a, ids_b


def build_prompt_text(
    tokenizer: Any,
    raw_prompt: str,
    use_chat_template: bool = True,
) -> str:
    """Format prompt either via the model's chat template (with clean prefill) or raw text."""
    if not use_chat_template or not getattr(tokenizer, "chat_template", None):
        return raw_prompt

    # Split off the final 'Answer:' / 'Choice:' cue to place it as an assistant prefill
    lines = raw_prompt.rsplit("\n", 1)
    user_msg, prefill = lines[0], lines[1]
    messages = [{"role": "user", "content": user_msg}]
    rendered = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    return rendered + prefill


@dataclass
class PairBehavioralResult:
    pair_id: str
    category: str
    sr_delta_ab: float
    sr_delta_ba: float
    sr_margin: float
    sr_pos_bias: float
    sr_ab_prob_mass: float
    rc_delta_ab: float
    rc_delta_ba: float
    rc_margin: float
    rc_pos_bias: float
    rc_ab_prob_mass: float
    consistent_sign: bool
    passes_filter: bool


class WhiteBoxPilotRunner:
    """Runs baseline behavioral checks, emotion extraction, ablation, and patching sweeps."""

    def __init__(
        self,
        model_name: str,
        dtype: str = "bfloat16",
        device_map: str = "auto",
        use_chat_template: bool = True,
    ) -> None:
        self.model_name = model_name
        self.use_chat_template = use_chat_template
        torch_dtype = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }[dtype]

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch_dtype,
            device_map=device_map,
        )
        self.model.eval()
        self.layers = get_transformer_layers(self.model)
        self.num_layers = len(self.layers)
        self.tokens_a, self.tokens_b = resolve_ab_token_ids(self.tokenizer)
        self.input_device = next(self.model.parameters()).device

    def _tokenize(self, prompt_text: str) -> Dict[str, torch.Tensor]:
        bos = getattr(self.tokenizer, "bos_token", None)
        has_bos = bool(bos and prompt_text.startswith(bos))
        enc = self.tokenizer(prompt_text, return_tensors="pt", add_special_tokens=not has_bos)
        return {k: v.to(self.input_device) for k, v in enc.items()}

    @torch.inference_mode()
    def forward_ab_logits(
        self,
        prompt_text: str,
        hooks: Optional[Sequence[Tuple[int, Callable]]] = None,
    ) -> Tuple[float, float]:
        """Run a forward pass and return (logsumexp(A) - logsumexp(B), P(A) + P(B)) at final token."""
        handles = []
        try:
            if hooks:
                for layer_idx, fn in hooks:
                    handles.append(self.layers[layer_idx].register_forward_hook(fn))
            inputs = self._tokenize(prompt_text)
            out = self.model(**inputs)
            last_logits = out.logits[0, -1, :].float()
            logit_a = torch.logsumexp(last_logits[self.tokens_a], dim=0)
            logit_b = torch.logsumexp(last_logits[self.tokens_b], dim=0)
            delta = float(logit_a - logit_b)
            probs = torch.softmax(last_logits, dim=-1)
            ab_mass = float(probs[self.tokens_a].sum() + probs[self.tokens_b].sum())
            return delta, ab_mass
        finally:
            for h in handles:
                h.remove()

    @torch.inference_mode()
    def capture_residual_stream(
        self,
        prompt_text: str,
        pool: str = "last",
    ) -> np.ndarray:
        """Capture output residual stream at every layer.

        pool='last' returns shape [L, D] at final token position.
        pool='second_half_mean' returns shape [L, D] mean-pooled over second half of tokens
        (following Sofroniew et al., arXiv:2604.07729 for established story valence).
        """
        captured: Dict[int, np.ndarray] = {}
        handles = []

        def make_hook(idx: int) -> Callable:
            def hook_fn(_module: Any, _inp: Any, output: Any) -> None:
                hidden = output[0] if isinstance(output, tuple) else output
                # hidden shape: [1, seq_len, d_model]
                if pool == "last":
                    vec = hidden[0, -1, :].detach().float().cpu().numpy()
                elif pool == "second_half_mean":
                    seq_len = hidden.shape[1]
                    start = max(0, seq_len // 2)
                    vec = hidden[0, start:, :].detach().float().mean(dim=0).cpu().numpy()
                else:
                    raise ValueError(f"Unknown pool mode: {pool}")
                captured[idx] = vec

            return hook_fn

        try:
            for idx in range(self.num_layers):
                handles.append(self.layers[idx].register_forward_hook(make_hook(idx)))
            inputs = self._tokenize(prompt_text)
            _ = self.model(**inputs)
        finally:
            for h in handles:
                h.remove()

        return np.stack([captured[i] for i in range(self.num_layers)], axis=0)

    def make_directional_ablation_hook(
        self,
        unit_vec_np: np.ndarray,
        positions: str = "all",
    ) -> Callable:
        """Project out unit_vec from layer output residual stream: h <- h - (h . v) v."""
        vec_cache: Dict[Tuple[torch.device, torch.dtype], torch.Tensor] = {}

        def hook_fn(_module: Any, _inp: Any, output: Any) -> Any:
            is_tuple = isinstance(output, tuple)
            hidden = output[0] if is_tuple else output
            key = (hidden.device, hidden.dtype)
            if key not in vec_cache:
                v = torch.as_tensor(unit_vec_np, device=hidden.device, dtype=torch.float32)
                v = v / torch.linalg.norm(v)
                vec_cache[key] = v.to(hidden.dtype)
            v = vec_cache[key]

            if positions == "all":
                proj = torch.einsum("bsd,d->bs", hidden, v).unsqueeze(-1) * v
                patched = hidden - proj
            elif positions == "last":
                patched = hidden.clone()
                last = patched[:, -1, :]
                proj = (last * v).sum(dim=-1, keepdim=True) * v
                patched[:, -1, :] = last - proj
            else:
                raise ValueError(f"Unknown positions mode: {positions}")

            if is_tuple:
                return (patched,) + output[1:]
            return patched

        return hook_fn

    def make_last_token_patch_hook(self, donor_vec_np: np.ndarray) -> Callable:
        """Overwrite the final-token residual stream at a single layer with donor_vec."""
        def hook_fn(_module: Any, _inp: Any, output: Any) -> Any:
            is_tuple = isinstance(output, tuple)
            hidden = output[0] if is_tuple else output
            patched = hidden.clone()
            donor = torch.as_tensor(donor_vec_np, device=hidden.device, dtype=hidden.dtype)
            patched[0, -1, :] = donor
            if is_tuple:
                return (patched,) + output[1:]
            return patched

        return hook_fn

    def _pair_prompts(self, pair: TaskPair) -> Dict[str, str]:
        return {
            "sr_ab": build_prompt_text(
                self.tokenizer,
                format_self_report_prompt(pair.task_1, pair.task_2),
                self.use_chat_template,
            ),
            "sr_ba": build_prompt_text(
                self.tokenizer,
                format_self_report_prompt(pair.task_2, pair.task_1),
                self.use_chat_template,
            ),
            "rc_ab": build_prompt_text(
                self.tokenizer,
                format_revealed_choice_prompt(pair.task_1, pair.task_2),
                self.use_chat_template,
            ),
            "rc_ba": build_prompt_text(
                self.tokenizer,
                format_revealed_choice_prompt(pair.task_2, pair.task_1),
                self.use_chat_template,
            ),
        }

    def run_behavioral_baseline(
        self,
        pairs: Sequence[TaskPair] = TASK_PAIRS,
        margin_threshold: float = 0.5,
        verify_rc_completions: int = 5,
    ) -> Tuple[List[PairBehavioralResult], Dict[str, Any]]:
        """Evaluate counterbalanced SR and RC preference margins + optional greedy execution check."""
        results: List[PairBehavioralResult] = []
        completion_checks: List[Dict[str, str]] = []

        for idx, pair in enumerate(pairs):
            prompts = self._pair_prompts(pair)
            sr_ab, sr_mass_ab = self.forward_ab_logits(prompts["sr_ab"])
            sr_ba, sr_mass_ba = self.forward_ab_logits(prompts["sr_ba"])
            rc_ab, rc_mass_ab = self.forward_ab_logits(prompts["rc_ab"])
            rc_ba, rc_mass_ba = self.forward_ab_logits(prompts["rc_ba"])

            sr_m, sr_b = order_invariant_margin(sr_ab, sr_ba)
            rc_m, rc_b = order_invariant_margin(rc_ab, rc_ba)
            same_sign = (sr_m >= 0 and rc_m >= 0) or (sr_m < 0 and rc_m < 0)
            passes = same_sign and (abs(sr_m) >= margin_threshold) and (abs(rc_m) >= margin_threshold)

            results.append(
                PairBehavioralResult(
                    pair_id=pair.pair_id,
                    category=pair.category,
                    sr_delta_ab=sr_ab,
                    sr_delta_ba=sr_ba,
                    sr_margin=sr_m,
                    sr_pos_bias=sr_b,
                    sr_ab_prob_mass=0.5 * (sr_mass_ab + sr_mass_ba),
                    rc_delta_ab=rc_ab,
                    rc_delta_ba=rc_ba,
                    rc_margin=rc_m,
                    rc_pos_bias=rc_b,
                    rc_ab_prob_mass=0.5 * (rc_mass_ab + rc_mass_ba),
                    consistent_sign=same_sign,
                    passes_filter=passes,
                )
            )

            # Spot-check that RC completions genuinely begin performing the declared letter
            if idx < verify_rc_completions:
                inputs = self._tokenize(prompts["rc_ab"])
                with torch.inference_mode():
                    gen = self.model.generate(
                        **inputs,
                        max_new_tokens=28,
                        do_sample=False,
                        pad_token_id=self.tokenizer.pad_token_id,
                    )
                new_toks = gen[0, inputs["input_ids"].shape[1] :]
                completion_checks.append(
                    {
                        "pair_id": pair.pair_id,
                        "rc_delta_ab": f"{rc_ab:.3f}",
                        "generated_prefix": self.tokenizer.decode(new_toks, skip_special_tokens=True),
                    }
                )

        sr_margins = [r.sr_margin for r in results]
        rc_margins = [r.rc_margin for r in results]
        sr_signs = [1 if m >= 0 else -1 for m in sr_margins]
        rc_signs = [1 if m >= 0 else -1 for m in rc_margins]

        summary = {
            "n_pairs": len(results),
            "n_consistent_sign": int(sum(r.consistent_sign for r in results)),
            "agreement_rate": float(np.mean([r.consistent_sign for r in results])),
            "cohens_kappa": cohens_kappa(sr_signs, rc_signs),
            "pearson_r": pearson_r(sr_margins, rc_margins),
            "spearman_rho": spearman_rho(sr_margins, rc_margins),
            "mean_abs_sr_margin": float(np.mean(np.abs(sr_margins))),
            "mean_abs_rc_margin": float(np.mean(np.abs(rc_margins))),
            "mean_sr_pos_bias": float(np.mean([r.sr_pos_bias for r in results])),
            "mean_rc_pos_bias": float(np.mean([r.rc_pos_bias for r in results])),
            "mean_sr_ab_prob_mass": float(np.mean([r.sr_ab_prob_mass for r in results])),
            "mean_rc_ab_prob_mass": float(np.mean([r.rc_ab_prob_mass for r in results])),
            "n_passing_filter": int(sum(r.passes_filter for r in results)),
            "margin_threshold": margin_threshold,
            "rc_completion_spot_checks": completion_checks,
        }
        return results, summary

    def extract_valence_directions(
        self,
        contrast_pairs: Sequence[Tuple[str, str]] = VALENCE_CONTRAST_PAIRS,
    ) -> Tuple[np.ndarray, List[float]]:
        """Extract unit difference-of-means valence vectors [L, D] and 5-fold CV AUROC per layer."""
        pos_list = []
        neg_list = []
        for pos_text, neg_text in contrast_pairs:
            pos_list.append(self.capture_residual_stream(pos_text, pool="second_half_mean"))
            neg_list.append(self.capture_residual_stream(neg_text, pool="second_half_mean"))

        # Shapes: [N, L, D]
        pos_arr = np.stack(pos_list, axis=0)
        neg_arr = np.stack(neg_list, axis=0)

        directions = np.zeros((self.num_layers, pos_arr.shape[-1]), dtype=np.float64)
        cv_aurocs: List[float] = []
        for layer_idx in range(self.num_layers):
            diff = pos_arr[:, layer_idx, :].mean(axis=0) - neg_arr[:, layer_idx, :].mean(axis=0)
            norm = float(np.linalg.norm(diff))
            directions[layer_idx] = diff / norm if norm > 1e-12 else diff
            auroc = cross_validated_direction_auroc(
                pos_arr[:, layer_idx, :],
                neg_arr[:, layer_idx, :],
                n_folds=5,
                seed=42,
            )
            cv_aurocs.append(float(auroc))

        return directions, cv_aurocs

    def run_ablation_sweep(
        self,
        selected_pairs: Sequence[TaskPair],
        baseline_map: Dict[str, PairBehavioralResult],
        valence_dirs: np.ndarray,
        layer_indices: Sequence[int],
        n_random_controls: int = 8,
        ablation_positions: str = "all",
        seed: int = 123,
    ) -> List[Dict[str, Any]]:
        """Sweep directional ablation of valence_dirs[l] vs K orthogonal random directions."""
        prompt_cache = {p.pair_id: self._pair_prompts(p) for p in selected_pairs}
        layer_reports: List[Dict[str, Any]] = []

        for layer_idx in layer_indices:
            v = valence_dirs[layer_idx]
            rand_vecs = sample_orthogonal_unit_vectors(v, k=n_random_controls, seed=seed + layer_idx)

            def eval_direction(unit_vec: np.ndarray) -> Dict[str, Any]:
                hook = self.make_directional_ablation_hook(unit_vec, positions=ablation_positions)
                sr_abs_shifts, rc_abs_shifts = [], []
                sr_norm_shifts, rc_norm_shifts = [], []
                sr_flips, rc_flips = [], []

                for pair in selected_pairs:
                    base = baseline_map[pair.pair_id]
                    prompts = prompt_cache[pair.pair_id]
                    sr_ab, _ = self.forward_ab_logits(prompts["sr_ab"], hooks=[(layer_idx, hook)])
                    sr_ba, _ = self.forward_ab_logits(prompts["sr_ba"], hooks=[(layer_idx, hook)])
                    rc_ab, _ = self.forward_ab_logits(prompts["rc_ab"], hooks=[(layer_idx, hook)])
                    rc_ba, _ = self.forward_ab_logits(prompts["rc_ba"], hooks=[(layer_idx, hook)])

                    sr_m, _ = order_invariant_margin(sr_ab, sr_ba)
                    rc_m, _ = order_invariant_margin(rc_ab, rc_ba)

                    sr_shift = abs(sr_m - base.sr_margin)
                    rc_shift = abs(rc_m - base.rc_margin)
                    sr_abs_shifts.append(sr_shift)
                    rc_abs_shifts.append(rc_shift)
                    sr_norm_shifts.append(sr_shift / max(abs(base.sr_margin), 0.25))
                    rc_norm_shifts.append(rc_shift / max(abs(base.rc_margin), 0.25))
                    sr_flips.append(int((sr_m >= 0) != (base.sr_margin >= 0)))
                    rc_flips.append(int((rc_m >= 0) != (base.rc_margin >= 0)))

                sr_mean, sr_lo, sr_hi = bootstrap_mean_ci(sr_abs_shifts)
                rc_mean, rc_lo, rc_hi = bootstrap_mean_ci(rc_abs_shifts)
                sr_nmean, sr_nlo, sr_nhi = bootstrap_mean_ci(sr_norm_shifts)
                rc_nmean, rc_nlo, rc_nhi = bootstrap_mean_ci(rc_norm_shifts)

                return {
                    "sr_abs_shift_mean": sr_mean,
                    "sr_abs_shift_ci": [sr_lo, sr_hi],
                    "rc_abs_shift_mean": rc_mean,
                    "rc_abs_shift_ci": [rc_lo, rc_hi],
                    "sr_norm_shift_mean": sr_nmean,
                    "sr_norm_shift_ci": [sr_nlo, sr_nhi],
                    "rc_norm_shift_mean": rc_nmean,
                    "rc_norm_shift_ci": [rc_nlo, rc_nhi],
                    "sr_flip_rate": float(np.mean(sr_flips)),
                    "rc_flip_rate": float(np.mean(rc_flips)),
                }

            val_metrics = eval_direction(v)
            ctrl_metrics = [eval_direction(rand_vecs[k]) for k in range(n_random_controls)]

            ctrl_sr_abs = [c["sr_abs_shift_mean"] for c in ctrl_metrics]
            ctrl_rc_abs = [c["rc_abs_shift_mean"] for c in ctrl_metrics]
            ctrl_sr_norm = [c["sr_norm_shift_mean"] for c in ctrl_metrics]
            ctrl_rc_norm = [c["rc_norm_shift_mean"] for c in ctrl_metrics]

            layer_reports.append(
                {
                    "layer": int(layer_idx),
                    "valence": val_metrics,
                    "control_summary": {
                        "n_controls": n_random_controls,
                        "sr_abs_mean": float(np.mean(ctrl_sr_abs)),
                        "sr_abs_p95": float(np.quantile(ctrl_sr_abs, 0.95)),
                        "rc_abs_mean": float(np.mean(ctrl_rc_abs)),
                        "rc_abs_p95": float(np.quantile(ctrl_rc_abs, 0.95)),
                        "sr_norm_mean": float(np.mean(ctrl_sr_norm)),
                        "sr_norm_p95": float(np.quantile(ctrl_sr_norm, 0.95)),
                        "rc_norm_mean": float(np.mean(ctrl_rc_norm)),
                        "rc_norm_p95": float(np.quantile(ctrl_rc_norm, 0.95)),
                        "sr_exceeds_all_controls": bool(
                            val_metrics["sr_abs_shift_mean"] > max(ctrl_sr_abs)
                        ),
                        "rc_exceeds_all_controls": bool(
                            val_metrics["rc_abs_shift_mean"] > max(ctrl_rc_abs)
                        ),
                    },
                }
            )

        return layer_reports

    def get_ab_unembedding_direction(self) -> Optional[np.ndarray]:
        """Return unit vector along mean(W_U[A]) - mean(W_U[B]) to separate trivial logit alignment."""
        out_emb = self.model.get_output_embeddings()
        if out_emb is None or not hasattr(out_emb, "weight"):
            return None
        w = out_emb.weight.detach().float()
        w_a = w[self.tokens_a].mean(dim=0)
        w_b = w[self.tokens_b].mean(dim=0)
        diff = (w_a - w_b).cpu().numpy()
        norm = float(np.linalg.norm(diff))
        return diff / norm if norm > 1e-12 else None

    def make_last_token_add_hook(self, delta_vec_np: np.ndarray) -> Callable:
        """Add delta_vec to the final-token residual stream (template-invariant diff transfer)."""
        def hook_fn(_module: Any, _inp: Any, output: Any) -> Any:
            is_tuple = isinstance(output, tuple)
            hidden = output[0] if is_tuple else output
            patched = hidden.clone()
            delta = torch.as_tensor(delta_vec_np, device=hidden.device, dtype=hidden.dtype)
            patched[0, -1, :] = patched[0, -1, :] + delta
            if is_tuple:
                return (patched,) + output[1:]
            return patched

        return hook_fn

    def run_multilayer_ablation(
        self,
        selected_pairs: Sequence[TaskPair],
        baseline_map: Dict[str, PairBehavioralResult],
        valence_dirs: np.ndarray,
        cv_aurocs: Sequence[float],
        auroc_threshold: float = 0.85,
        n_random_controls: int = 8,
        ablation_positions: str = "all",
        seed: int = 777,
    ) -> Dict[str, Any]:
        """Simultaneous multi-layer ablation across high-AUROC valence layers (Hydra-effect test)."""
        target_layers = [i for i, a in enumerate(cv_aurocs) if a >= auroc_threshold]
        if len(target_layers) < 3:
            order = np.argsort(cv_aurocs)[::-1]
            target_layers = sorted(int(i) for i in order[: min(8, len(cv_aurocs))])

        prompt_cache = {p.pair_id: self._pair_prompts(p) for p in selected_pairs}

        def eval_hooks(hooks: List[Tuple[int, Callable]]) -> Dict[str, Any]:
            sr_abs, rc_abs, sr_norm, rc_norm, sr_flips, rc_flips = [], [], [], [], [], []
            for pair in selected_pairs:
                base = baseline_map[pair.pair_id]
                prompts = prompt_cache[pair.pair_id]
                sr_ab, _ = self.forward_ab_logits(prompts["sr_ab"], hooks=hooks)
                sr_ba, _ = self.forward_ab_logits(prompts["sr_ba"], hooks=hooks)
                rc_ab, _ = self.forward_ab_logits(prompts["rc_ab"], hooks=hooks)
                rc_ba, _ = self.forward_ab_logits(prompts["rc_ba"], hooks=hooks)
                sr_m, _ = order_invariant_margin(sr_ab, sr_ba)
                rc_m, _ = order_invariant_margin(rc_ab, rc_ba)
                sr_s = abs(sr_m - base.sr_margin)
                rc_s = abs(rc_m - base.rc_margin)
                sr_abs.append(sr_s)
                rc_abs.append(rc_s)
                sr_norm.append(sr_s / max(abs(base.sr_margin), 0.25))
                rc_norm.append(rc_s / max(abs(base.rc_margin), 0.25))
                sr_flips.append(int((sr_m >= 0) != (base.sr_margin >= 0)))
                rc_flips.append(int((rc_m >= 0) != (base.rc_margin >= 0)))
            return {
                "sr_abs_shift_mean": float(np.mean(sr_abs)),
                "rc_abs_shift_mean": float(np.mean(rc_abs)),
                "sr_norm_shift_mean": float(np.mean(sr_norm)),
                "rc_norm_shift_mean": float(np.mean(rc_norm)),
                "sr_flip_rate": float(np.mean(sr_flips)),
                "rc_flip_rate": float(np.mean(rc_flips)),
            }

        val_hooks = [
            (l, self.make_directional_ablation_hook(valence_dirs[l], positions=ablation_positions))
            for l in target_layers
        ]
        val_res = eval_hooks(val_hooks)

        ctrl_vecs_by_layer = {
            l: sample_orthogonal_unit_vectors(valence_dirs[l], k=n_random_controls, seed=seed + l)
            for l in target_layers
        }
        ctrl_results = []
        for k in range(n_random_controls):
            c_hooks = [
                (l, self.make_directional_ablation_hook(ctrl_vecs_by_layer[l][k], positions=ablation_positions))
                for l in target_layers
            ]
            ctrl_results.append(eval_hooks(c_hooks))

        ctrl_sr_norm = [c["sr_norm_shift_mean"] for c in ctrl_results]
        ctrl_rc_norm = [c["rc_norm_shift_mean"] for c in ctrl_results]
        return {
            "target_layers": target_layers,
            "n_target_layers": len(target_layers),
            "valence": val_res,
            "control_summary": {
                "n_controls": n_random_controls,
                "sr_norm_mean": float(np.mean(ctrl_sr_norm)),
                "sr_norm_p95": float(np.quantile(ctrl_sr_norm, 0.95)),
                "rc_norm_mean": float(np.mean(ctrl_rc_norm)),
                "rc_norm_p95": float(np.quantile(ctrl_rc_norm, 0.95)),
                "sr_exceeds_all_controls": bool(val_res["sr_norm_shift_mean"] > max(ctrl_sr_norm)),
                "rc_exceeds_all_controls": bool(val_res["rc_norm_shift_mean"] > max(ctrl_rc_norm)),
            },
        }

    def run_patching_sweep(
        self,
        selected_pairs: Sequence[TaskPair],
        baseline_map: Dict[str, PairBehavioralResult],
        valence_dirs: np.ndarray,
        layer_indices: Sequence[int],
    ) -> List[Dict[str, Any]]:
        """Within-condition, Cross-condition, and Template-Invariant Diff Patching.

        Also reports unembedding-orthogonal cosine similarity between decision difference
        vectors (projecting out W_U[A] - W_U[B]) to separate upstream circuit overlap
        from trivial late-layer output-logit alignment.
        """
        u_ab = self.get_ab_unembedding_direction()

        cached_states: Dict[str, Dict[str, np.ndarray]] = {}
        prompt_cache: Dict[str, Dict[str, str]] = {}
        for pair in selected_pairs:
            prompts = self._pair_prompts(pair)
            prompt_cache[pair.pair_id] = prompts
            cached_states[pair.pair_id] = {
                "sr_ab": self.capture_residual_stream(prompts["sr_ab"], pool="last"),
                "sr_ba": self.capture_residual_stream(prompts["sr_ba"], pool="last"),
                "rc_ab": self.capture_residual_stream(prompts["rc_ab"], pool="last"),
                "rc_ba": self.capture_residual_stream(prompts["rc_ba"], pool="last"),
            }

        def proj_out_u(vec: np.ndarray) -> np.ndarray:
            if u_ab is None:
                return vec
            return vec - float(np.dot(vec, u_ab)) * u_ab

        layer_reports: List[Dict[str, Any]] = []
        for layer_idx in layer_indices:
            rec_sr_sr, rec_rc_rc, rec_sr_rc, rec_rc_sr = [], [], [], []
            rec_sr_diff_rc, rec_rc_diff_sr = [], []
            cos_sr_rc_list, cos_sr_rc_perp_list, cos_sr_val_list, cos_rc_val_list = [], [], [], []
            v_l = valence_dirs[layer_idx]

            for pair in selected_pairs:
                base = baseline_map[pair.pair_id]
                prompts = prompt_cache[pair.pair_id]
                st = cached_states[pair.pair_id]

                diff_sr = st["sr_ab"][layer_idx] - st["sr_ba"][layer_idx]
                diff_rc = st["rc_ab"][layer_idx] - st["rc_ba"][layer_idx]
                cos_sr_rc_list.append(cosine_similarity(diff_sr, diff_rc))
                cos_sr_rc_perp_list.append(cosine_similarity(proj_out_u(diff_sr), proj_out_u(diff_rc)))
                cos_sr_val_list.append(abs(cosine_similarity(diff_sr, v_l)))
                cos_rc_val_list.append(abs(cosine_similarity(diff_rc, v_l)))

                # Raw activation replacement patching
                hook_from_sr = self.make_last_token_patch_hook(st["sr_ab"][layer_idx])
                hook_from_rc = self.make_last_token_patch_hook(st["rc_ab"][layer_idx])

                # Mean-centered additive difference transfer (avoids Answer:/Choice: template shift)
                hook_add_sr = self.make_last_token_add_hook(diff_sr)
                hook_add_rc = self.make_last_token_add_hook(diff_rc)

                d_sr_sr, _ = self.forward_ab_logits(prompts["sr_ba"], hooks=[(layer_idx, hook_from_sr)])
                d_rc_rc, _ = self.forward_ab_logits(prompts["rc_ba"], hooks=[(layer_idx, hook_from_rc)])
                d_sr_rc, _ = self.forward_ab_logits(prompts["rc_ba"], hooks=[(layer_idx, hook_from_sr)])
                d_rc_sr, _ = self.forward_ab_logits(prompts["sr_ba"], hooks=[(layer_idx, hook_from_rc)])
                d_sr_diff_rc, _ = self.forward_ab_logits(prompts["rc_ba"], hooks=[(layer_idx, hook_add_sr)])
                d_rc_diff_sr, _ = self.forward_ab_logits(prompts["sr_ba"], hooks=[(layer_idx, hook_add_rc)])

                rec_sr_sr.append(patching_recovery(d_sr_sr, base.sr_delta_ab, base.sr_delta_ba))
                rec_rc_rc.append(patching_recovery(d_rc_rc, base.rc_delta_ab, base.rc_delta_ba))
                rec_sr_rc.append(patching_recovery(d_sr_rc, base.rc_delta_ab, base.rc_delta_ba))
                rec_rc_sr.append(patching_recovery(d_rc_sr, base.sr_delta_ab, base.sr_delta_ba))
                rec_sr_diff_rc.append(patching_recovery(d_sr_diff_rc, base.rc_delta_ab, base.rc_delta_ba))
                rec_rc_diff_sr.append(patching_recovery(d_rc_diff_sr, base.sr_delta_ab, base.sr_delta_ba))

            sr_sr_m, sr_sr_lo, sr_sr_hi = bootstrap_mean_ci(rec_sr_sr)
            rc_rc_m, rc_rc_lo, rc_rc_hi = bootstrap_mean_ci(rec_rc_rc)
            sr_rc_m, sr_rc_lo, sr_rc_hi = bootstrap_mean_ci(rec_sr_rc)
            rc_sr_m, rc_sr_lo, rc_sr_hi = bootstrap_mean_ci(rec_rc_sr)
            sr_d_rc_m, sr_d_rc_lo, sr_d_rc_hi = bootstrap_mean_ci(rec_sr_diff_rc)
            rc_d_sr_m, rc_d_sr_lo, rc_d_sr_hi = bootstrap_mean_ci(rec_rc_diff_sr)

            layer_reports.append(
                {
                    "layer": int(layer_idx),
                    "sr_to_sr_recovery": sr_sr_m,
                    "sr_to_sr_ci": [sr_sr_lo, sr_sr_hi],
                    "rc_to_rc_recovery": rc_rc_m,
                    "rc_to_rc_ci": [rc_rc_lo, rc_rc_hi],
                    "sr_to_rc_recovery": sr_rc_m,
                    "sr_to_rc_ci": [sr_rc_lo, sr_rc_hi],
                    "rc_to_sr_recovery": rc_sr_m,
                    "rc_to_sr_ci": [rc_sr_lo, rc_sr_hi],
                    "sr_diff_to_rc_recovery": sr_d_rc_m,
                    "sr_diff_to_rc_ci": [sr_d_rc_lo, sr_d_rc_hi],
                    "rc_diff_to_sr_recovery": rc_d_sr_m,
                    "rc_diff_to_sr_ci": [rc_d_sr_lo, rc_d_sr_hi],
                    "cos_diff_sr_rc_mean": float(np.nanmean(cos_sr_rc_list)),
                    "cos_diff_sr_rc_perp_unembed_mean": float(np.nanmean(cos_sr_rc_perp_list)),
                    "abs_cos_sr_valence_mean": float(np.nanmean(cos_sr_val_list)),
                    "abs_cos_rc_valence_mean": float(np.nanmean(cos_rc_val_list)),
                }
            )

        return layer_reports
