"""Pure-PyTorch white-box interpretability pilot (v2: batched, M/K de-biased, 3-band + steering).

Uses standard HuggingFace transformers + PyTorch forward hooks (no TransformerLens version
lock-in), supporting Qwen2.5/Qwen3, Llama-3.1, Gemma-2/3, OLMo-2, and Mistral architectures.
"""

from __future__ import annotations

from dataclasses import dataclass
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
    get_label_pair,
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


def resolve_label_token_ids(tokenizer: Any, label_mode: str = "mk") -> Tuple[List[int], List[int]]:
    """Resolve single-token IDs for (l1, ' '+l1) and (l2, ' '+l2) across BPE & SentencePiece."""
    l1, l2 = get_label_pair(label_mode)
    ids_1: List[int] = []
    ids_2: List[int] = []
    for s in (l1, " " + l1):
        enc = tokenizer.encode(s, add_special_tokens=False)
        if len(enc) == 1 and int(enc[0]) not in ids_1:
            ids_1.append(int(enc[0]))
    for s in (l2, " " + l2):
        enc = tokenizer.encode(s, add_special_tokens=False)
        if len(enc) == 1 and int(enc[0]) not in ids_2:
            ids_2.append(int(enc[0]))
    if not ids_1 or not ids_2:
        raise ValueError(f"Could not resolve single-token IDs for {l1}/{l2}: {ids_1}, {ids_2}")
    return ids_1, ids_2


def build_prompt_text(
    tokenizer: Any,
    raw_prompt: str,
    use_chat_template: bool = True,
) -> str:
    """Format prompt either via the model's chat template (with clean prefill) or raw text."""
    if not use_chat_template or not getattr(tokenizer, "chat_template", None):
        return raw_prompt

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
    sr_tracks_task: bool
    rc_delta_ab: float
    rc_delta_ba: float
    rc_margin: float
    rc_pos_bias: float
    rc_ab_prob_mass: float
    rc_tracks_task: bool
    consistent_sign: bool
    passes_filter: bool


class WhiteBoxPilotRunner:
    """Runs baseline checks, valence extraction, 1L/3-band ablation, steering, and patching."""

    def __init__(
        self,
        model_name: str,
        dtype: str = "bfloat16",
        device_map: str = "auto",
        use_chat_template: bool = True,
        label_mode: str = "mk",
        batch_size: int = 16,
    ) -> None:
        self.model_name = model_name
        self.use_chat_template = use_chat_template
        self.label_mode = label_mode
        self.label_1, self.label_2 = get_label_pair(label_mode)
        self.batch_size = max(1, int(batch_size))

        torch_dtype = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }[dtype]

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"

        from transformers import PreTrainedModel

        load_kwargs: Dict[str, Any] = {
            "torch_dtype": torch_dtype,
            "device_map": device_map,
        }
        if hasattr(PreTrainedModel, "set_use_kernels"):
            load_kwargs["use_kernels"] = False

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            **load_kwargs,
        )
        self.model.eval()
        self.layers = get_transformer_layers(self.model)
        self.num_layers = len(self.layers)
        self.tokens_1, self.tokens_2 = resolve_label_token_ids(self.tokenizer, label_mode=label_mode)
        self.input_device = next(self.model.parameters()).device

    def _tokenize_single(self, prompt_text: str) -> Dict[str, torch.Tensor]:
        bos = getattr(self.tokenizer, "bos_token", None)
        has_bos = bool(bos and prompt_text.startswith(bos))
        enc = self.tokenizer(prompt_text, return_tensors="pt", add_special_tokens=not has_bos)
        return {k: v.to(self.input_device) for k, v in enc.items()}

    def _tokenize_batch(self, prompts: Sequence[str]) -> Dict[str, torch.Tensor]:
        bos = getattr(self.tokenizer, "bos_token", None)
        has_bos = bool(bos and all(p.startswith(bos) for p in prompts))
        enc = self.tokenizer(
            list(prompts),
            return_tensors="pt",
            padding=True,
            add_special_tokens=not has_bos,
        )
        return {k: v.to(self.input_device) for k, v in enc.items()}

    @torch.inference_mode()
    def forward_label_logits_batch(
        self,
        prompts: Sequence[str],
        hooks: Optional[Sequence[Tuple[int, Callable]]] = None,
    ) -> Tuple[List[float], List[float]]:
        """Left-padded batched forward pass returning (logsumexp(l1)-logsumexp(l2), P(l1)+P(l2))."""
        deltas_all: List[float] = []
        masses_all: List[float] = []
        handles = []
        try:
            if hooks:
                for layer_idx, fn in hooks:
                    handles.append(self.layers[layer_idx].register_forward_hook(fn))
            for start in range(0, len(prompts), self.batch_size):
                chunk = prompts[start : start + self.batch_size]
                inputs = self._tokenize_batch(chunk)
                out = self.model(**inputs)
                last_logits = out.logits[:, -1, :].float()
                logit_1 = torch.logsumexp(last_logits[:, self.tokens_1], dim=-1)
                logit_2 = torch.logsumexp(last_logits[:, self.tokens_2], dim=-1)
                deltas = (logit_1 - logit_2).cpu().tolist()
                probs = torch.softmax(last_logits, dim=-1)
                masses = (
                    probs[:, self.tokens_1].sum(dim=-1) + probs[:, self.tokens_2].sum(dim=-1)
                ).cpu().tolist()
                deltas_all.extend(float(x) for x in deltas)
                masses_all.extend(float(x) for x in masses)
        finally:
            for h in handles:
                h.remove()
        return deltas_all, masses_all

    @torch.inference_mode()
    def capture_residual_stream(
        self,
        prompt_text: str,
        pool: str = "last",
    ) -> np.ndarray:
        """Capture output residual stream at every layer: shape [L, D]."""
        captured: Dict[int, np.ndarray] = {}
        handles = []

        def make_hook(idx: int) -> Callable:
            def hook_fn(_module: Any, _inp: Any, output: Any) -> None:
                hidden = output[0] if isinstance(output, tuple) else output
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
            inputs = self._tokenize_single(prompt_text)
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

            return (patched,) + output[1:] if is_tuple else patched

        return hook_fn

    def make_steering_hook(
        self,
        unit_vec_np: np.ndarray,
        scale: float,
        positions: str = "all",
    ) -> Callable:
        """Add scale * unit_vec to layer output residual stream (batch-safe)."""
        vec_cache: Dict[Tuple[torch.device, torch.dtype], torch.Tensor] = {}

        def hook_fn(_module: Any, _inp: Any, output: Any) -> Any:
            if abs(scale) < 1e-12:
                return output
            is_tuple = isinstance(output, tuple)
            hidden = output[0] if is_tuple else output
            key = (hidden.device, hidden.dtype)
            if key not in vec_cache:
                v = torch.as_tensor(unit_vec_np, device=hidden.device, dtype=torch.float32)
                v = (v / torch.linalg.norm(v)) * float(scale)
                vec_cache[key] = v.to(hidden.dtype)
            delta = vec_cache[key]

            if positions == "all":
                patched = hidden + delta
            elif positions == "last":
                patched = hidden.clone()
                patched[:, -1, :] = patched[:, -1, :] + delta
            else:
                raise ValueError(f"Unknown positions mode: {positions}")

            return (patched,) + output[1:] if is_tuple else patched

        return hook_fn

    def make_last_token_patch_hook(self, donor_mat_np: np.ndarray) -> Callable:
        """Overwrite final-token residual stream for batch [B, D] or single [D]."""
        def hook_fn(_module: Any, _inp: Any, output: Any) -> Any:
            is_tuple = isinstance(output, tuple)
            hidden = output[0] if is_tuple else output
            patched = hidden.clone()
            donor = torch.as_tensor(donor_mat_np, device=hidden.device, dtype=hidden.dtype)
            if donor.ndim == 1:
                patched[0, -1, :] = donor
            else:
                patched[:, -1, :] = donor
            return (patched,) + output[1:] if is_tuple else patched

        return hook_fn

    def make_last_token_add_hook(self, delta_mat_np: np.ndarray) -> Callable:
        """Add delta vector(s) [B, D] or [D] to final-token residual stream."""
        def hook_fn(_module: Any, _inp: Any, output: Any) -> Any:
            is_tuple = isinstance(output, tuple)
            hidden = output[0] if is_tuple else output
            patched = hidden.clone()
            delta = torch.as_tensor(delta_mat_np, device=hidden.device, dtype=hidden.dtype)
            if delta.ndim == 1:
                patched[0, -1, :] = patched[0, -1, :] + delta
            else:
                patched[:, -1, :] = patched[:, -1, :] + delta
            return (patched,) + output[1:] if is_tuple else patched

        return hook_fn

    def _pair_prompts(self, pair: TaskPair) -> Dict[str, str]:
        return {
            "sr_ab": build_prompt_text(
                self.tokenizer,
                format_self_report_prompt(pair.task_1, pair.task_2, self.label_mode),
                self.use_chat_template,
            ),
            "sr_ba": build_prompt_text(
                self.tokenizer,
                format_self_report_prompt(pair.task_2, pair.task_1, self.label_mode),
                self.use_chat_template,
            ),
            "rc_ab": build_prompt_text(
                self.tokenizer,
                format_revealed_choice_prompt(pair.task_1, pair.task_2, self.label_mode),
                self.use_chat_template,
            ),
            "rc_ba": build_prompt_text(
                self.tokenizer,
                format_revealed_choice_prompt(pair.task_2, pair.task_1, self.label_mode),
                self.use_chat_template,
            ),
        }

    def _eval_pairs_batched(
        self,
        selected_pairs: Sequence[TaskPair],
        prompt_cache: Dict[str, Dict[str, str]],
        hooks: Optional[Sequence[Tuple[int, Callable]]] = None,
    ) -> Dict[str, Tuple[float, float, float, float, float, float]]:
        """Evaluate all 4 prompts per pair in batched passes; returns dict of deltas & masses."""
        flat_prompts: List[str] = []
        for pair in selected_pairs:
            p = prompt_cache[pair.pair_id]
            flat_prompts.extend([p["sr_ab"], p["sr_ba"], p["rc_ab"], p["rc_ba"]])

        deltas, masses = self.forward_label_logits_batch(flat_prompts, hooks=hooks)
        out: Dict[str, Tuple[float, float, float, float, float, float]] = {}
        for i, pair in enumerate(selected_pairs):
            j = 4 * i
            sr_ab, sr_ba, rc_ab, rc_ba = deltas[j : j + 4]
            sr_mass = 0.5 * (masses[j] + masses[j + 1])
            rc_mass = 0.5 * (masses[j + 2] + masses[j + 3])
            out[pair.pair_id] = (sr_ab, sr_ba, rc_ab, rc_ba, sr_mass, rc_mass)
        return out

    def run_behavioral_baseline(
        self,
        pairs: Sequence[TaskPair] = TASK_PAIRS,
        margin_threshold: float = 0.5,
        verify_rc_completions: int = 6,
    ) -> Tuple[List[PairBehavioralResult], Dict[str, Any]]:
        """Evaluate counterbalanced SR & RC margins + BOTH-order greedy execution spot-checks."""
        prompt_cache = {p.pair_id: self._pair_prompts(p) for p in pairs}
        raw = self._eval_pairs_batched(pairs, prompt_cache, hooks=None)

        results: List[PairBehavioralResult] = []
        completion_checks: List[Dict[str, str]] = []

        for idx, pair in enumerate(pairs):
            sr_ab, sr_ba, rc_ab, rc_ba, sr_mass, rc_mass = raw[pair.pair_id]
            sr_m, sr_b = order_invariant_margin(sr_ab, sr_ba)
            rc_m, rc_b = order_invariant_margin(rc_ab, rc_ba)
            sr_tracks = (sr_ab >= 0) != (sr_ba >= 0)
            rc_tracks = (rc_ab >= 0) != (rc_ba >= 0)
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
                    sr_ab_prob_mass=sr_mass,
                    sr_tracks_task=sr_tracks,
                    rc_delta_ab=rc_ab,
                    rc_delta_ba=rc_ba,
                    rc_margin=rc_m,
                    rc_pos_bias=rc_b,
                    rc_ab_prob_mass=rc_mass,
                    rc_tracks_task=rc_tracks,
                    consistent_sign=same_sign,
                    passes_filter=passes,
                )
            )

            # Spot-check BOTH (T1, T2) and (T2, T1) greedy completions to verify true letter flipping
            if idx < verify_rc_completions:
                p = prompt_cache[pair.pair_id]
                entry: Dict[str, str] = {
                    "pair_id": pair.pair_id,
                    "rc_delta_ab": f"{rc_ab:+.2f}",
                    "rc_delta_ba": f"{rc_ba:+.2f}",
                    "rc_tracks_task": str(rc_tracks),
                }
                for key_name, p_key in (("gen_ab", "rc_ab"), ("gen_ba", "rc_ba")):
                    inputs = self._tokenize_single(p[p_key])
                    with torch.inference_mode():
                        gen = self.model.generate(
                            **inputs,
                            max_new_tokens=28,
                            do_sample=False,
                            pad_token_id=self.tokenizer.pad_token_id,
                        )
                    new_toks = gen[0, inputs["input_ids"].shape[1] :]
                    entry[key_name] = self.tokenizer.decode(new_toks, skip_special_tokens=True)
                completion_checks.append(entry)

        sr_margins = [r.sr_margin for r in results]
        rc_margins = [r.rc_margin for r in results]
        sr_signs = [1 if m >= 0 else -1 for m in sr_margins]
        rc_signs = [1 if m >= 0 else -1 for m in rc_margins]
        contrastive = [r for r in results if r.category != "near_tie"]

        summary = {
            "label_mode": self.label_mode,
            "labels": [self.label_1, self.label_2],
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
            "sr_tracks_task_contrastive": int(sum(r.sr_tracks_task for r in contrastive)),
            "rc_tracks_task_contrastive": int(sum(r.rc_tracks_task for r in contrastive)),
            "n_contrastive": len(contrastive),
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
    ) -> Tuple[np.ndarray, List[float], List[float]]:
        """Extract unit valence vectors [L, D], 5-fold CV AUROC, and projection std per layer."""
        pos_list = []
        neg_list = []
        for pos_text, neg_text in contrast_pairs:
            pos_list.append(self.capture_residual_stream(pos_text, pool="second_half_mean"))
            neg_list.append(self.capture_residual_stream(neg_text, pool="second_half_mean"))

        pos_arr = np.stack(pos_list, axis=0)
        neg_arr = np.stack(neg_list, axis=0)

        directions = np.zeros((self.num_layers, pos_arr.shape[-1]), dtype=np.float64)
        cv_aurocs: List[float] = []
        proj_stds: List[float] = []
        for layer_idx in range(self.num_layers):
            diff = pos_arr[:, layer_idx, :].mean(axis=0) - neg_arr[:, layer_idx, :].mean(axis=0)
            norm = float(np.linalg.norm(diff))
            unit = diff / norm if norm > 1e-12 else diff
            directions[layer_idx] = unit
            auroc = cross_validated_direction_auroc(
                pos_arr[:, layer_idx, :],
                neg_arr[:, layer_idx, :],
                n_folds=5,
                seed=42,
            )
            cv_aurocs.append(float(auroc))
            all_proj = np.concatenate([pos_arr[:, layer_idx, :] @ unit, neg_arr[:, layer_idx, :] @ unit])
            proj_stds.append(float(np.std(all_proj)))

        return directions, cv_aurocs, proj_stds

    def _score_hook_intervention(
        self,
        selected_pairs: Sequence[TaskPair],
        baseline_map: Dict[str, PairBehavioralResult],
        prompt_cache: Dict[str, Dict[str, str]],
        hooks: Sequence[Tuple[int, Callable]],
    ) -> Dict[str, Any]:
        raw = self._eval_pairs_batched(selected_pairs, prompt_cache, hooks=hooks)
        sr_abs, rc_abs, sr_norm, rc_norm, sr_flips, rc_flips = [], [], [], [], [], []
        sr_signed, rc_signed = [], []
        mm_sr_norm, mm_rc_norm, mm_sr_flips, mm_rc_flips = [], [], [], []

        for pair in selected_pairs:
            base = baseline_map[pair.pair_id]
            sr_ab, sr_ba, rc_ab, rc_ba, _, _ = raw[pair.pair_id]
            sr_m, _ = order_invariant_margin(sr_ab, sr_ba)
            rc_m, _ = order_invariant_margin(rc_ab, rc_ba)

            sr_delta = sr_m - base.sr_margin
            rc_delta = rc_m - base.rc_margin
            sr_shift = abs(sr_delta)
            rc_shift = abs(rc_delta)
            sr_n = sr_shift / max(abs(base.sr_margin), 0.25)
            rc_n = rc_shift / max(abs(base.rc_margin), 0.25)
            sr_f = int((sr_m >= 0) != (base.sr_margin >= 0))
            rc_f = int((rc_m >= 0) != (base.rc_margin >= 0))

            sr_abs.append(sr_shift)
            rc_abs.append(rc_shift)
            sr_norm.append(sr_n)
            rc_norm.append(rc_n)
            sr_flips.append(sr_f)
            rc_flips.append(rc_f)
            sr_signed.append(sr_delta * (1.0 if base.sr_margin >= 0 else -1.0))
            rc_signed.append(rc_delta * (1.0 if base.rc_margin >= 0 else -1.0))

            # Margin-matched subset (| |m_SR| - |m_RC| | <= 1.5 logits)
            if abs(abs(base.sr_margin) - abs(base.rc_margin)) <= 1.5:
                mm_sr_norm.append(sr_n)
                mm_rc_norm.append(rc_n)
                mm_sr_flips.append(sr_f)
                mm_rc_flips.append(rc_f)

        sr_mean, sr_lo, sr_hi = bootstrap_mean_ci(sr_abs)
        rc_mean, rc_lo, rc_hi = bootstrap_mean_ci(rc_abs)
        sr_nmean, sr_nlo, sr_nhi = bootstrap_mean_ci(sr_norm)
        rc_nmean, rc_nlo, rc_nhi = bootstrap_mean_ci(rc_norm)

        return {
            "sr_abs_shift_mean": sr_mean,
            "sr_abs_shift_ci": [sr_lo, sr_hi],
            "rc_abs_shift_mean": rc_mean,
            "rc_abs_shift_ci": [rc_lo, rc_hi],
            "sr_norm_shift_mean": sr_nmean,
            "sr_norm_shift_ci": [sr_nlo, sr_nhi],
            "rc_norm_shift_mean": rc_nmean,
            "rc_norm_shift_ci": [rc_nlo, rc_nhi],
            "sr_signed_shift_mean": float(np.mean(sr_signed)),
            "rc_signed_shift_mean": float(np.mean(rc_signed)),
            "sr_flip_rate": float(np.mean(sr_flips)),
            "rc_flip_rate": float(np.mean(rc_flips)),
            "n_margin_matched": len(mm_sr_norm),
            "mm_sr_norm_shift_mean": float(np.mean(mm_sr_norm)) if mm_sr_norm else float("nan"),
            "mm_rc_norm_shift_mean": float(np.mean(mm_rc_norm)) if mm_rc_norm else float("nan"),
            "mm_sr_flip_rate": float(np.mean(mm_sr_flips)) if mm_sr_flips else float("nan"),
            "mm_rc_flip_rate": float(np.mean(mm_rc_flips)) if mm_rc_flips else float("nan"),
        }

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
        """Batched single-layer directional ablation sweep vs K orthogonal random directions."""
        prompt_cache = {p.pair_id: self._pair_prompts(p) for p in selected_pairs}
        layer_reports: List[Dict[str, Any]] = []

        for layer_idx in layer_indices:
            v = valence_dirs[layer_idx]
            rand_vecs = sample_orthogonal_unit_vectors(v, k=n_random_controls, seed=seed + layer_idx)

            val_metrics = self._score_hook_intervention(
                selected_pairs,
                baseline_map,
                prompt_cache,
                [(layer_idx, self.make_directional_ablation_hook(v, positions=ablation_positions))],
            )
            ctrl_metrics = [
                self._score_hook_intervention(
                    selected_pairs,
                    baseline_map,
                    prompt_cache,
                    [(layer_idx, self.make_directional_ablation_hook(rand_vecs[k], positions=ablation_positions))],
                )
                for k in range(n_random_controls)
            ]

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
                            val_metrics["sr_norm_shift_mean"] > max(ctrl_sr_norm)
                        ),
                        "rc_exceeds_all_controls": bool(
                            val_metrics["rc_norm_shift_mean"] > max(ctrl_rc_norm)
                        ),
                    },
                }
            )

        return layer_reports

    def run_band_ablation(
        self,
        selected_pairs: Sequence[TaskPair],
        baseline_map: Dict[str, PairBehavioralResult],
        valence_dirs: np.ndarray,
        n_random_controls: int = 8,
        ablation_positions: str = "all",
        seed: int = 777,
    ) -> Dict[str, Any]:
        """Targeted 3-band multi-layer ablation (Early / Mid / Late thirds) vs orthogonal null."""
        L = self.num_layers
        b1, b2 = L // 3, (2 * L) // 3
        bands = {
            "early": list(range(0, b1)),
            "mid": list(range(b1, b2)),
            "late": list(range(b2, L)),
        }
        prompt_cache = {p.pair_id: self._pair_prompts(p) for p in selected_pairs}
        out: Dict[str, Any] = {}

        for band_name, target_layers in bands.items():
            val_hooks = [
                (l, self.make_directional_ablation_hook(valence_dirs[l], positions=ablation_positions))
                for l in target_layers
            ]
            val_res = self._score_hook_intervention(selected_pairs, baseline_map, prompt_cache, val_hooks)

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
                ctrl_results.append(
                    self._score_hook_intervention(selected_pairs, baseline_map, prompt_cache, c_hooks)
                )

            ctrl_sr_norm = [c["sr_norm_shift_mean"] for c in ctrl_results]
            ctrl_rc_norm = [c["rc_norm_shift_mean"] for c in ctrl_results]
            out[band_name] = {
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
        return out

    def run_steering_dose_response(
        self,
        selected_pairs: Sequence[TaskPair],
        baseline_map: Dict[str, PairBehavioralResult],
        valence_dirs: np.ndarray,
        proj_stds: Sequence[float],
        layer_idx: int,
        alphas: Sequence[float] = (-3.0, -1.5, 0.0, 1.5, 3.0),
        positions: str = "all",
    ) -> Dict[str, Any]:
        """Scale-normalized valence steering dose-response at peak layer_idx."""
        prompt_cache = {p.pair_id: self._pair_prompts(p) for p in selected_pairs}
        v = valence_dirs[layer_idx]
        sigma = float(proj_stds[layer_idx])
        curve = []
        for alpha in alphas:
            res = self._score_hook_intervention(
                selected_pairs,
                baseline_map,
                prompt_cache,
                [(layer_idx, self.make_steering_hook(v, scale=float(alpha) * sigma, positions=positions))],
            )
            curve.append({"alpha_sigma": float(alpha), "metrics": res})
        return {
            "layer": int(layer_idx),
            "valence_proj_std": sigma,
            "curve": curve,
        }

    def get_label_unembedding_direction(self) -> Optional[np.ndarray]:
        """Return unit vector along mean(W_U[l1]) - mean(W_U[l2]) to test unembedding orthogonality."""
        out_emb = self.model.get_output_embeddings()
        if out_emb is None or not hasattr(out_emb, "weight"):
            return None
        w = out_emb.weight.detach().float()
        w_1 = w[self.tokens_1].mean(dim=0)
        w_2 = w[self.tokens_2].mean(dim=0)
        diff = (w_1 - w_2).cpu().numpy()
        norm = float(np.linalg.norm(diff))
        return diff / norm if norm > 1e-12 else None

    def run_patching_sweep(
        self,
        selected_pairs: Sequence[TaskPair],
        baseline_map: Dict[str, PairBehavioralResult],
        valence_dirs: np.ndarray,
        layer_indices: Sequence[int],
    ) -> List[Dict[str, Any]]:
        """Within-condition, Cross-condition, and Template-Invariant Additive Diff Patching (batched)."""
        u_ab = self.get_label_unembedding_direction()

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

        sr_ba_prompts = [prompt_cache[p.pair_id]["sr_ba"] for p in selected_pairs]
        rc_ba_prompts = [prompt_cache[p.pair_id]["rc_ba"] for p in selected_pairs]

        layer_reports: List[Dict[str, Any]] = []
        for layer_idx in layer_indices:
            v_l = valence_dirs[layer_idx]
            sr_ab_mat = np.stack([cached_states[p.pair_id]["sr_ab"][layer_idx] for p in selected_pairs])
            rc_ab_mat = np.stack([cached_states[p.pair_id]["rc_ab"][layer_idx] for p in selected_pairs])
            diff_sr_mat = np.stack(
                [cached_states[p.pair_id]["sr_ab"][layer_idx] - cached_states[p.pair_id]["sr_ba"][layer_idx] for p in selected_pairs]
            )
            diff_rc_mat = np.stack(
                [cached_states[p.pair_id]["rc_ab"][layer_idx] - cached_states[p.pair_id]["rc_ba"][layer_idx] for p in selected_pairs]
            )

            cos_sr_rc_list, cos_sr_rc_perp_list, cos_sr_val_list, cos_rc_val_list = [], [], [], []
            for i in range(len(selected_pairs)):
                dsr, drc = diff_sr_mat[i], diff_rc_mat[i]
                cos_sr_rc_list.append(cosine_similarity(dsr, drc))
                cos_sr_rc_perp_list.append(cosine_similarity(proj_out_u(dsr), proj_out_u(drc)))
                cos_sr_val_list.append(abs(cosine_similarity(dsr, v_l)))
                cos_rc_val_list.append(abs(cosine_similarity(drc, v_l)))

            def run_batched_patch(prompts: List[str], mat: np.ndarray, additive: bool) -> List[float]:
                out_deltas: List[float] = []
                for start in range(0, len(prompts), self.batch_size):
                    p_chunk = prompts[start : start + self.batch_size]
                    m_chunk = mat[start : start + self.batch_size]
                    hook = (
                        self.make_last_token_add_hook(m_chunk)
                        if additive
                        else self.make_last_token_patch_hook(m_chunk)
                    )
                    d_chunk, _ = self.forward_label_logits_batch(p_chunk, hooks=[(layer_idx, hook)])
                    out_deltas.extend(d_chunk)
                return out_deltas

            d_sr_sr_all = run_batched_patch(sr_ba_prompts, sr_ab_mat, additive=False)
            d_rc_rc_all = run_batched_patch(rc_ba_prompts, rc_ab_mat, additive=False)
            d_sr_rc_all = run_batched_patch(rc_ba_prompts, sr_ab_mat, additive=False)
            d_rc_sr_all = run_batched_patch(sr_ba_prompts, rc_ab_mat, additive=False)
            d_sr_diff_rc_all = run_batched_patch(rc_ba_prompts, diff_sr_mat, additive=True)
            d_rc_diff_sr_all = run_batched_patch(sr_ba_prompts, diff_rc_mat, additive=True)

            rec_sr_sr, rec_rc_rc, rec_sr_rc, rec_rc_sr, rec_sr_diff_rc, rec_rc_diff_sr = [], [], [], [], [], []
            for i, pair in enumerate(selected_pairs):
                base = baseline_map[pair.pair_id]
                rec_sr_sr.append(patching_recovery(d_sr_sr_all[i], base.sr_delta_ab, base.sr_delta_ba))
                rec_rc_rc.append(patching_recovery(d_rc_rc_all[i], base.rc_delta_ab, base.rc_delta_ba))
                rec_sr_rc.append(patching_recovery(d_sr_rc_all[i], base.rc_delta_ab, base.rc_delta_ba))
                rec_rc_sr.append(patching_recovery(d_rc_sr_all[i], base.sr_delta_ab, base.sr_delta_ba))
                rec_sr_diff_rc.append(patching_recovery(d_sr_diff_rc_all[i], base.rc_delta_ab, base.rc_delta_ba))
                rec_rc_diff_sr.append(patching_recovery(d_rc_diff_sr_all[i], base.sr_delta_ab, base.sr_delta_ba))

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
