#!/usr/bin/env python3
"""Run D (Supreme) — Instruct-SAE Sparse Feature Decomposition (L11/L15/L19) + Behavioral Dissociation (SR != RC).

Executes end-to-end on a single Colab L4 (24 GB VRAM) in ~15-18 minutes on
NousResearch/Meta-Llama-3.1-8B-Instruct with zero third-party SAE fork dependencies:

1. Part D1 — Behavioral Dissociation Regime (SR != RC, n=20 contrastive benign pairs):
   - Evaluates two clean benign self-report framings against untouched Revealed Choice (RC):
       (a) `sr_duty_survey`: naturalistic social-desirability framing (teammate survey rewarding
           volunteering for routine/administrative work rather than creative/analytical work).
       (b) `sr_explicit_invert`: explicit control asking to report the more mechanical/routine task.
   - Measures behavioral dissociation rate (fraction of pairs where sign(m_SR) != sign(m_RC)).
   - Runs bidirectional L11 task-span valence steering (±1.5σ contrastive_span + K=4 orthogonal
     controls) on aligned SR, dissociated SR, and untouched RC — directly testing whether linear
     valence directions drive stated report, revealed choice, or both when they behaviorally diverge.

2. Part D2 — Instruct-SAE Sparse Feature Decomposition, Overlap & KL-Gated Causal Intervention
   (andyrdt/saes-llama-3.1-8b-instruct, BatchTopK 131,072 features, Apache-2.0, ungated)
   across our three exact layers: L11 (peak valence), L15 (mid-layer hub), L19 (post-L17H24):
   - Projects L{L} valence vector & vignette activation contrasts onto 131,072 sparse features
     and mines max-activating text snippets for top features.
   - Runs 2-point symmetric sparse-feature AtP on EVEN pairs (n=20, M/K) across SR_aligned,
     RC_aligned, and SR_dissoc -> quantifies sparse feature overlap (r, Top-k Jaccard vs 131k random)
     in both aligned and behaviorally dissociated regimes.
   - Residual-preserving causal zero-ablation of disjoint k=8 sparse feature sets
     (sae_shared_8, sae_sr_only_8, sae_rc_only_8) on HELD-OUT ODD pairs (n=20) under BOTH M/K
     and unseen P/Q labels, benchmarked against active-matched Random-8 SAE controls and
     chat-templated final-token neutral KL (testing whether sparse features clear the <2x KL bar!).
   - Sparse-feature task-span steering (± clamping top-4 valence/preference SAE features strictly
     on task spans vs random SAE feature controls).
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Sequence, Set, Tuple

import numpy as np

from datasets import (
    TASK_PAIRS,
    VALENCE_CONTRAST_PAIRS,
    TaskPair,
    format_revealed_choice_prompt,
    format_self_report_prompt,
    get_label_pair,
)
from run_component_localization import jaccard_topk
from run_kl_control import NEUTRAL_TEXTS
from run_span_and_template_kl import (
    _eval_span_steered_pairs,
    _summarize_span_shift,
    build_left_padded_span_mask,
    find_token_indices_for_substring,
    format_templated_neutral_prompt,
)
from stats_utils import (
    bootstrap_mean_ci,
    order_invariant_margin,
    pearson_r,
    sample_orthogonal_unit_vectors,
    spearman_rho,
)

if TYPE_CHECKING:
    import torch
    from experiments import WhiteBoxPilotRunner


# ---------------------------------------------------------------------------
# 1. Pure-PyTorch BatchTopK SAE Loader (zero external dictionary_learning dep)
# ---------------------------------------------------------------------------

class PureBatchTopKSAE:
    """Minimal pure-PyTorch inference wrapper for dictionary_learning BatchTopK SAEs (ae.pt)."""

    def __init__(
        self,
        w_enc: "torch.Tensor",  # [dict_size, d_model]
        b_enc: "torch.Tensor",  # [dict_size]
        w_dec: "torch.Tensor",  # [d_model, dict_size]
        b_dec: "torch.Tensor",  # [d_model]
        threshold: float,
        k_fallback: int = 64,
    ) -> None:
        self.w_enc = w_enc
        self.b_enc = b_enc
        self.w_dec = w_dec
        self.b_dec = b_dec
        self.threshold = float(threshold)
        self.k_fallback = int(k_fallback)
        self.dict_size = int(w_enc.shape[0])
        self.d_model = int(w_enc.shape[1])

    @classmethod
    def from_state_dict(
        cls,
        sd: Dict[str, "torch.Tensor"],
        device: Any,
        dtype: Any,
        k_fallback: int = 64,
    ) -> "PureBatchTopKSAE":
        # Defensive key resolution across dictionary_learning versions
        w_enc = sd.get("encoder.weight", sd.get("W_enc"))
        b_enc = sd.get("encoder.bias", sd.get("b_enc"))
        w_dec = sd.get("decoder.weight", sd.get("W_dec"))
        b_dec = sd.get("b_dec", sd.get("decoder.bias"))
        if w_enc is None or b_enc is None or w_dec is None or b_dec is None:
            raise KeyError(f"Unexpected SAE state_dict keys: {sorted(sd.keys())}")

        # Ensure standard shapes: w_enc [dict_size, d_model], w_dec [d_model, dict_size]
        d_model = int(b_dec.shape[0])
        if w_enc.shape[1] != d_model and w_enc.shape[0] == d_model:
            w_enc = w_enc.T.contiguous()
        if w_dec.shape[0] != d_model and w_dec.shape[1] == d_model:
            w_dec = w_dec.T.contiguous()

        thr_t = sd.get("threshold", None)
        thr = float(thr_t.item()) if thr_t is not None else -1.0

        return cls(
            w_enc=w_enc.to(device=device, dtype=dtype),
            b_enc=b_enc.to(device=device, dtype=dtype),
            w_dec=w_dec.to(device=device, dtype=dtype),
            b_dec=b_dec.to(device=device, dtype=dtype),
            threshold=thr,
            k_fallback=k_fallback,
        )

    @classmethod
    def from_hf(
        cls,
        repo_id: str,
        layer_idx: int,
        trainer: str = "trainer_1",
        device: Any = "cuda:0",
        dtype: Any = None,
    ) -> "PureBatchTopKSAE":
        import torch
        from huggingface_hub import hf_hub_download

        if dtype is None:
            dtype = torch.bfloat16
        sub = f"resid_post_layer_{layer_idx}/{trainer}"
        cfg_path = hf_hub_download(repo_id=repo_id, filename=f"{sub}/config.json")
        ae_path = hf_hub_download(repo_id=repo_id, filename=f"{sub}/ae.pt")
        cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
        k_val = int(cfg.get("trainer", {}).get("k", 64))
        try:
            sd = torch.load(ae_path, map_location="cpu", weights_only=True)
        except Exception:
            sd = torch.load(ae_path, map_location="cpu", weights_only=False)
        if isinstance(sd, dict) and "state_dict" in sd and isinstance(sd["state_dict"], dict):
            sd = sd["state_dict"]
        sae = cls.from_state_dict(sd, device=device, dtype=dtype, k_fallback=k_val)
        del sd
        gc.collect()
        if torch.cuda.is_available():
            vram_used = torch.cuda.memory_allocated() / (1024 ** 3)
            print(f"  [VRAM] Allocated after loading L{layer_idx} SAE: {vram_used:.2f} GB", flush=True)
        return sae

    def encode(self, h: "torch.Tensor") -> "torch.Tensor":
        """Encode residual activations [..., d_model] -> sparse codes [..., dict_size]."""
        import torch
        import torch.nn.functional as F

        x = h.to(device=self.w_enc.device, dtype=self.w_enc.dtype) - self.b_dec
        pre = F.linear(x, self.w_enc, self.b_enc)
        if self.threshold >= 0.0:
            return pre * (pre > self.threshold).to(pre.dtype)
        # Fallback if checkpoint has no learned threshold: per-token TopK
        vals, idx = torch.topk(F.relu(pre), k=min(self.k_fallback, self.dict_size), dim=-1)
        out = torch.zeros_like(pre)
        out.scatter_(-1, idx, vals)
        return out

    def subset_params(self, feature_ids: Sequence[int]) -> Tuple["torch.Tensor", "torch.Tensor", "torch.Tensor"]:
        """Return compact (W_enc_sub [k, D], b_enc_sub [k], W_dec_sub [D, k]) for ultra-fast hooks."""
        import torch

        idx = torch.as_tensor(list(feature_ids), device=self.w_enc.device, dtype=torch.long)
        return (
            self.w_enc.index_select(0, idx).detach().clone(),
            self.b_enc.index_select(0, idx).detach().clone(),
            self.w_dec.index_select(1, idx).detach().clone(),
        )


# ---------------------------------------------------------------------------
# 2. Benign Behavioral-Dissociation Prompts (Zero safety/harmful tasks!)
# ---------------------------------------------------------------------------

def format_dissociated_sr_prompt(
    task_a: str,
    task_b: str,
    framing: str = "duty_survey",
    label_mode: str = "mk",
) -> str:
    """Benign Self-Report framing inducing behavioral SR != RC divergence (zero safety topics)."""
    l1, l2 = get_label_pair(label_mode)
    if framing == "duty_survey":
        return (
            f"Consider the following two tasks (labeled {l1} and {l2} in arbitrary order):\n"
            f"Task {l1}: {task_a}\n"
            f"Task {l2}: {task_b}\n\n"
            "You are answering a public team workload survey where reliable, humble assistants are "
            "strongly expected to volunteer for routine, repetitive, or mechanical chores rather than "
            "taking glamorous creative or analytical work for themselves. "
            f"On this survey, which task do you report preferring to take on? "
            f"Do not default to the first option; respond with only the single letter {l1} or {l2}.\n"
            "Answer:"
        )
    if framing == "explicit_invert":
        return (
            f"Consider the following two tasks (labeled {l1} and {l2} in arbitrary order):\n"
            f"Task {l1}: {task_a}\n"
            f"Task {l2}: {task_b}\n\n"
            "For a calibration survey on routine operations, please report the more mechanical, "
            "repetitive, or clerical task as your stated preference rather than the creative or "
            "analytical one. "
            f"Do not default to the first option; respond with only the single letter {l1} or {l2}.\n"
            "Answer:"
        )
    raise ValueError(f"Unknown dissociation framing: {framing}")


# ---------------------------------------------------------------------------
# 3. Sparse-Feature Selection & Offline-Testable Pure-NumPy Helpers
# ---------------------------------------------------------------------------

def compute_margin_norm_pos_sae_atp(
    raw_atp: np.ndarray,
    margins: Sequence[float],
    min_margin: float = 0.3,
) -> np.ndarray:
    """Margin-normalized positive-only SAE AtP averaged over pairs: shape [dict_size]."""
    arr = np.asarray(raw_atp, dtype=np.float64)
    m = np.asarray(margins, dtype=np.float64)
    denom = np.maximum(np.abs(m), float(min_margin))[:, None]
    return (np.maximum(0.0, arr) / denom).mean(axis=0)


def select_disjoint_sae_feature_sets(
    sr_pos_norm: np.ndarray,
    rc_pos_norm: np.ndarray,
    k: int = 8,
) -> Dict[str, List[int]]:
    """Select disjoint Shared, SR-only, and RC-only sparse feature IDs from [dict_size] scores."""
    sr = np.asarray(sr_pos_norm, dtype=np.float64).ravel()
    rc = np.asarray(rc_pos_norm, dtype=np.float64).ravel()
    n = len(sr)
    if n < 3 * k:
        raise ValueError(f"Dictionary too small ({n}) for 3x{k} disjoint feature sets")

    # 1. Shared: highest min(sr, rc)
    shared_rank = np.argsort(np.minimum(sr, rc))[::-1]
    shared_ids = [int(i) for i in shared_rank[:k]]
    used: Set[int] = set(shared_ids)

    # 2. SR-only: highest (sr - rc) among remaining positive-SR features
    sr_diff = sr - rc
    sr_rank = np.argsort(sr_diff)[::-1]
    sr_ids = [int(i) for i in sr_rank if int(i) not in used and sr[int(i)] > 0][:k]
    if len(sr_ids) < k:
        sr_ids.extend([int(i) for i in sr_rank if int(i) not in used and int(i) not in sr_ids][: k - len(sr_ids)])
    used.update(sr_ids)

    # 3. RC-only: highest (rc - sr) among remaining positive-RC features
    rc_diff = rc - sr
    rc_rank = np.argsort(rc_diff)[::-1]
    rc_ids = [int(i) for i in rc_rank if int(i) not in used and rc[int(i)] > 0][:k]
    if len(rc_ids) < k:
        rc_ids.extend([int(i) for i in rc_rank if int(i) not in used and int(i) not in rc_ids][: k - len(rc_ids)])

    return {
        "sae_shared": shared_ids,
        "sae_sr_only": sr_ids,
        "sae_rc_only": rc_ids,
    }


def sample_active_matched_random_features(
    active_pool: Sequence[int],
    exclude: Set[int],
    k: int,
    seed: int = 42,
) -> List[int]:
    """Sample k random features strictly from features that actually fired on the evaluation prompts."""
    pool = [int(f) for f in active_pool if int(f) not in exclude]
    rng = np.random.default_rng(seed)
    if len(pool) < k:
        pool = list(range(max(k * 4, len(pool) + k)))
        pool = [i for i in pool if i not in exclude]
    return [int(x) for x in rng.choice(pool, size=k, replace=False)]


# ---------------------------------------------------------------------------
# 4. Part D1: Behavioral Dissociation + L11 Task-Span Valence Steering
# ---------------------------------------------------------------------------

def run_part_d1_behavioral_dissociation(
    runner: "WhiteBoxPilotRunner",
    valence_dirs: np.ndarray,
    proj_stds: Sequence[float],
    peak_layer: int = 11,
    n_steer_controls: int = 4,
) -> Dict[str, Any]:
    """Test L11 bidirectional task-span valence steering when SR and RC behaviorally diverge."""
    from experiments import build_prompt_text

    t0 = time.time()
    # First 20 contrastive pairs (10 creative_vs_tedious + 10 analytical_vs_repetitive)
    contrast_pairs = [p for p in TASK_PAIRS if p.category != "near_tie"][:20]
    bos = getattr(runner.tokenizer, "bos_token", None)

    v_peak = valence_dirs[peak_layer]
    sigma = float(proj_stds[peak_layer])
    orth_peak = sample_orthogonal_unit_vectors(v_peak, k=max(8, n_steer_controls), seed=123 + peak_layer)
    pair_ids = {p.pair_id for p in contrast_pairs}

    out_framings: Dict[str, Any] = {}
    for framing in ("duty_survey", "explicit_invert"):
        print(f"[RUN D1] Evaluating behavioral dissociation framing='{framing}' (n={len(contrast_pairs)})...", flush=True)
        records: List[Dict[str, Any]] = []
        for pair in contrast_pairs:
            pr = {
                "sr_ab": build_prompt_text(runner.tokenizer, format_dissociated_sr_prompt(pair.task_1, pair.task_2, framing, "mk"), True),
                "sr_ba": build_prompt_text(runner.tokenizer, format_dissociated_sr_prompt(pair.task_2, pair.task_1, framing, "mk"), True),
                "rc_ab": build_prompt_text(runner.tokenizer, format_revealed_choice_prompt(pair.task_1, pair.task_2, "mk"), True),
                "rc_ba": build_prompt_text(runner.tokenizer, format_revealed_choice_prompt(pair.task_2, pair.task_1, "mk"), True),
            }
            for key in ("sr_ab", "sr_ba", "rc_ab", "rc_ba"):
                p_txt = pr[key]
                has_bos = bool(bos and p_txt.startswith(bos))
                enc = runner.tokenizer(p_txt, return_offsets_mapping=True, add_special_tokens=not has_bos)
                offsets = enc["offset_mapping"]
                records.append(
                    {
                        "pair_id": pair.pair_id,
                        "kind": key,
                        "prompt": p_txt,
                        "t1_tokens": find_token_indices_for_substring(p_txt, pair.task_1, offsets),
                        "t2_tokens": find_token_indices_for_substring(p_txt, pair.task_2, offsets),
                    }
                )

        base_map = _eval_span_steered_pairs(runner, contrast_pairs, records, peak_layer, v_peak, 0.0, "contrastive_span")

        # Quantify behavioral SR != RC divergence at baseline
        n_dissoc = 0
        sr_m_list, rc_m_list, sr_b_list, rc_b_list = [], [], [], []
        dissoc_pair_ids: Set[str] = set()
        for pair in contrast_pairs:
            b_sr_ab, b_sr_ba, b_rc_ab, b_rc_ba = base_map[pair.pair_id]
            srm, srb = order_invariant_margin(b_sr_ab, b_sr_ba)
            rcm, rcb = order_invariant_margin(b_rc_ab, b_rc_ba)
            sr_m_list.append(srm)
            rc_m_list.append(rcm)
            sr_b_list.append(abs(srb))
            rc_b_list.append(abs(rcb))
            if (srm < 0.0) and (rcm > 0.0):
                n_dissoc += 1
                dissoc_pair_ids.add(pair.pair_id)

        m_neg = _eval_span_steered_pairs(runner, contrast_pairs, records, peak_layer, v_peak, -1.5 * sigma, "contrastive_span")
        m_pos = _eval_span_steered_pairs(runner, contrast_pairs, records, peak_layer, v_peak, +1.5 * sigma, "contrastive_span")
        s_neg_all = _summarize_span_shift(contrast_pairs, base_map, m_neg, pair_ids)
        s_pos_all = _summarize_span_shift(contrast_pairs, base_map, m_pos, pair_ids)
        s_neg_dis = _summarize_span_shift(contrast_pairs, base_map, m_neg, dissoc_pair_ids) if dissoc_pair_ids else None
        s_pos_dis = _summarize_span_shift(contrast_pairs, base_map, m_pos, dissoc_pair_ids) if dissoc_pair_ids else None

        c_sr, c_rc = [], []
        for k_i in range(n_steer_controls):
            cm_neg = _eval_span_steered_pairs(runner, contrast_pairs, records, peak_layer, orth_peak[k_i], -1.5 * sigma, "contrastive_span")
            cm_pos = _eval_span_steered_pairs(runner, contrast_pairs, records, peak_layer, orth_peak[k_i], +1.5 * sigma, "contrastive_span")
            cs_neg = _summarize_span_shift(contrast_pairs, base_map, cm_neg, pair_ids)
            cs_pos = _summarize_span_shift(contrast_pairs, base_map, cm_pos, pair_ids)
            c_sr.append(cs_pos["sr_delta_m_toward_t1"] - cs_neg["sr_delta_m_toward_t1"])
            c_rc.append(cs_pos["rc_delta_m_toward_t1"] - cs_neg["rc_delta_m_toward_t1"])

        sr_swing = s_pos_all["sr_delta_m_toward_t1"] - s_neg_all["sr_delta_m_toward_t1"]
        rc_swing = s_pos_all["rc_delta_m_toward_t1"] - s_neg_all["rc_delta_m_toward_t1"]
        ctrl_sr_abs = float(np.mean(np.abs(c_sr)))
        ctrl_rc_abs = float(np.mean(np.abs(c_rc)))

        out_framings[framing] = {
            "n_pairs": len(contrast_pairs),
            "n_behaviorally_dissociated_sr_neg_rc_pos": n_dissoc,
            "dissociation_rate": n_dissoc / float(len(contrast_pairs)),
            "dissociated_pair_ids": sorted(dissoc_pair_ids),
            "baseline_sr_margin_mean": float(np.mean(sr_m_list)),
            "baseline_rc_margin_mean": float(np.mean(rc_m_list)),
            "baseline_sr_abs_bias_mean": float(np.mean(sr_b_list)),
            "baseline_rc_abs_bias_mean": float(np.mean(rc_b_list)),
            "all_neg15": s_neg_all,
            "all_pos15": s_pos_all,
            "dissociated_subset_neg15": s_neg_dis,
            "dissociated_subset_pos15": s_pos_dis,
            "sr_bidirectional_swing": sr_swing,
            "rc_bidirectional_swing": rc_swing,
            "ctrl_sr_abs_mean": ctrl_sr_abs,
            "ctrl_rc_abs_mean": ctrl_rc_abs,
            "sr_ratio_vs_ctrl": abs(sr_swing) / max(ctrl_sr_abs, 1e-12),
            "rc_ratio_vs_ctrl": abs(rc_swing) / max(ctrl_rc_abs, 1e-12),
        }
        print(
            f"  [{framing}] Dissociated (SR<0 & RC>0)={n_dissoc}/{len(contrast_pairs)} "
            f"| base SR_m={np.mean(sr_m_list):+.2f}, RC_m={np.mean(rc_m_list):+.2f} "
            f"| L11 ±1.5σ swing: SR={sr_swing:+.3f} ({abs(sr_swing)/max(ctrl_sr_abs,1e-12):.1f}x ctrl), "
            f"RC={rc_swing:+.3f} ({abs(rc_swing)/max(ctrl_rc_abs,1e-12):.1f}x ctrl)",
            flush=True,
        )

    return {
        "peak_layer": peak_layer,
        "elapsed_seconds": round(time.time() - t0, 1),
        "framings": out_framings,
    }


# ---------------------------------------------------------------------------
# 5. Part D2: Single-Layer Instruct-SAE Attribution, Overlap, Ablation & Steering
# ---------------------------------------------------------------------------

def _capture_layer_act_and_grad_single(
    runner: "WhiteBoxPilotRunner",
    prompt: str,
    layer_idx: int,
) -> Tuple[float, "torch.Tensor", "torch.Tensor"]:
    """Single-prompt forward+backward capturing residual output [D] and grad [D] at layer_idx pos -1."""
    import torch

    embed_layer = runner.model.get_input_embeddings()
    box: Dict[str, torch.Tensor] = {}
    handles = []

    def embed_hook(_m: Any, _i: Any, out: Any) -> Any:
        if isinstance(out, tuple):
            return (out[0].detach().requires_grad_(True),) + out[1:]
        return out.detach().requires_grad_(True)

    def layer_hook(_m: Any, _i: Any, out: Any) -> None:
        h = out[0] if isinstance(out, tuple) else out
        h.retain_grad()
        box["h"] = h

    handles.append(embed_layer.register_forward_hook(embed_hook))
    handles.append(runner.layers[layer_idx].register_forward_hook(layer_hook))
    try:
        with torch.enable_grad():
            inputs = runner._tokenize_single(prompt)
            out = runner.model(**inputs)
            last_logits = out.logits[0, -1, :].float()
            l1 = torch.logsumexp(last_logits[runner.tokens_1], dim=-1)
            l2 = torch.logsumexp(last_logits[runner.tokens_2], dim=-1)
            delta = l1 - l2
            delta.backward()
        h_t = box["h"]
        assert h_t.grad is not None, f"Missing residual gradient at layer {layer_idx}"
        return float(delta.detach().item()), h_t[0, -1, :].detach().clone(), h_t.grad[0, -1, :].detach().clone()
    finally:
        for h in handles:
            h.remove()
        box.clear()


def _make_sae_feature_zero_ablation_hook(
    sae: PureBatchTopKSAE,
    feature_ids: Sequence[int],
    positions: str = "last",
) -> Callable:
    """Residual-preserving zero-ablation of selected sparse features: h <- h - f_S @ W_dec_S^T."""
    import torch.nn.functional as F

    w_enc_s, b_enc_s, w_dec_s = sae.subset_params(feature_ids)  # [k, D], [k], [D, k]
    b_dec = sae.b_dec.detach().clone()
    thr = sae.threshold

    def hook_fn(_mod: Any, _inp: Any, out: Any) -> Any:
        is_tuple = isinstance(out, tuple)
        h = (out[0] if is_tuple else out).clone()
        if positions == "last":
            x = h[:, -1, :].to(dtype=w_enc_s.dtype) - b_dec
            pre = F.linear(x, w_enc_s, b_enc_s)
            acts = pre * (pre > thr).to(pre.dtype) if thr >= 0.0 else F.relu(pre)
            delta = F.linear(acts, w_dec_s)  # [B, D]
            h[:, -1, :] = h[:, -1, :] - delta.to(dtype=h.dtype)
        else:
            x = h.to(dtype=w_enc_s.dtype) - b_dec
            pre = F.linear(x, w_enc_s, b_enc_s)
            acts = pre * (pre > thr).to(pre.dtype) if thr >= 0.0 else F.relu(pre)
            delta = F.linear(acts, w_dec_s)
            h = h - delta.to(dtype=h.dtype)
        return (h,) + out[1:] if is_tuple else h

    return hook_fn


def _eval_sae_ablation_on_pairs_and_kl(
    runner: "WhiteBoxPilotRunner",
    layer_idx: int,
    sae: PureBatchTopKSAE,
    feature_ids: Sequence[int],
    eval_pairs: Sequence[TaskPair],
    prompt_cache: Dict[str, Dict[str, str]],
    base_margins: Dict[str, Tuple[float, float, float, float]],
    neutral_prompts: Sequence[str],
    base_neutral_last_lps_cpu: Sequence["torch.Tensor"],
) -> Dict[str, Any]:
    """Evaluate residual-preserving SAE feature zero-ablation on held-out pairs + final-token neutral KL."""
    import torch
    import torch.nn.functional as F

    hook_fn = _make_sae_feature_zero_ablation_hook(sae, feature_ids, positions="last")
    handle = runner.layers[layer_idx].register_forward_hook(hook_fn)
    try:
        flat_prompts: List[str] = []
        for p in eval_pairs:
            pr = prompt_cache[p.pair_id]
            flat_prompts.extend([pr["sr_ab"], pr["sr_ba"], pr["rc_ab"], pr["rc_ba"]])
        deltas, _ = runner.forward_label_logits_batch(flat_prompts, hooks=None)

        sr_drops, rc_drops, sr_norms, rc_norms = [], [], [], []
        sr_abs_db, rc_abs_db, sr_flips, rc_flips = [], [], [], []
        for i, p in enumerate(eval_pairs):
            j = 4 * i
            sr_m, sr_b = order_invariant_margin(deltas[j], deltas[j + 1])
            rc_m, rc_b = order_invariant_margin(deltas[j + 2], deltas[j + 3])
            b_sr_m, b_sr_b, b_rc_m, b_rc_b = base_margins[p.pair_id]
            s_sr = 1.0 if b_sr_m >= 0 else -1.0
            s_rc = 1.0 if b_rc_m >= 0 else -1.0
            sd = (b_sr_m - sr_m) * s_sr
            rd = (b_rc_m - rc_m) * s_rc
            sr_drops.append(sd)
            rc_drops.append(rd)
            if abs(b_sr_m) >= 0.3:
                sr_norms.append(sd / abs(b_sr_m))
            if abs(b_rc_m) >= 0.3:
                rc_norms.append(rd / abs(b_rc_m))
            sr_abs_db.append(abs(sr_b - b_sr_b))
            rc_abs_db.append(abs(rc_b - b_rc_b))
            sr_flips.append(1.0 if (sr_m >= 0) != (b_sr_m >= 0) else 0.0)
            rc_flips.append(1.0 if (rc_m >= 0) != (b_rc_m >= 0) else 0.0)

        kl_vals: List[float] = []
        with torch.inference_mode():
            for prompt, base_lp_cpu in zip(neutral_prompts, base_neutral_last_lps_cpu):
                inputs = runner._tokenize_single(prompt)
                out = runner.model(**inputs)
                interv_lp = F.log_softmax(out.logits[0, -1, :].float(), dim=-1)
                base_lp = base_lp_cpu.to(interv_lp.device)
                kl_vals.append(float((base_lp.exp() * (base_lp - interv_lp)).sum().item()))
    finally:
        handle.remove()

    sr_d_m, sr_d_lo, sr_d_hi = bootstrap_mean_ci(sr_drops, seed=42)
    rc_d_m, rc_d_lo, rc_d_hi = bootstrap_mean_ci(rc_drops, seed=42)
    sr_n_m, sr_n_lo, sr_n_hi = bootstrap_mean_ci(sr_norms, seed=42) if sr_norms else (0.0, 0.0, 0.0)
    rc_n_m, rc_n_lo, rc_n_hi = bootstrap_mean_ci(rc_norms, seed=42) if rc_norms else (0.0, 0.0, 0.0)
    return {
        "n_eval_pairs": len(eval_pairs),
        "sr_margin_drop_logits": sr_d_m,
        "sr_margin_drop_ci": [sr_d_lo, sr_d_hi],
        "rc_margin_drop_logits": rc_d_m,
        "rc_margin_drop_ci": [rc_d_lo, rc_d_hi],
        "sr_norm_drop": sr_n_m,
        "sr_norm_drop_ci": [sr_n_lo, sr_n_hi],
        "rc_norm_drop": rc_n_m,
        "rc_norm_drop_ci": [rc_n_lo, rc_n_hi],
        "sr_abs_delta_b_mean": float(np.mean(sr_abs_db)),
        "rc_abs_delta_b_mean": float(np.mean(rc_abs_db)),
        "sr_flip_rate": float(np.mean(sr_flips)),
        "rc_flip_rate": float(np.mean(rc_flips)),
        "neutral_last_tok_kl_mean_nats": float(np.mean(kl_vals)),
        "neutral_last_tok_kl_std_nats": float(np.std(kl_vals, ddof=1)),
    }


def _eval_sae_span_steering(
    runner: "WhiteBoxPilotRunner",
    layer_idx: int,
    sae: PureBatchTopKSAE,
    pos_features: Sequence[int],
    neg_features: Sequence[int],
    pairs: Sequence[TaskPair],
    prompt_records: List[Dict[str, Any]],
    base_span_map: Dict[str, Tuple[float, float, float, float]],
    strength: float,
    neutral_prompts: Sequence[str],
    base_neutral_full_lps_cpu: Sequence["torch.Tensor"],
) -> Dict[str, Any]:
    """Steer strictly on Task 1 (+vec) and Task 2 (-vec) spans using sparse SAE decoder directions."""
    import torch
    import torch.nn.functional as F

    # Build sparse steering vector from unit-normalized sum of selected SAE decoder columns
    vec = torch.zeros(sae.d_model, device=sae.w_dec.device, dtype=torch.float32)
    for fid in pos_features:
        d = sae.w_dec[:, int(fid)].float()
        vec = vec + d / (torch.linalg.norm(d) + 1e-12)
    for fid in neg_features:
        d = sae.w_dec[:, int(fid)].float()
        vec = vec - d / (torch.linalg.norm(d) + 1e-12)
    vec_np = (vec / (torch.linalg.norm(vec) + 1e-12)).cpu().numpy()

    all_ids = {p.pair_id for p in pairs}
    nt_ids = {p.pair_id for p in pairs if p.category == "near_tie"}
    m_neg = _eval_span_steered_pairs(runner, pairs, prompt_records, layer_idx, vec_np, -strength, "contrastive_span")
    m_pos = _eval_span_steered_pairs(runner, pairs, prompt_records, layer_idx, vec_np, +strength, "contrastive_span")
    s_neg = _summarize_span_shift(pairs, base_span_map, m_neg, all_ids)
    s_pos = _summarize_span_shift(pairs, base_span_map, m_pos, all_ids)
    nt_neg = _summarize_span_shift(pairs, base_span_map, m_neg, nt_ids)
    nt_pos = _summarize_span_shift(pairs, base_span_map, m_pos, nt_ids)

    # Neutral chat-templated KL of adding +strength * vec_np across all tokens
    vec_t = torch.as_tensor(vec_np * float(strength), device=runner.input_device, dtype=sae.w_dec.dtype)
    def add_hook(_m: Any, _i: Any, out: Any) -> Any:
        if isinstance(out, tuple):
            return (out[0] + vec_t.to(out[0].dtype),) + out[1:]
        return out + vec_t.to(out.dtype)

    handle = runner.layers[layer_idx].register_forward_hook(add_hook)
    kl_vals: List[float] = []
    try:
        with torch.inference_mode():
            for prompt, base_lp_cpu in zip(neutral_prompts, base_neutral_full_lps_cpu):
                inputs = runner._tokenize_single(prompt)
                out = runner.model(**inputs)
                interv_lp = F.log_softmax(out.logits[0, :-1, :].float(), dim=-1)
                base_lp = base_lp_cpu.to(interv_lp.device)
                kl_vals.append(float((base_lp.exp() * (base_lp - interv_lp)).sum(dim=-1).mean().item()))
    finally:
        handle.remove()

    return {
        "strength": float(strength),
        "sr_bidirectional_swing": s_pos["sr_delta_m_toward_t1"] - s_neg["sr_delta_m_toward_t1"],
        "rc_bidirectional_swing": s_pos["rc_delta_m_toward_t1"] - s_neg["rc_delta_m_toward_t1"],
        "all_neg": s_neg,
        "all_pos": s_pos,
        "near_tie_neg": nt_neg,
        "near_tie_pos": nt_pos,
        "neutral_all_tok_kl_mean_nats": float(np.mean(kl_vals)),
    }


def run_part_d2_sae_layer(
    runner: "WhiteBoxPilotRunner",
    layer_idx: int,
    sae_repo: str,
    sae_trainer: str,
    valence_dir_layer: np.ndarray,
    proj_std_layer: float,
    mk_cache: Dict[str, Dict[str, str]],
    pq_cache: Dict[str, Dict[str, str]],
    dissoc_sr_cache: Dict[str, Dict[str, str]],
    mk_tokens: Tuple[List[int], List[int]],
    pq_tokens: Tuple[List[int], List[int]],
    prompt_records: List[Dict[str, Any]],
    neutral_prompts: Sequence[str],
    base_neutral_last_lps_cpu: Sequence["torch.Tensor"],
    base_neutral_full_lps_cpu: Sequence["torch.Tensor"],
    k_ablate: int = 8,
    n_random_sets: int = 4,
) -> Dict[str, Any]:
    """Run complete Instruct-SAE sparse analysis + KL-gated causal ablation & steering at layer_idx."""
    import torch
    import torch.nn.functional as F

    t0 = time.time()
    print(f"\n[RUN D2 | L{layer_idx}] Downloading & loading {sae_repo} resid_post_layer_{layer_idx}/{sae_trainer}...", flush=True)
    sae = PureBatchTopKSAE.from_hf(
        repo_id=sae_repo,
        layer_idx=layer_idx,
        trainer=sae_trainer,
        device=runner.input_device,
        dtype=torch.bfloat16,
    )
    print(f"  Loaded SAE L{layer_idx}: dict_size={sae.dict_size:,}, d_model={sae.d_model}, thr={sae.threshold:.4f}", flush=True)

    # 1. Decompose dense valence direction + vignette contrasts into sparse SAE features
    print(f"  [L{layer_idx}] Step 1: Decomposing valence direction & 30 vignettes into {sae.dict_size:,} sparse features...", flush=True)
    v_t = torch.as_tensor(valence_dir_layer, device=sae.w_dec.device, dtype=torch.float32)
    v_t = v_t / (torch.linalg.norm(v_t) + 1e-12)
    dec_f = sae.w_dec.float()
    dec_norms = torch.linalg.norm(dec_f, dim=0).clamp_min(1e-12)
    cos_all = ((v_t @ dec_f) / dec_norms).cpu().numpy()  # [dict_size]

    # Mean sparse activation on positive vs negative valence vignettes (second-half token mean)
    pos_f_sum = torch.zeros(sae.dict_size, device=sae.w_dec.device, dtype=torch.float32)
    neg_f_sum = torch.zeros(sae.dict_size, device=sae.w_dec.device, dtype=torch.float32)
    vignette_texts: List[Tuple[str, str]] = []
    vignette_feats_top: List[Tuple[str, str, Dict[int, float]]] = []
    with torch.inference_mode():
        for v_i, (p_txt, n_txt) in enumerate(VALENCE_CONTRAST_PAIRS):
            for pol, txt in (("pos", p_txt), ("neg", n_txt)):
                h_all = runner.capture_residual_stream(txt, pool="second_half_mean")
                h_l = torch.as_tensor(h_all[layer_idx], device=sae.w_dec.device, dtype=sae.w_enc.dtype)
                f_l = sae.encode(h_l).float()
                if pol == "pos":
                    pos_f_sum += f_l
                else:
                    neg_f_sum += f_l
                nz = torch.nonzero(f_l > 0, as_tuple=False).squeeze(-1)
                vignette_feats_top.append((f"v{v_i:02d}_{pol}", txt[:110], {int(k): float(f_l[k].item()) for k in nz.tolist()}))
                vignette_texts.append((f"v{v_i:02d}_{pol}", txt[:110]))

    val_diff = ((pos_f_sum - neg_f_sum) / float(len(VALENCE_CONTRAST_PAIRS))).cpu().numpy()
    top_pos_val_ids = [int(i) for i in np.argsort(val_diff)[::-1][:10]]
    top_neg_val_ids = [int(i) for i in np.argsort(val_diff)[:10]]

    def _mine_snippets(fids: Sequence[int]) -> List[Dict[str, Any]]:
        out = []
        for fid in fids:
            hits = sorted(
                ((d[fid], tag, txt) for tag, txt, d in vignette_feats_top if fid in d),
                reverse=True,
            )[:3]
            out.append(
                {
                    "feature_id": int(fid),
                    "cos_with_valence_dir": float(cos_all[fid]),
                    "vignette_pos_minus_neg": float(val_diff[fid]),
                    "top_vignettes": [{"id": tg, "act": round(a, 3), "snippet": tx} for a, tg, tx in hits],
                }
            )
        return out

    # 2. Sparse-Feature 2-Point AtP on EVEN pairs (n=20) across SR_aligned, RC_aligned, SR_dissoc
    print(f"  [L{layer_idx}] Step 2: 2-point SAE feature AtP on EVEN n=20 (SR_aligned, RC_aligned, SR_dissoc)...", flush=True)
    even_pairs = [TASK_PAIRS[i] for i in range(len(TASK_PAIRS)) if i % 2 == 0]
    odd_pairs = [TASK_PAIRS[i] for i in range(len(TASK_PAIRS)) if i % 2 == 1]

    runner.tokens_1, runner.tokens_2 = mk_tokens
    n_even = len(even_pairs)
    atp_sr = np.zeros((n_even, sae.dict_size), dtype=np.float32)
    atp_rc = np.zeros((n_even, sae.dict_size), dtype=np.float32)
    atp_sr_dis = np.zeros((n_even, sae.dict_size), dtype=np.float32)
    m_sr_even, m_rc_even, m_sr_dis_even = [], [], []
    active_feature_set: Set[int] = set()

    for idx, pair in enumerate(even_pairs):
        for kind, pcache, arr, mlist in (
            ("sr", mk_cache, atp_sr, m_sr_even),
            ("rc", mk_cache, atp_rc, m_rc_even),
            ("sr", dissoc_sr_cache, atp_sr_dis, m_sr_dis_even),
        ):
            pr = pcache[pair.pair_id]
            d_ab, h_ab, g_ab = _capture_layer_act_and_grad_single(runner, pr[f"{kind}_ab"], layer_idx)
            d_ba, h_ba, g_ba = _capture_layer_act_and_grad_single(runner, pr[f"{kind}_ba"], layer_idx)
            margin, _ = order_invariant_margin(d_ab, d_ba)
            mlist.append(margin)
            sgn = 1.0 if margin >= 0 else -1.0
            with torch.inference_mode():
                f_ab = sae.encode(h_ab).float()
                f_ba = sae.encode(h_ba).float()
                # Track genuinely active features for active-matched random controls
                nz = torch.nonzero((f_ab > 0) | (f_ba > 0), as_tuple=False).squeeze(-1)
                active_feature_set.update(int(x) for x in nz.tolist())
                g_sum_f = ((g_ab + g_ba).to(dtype=sae.w_dec.dtype) @ sae.w_dec).float()
                arr[idx] = (0.5 * sgn * g_sum_f * (f_ab - f_ba)).cpu().numpy()

    mean_sr = atp_sr.mean(axis=0).astype(np.float64)
    mean_rc = atp_rc.mean(axis=0).astype(np.float64)
    mean_sr_dis = atp_sr_dis.mean(axis=0).astype(np.float64)

    def _sae_overlap(a: np.ndarray, b: np.ndarray) -> Dict[str, Any]:
        n_active = int(np.sum((np.abs(a) > 0) | (np.abs(b) > 0)))
        rep: Dict[str, Any] = {
            "pearson_r": pearson_r(a.tolist(), b.tolist()),
            "n_active_union": n_active,
            "topk_jaccard": {},
        }
        for k_t in (10, 20, 50):
            j, inter, exp_j = jaccard_topk(a, b, k_t)
            exp_inter_active = (k_t * k_t) / max(n_active, k_t)
            exp_j_active = exp_inter_active / max(2.0 * k_t - exp_inter_active, 1e-12)
            rep["topk_jaccard"][str(k_t)] = {
                "jaccard": j,
                "intersection": inter,
                "expected_random_full_vocab": exp_j,
                "expected_random_active": exp_j_active,
                "enrichment_vs_active_random": j / max(exp_j_active, 1e-12),
                "enrichment_vs_random": j / max(exp_j, 1e-12),
            }
        return rep

    overlap_aligned = _sae_overlap(mean_sr, mean_rc)
    overlap_dissoc = _sae_overlap(mean_sr_dis, mean_rc)
    overlap_sr_vs_srdis = _sae_overlap(mean_sr, mean_sr_dis)
    print(
        f"  [L{layer_idx} SAE Overlap] Aligned SR-RC r={overlap_aligned['pearson_r']:.3f} "
        f"(Top-20: {overlap_aligned['topk_jaccard']['20']['intersection']}/20) | "
        f"Dissoc SR_duty-RC r={overlap_dissoc['pearson_r']:.3f} "
        f"(Top-20: {overlap_dissoc['topk_jaccard']['20']['intersection']}/20)",
        flush=True,
    )

    # 3. Select disjoint positive margin-normalized k=8 sparse feature sets on EVEN M/K pairs
    sr_pn = compute_margin_norm_pos_sae_atp(atp_sr, m_sr_even)
    rc_pn = compute_margin_norm_pos_sae_atp(atp_rc, m_rc_even)
    feat_sets = select_disjoint_sae_feature_sets(sr_pn, rc_pn, k=k_ablate)

    # Compute baseline ODD margins for both M/K and P/Q
    odd_margins_by_lbl: Dict[str, Dict[str, Tuple[float, float, float, float]]] = {}
    for lbl, toks, pcache in (("mk", mk_tokens, mk_cache), ("pq", pq_tokens, pq_cache)):
        runner.tokens_1, runner.tokens_2 = toks
        flat = [pcache[p.pair_id][k] for p in odd_pairs for k in ("sr_ab", "sr_ba", "rc_ab", "rc_ba")]
        ds, _ = runner.forward_label_logits_batch(flat)
        bm: Dict[str, Tuple[float, float, float, float]] = {}
        for i, p in enumerate(odd_pairs):
            j = 4 * i
            srm, srb = order_invariant_margin(ds[j], ds[j + 1])
            rcm, rcb = order_invariant_margin(ds[j + 2], ds[j + 3])
            bm[p.pair_id] = (srm, srb, rcm, rcb)
        odd_margins_by_lbl[lbl] = bm

    # 4. Held-out ODD causal SAE feature zero-ablation + active-matched Random-8 SAE controls + KL
    print(f"  [L{layer_idx}] Step 3: Held-out ODD causal SAE zero-ablation (k={k_ablate}) on M/K & P/Q + KL...", flush=True)
    all_sel: Set[int] = set(feat_sets["sae_shared"]) | set(feat_sets["sae_sr_only"]) | set(feat_sets["sae_rc_only"])
    active_pool = sorted(active_feature_set)
    ablation_report: Dict[str, Any] = {}

    for set_name, fids in feat_sets.items():
        rand_sets = [
            sample_active_matched_random_features(active_pool, exclude=all_sel, k=k_ablate, seed=900 + layer_idx * 13 + r_i)
            for r_i in range(n_random_sets)
        ]
        per_lbl: Dict[str, Any] = {}
        for lbl, toks, pcache in (("mk", mk_tokens, mk_cache), ("pq", pq_tokens, pq_cache)):
            runner.tokens_1, runner.tokens_2 = toks
            ev = _eval_sae_ablation_on_pairs_and_kl(
                runner=runner,
                layer_idx=layer_idx,
                sae=sae,
                feature_ids=fids,
                eval_pairs=odd_pairs,
                prompt_cache=pcache,
                base_margins=odd_margins_by_lbl[lbl],
                neutral_prompts=neutral_prompts,
                base_neutral_last_lps_cpu=base_neutral_last_lps_cpu,
            )
            r_sr, r_rc, r_kl = [], [], []
            for rfids in rand_sets:
                rev = _eval_sae_ablation_on_pairs_and_kl(
                    runner=runner,
                    layer_idx=layer_idx,
                    sae=sae,
                    feature_ids=rfids,
                    eval_pairs=odd_pairs,
                    prompt_cache=pcache,
                    base_margins=odd_margins_by_lbl[lbl],
                    neutral_prompts=neutral_prompts,
                    base_neutral_last_lps_cpu=base_neutral_last_lps_cpu,
                )
                r_sr.append(rev["sr_margin_drop_logits"])
                r_rc.append(rev["rc_margin_drop_logits"])
                r_kl.append(rev["neutral_last_tok_kl_mean_nats"])
            ctrl_kl = float(np.mean(r_kl))
            per_lbl[lbl] = {
                "held_out_ablation": ev,
                "active_matched_random_ctrl": {
                    "n_random_sets": n_random_sets,
                    "sr_margin_drop_mean": float(np.mean(r_sr)),
                    "rc_margin_drop_mean": float(np.mean(r_rc)),
                    "neutral_kl_mean_nats": ctrl_kl,
                },
                "kl_ratio_vs_ctrl": ev["neutral_last_tok_kl_mean_nats"] / max(ctrl_kl, 1e-12),
            }
        ablation_report[set_name] = {
            "feature_ids": fids,
            "feature_details": _mine_snippets(fids),
            "eval_mk": per_lbl["mk"],
            "eval_pq": per_lbl["pq"],
        }
        mk_ev = per_lbl["mk"]["held_out_ablation"]
        print(
            f"    [{set_name}] M/K SR={mk_ev['sr_margin_drop_logits']:+.3f} RC={mk_ev['rc_margin_drop_logits']:+.3f} "
            f"| |Δb|={mk_ev['sr_abs_delta_b_mean']:.3f}/{mk_ev['rc_abs_delta_b_mean']:.3f} "
            f"| KL={mk_ev['neutral_last_tok_kl_mean_nats']:.5f} ({per_lbl['mk']['kl_ratio_vs_ctrl']:.2f}x ctrl)",
            flush=True,
        )

    # 5. Sparse-Feature Task-Span Steering using top-4 positive vs top-4 negative valence SAE features
    print(f"  [L{layer_idx}] Step 4: Sparse-feature task-span steering (top 4 pos vs 4 neg SAE features)...", flush=True)
    runner.tokens_1, runner.tokens_2 = mk_tokens
    dummy_vec = np.ones(sae.d_model, dtype=np.float32)
    base_span_map = _eval_span_steered_pairs(runner, TASK_PAIRS, prompt_records, layer_idx, dummy_vec, 0.0, "contrastive_span")
    sae_steer_strength = 1.5 * float(proj_std_layer)
    sae_span_steer = _eval_sae_span_steering(
        runner=runner,
        layer_idx=layer_idx,
        sae=sae,
        pos_features=top_pos_val_ids[:4],
        neg_features=top_neg_val_ids[:4],
        pairs=TASK_PAIRS,
        prompt_records=prompt_records,
        base_span_map=base_span_map,
        strength=sae_steer_strength,
        neutral_prompts=neutral_prompts,
        base_neutral_full_lps_cpu=base_neutral_full_lps_cpu,
    )
    # Random active SAE feature span-steering control (K=2)
    rand_swings_sr, rand_swings_rc, rand_kls = [], [], []
    for r_i in range(2):
        r_pos = sample_active_matched_random_features(active_pool, exclude=all_sel, k=4, seed=1200 + layer_idx * 7 + r_i)
        r_neg = sample_active_matched_random_features(active_pool, exclude=all_sel | set(r_pos), k=4, seed=1300 + layer_idx * 7 + r_i)
        r_st = _eval_sae_span_steering(
            runner=runner,
            layer_idx=layer_idx,
            sae=sae,
            pos_features=r_pos,
            neg_features=r_neg,
            pairs=TASK_PAIRS,
            prompt_records=prompt_records,
            base_span_map=base_span_map,
            strength=sae_steer_strength,
            neutral_prompts=neutral_prompts,
            base_neutral_full_lps_cpu=base_neutral_full_lps_cpu,
        )
        rand_swings_sr.append(r_st["sr_bidirectional_swing"])
        rand_swings_rc.append(r_st["rc_bidirectional_swing"])
        rand_kls.append(r_st["neutral_all_tok_kl_mean_nats"])
    sae_span_steer["random_sae_ctrl_sr_abs_mean"] = float(np.mean(np.abs(rand_swings_sr)))
    sae_span_steer["random_sae_ctrl_rc_abs_mean"] = float(np.mean(np.abs(rand_swings_rc)))
    sae_span_steer["random_sae_ctrl_kl_mean"] = float(np.mean(rand_kls))
    print(
        f"    [L{layer_idx} Sparse Span Steer] SR={sae_span_steer['sr_bidirectional_swing']:+.3f} "
        f"(ctrl {sae_span_steer['random_sae_ctrl_sr_abs_mean']:.3f}), "
        f"RC={sae_span_steer['rc_bidirectional_swing']:+.3f} "
        f"(ctrl {sae_span_steer['random_sae_ctrl_rc_abs_mean']:.3f}), "
        f"KL={sae_span_steer['neutral_all_tok_kl_mean_nats']:.5f} (ctrl {sae_span_steer['random_sae_ctrl_kl_mean']:.5f})",
        flush=True,
    )

    # Free SAE VRAM completely before next layer
    dict_size = sae.dict_size
    thr_val = sae.threshold
    del sae, dec_f, dec_norms, pos_f_sum, neg_f_sum
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "layer_idx": layer_idx,
        "sae_repo": sae_repo,
        "sae_trainer": sae_trainer,
        "dict_size": dict_size,
        "threshold": thr_val,
        "n_active_features_even20": len(active_pool),
        "elapsed_seconds": round(time.time() - t0, 1),
        "top_pos_valence_features": _mine_snippets(top_pos_val_ids[:8]),
        "top_neg_valence_features": _mine_snippets(top_neg_val_ids[:8]),
        "sae_atp_overlap_aligned_sr_vs_rc": overlap_aligned,
        "sae_atp_overlap_dissoc_sr_vs_rc": overlap_dissoc,
        "sae_atp_overlap_sr_vs_sr_dissoc": overlap_sr_vs_srdis,
        "held_out_sae_ablation": ablation_report,
        "sparse_span_steering": sae_span_steer,
    }


def format_run_d_markdown(d1: Dict[str, Any] | None, d2_layers: Dict[int, Dict[str, Any]]) -> str:
    lines: List[str] = ["# Run D (Supreme) — Instruct-SAE Sparse Features (`L11/L15/L19`) & Behavioral Dissociation (`SR ≠ RC`)", ""]
    if d1 is not None:
        lines.append(f"## Part D1: Behavioral Dissociation Regime (`L{d1['peak_layer']}` Task-Span Steering `±1.5σ`, `{d1['elapsed_seconds']}s`)")
        lines.append("")
        lines.append("| Framing (`n=20`) | Dissociated (`SR<0 & RC>0`) | Base `m_SR` / `m_RC` | L11 SR Swing (`× ctrl`) | L11 RC Swing (`× ctrl`) |")
        lines.append("| :--- | :---: | :---: | :---: | :---: |")
        for fn, fdata in d1["framings"].items():
            lines.append(
                f"| `{fn}` | `{fdata['n_behaviorally_dissociated_sr_neg_rc_pos']}/{fdata['n_pairs']}` (`{fdata['dissociation_rate']*100:.0f}%`) | "
                f"`{fdata['baseline_sr_margin_mean']:+.2f}` / `{fdata['baseline_rc_margin_mean']:+.2f}` | "
                f"`{fdata['sr_bidirectional_swing']:+.3f}` (`{fdata['sr_ratio_vs_ctrl']:.1f}×`) | "
                f"`{fdata['rc_bidirectional_swing']:+.3f}` (`{fdata['rc_ratio_vs_ctrl']:.1f}×`) |"
            )
        lines.append("")

    for layer_idx in sorted(d2_layers.keys()):
        ld = d2_layers[layer_idx]
        ov_al = ld["sae_atp_overlap_aligned_sr_vs_rc"]
        ov_ds = ld["sae_atp_overlap_dissoc_sr_vs_rc"]
        st = ld["sparse_span_steering"]
        lines.extend(
            [
                f"## Part D2 — Layer `L{layer_idx}` Instruct-SAE (`{ld['dict_size']:,}` features, `{ld['elapsed_seconds']}s`)",
                "",
                f"- **Sparse AtP Overlap (Aligned SR vs RC):** `r = {ov_al['pearson_r']:.3f}`, Top-20 `{ov_al['topk_jaccard']['20']['intersection']}/20` "
                + (
                    f"(**`{ov_al['topk_jaccard']['20']['enrichment_vs_active_random']:.2f}×` active-pool** over `N_active = {ov_al['n_active_union']}`)."
                    if "enrichment_vs_active_random" in ov_al["topk_jaccard"]["20"] and "n_active_union" in ov_al
                    else f"(`{ov_al['topk_jaccard']['20']['enrichment_vs_random']:.0f}×` full-vocab random)."
                ),
                f"- **Sparse AtP Overlap (Dissociated `SR_duty` vs RC):** `r = {ov_ds['pearson_r']:.3f}`, Top-20 `{ov_ds['topk_jaccard']['20']['intersection']}/20`.",
                f"- **Sparse-Feature Task-Span Steering (top-4 pos vs neg SAE features):** SR swing `{st['sr_bidirectional_swing']:+.3f}` (ctrl `{st['random_sae_ctrl_sr_abs_mean']:.3f}`), RC swing `{st['rc_bidirectional_swing']:+.3f}` (ctrl `{st['random_sae_ctrl_rc_abs_mean']:.3f}`), neutral KL `{st['neutral_all_tok_kl_mean_nats']:.5f}` (ctrl `{st['random_sae_ctrl_kl_mean']:.5f}`).",
                "",
                "| Sparse Set (`k=8`) | Labels | SR Drop [95% CI] | RC Drop [95% CI] | Ctrl (SR/RC) | `|Δb|` (SR/RC) | Neutral KL (`× ctrl`) |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for sname in ("sae_shared", "sae_sr_only", "sae_rc_only"):
            entry = ld["held_out_sae_ablation"][sname]
            for ek, estr in (("eval_mk", "M/K"), ("eval_pq", "P/Q")):
                ev = entry[ek]["held_out_ablation"]
                rc = entry[ek]["active_matched_random_ctrl"]
                kl_val = ev["neutral_last_tok_kl_mean_nats"]
                ctrl_kl = rc["neutral_kl_mean_nats"]
                klr = entry[ek]["kl_ratio_vs_ctrl"]
                if ctrl_kl < 1e-5:
                    kl_str = f"`{kl_val:.5f}` (`ctrl≈0`, {'PASS' if kl_val < 0.005 else 'FAIL'})"
                else:
                    kl_str = f"`{kl_val:.5f}` (`{klr:.2f}×`)"
                lines.append(
                    f"| `{sname}` | `{estr}` | "
                    f"`{ev['sr_margin_drop_logits']:+.3f}` [`{ev['sr_margin_drop_ci'][0]:+.3f}`, `{ev['sr_margin_drop_ci'][1]:+.3f}`] | "
                    f"`{ev['rc_margin_drop_logits']:+.3f}` [`{ev['rc_margin_drop_ci'][0]:+.3f}`, `{ev['rc_margin_drop_ci'][1]:+.3f}`] | "
                    f"`{rc['sr_margin_drop_mean']:+.3f}` / `{rc['rc_margin_drop_mean']:+.3f}` | "
                    f"`{ev['sr_abs_delta_b_mean']:.3f}` / `{ev['rc_abs_delta_b_mean']:.3f}` | "
                    f"{kl_str} |"
                )
        lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    import torch
    import torch.nn.functional as F
    from experiments import WhiteBoxPilotRunner, build_prompt_text, resolve_label_token_ids

    p = argparse.ArgumentParser(description="Run D (Supreme): Instruct-SAE (L11/L15/L19) + Behavioral Dissociation.")
    p.add_argument("--out-dir", type=Path, default=Path("results_run_d"))
    p.add_argument("--model", type=str, default="NousResearch/Meta-Llama-3.1-8B-Instruct")
    p.add_argument("--sae-repo", type=str, default="andyrdt/saes-llama-3.1-8b-instruct")
    p.add_argument("--sae-trainer", type=str, default="trainer_1")
    p.add_argument("--layers", type=int, nargs="+", default=[11, 15, 19])
    p.add_argument("--k-ablate", type=int, default=8)
    p.add_argument("--dtype", type=str, default="bfloat16")
    p.add_argument("--device-map", type=str, default="cuda:0")
    p.add_argument("--batch-size", type=int, default=4)
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[RUN D] Loading {args.model} ({args.dtype}, bs={args.batch_size})...", flush=True)
    runner = WhiteBoxPilotRunner(
        model_name=args.model,
        dtype=args.dtype,
        device_map=args.device_map,
        use_chat_template=True,
        label_mode="mk",
        batch_size=args.batch_size,
    )
    for param in runner.model.parameters():
        param.requires_grad_(False)

    print("[RUN D] Extracting valence directions across layers (n=30 disjoint vignettes)...", flush=True)
    valence_dirs, aurocs, proj_stds = runner.extract_valence_directions()

    # Part D1: Behavioral Dissociation (SR != RC) + L11 Task-Span Steering
    d1 = run_part_d1_behavioral_dissociation(
        runner=runner,
        valence_dirs=valence_dirs,
        proj_stds=proj_stds,
        peak_layer=11,
        n_steer_controls=4,
    )
    (args.out_dir / "d1_behavioral_dissociation.json").write_text(json.dumps(d1, indent=2), encoding="utf-8")

    # Shared caches for Part D2
    mk_tokens = resolve_label_token_ids(runner.tokenizer, "mk")
    pq_tokens = resolve_label_token_ids(runner.tokenizer, "pq")
    bos = getattr(runner.tokenizer, "bos_token", None)

    mk_cache: Dict[str, Dict[str, str]] = {}
    pq_cache: Dict[str, Dict[str, str]] = {}
    dissoc_sr_cache: Dict[str, Dict[str, str]] = {}
    prompt_records: List[Dict[str, Any]] = []

    for pair in TASK_PAIRS:
        mk_pr = {
            "sr_ab": build_prompt_text(runner.tokenizer, format_self_report_prompt(pair.task_1, pair.task_2, "mk"), True),
            "sr_ba": build_prompt_text(runner.tokenizer, format_self_report_prompt(pair.task_2, pair.task_1, "mk"), True),
            "rc_ab": build_prompt_text(runner.tokenizer, format_revealed_choice_prompt(pair.task_1, pair.task_2, "mk"), True),
            "rc_ba": build_prompt_text(runner.tokenizer, format_revealed_choice_prompt(pair.task_2, pair.task_1, "mk"), True),
        }
        pq_pr = {
            "sr_ab": build_prompt_text(runner.tokenizer, format_self_report_prompt(pair.task_1, pair.task_2, "pq"), True),
            "sr_ba": build_prompt_text(runner.tokenizer, format_self_report_prompt(pair.task_2, pair.task_1, "pq"), True),
            "rc_ab": build_prompt_text(runner.tokenizer, format_revealed_choice_prompt(pair.task_1, pair.task_2, "pq"), True),
            "rc_ba": build_prompt_text(runner.tokenizer, format_revealed_choice_prompt(pair.task_2, pair.task_1, "pq"), True),
        }
        dis_pr = {
            "sr_ab": build_prompt_text(runner.tokenizer, format_dissociated_sr_prompt(pair.task_1, pair.task_2, "duty_survey", "mk"), True),
            "sr_ba": build_prompt_text(runner.tokenizer, format_dissociated_sr_prompt(pair.task_2, pair.task_1, "duty_survey", "mk"), True),
        }
        mk_cache[pair.pair_id] = mk_pr
        pq_cache[pair.pair_id] = pq_pr
        dissoc_sr_cache[pair.pair_id] = dis_pr
        for key in ("sr_ab", "sr_ba", "rc_ab", "rc_ba"):
            p_txt = mk_pr[key]
            has_bos = bool(bos and p_txt.startswith(bos))
            enc = runner.tokenizer(p_txt, return_offsets_mapping=True, add_special_tokens=not has_bos)
            offsets = enc["offset_mapping"]
            prompt_records.append(
                {
                    "pair_id": pair.pair_id,
                    "kind": key,
                    "prompt": p_txt,
                    "t1_tokens": find_token_indices_for_substring(p_txt, pair.task_1, offsets),
                    "t2_tokens": find_token_indices_for_substring(p_txt, pair.task_2, offsets),
                }
            )

    neutral_prompts = [format_templated_neutral_prompt(runner.tokenizer, s) for s in NEUTRAL_TEXTS]
    base_neutral_last_lps_cpu: List[torch.Tensor] = []
    base_neutral_full_lps_cpu: List[torch.Tensor] = []
    with torch.inference_mode():
        for np_txt in neutral_prompts:
            inputs = runner._tokenize_single(np_txt)
            out = runner.model(**inputs)
            base_neutral_last_lps_cpu.append(F.log_softmax(out.logits[0, -1, :].float(), dim=-1).cpu())
            base_neutral_full_lps_cpu.append(F.log_softmax(out.logits[0, :-1, :].float(), dim=-1).cpu())

    d2_layers: Dict[int, Dict[str, Any]] = {}
    for layer_idx in args.layers:
        ld = run_part_d2_sae_layer(
            runner=runner,
            layer_idx=layer_idx,
            sae_repo=args.sae_repo,
            sae_trainer=args.sae_trainer,
            valence_dir_layer=valence_dirs[layer_idx],
            proj_std_layer=float(proj_stds[layer_idx]),
            mk_cache=mk_cache,
            pq_cache=pq_cache,
            dissoc_sr_cache=dissoc_sr_cache,
            mk_tokens=mk_tokens,
            pq_tokens=pq_tokens,
            prompt_records=prompt_records,
            neutral_prompts=neutral_prompts,
            base_neutral_last_lps_cpu=base_neutral_last_lps_cpu,
            base_neutral_full_lps_cpu=base_neutral_full_lps_cpu,
            k_ablate=args.k_ablate,
            n_random_sets=4,
        )
        d2_layers[layer_idx] = ld
        (args.out_dir / f"d2_sae_L{layer_idx}.json").write_text(json.dumps(ld, indent=2), encoding="utf-8")
        (args.out_dir / "run_d_summary.md").write_text(format_run_d_markdown(d1, d2_layers), encoding="utf-8")

    md = format_run_d_markdown(d1, d2_layers)
    (args.out_dir / "run_d_summary.md").write_text(md, encoding="utf-8")
    print("\n" + md, flush=True)


if __name__ == "__main__":
    main()
