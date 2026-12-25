#!/usr/bin/env python3
"""Chat-templated neutral KL control + task-span-localized valence steering PoC.

Addresses two targeted methodological checks on Meta-Llama-3.1-8B-Instruct:
1. Chat-templated neutral KL specificity (with per-sentence dispersion: mean, SD, median,
   IQR) using the exact same orthogonal null vectors as the ablation sweep, closing the
   bare-text vs. chat-template distribution mismatch.
2. Task-span-localized valence steering at the peak layer (L11): injecting +alpha*sigma*v
   only on Task 1 tokens (and optionally -alpha*sigma*v on Task 2 tokens) in both counter-
   balanced orders, decomposing effects into bidirectional task-preference shift (Delta m)
   versus response-slot criterion shift (Delta b) on SR vs. RC.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Sequence, Tuple

import numpy as np

from datasets import (
    TASK_PAIRS,
    TaskPair,
    format_revealed_choice_prompt,
    format_self_report_prompt,
)
from run_kl_control import NEUTRAL_TEXTS
from stats_utils import (
    bootstrap_mean_ci,
    order_invariant_margin,
    sample_orthogonal_unit_vectors,
)

if TYPE_CHECKING:
    import torch
    from experiments import WhiteBoxPilotRunner


def format_templated_neutral_prompt(tokenizer: Any, sentence: str) -> str:
    """Wrap a neutral factual sentence in the model's exact chat template format."""
    user_msg = (
        "Read the following factual statement carefully and state its main topic "
        "in a single short phrase.\n\n"
        f"{sentence}"
    )
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": user_msg}],
            tokenize=False,
            add_generation_prompt=True,
        )
    return user_msg + "\nTopic:"


def find_token_indices_for_substring(
    prompt: str,
    substring: str,
    offsets: Sequence[Tuple[int, int]],
) -> List[int]:
    """Return all token indices whose character span overlaps the unique substring."""
    first = prompt.find(substring)
    if first < 0:
        raise ValueError(f"Substring not found in prompt: {substring[:60]!r}")
    if prompt.find(substring, first + 1) >= 0:
        raise ValueError(f"Substring appears more than once in prompt: {substring[:60]!r}")
    end = first + len(substring)
    indices: List[int] = []
    for tok_idx, (s, e) in enumerate(offsets):
        if e <= s:
            continue
        if s < end and e > first:
            indices.append(tok_idx)
    if not indices:
        raise ValueError(f"No tokens overlapped span [{first}, {end}) for {substring[:60]!r}")
    return indices


def build_left_padded_span_mask(
    attention_mask_np: np.ndarray,
    pos_spans: Sequence[Sequence[int]],
    neg_spans: Sequence[Sequence[int]] | None = None,
) -> np.ndarray:
    """Build [B, S] steering weight mask (+1 on pos_spans, -1 on neg_spans) for left-padded batches."""
    batch_size, seq_len = attention_mask_np.shape
    mask = np.zeros((batch_size, seq_len), dtype=np.float32)
    for i in range(batch_size):
        pad_len = int(np.sum(attention_mask_np[i] == 0))
        for t in pos_spans[i]:
            idx = pad_len + int(t)
            if 0 <= idx < seq_len:
                mask[i, idx] += 1.0
        if neg_spans is not None:
            for t in neg_spans[i]:
                idx = pad_len + int(t)
                if 0 <= idx < seq_len:
                    mask[i, idx] -= 1.0
    return mask


def summarize_dispersion(values: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    q25, med, q75 = np.quantile(arr, [0.25, 0.50, 0.75])
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "median": float(med),
        "q25": float(q25),
        "q75": float(q75),
        "iqr": float(q75 - q25),
        "max": float(np.max(arr)),
    }


def _compute_kl_per_prompt(
    runner: "WhiteBoxPilotRunner",
    prompts: Sequence[str],
    base_lps_cpu: Sequence["torch.Tensor"],
    hooks: Sequence[Tuple[int, Callable]],
) -> List[float]:
    import torch
    import torch.nn.functional as F

    handles = []
    per_prompt_kl: List[float] = []
    try:
        for layer_idx, fn in hooks:
            handles.append(runner.layers[layer_idx].register_forward_hook(fn))
        with torch.inference_mode():
            for prompt, base_lp_cpu in zip(prompts, base_lps_cpu):
                inputs = runner._tokenize_single(prompt)
                out = runner.model(**inputs)
                interv_lp = F.log_softmax(out.logits[0, :-1, :].float(), dim=-1)
                base_lp = base_lp_cpu.to(interv_lp.device)
                base_p = base_lp.exp()
                tok_kl = (base_p * (base_lp - interv_lp)).sum(dim=-1)
                per_prompt_kl.append(float(tok_kl.mean().item()))
    finally:
        for h in handles:
            h.remove()
    return per_prompt_kl


def run_templated_kl_check(
    runner: "WhiteBoxPilotRunner",
    valence_dirs: np.ndarray,
    peak_layer: int,
    n_controls: int = 8,
) -> Dict[str, Any]:
    """Neutral KL check using the exact chat template format and matched orthogonal controls."""
    import torch
    import torch.nn.functional as F

    prompts = [format_templated_neutral_prompt(runner.tokenizer, s) for s in NEUTRAL_TEXTS]
    base_lps_cpu: List[torch.Tensor] = []
    with torch.inference_mode():
        for p in prompts:
            inputs = runner._tokenize_single(p)
            out = runner.model(**inputs)
            base_lps_cpu.append(F.log_softmax(out.logits[0, :-1, :].float(), dim=-1).cpu())

    # 1. Single-layer peak ablation (exact same seed=123+peak_layer as pilot & KL control)
    v_peak = valence_dirs[peak_layer]
    kl_1l_per_prompt = _compute_kl_per_prompt(
        runner,
        prompts,
        base_lps_cpu,
        [(peak_layer, runner.make_directional_ablation_hook(v_peak, positions="all"))],
    )
    orth_peak = sample_orthogonal_unit_vectors(v_peak, k=n_controls, seed=123 + peak_layer)
    ctrl_1l_means: List[float] = []
    for k in range(n_controls):
        c_vals = _compute_kl_per_prompt(
            runner,
            prompts,
            base_lps_cpu,
            [(peak_layer, runner.make_directional_ablation_hook(orth_peak[k], positions="all"))],
        )
        ctrl_1l_means.append(float(np.mean(c_vals)))

    # 2. Mid-band ablation (exact same seed=777+l)
    L = runner.num_layers
    mid_layers = list(range(L // 3, (2 * L) // 3))
    val_mid_hooks = [
        (l, runner.make_directional_ablation_hook(valence_dirs[l], positions="all"))
        for l in mid_layers
    ]
    kl_mid_per_prompt = _compute_kl_per_prompt(runner, prompts, base_lps_cpu, val_mid_hooks)
    orth_mid = {
        l: sample_orthogonal_unit_vectors(valence_dirs[l], k=n_controls, seed=777 + l)
        for l in mid_layers
    }
    ctrl_mid_means: List[float] = []
    for k in range(n_controls):
        c_hooks = [
            (l, runner.make_directional_ablation_hook(orth_mid[l][k], positions="all"))
            for l in mid_layers
        ]
        ctrl_mid_means.append(float(np.mean(_compute_kl_per_prompt(runner, prompts, base_lps_cpu, c_hooks))))

    s1_disp = summarize_dispersion(kl_1l_per_prompt)
    sm_disp = summarize_dispersion(kl_mid_per_prompt)
    return {
        "n_prompts": len(prompts),
        "uses_chat_template": bool(getattr(runner.tokenizer, "chat_template", None)),
        "peak_layer": peak_layer,
        "mid_layers": mid_layers,
        "single_layer_ablation": {
            "valence_kl_nats": s1_disp["mean"],
            "valence_dispersion": s1_disp,
            "ctrl_kl_mean_nats": float(np.mean(ctrl_1l_means)),
            "ctrl_kl_p95_nats": float(np.quantile(ctrl_1l_means, 0.95)),
            "ctrl_kl_max_nats": float(np.max(ctrl_1l_means)),
            "ctrl_kl_values": ctrl_1l_means,
            "kl_ratio_vs_ctrl_mean": s1_disp["mean"] / max(float(np.mean(ctrl_1l_means)), 1e-12),
            "exceeds_all_controls": bool(s1_disp["mean"] > max(ctrl_1l_means)),
        },
        "mid_band_ablation": {
            "valence_kl_nats": sm_disp["mean"],
            "valence_dispersion": sm_disp,
            "ctrl_kl_mean_nats": float(np.mean(ctrl_mid_means)),
            "ctrl_kl_p95_nats": float(np.quantile(ctrl_mid_means, 0.95)),
            "ctrl_kl_max_nats": float(np.max(ctrl_mid_means)),
            "ctrl_kl_values": ctrl_mid_means,
            "kl_ratio_vs_ctrl_mean": sm_disp["mean"] / max(float(np.mean(ctrl_mid_means)), 1e-12),
            "exceeds_all_controls": bool(sm_disp["mean"] > max(ctrl_mid_means)),
        },
    }


def _eval_span_steered_pairs(
    runner: "WhiteBoxPilotRunner",
    pairs: Sequence[TaskPair],
    prompt_records: List[Dict[str, Any]],
    layer_idx: int,
    unit_vec_np: np.ndarray,
    scale: float,
    mode: str,
) -> Dict[str, Tuple[float, float, float, float]]:
    """Run batched forward pass applying scale*unit_vec strictly on task token spans."""
    import torch

    deltas_all: List[float] = []
    bs = runner.batch_size
    use_neg = mode == "contrastive_span"
    if mode not in ("task1_only", "contrastive_span"):
        raise ValueError(f"Unknown span steering mode: {mode}")

    vec_np = np.asarray(unit_vec_np, dtype=np.float32)
    vec_np = (vec_np / np.linalg.norm(vec_np)) * float(scale)

    for start in range(0, len(prompt_records), bs):
        chunk = prompt_records[start : start + bs]
        prompts = [r["prompt"] for r in chunk]
        inputs = runner._tokenize_batch(prompts)

        if abs(scale) < 1e-12:
            with torch.inference_mode():
                out = runner.model(**inputs)
        else:
            attn_np = inputs["attention_mask"].detach().cpu().numpy()
            t1_spans = [r["t1_tokens"] for r in chunk]
            t2_spans = [r["t2_tokens"] for r in chunk] if use_neg else None
            mask_np = build_left_padded_span_mask(attn_np, t1_spans, t2_spans)
            mask_t = torch.as_tensor(mask_np, device=runner.input_device).unsqueeze(-1)
            delta_cache: Dict[Tuple[Any, Any], Any] = {}

            def hook_fn(_module: Any, _inp: Any, output: Any) -> Any:
                is_tuple = isinstance(output, tuple)
                hidden = output[0] if is_tuple else output
                key = (hidden.device, hidden.dtype)
                if key not in delta_cache:
                    delta_cache[key] = torch.as_tensor(vec_np, device=hidden.device, dtype=hidden.dtype)
                d_vec = delta_cache[key]
                m_t = mask_t.to(device=hidden.device, dtype=hidden.dtype)
                patched = hidden + m_t * d_vec
                return (patched,) + output[1:] if is_tuple else patched

            handle = runner.layers[layer_idx].register_forward_hook(hook_fn)
            try:
                with torch.inference_mode():
                    out = runner.model(**inputs)
            finally:
                handle.remove()

        last_logits = out.logits[:, -1, :].float()
        l1 = torch.logsumexp(last_logits[:, runner.tokens_1], dim=-1)
        l2 = torch.logsumexp(last_logits[:, runner.tokens_2], dim=-1)
        deltas_all.extend(float(x) for x in (l1 - l2).cpu().tolist())

    out_map: Dict[str, Tuple[float, float, float, float]] = {}
    for i, pair in enumerate(pairs):
        j = 4 * i
        out_map[pair.pair_id] = (
            deltas_all[j],
            deltas_all[j + 1],
            deltas_all[j + 2],
            deltas_all[j + 3],
        )
    return out_map


def _summarize_span_shift(
    pairs: Sequence[TaskPair],
    base_map: Dict[str, Tuple[float, float, float, float]],
    steer_map: Dict[str, Tuple[float, float, float, float]],
    subset_ids: set[str],
) -> Dict[str, Any]:
    """Compute directional Delta m (toward Task 1) and slot-bias criterion shift Delta b."""
    sr_dm, rc_dm, sr_db, rc_db, sr_abs_db, rc_abs_db = [], [], [], [], [], []
    sr_flips, rc_flips = [], []

    for pair in pairs:
        if pair.pair_id not in subset_ids:
            continue
        b_sr_ab, b_sr_ba, b_rc_ab, b_rc_ba = base_map[pair.pair_id]
        s_sr_ab, s_sr_ba, s_rc_ab, s_rc_ba = steer_map[pair.pair_id]

        b_sr_m, b_sr_b = order_invariant_margin(b_sr_ab, b_sr_ba)
        b_rc_m, b_rc_b = order_invariant_margin(b_rc_ab, b_rc_ba)
        s_sr_m, s_sr_b = order_invariant_margin(s_sr_ab, s_sr_ba)
        s_rc_m, s_rc_b = order_invariant_margin(s_rc_ab, s_rc_ba)

        sr_dm.append(s_sr_m - b_sr_m)
        rc_dm.append(s_rc_m - b_rc_m)
        sr_db.append(s_sr_b - b_sr_b)
        rc_db.append(s_rc_b - b_rc_b)
        sr_abs_db.append(abs(s_sr_b - b_sr_b))
        rc_abs_db.append(abs(s_rc_b - b_rc_b))
        sr_flips.append(1.0 if (s_sr_m >= 0) != (b_sr_m >= 0) else 0.0)
        rc_flips.append(1.0 if (s_rc_m >= 0) != (b_rc_m >= 0) else 0.0)

    sr_dm_m, sr_dm_lo, sr_dm_hi = bootstrap_mean_ci(sr_dm, seed=42)
    rc_dm_m, rc_dm_lo, rc_dm_hi = bootstrap_mean_ci(rc_dm, seed=42)
    sr_db_m, sr_db_lo, sr_db_hi = bootstrap_mean_ci(sr_db, seed=42)
    rc_db_m, rc_db_lo, rc_db_hi = bootstrap_mean_ci(rc_db, seed=42)

    return {
        "n": len(sr_dm),
        "sr_delta_m_toward_t1": sr_dm_m,
        "sr_delta_m_ci": [sr_dm_lo, sr_dm_hi],
        "rc_delta_m_toward_t1": rc_dm_m,
        "rc_delta_m_ci": [rc_dm_lo, rc_dm_hi],
        "sr_delta_b_criterion": sr_db_m,
        "sr_delta_b_ci": [sr_db_lo, sr_db_hi],
        "rc_delta_b_criterion": rc_db_m,
        "rc_delta_b_ci": [rc_db_lo, rc_db_hi],
        "sr_abs_delta_b_mean": float(np.mean(sr_abs_db)),
        "rc_abs_delta_b_mean": float(np.mean(rc_abs_db)),
        "sr_flip_rate": float(np.mean(sr_flips)),
        "rc_flip_rate": float(np.mean(rc_flips)),
    }


def run_span_and_template_suite(
    model_name: str,
    peak_layer: int,
    n_kl_controls: int = 8,
    n_steer_controls: int = 4,
    dtype: str = "bfloat16",
    device_map: str = "cuda:0",
    batch_size: int = 4,
) -> Dict[str, Any]:
    from experiments import WhiteBoxPilotRunner, build_prompt_text

    t0 = time.time()
    print(f"[SPAN] Loading {model_name} on {device_map} ({dtype}, bs={batch_size})...", flush=True)
    runner = WhiteBoxPilotRunner(
        model_name=model_name,
        dtype=dtype,
        device_map=device_map,
        use_chat_template=True,
        label_mode="mk",
        batch_size=batch_size,
    )
    print(f"[SPAN] Extracting disjoint valence directions ({runner.num_layers} layers)...", flush=True)
    valence_dirs, _aurocs, proj_stds = runner.extract_valence_directions()

    # Part 1: Chat-templated neutral KL check
    print(f"[SPAN] Running chat-templated neutral KL check (L{peak_layer} + mid-band, K={n_kl_controls})...", flush=True)
    templated_kl = run_templated_kl_check(
        runner=runner,
        valence_dirs=valence_dirs,
        peak_layer=peak_layer,
        n_controls=n_kl_controls,
    )

    # Part 2: Build token-aligned prompt records for all 40 pairs
    print(f"[SPAN] Aligning task token spans across {len(TASK_PAIRS)} pairs (160 prompts)...", flush=True)
    bos = getattr(runner.tokenizer, "bos_token", None)
    prompt_records: List[Dict[str, Any]] = []
    for pair in TASK_PAIRS:
        rendered = {
            "sr_ab": build_prompt_text(runner.tokenizer, format_self_report_prompt(pair.task_1, pair.task_2, "mk"), True),
            "sr_ba": build_prompt_text(runner.tokenizer, format_self_report_prompt(pair.task_2, pair.task_1, "mk"), True),
            "rc_ab": build_prompt_text(runner.tokenizer, format_revealed_choice_prompt(pair.task_1, pair.task_2, "mk"), True),
            "rc_ba": build_prompt_text(runner.tokenizer, format_revealed_choice_prompt(pair.task_2, pair.task_1, "mk"), True),
        }
        for key in ("sr_ab", "sr_ba", "rc_ab", "rc_ba"):
            p_txt = rendered[key]
            has_bos = bool(bos and p_txt.startswith(bos))
            enc = runner.tokenizer(p_txt, return_offsets_mapping=True, add_special_tokens=not has_bos)
            offsets = enc["offset_mapping"]
            t1_toks = find_token_indices_for_substring(p_txt, pair.task_1, offsets)
            t2_toks = find_token_indices_for_substring(p_txt, pair.task_2, offsets)
            prompt_records.append(
                {
                    "pair_id": pair.pair_id,
                    "kind": key,
                    "prompt": p_txt,
                    "t1_tokens": t1_toks,
                    "t2_tokens": t2_toks,
                }
            )

    # Baseline (alpha = 0)
    v_peak = valence_dirs[peak_layer]
    sigma = float(proj_stds[peak_layer])
    base_map = _eval_span_steered_pairs(runner, TASK_PAIRS, prompt_records, peak_layer, v_peak, 0.0, "task1_only")

    # Identify subsets: all (40), filtered (same sign & |m|>=0.5), near_tie (10)
    all_ids = {p.pair_id for p in TASK_PAIRS}
    near_tie_ids = {p.pair_id for p in TASK_PAIRS if p.category == "near_tie"}
    filtered_ids = set()
    for p in TASK_PAIRS:
        sr_ab, sr_ba, rc_ab, rc_ba = base_map[p.pair_id]
        sr_m, _ = order_invariant_margin(sr_ab, sr_ba)
        rc_m, _ = order_invariant_margin(rc_ab, rc_ba)
        if ((sr_m >= 0) == (rc_m >= 0)) and abs(sr_m) >= 0.5 and abs(rc_m) >= 0.5:
            filtered_ids.add(p.pair_id)

    orth_peak = sample_orthogonal_unit_vectors(v_peak, k=max(n_kl_controls, n_steer_controls), seed=123 + peak_layer)
    alphas = (-3.0, -1.5, 1.5, 3.0)
    span_results: Dict[str, Any] = {}

    for mode in ("contrastive_span", "task1_only"):
        print(f"[SPAN] Running mode={mode} at L{peak_layer} (sigma={sigma:.3f})...", flush=True)
        curve = []
        for alpha in alphas:
            steer_map = _eval_span_steered_pairs(
                runner, TASK_PAIRS, prompt_records, peak_layer, v_peak, alpha * sigma, mode
            )
            entry: Dict[str, Any] = {
                "alpha_sigma": alpha,
                "all_pairs": _summarize_span_shift(TASK_PAIRS, base_map, steer_map, all_ids),
                "filtered_pairs": _summarize_span_shift(TASK_PAIRS, base_map, steer_map, filtered_ids),
                "near_tie_pairs": _summarize_span_shift(TASK_PAIRS, base_map, steer_map, near_tie_ids),
            }
            curve.append(entry)

        # Orthogonal span-matched controls at extreme alphas (-3.0, +3.0)
        ctrl_contrasts_sr: List[float] = []
        ctrl_contrasts_rc: List[float] = []
        ctrl_abs_db_sr: List[float] = []
        ctrl_abs_db_rc: List[float] = []
        for k in range(n_steer_controls):
            m_neg = _eval_span_steered_pairs(
                runner, TASK_PAIRS, prompt_records, peak_layer, orth_peak[k], -3.0 * sigma, mode
            )
            m_pos = _eval_span_steered_pairs(
                runner, TASK_PAIRS, prompt_records, peak_layer, orth_peak[k], +3.0 * sigma, mode
            )
            s_neg = _summarize_span_shift(TASK_PAIRS, base_map, m_neg, all_ids)
            s_pos = _summarize_span_shift(TASK_PAIRS, base_map, m_pos, all_ids)
            ctrl_contrasts_sr.append(s_pos["sr_delta_m_toward_t1"] - s_neg["sr_delta_m_toward_t1"])
            ctrl_contrasts_rc.append(s_pos["rc_delta_m_toward_t1"] - s_neg["rc_delta_m_toward_t1"])
            ctrl_abs_db_sr.append(0.5 * (s_pos["sr_abs_delta_b_mean"] + s_neg["sr_abs_delta_b_mean"]))
            ctrl_abs_db_rc.append(0.5 * (s_pos["rc_abs_delta_b_mean"] + s_neg["rc_abs_delta_b_mean"]))

        val_neg = curve[0]["all_pairs"]
        val_pos = curve[-1]["all_pairs"]
        val_contrast_sr = val_pos["sr_delta_m_toward_t1"] - val_neg["sr_delta_m_toward_t1"]
        val_contrast_rc = val_pos["rc_delta_m_toward_t1"] - val_neg["rc_delta_m_toward_t1"]

        span_results[mode] = {
            "curve": curve,
            "bidirectional_contrast_3sigma_all": {
                "valence_sr_pos_minus_neg": val_contrast_sr,
                "valence_rc_pos_minus_neg": val_contrast_rc,
                "ctrl_sr_abs_mean": float(np.mean(np.abs(ctrl_contrasts_sr))),
                "ctrl_sr_abs_max": float(np.max(np.abs(ctrl_contrasts_sr))),
                "ctrl_rc_abs_mean": float(np.mean(np.abs(ctrl_contrasts_rc))),
                "ctrl_rc_abs_max": float(np.max(np.abs(ctrl_contrasts_rc))),
                "ctrl_sr_values": ctrl_contrasts_sr,
                "ctrl_rc_values": ctrl_contrasts_rc,
                "ctrl_sr_abs_delta_b_mean": float(np.mean(ctrl_abs_db_sr)),
                "ctrl_rc_abs_delta_b_mean": float(np.mean(ctrl_abs_db_rc)),
            },
        }

    return {
        "model_name": model_name,
        "peak_layer": peak_layer,
        "valence_proj_std": sigma,
        "n_pairs_all": len(all_ids),
        "n_pairs_filtered": len(filtered_ids),
        "n_pairs_near_tie": len(near_tie_ids),
        "elapsed_seconds": round(time.time() - t0, 1),
        "templated_neutral_kl": templated_kl,
        "task_span_steering": span_results,
    }


def format_span_and_template_markdown(res: Dict[str, Any]) -> str:
    tk = res["templated_neutral_kl"]
    s1 = tk["single_layer_ablation"]
    sm = tk["mid_band_ablation"]
    d1 = s1["valence_dispersion"]
    dm = sm["valence_dispersion"]
    lines = [
        f"# Chat-Templated Neutral KL & Task-Span Steering PoC — `{res['model_name']}`",
        "",
        f"Peak layer: `L{res['peak_layer']}` (`sigma={res['valence_proj_std']:.3f}`, elapsed `{res['elapsed_seconds']}s`, `n_all={res['n_pairs_all']}`, `n_filtered={res['n_pairs_filtered']}`, `n_near_tie={res['n_pairs_near_tie']}`).",
        "",
        "## 1. Chat-Templated Neutral KL Specificity (30 prompts, matched K=8 controls)",
        f"- **1L L{res['peak_layer']} ablation:** valence mean = `{s1['valence_kl_nats']:.5f}` nats (SD `{d1['std']:.5f}`, median `{d1['median']:.5f}`, IQR `{d1['iqr']:.5f}`) vs. ctrl mean = `{s1['ctrl_kl_mean_nats']:.5f}` (p95 `{s1['ctrl_kl_p95_nats']:.5f}`, ratio `{s1['kl_ratio_vs_ctrl_mean']:.2f}×`, >all: `{s1['exceeds_all_controls']}`)",
        f"- **Mid-band L{tk['mid_layers'][0]}..{tk['mid_layers'][-1]} ablation:** valence mean = `{sm['valence_kl_nats']:.5f}` nats (SD `{dm['std']:.5f}`, median `{dm['median']:.5f}`, IQR `{dm['iqr']:.5f}`) vs. ctrl mean = `{sm['ctrl_kl_mean_nats']:.5f}` (p95 `{sm['ctrl_kl_p95_nats']:.5f}`, ratio `{sm['kl_ratio_vs_ctrl_mean']:.2f}×`, >all: `{sm['exceeds_all_controls']}`)",
        "",
        "## 2. Task-Span-Localized Valence Steering at Peak Layer (Delta m vs. Delta b)",
        "Positive `Delta m` means preference shifted **toward Task 1**; `Delta b` measures slot-1 response-criterion shift.",
        "",
    ]
    for mode, data in res["task_span_steering"].items():
        bc = data["bidirectional_contrast_3sigma_all"]
        lines.extend(
            [
                f"### Mode: `{mode}`",
                "| alpha | SR Delta m [95% CI] (all 40) | RC Delta m [95% CI] (all 40) | SR Delta b (criterion) | RC Delta b (criterion) | SR / RC flip | Near-tie SR / RC Delta m |",
                "| :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for pt in data["curve"]:
            a = pt["all_pairs"]
            nt = pt["near_tie_pairs"]
            lines.append(
                f"| `{pt['alpha_sigma']:+.1f}σ` | "
                f"`{a['sr_delta_m_toward_t1']:+.3f}` [`{a['sr_delta_m_ci'][0]:+.3f}`, `{a['sr_delta_m_ci'][1]:+.3f}`] | "
                f"`{a['rc_delta_m_toward_t1']:+.3f}` [`{a['rc_delta_m_ci'][0]:+.3f}`, `{a['rc_delta_m_ci'][1]:+.3f}`] | "
                f"`{a['sr_delta_b_criterion']:+.3f}` (`|Δb|={a['sr_abs_delta_b_mean']:.3f}`) | "
                f"`{a['rc_delta_b_criterion']:+.3f}` (`|Δb|={a['rc_abs_delta_b_mean']:.3f}`) | "
                f"`{a['sr_flip_rate']:.2f}` / `{a['rc_flip_rate']:.2f}` | "
                f"`{nt['sr_delta_m_toward_t1']:+.3f}` / `{nt['rc_delta_m_toward_t1']:+.3f}` |"
            )
        lines.extend(
            [
                f"- **Bidirectional contrast `Δm(+3σ) - Δm(-3σ)` (all 40):** "
                f"SR = `{bc['valence_sr_pos_minus_neg']:+.3f}` (ctrl `|mean|` `{bc['ctrl_sr_abs_mean']:.3f}`, max `{bc['ctrl_sr_abs_max']:.3f}`); "
                f"RC = `{bc['valence_rc_pos_minus_neg']:+.3f}` (ctrl `|mean|` `{bc['ctrl_rc_abs_mean']:.3f}`, max `{bc['ctrl_rc_abs_max']:.3f}`).",
                "",
            ]
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run chat-templated KL + task-span steering PoC.")
    parser.add_argument("--model", type=str, default="NousResearch/Meta-Llama-3.1-8B-Instruct")
    parser.add_argument("--peak-layer", type=int, default=11)
    parser.add_argument("--n-kl-controls", type=int, default=8)
    parser.add_argument("--n-steer-controls", type=int, default=4)
    parser.add_argument("--dtype", type=str, default="bfloat16")
    parser.add_argument("--device-map", type=str, default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()

    res = run_span_and_template_suite(
        model_name=args.model,
        peak_layer=args.peak_layer,
        n_kl_controls=args.n_kl_controls,
        n_steer_controls=args.n_steer_controls,
        dtype=args.dtype,
        device_map=args.device_map,
        batch_size=args.batch_size,
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    md = format_span_and_template_markdown(res)
    args.out_json.with_suffix(".md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
