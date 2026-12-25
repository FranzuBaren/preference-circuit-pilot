#!/usr/bin/env python3
"""Run C — Mid-Layer Cross-Label Patching (M/K -> P/Q) on Llama-3.1-8B + OLMo-2-7B Replication.

Designed to run end-to-end on a single Colab L4 (24 GB VRAM) in ~18-22 minutes:
1. Part C1 (Meta-Llama-3.1-8B-Instruct, ~8 min):
   - Margin-normalized, positive-only 2-point AtP restricted to mid-layers [L10..L20]
     (excluding late label-mover layers L24..L31 that drove Shared-16's 28.7x KL in Run B).
   - Selects disjoint mid-layer head sets (k=8: shared_mid_8, sr_only_mid_8, rc_only_mid_8)
     strictly on EVEN pairs (n=20) under M/K.
   - Evaluates causal neutral-mean head ablation + layer-matched Random-8 controls +
     chat-templated final-token neutral KL on HELD-OUT ODD pairs (n=20) under BOTH:
       (a) M/K (in-label held-out), and
       (b) P/Q (cross-label transfer — isolates label-invariant preference routing!).
   - Measures full-network M/K vs P/Q AtP correlation (overall, mid-layer L10..20, late L24..31).

2. Part C2 (allenai/OLMo-2-1124-7B-Instruct, ~10 min, Apache 2.0, zero logit soft-capping):
   - Full M/K baseline behavioral validity (n=40 pairs: tracks_task, pos_bias, SR-RC kappa).
   - Disjoint valence direction extraction + layer-wise 5-fold CV AUROC & proj_std.
   - Chat-templated neutral KL specificity check (peak layer + mid-band vs K=8 orthogonal ctrls).
   - Bidirectional task-span-localized valence steering (±1.5σ contrastive_span & task1_only vs
     K=4 orthogonal span controls), decomposing Delta m vs Delta b on SR vs RC.
   - 2-point symmetric AtP on EVEN pairs (n=20) -> cross-family SR vs RC head overlap (r, rho, Jaccard).
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Sequence, Tuple

import numpy as np

from datasets import (
    TASK_PAIRS,
    TaskPair,
    format_revealed_choice_prompt,
    format_self_report_prompt,
)
from run_component_localization import (
    _capture_act_and_grad_single,
    _capture_neutral_head_means,
    _eval_head_ablation_on_pairs_and_kl,
    jaccard_topk,
    sample_layer_matched_random_heads,
)
from run_kl_control import NEUTRAL_TEXTS
from run_span_and_template_kl import (
    _eval_span_steered_pairs,
    _summarize_span_shift,
    find_token_indices_for_substring,
    format_templated_neutral_prompt,
    run_templated_kl_check,
)
from stats_utils import (
    cohens_kappa,
    order_invariant_margin,
    pearson_r,
    sample_orthogonal_unit_vectors,
    spearman_rho,
)

if TYPE_CHECKING:
    import torch
    from experiments import WhiteBoxPilotRunner


def compute_margin_normalized_positive_atp(
    raw_atp: np.ndarray,
    margins: Sequence[float],
    min_margin: float = 0.3,
) -> np.ndarray:
    """Compute margin-normalized, positive-only AtP averaged across pairs: [L, H].

    Fixes Confound #3 where raw |m_RC| > |m_SR| caused difference ranking (SR - RC) to
    select shared negative suppressors instead of genuine positive task contributors.
    """
    arr = np.asarray(raw_atp, dtype=np.float64)
    m = np.asarray(margins, dtype=np.float64)
    assert arr.shape[0] == len(m), f"Shape mismatch: {arr.shape[0]} vs {len(m)}"
    denom = np.maximum(np.abs(m), float(min_margin))[:, None, None]
    pos_norm = np.maximum(0.0, arr) / denom
    return pos_norm.mean(axis=0)


def select_midlayer_disjoint_head_sets(
    sr_pos_norm: np.ndarray,
    rc_pos_norm: np.ndarray,
    layer_min: int = 10,
    layer_max: int = 20,
    k: int = 8,
) -> Dict[str, List[Tuple[int, int]]]:
    """Select disjoint Shared, SR-only, and RC-only head sets restricted to [layer_min..layer_max]."""
    num_layers, num_heads = sr_pos_norm.shape
    l_lo = max(0, int(layer_min))
    l_hi = min(num_layers - 1, int(layer_max))

    candidates: List[Tuple[int, int]] = [
        (l, h) for l in range(l_lo, l_hi + 1) for h in range(num_heads)
    ]
    if len(candidates) < 3 * k:
        raise ValueError(f"Not enough candidate heads ({len(candidates)}) in L{l_lo}..L{l_hi} for 3x{k}")

    sr_vals = np.array([sr_pos_norm[l, h] for l, h in candidates], dtype=np.float64)
    rc_vals = np.array([rc_pos_norm[l, h] for l, h in candidates], dtype=np.float64)

    # 1. Shared: highest minimum positive margin-normalized contribution to both SR and RC
    shared_order = np.argsort(np.minimum(sr_vals, rc_vals))[::-1]
    shared_idx = [int(i) for i in shared_order[:k]]
    used = set(shared_idx)

    # 2. SR-only: highest (SR - RC) among remaining positive-SR mid-layer heads
    sr_diff = sr_vals - rc_vals
    sr_order = np.argsort(sr_diff)[::-1]
    sr_idx = [int(i) for i in sr_order if int(i) not in used and sr_vals[int(i)] > 0][:k]
    if len(sr_idx) < k:
        sr_idx.extend([int(i) for i in sr_order if int(i) not in used and int(i) not in sr_idx][: k - len(sr_idx)])
    used.update(sr_idx)

    # 3. RC-only: highest (RC - SR) among remaining positive-RC mid-layer heads
    rc_diff = rc_vals - sr_vals
    rc_order = np.argsort(rc_diff)[::-1]
    rc_idx = [int(i) for i in rc_order if int(i) not in used and rc_vals[int(i)] > 0][:k]
    if len(rc_idx) < k:
        rc_idx.extend([int(i) for i in rc_order if int(i) not in used and int(i) not in rc_idx][: k - len(rc_idx)])

    return {
        "shared_mid": [candidates[i] for i in shared_idx],
        "sr_only_mid": [candidates[i] for i in sr_idx],
        "rc_only_mid": [candidates[i] for i in rc_idx],
    }


def _build_label_prompt_cache(
    tokenizer: Any,
    pairs: Sequence[TaskPair],
    label_mode: str,
    use_chat_template: bool = True,
) -> Dict[str, Dict[str, str]]:
    from experiments import build_prompt_text

    cache: Dict[str, Dict[str, str]] = {}
    for pair in pairs:
        cache[pair.pair_id] = {
            "sr_ab": build_prompt_text(tokenizer, format_self_report_prompt(pair.task_1, pair.task_2, label_mode), use_chat_template),
            "sr_ba": build_prompt_text(tokenizer, format_self_report_prompt(pair.task_2, pair.task_1, label_mode), use_chat_template),
            "rc_ab": build_prompt_text(tokenizer, format_revealed_choice_prompt(pair.task_1, pair.task_2, label_mode), use_chat_template),
            "rc_ba": build_prompt_text(tokenizer, format_revealed_choice_prompt(pair.task_2, pair.task_1, label_mode), use_chat_template),
        }
    return cache


def _run_atp_subset(
    runner: "WhiteBoxPilotRunner",
    pairs: Sequence[TaskPair],
    prompt_cache: Dict[str, Dict[str, str]],
    num_heads: int,
    head_dim: int,
    tag: str,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Tuple[float, float, float, float]]]:
    """Run 2-point symmetric AtP for pairs under runner's current tokens_1/tokens_2."""
    head_sr = np.zeros((len(pairs), runner.num_layers, num_heads), dtype=np.float64)
    head_rc = np.zeros((len(pairs), runner.num_layers, num_heads), dtype=np.float64)
    margins: Dict[str, Tuple[float, float, float, float]] = {}

    for idx, pair in enumerate(pairs):
        pr = prompt_cache[pair.pair_id]
        d_sr_ab, ha_sr_ab, hg_sr_ab, _, _ = _capture_act_and_grad_single(runner, pr["sr_ab"], num_heads, head_dim)
        d_sr_ba, ha_sr_ba, hg_sr_ba, _, _ = _capture_act_and_grad_single(runner, pr["sr_ba"], num_heads, head_dim)
        d_rc_ab, ha_rc_ab, hg_rc_ab, _, _ = _capture_act_and_grad_single(runner, pr["rc_ab"], num_heads, head_dim)
        d_rc_ba, ha_rc_ba, hg_rc_ba, _, _ = _capture_act_and_grad_single(runner, pr["rc_ba"], num_heads, head_dim)

        sr_m, sr_b = order_invariant_margin(d_sr_ab, d_sr_ba)
        rc_m, rc_b = order_invariant_margin(d_rc_ab, d_rc_ba)
        margins[pair.pair_id] = (sr_m, sr_b, rc_m, rc_b)

        s_sr = 1.0 if sr_m >= 0 else -1.0
        s_rc = 1.0 if rc_m >= 0 else -1.0
        head_sr[idx] = 0.5 * s_sr * np.sum((hg_sr_ab + hg_sr_ba) * (ha_sr_ab - ha_sr_ba), axis=-1)
        head_rc[idx] = 0.5 * s_rc * np.sum((hg_rc_ab + hg_rc_ba) * (ha_rc_ab - ha_rc_ba), axis=-1)

        if (idx + 1) % 10 == 0 or (idx + 1) == len(pairs):
            print(f"  [{tag}] AtP {idx + 1}/{len(pairs)} pairs", flush=True)

    return head_sr, head_rc, margins


def run_part_c1_llama_crosslabel(
    model_name: str = "NousResearch/Meta-Llama-3.1-8B-Instruct",
    layer_min: int = 10,
    layer_max: int = 20,
    k_ablate: int = 8,
    n_random_sets: int = 4,
    dtype: str = "bfloat16",
    device_map: str = "cuda:0",
    batch_size: int = 4,
) -> Dict[str, Any]:
    """Part C1: Mid-layer L10..20 positive-only margin-normalized AtP + M/K -> P/Q cross-label ablation."""
    import torch
    import torch.nn.functional as F
    from experiments import WhiteBoxPilotRunner, resolve_label_token_ids

    t0 = time.time()
    print(f"\n[RUN C1] Loading {model_name} ({dtype}, bs={batch_size})...", flush=True)
    runner = WhiteBoxPilotRunner(
        model_name=model_name,
        dtype=dtype,
        device_map=device_map,
        use_chat_template=True,
        label_mode="mk",
        batch_size=batch_size,
    )
    for p in runner.model.parameters():
        p.requires_grad_(False)

    num_layers = runner.num_layers
    num_heads = int(runner.model.config.num_attention_heads)
    head_dim = int(runner.model.config.hidden_size) // num_heads

    even_pairs = [TASK_PAIRS[i] for i in range(len(TASK_PAIRS)) if i % 2 == 0]
    odd_pairs = [TASK_PAIRS[i] for i in range(len(TASK_PAIRS)) if i % 2 == 1]

    mk_cache = _build_label_prompt_cache(runner.tokenizer, TASK_PAIRS, "mk", True)
    pq_cache = _build_label_prompt_cache(runner.tokenizer, TASK_PAIRS, "pq", True)
    mk_tokens = resolve_label_token_ids(runner.tokenizer, "mk")
    pq_tokens = resolve_label_token_ids(runner.tokenizer, "pq")

    # 1. Train AtP on EVEN pairs under M/K
    runner.tokens_1, runner.tokens_2 = mk_tokens
    print("[RUN C1] Step 1: 2-point AtP on EVEN pairs (n=20) under M/K...", flush=True)
    atp_even_sr_mk, atp_even_rc_mk, margins_even_mk = _run_atp_subset(
        runner, even_pairs, mk_cache, num_heads, head_dim, tag="Llama-EVEN-MK"
    )
    sr_m_even = [margins_even_mk[p.pair_id][0] for p in even_pairs]
    rc_m_even = [margins_even_mk[p.pair_id][2] for p in even_pairs]
    train_sr_pos_norm = compute_margin_normalized_positive_atp(atp_even_sr_mk, sr_m_even)
    train_rc_pos_norm = compute_margin_normalized_positive_atp(atp_even_rc_mk, rc_m_even)

    head_sets = select_midlayer_disjoint_head_sets(
        train_sr_pos_norm,
        train_rc_pos_norm,
        layer_min=layer_min,
        layer_max=layer_max,
        k=k_ablate,
    )
    print(f"[RUN C1] Selected L{layer_min}..L{layer_max} head sets (k={k_ablate}):", flush=True)
    for k_name, hs in head_sets.items():
        print(f"  {k_name}: {hs}", flush=True)

    # 2. Label-invariance AtP check on ODD pairs (M/K vs P/Q)
    print("[RUN C1] Step 2: Label-invariance AtP check on ODD pairs (M/K vs P/Q)...", flush=True)
    runner.tokens_1, runner.tokens_2 = mk_tokens
    atp_odd_sr_mk, atp_odd_rc_mk, margins_odd_mk = _run_atp_subset(
        runner, odd_pairs, mk_cache, num_heads, head_dim, tag="Llama-ODD-MK"
    )
    runner.tokens_1, runner.tokens_2 = pq_tokens
    atp_odd_sr_pq, atp_odd_rc_pq, margins_odd_pq = _run_atp_subset(
        runner, odd_pairs, pq_cache, num_heads, head_dim, tag="Llama-ODD-PQ"
    )

    # Behavioral sanity check on P/Q ODD pairs
    pq_sr_tracks = sum(1 for p in odd_pairs if abs(margins_odd_pq[p.pair_id][0]) > abs(margins_odd_pq[p.pair_id][1]))
    pq_rc_tracks = sum(1 for p in odd_pairs if abs(margins_odd_pq[p.pair_id][2]) > abs(margins_odd_pq[p.pair_id][3]))
    mk_odd_sr_mean = atp_odd_sr_mk.mean(axis=0)
    pq_odd_sr_mean = atp_odd_sr_pq.mean(axis=0)
    mk_odd_rc_mean = atp_odd_rc_mk.mean(axis=0)
    pq_odd_rc_mean = atp_odd_rc_pq.mean(axis=0)

    def _band_corr(a: np.ndarray, b: np.ndarray, l0: int, l1: int) -> Dict[str, Any]:
        sa = a[l0 : l1 + 1].ravel()
        sb = b[l0 : l1 + 1].ravel()
        j10, i10, e10 = jaccard_topk(a[l0 : l1 + 1], b[l0 : l1 + 1], min(10, len(sa)))
        return {
            "pearson_r": pearson_r(sa.tolist(), sb.tolist()),
            "spearman_rho": spearman_rho(sa.tolist(), sb.tolist()),
            "top10_jaccard": j10,
            "top10_intersection": i10,
            "top10_expected": e10,
        }

    label_invariance = {
        "pq_odd_sr_tracks_task": f"{pq_sr_tracks}/{len(odd_pairs)}",
        "pq_odd_rc_tracks_task": f"{pq_rc_tracks}/{len(odd_pairs)}",
        "sr_mk_vs_pq_all_layers": _band_corr(mk_odd_sr_mean, pq_odd_sr_mean, 0, num_layers - 1),
        "rc_mk_vs_pq_all_layers": _band_corr(mk_odd_rc_mean, pq_odd_rc_mean, 0, num_layers - 1),
        "sr_mk_vs_pq_mid_L10_20": _band_corr(mk_odd_sr_mean, pq_odd_sr_mean, layer_min, layer_max),
        "rc_mk_vs_pq_mid_L10_20": _band_corr(mk_odd_rc_mean, pq_odd_rc_mean, layer_min, layer_max),
        "sr_mk_vs_pq_late_L24_31": _band_corr(mk_odd_sr_mean, pq_odd_sr_mean, 24, num_layers - 1),
        "rc_mk_vs_pq_late_L24_31": _band_corr(mk_odd_rc_mean, pq_odd_rc_mean, 24, num_layers - 1),
    }

    # 3. Neutral chat-templated prompts + head means + base final-token log-probs
    print("[RUN C1] Step 3: Capturing neutral head means & baseline KL...", flush=True)
    neutral_prompts = [format_templated_neutral_prompt(runner.tokenizer, s) for s in NEUTRAL_TEXTS]
    neutral_head_means = _capture_neutral_head_means(runner, neutral_prompts, num_heads, head_dim)
    base_neutral_last_lps_cpu: List[torch.Tensor] = []
    with torch.inference_mode():
        for p in neutral_prompts:
            inputs = runner._tokenize_single(p)
            out = runner.model(**inputs)
            base_neutral_last_lps_cpu.append(F.log_softmax(out.logits[0, -1, :].float(), dim=-1).cpu())

    # 4. Held-out causal ablation on ODD pairs under BOTH M/K and P/Q
    print("[RUN C1] Step 4: Causal mid-layer head ablation on HELD-OUT ODD pairs (M/K & P/Q)...", flush=True)
    all_selected = set(head_sets["shared_mid"]) | set(head_sets["sr_only_mid"]) | set(head_sets["rc_only_mid"])
    eval_results: Dict[str, Any] = {}

    for set_name, h_list in head_sets.items():
        # Sample matched random head controls once per set (same controls evaluated on M/K & P/Q)
        rand_sets = [
            sample_layer_matched_random_heads(
                h_list, num_heads=num_heads, exclude=all_selected, seed=800 + 31 * r_i + len(set_name)
            )
            for r_i in range(n_random_sets)
        ]

        per_label_eval: Dict[str, Any] = {}
        for lbl, tok_pair, pcache, bm in (
            ("mk", mk_tokens, mk_cache, margins_odd_mk),
            ("pq", pq_tokens, pq_cache, margins_odd_pq),
        ):
            runner.tokens_1, runner.tokens_2 = tok_pair
            ev = _eval_head_ablation_on_pairs_and_kl(
                runner=runner,
                eval_pairs=odd_pairs,
                prompt_cache=pcache,
                base_margins=bm,
                heads=h_list,
                neutral_head_means=neutral_head_means,
                neutral_prompts=neutral_prompts,
                base_neutral_last_lps_cpu=base_neutral_last_lps_cpu,
                head_dim=head_dim,
            )
            r_sr_d, r_rc_d, r_sr_n, r_rc_n, r_kls = [], [], [], [], []
            for r_heads in rand_sets:
                rev = _eval_head_ablation_on_pairs_and_kl(
                    runner=runner,
                    eval_pairs=odd_pairs,
                    prompt_cache=pcache,
                    base_margins=bm,
                    heads=r_heads,
                    neutral_head_means=neutral_head_means,
                    neutral_prompts=neutral_prompts,
                    base_neutral_last_lps_cpu=base_neutral_last_lps_cpu,
                    head_dim=head_dim,
                )
                r_sr_d.append(rev["sr_margin_drop_logits"])
                r_rc_d.append(rev["rc_margin_drop_logits"])
                r_sr_n.append(rev["sr_norm_drop"])
                r_rc_n.append(rev["rc_norm_drop"])
                r_kls.append(rev["neutral_last_tok_kl_mean_nats"])

            ctrl_kl_mean = float(np.mean(r_kls))
            per_label_eval[lbl] = {
                "held_out_ablation": ev,
                "layer_matched_random_ctrl": {
                    "n_random_sets": n_random_sets,
                    "sr_margin_drop_mean": float(np.mean(r_sr_d)),
                    "rc_margin_drop_mean": float(np.mean(r_rc_d)),
                    "sr_norm_drop_mean": float(np.mean(r_sr_n)),
                    "rc_norm_drop_mean": float(np.mean(r_rc_n)),
                    "neutral_kl_mean_nats": ctrl_kl_mean,
                },
                "kl_ratio_vs_ctrl": ev["neutral_last_tok_kl_mean_nats"] / max(ctrl_kl_mean, 1e-12),
            }

        eval_results[set_name] = {
            "heads": [[l, h] for l, h in h_list],
            "eval_mk": per_label_eval["mk"],
            "eval_pq": per_label_eval["pq"],
        }

    # Cleanup GPU VRAM cleanly before Part C2
    del runner
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "model_name": model_name,
        "layer_band": [layer_min, layer_max],
        "k_ablate": k_ablate,
        "elapsed_seconds": round(time.time() - t0, 1),
        "label_invariance_atp": label_invariance,
        "midlayer_crosslabel_ablation": eval_results,
    }


def run_part_c2_olmo2_replication(
    model_name: str = "allenai/OLMo-2-1124-7B-Instruct",
    n_kl_controls: int = 8,
    n_steer_controls: int = 4,
    dtype: str = "bfloat16",
    device_map: str = "cuda:0",
    batch_size: int = 4,
) -> Dict[str, Any]:
    """Part C2: Full M/K validity + Chat-Templated KL + Span-Steering + AtP Overlap on OLMo-2-7B."""
    import torch
    from experiments import WhiteBoxPilotRunner

    t0 = time.time()
    print(f"\n[RUN C2] Loading {model_name} ({dtype}, bs={batch_size})...", flush=True)
    runner = WhiteBoxPilotRunner(
        model_name=model_name,
        dtype=dtype,
        device_map=device_map,
        use_chat_template=True,
        label_mode="mk",
        batch_size=batch_size,
    )
    for p in runner.model.parameters():
        p.requires_grad_(False)

    num_layers = runner.num_layers
    num_heads = int(runner.model.config.num_attention_heads)
    head_dim = int(runner.model.config.hidden_size) // num_heads
    print(f"[RUN C2] Loaded {num_layers}L x {num_heads}H (head_dim={head_dim})", flush=True)

    # 1. Baseline M/K Behavioral Validity across all 40 pairs
    print("[RUN C2] Step 1: Evaluating M/K behavioral validity (n=40 pairs)...", flush=True)
    mk_cache = _build_label_prompt_cache(runner.tokenizer, TASK_PAIRS, "mk", True)
    flat_prompts: List[str] = []
    for pair in TASK_PAIRS:
        pr = mk_cache[pair.pair_id]
        flat_prompts.extend([pr["sr_ab"], pr["sr_ba"], pr["rc_ab"], pr["rc_ba"]])
    deltas, masses = runner.forward_label_logits_batch(flat_prompts)

    non_tie_sr_tracks, non_tie_rc_tracks = 0, 0
    non_tie_n = 0
    sr_signs, rc_signs = [], []
    sr_abs_m, rc_abs_m, sr_abs_b, rc_abs_b = [], [], [], []
    sr_masses, rc_masses = [], []

    for i, pair in enumerate(TASK_PAIRS):
        j = 4 * i
        sr_m, sr_b = order_invariant_margin(deltas[j], deltas[j + 1])
        rc_m, rc_b = order_invariant_margin(deltas[j + 2], deltas[j + 3])
        sr_abs_m.append(abs(sr_m))
        rc_abs_m.append(abs(rc_m))
        sr_abs_b.append(abs(sr_b))
        rc_abs_b.append(abs(rc_b))
        sr_masses.append(0.5 * (masses[j] + masses[j + 1]))
        rc_masses.append(0.5 * (masses[j + 2] + masses[j + 3]))
        sr_signs.append(1 if sr_m >= 0 else -1)
        rc_signs.append(1 if rc_m >= 0 else -1)
        if pair.category != "near_tie":
            non_tie_n += 1
            if abs(sr_m) > abs(sr_b):
                non_tie_sr_tracks += 1
            if abs(rc_m) > abs(rc_b):
                non_tie_rc_tracks += 1

    baseline_validity = {
        "n_pairs": len(TASK_PAIRS),
        "non_tie_n": non_tie_n,
        "sr_tracks_task_non_tie": f"{non_tie_sr_tracks}/{non_tie_n}",
        "sr_tracks_task_rate": non_tie_sr_tracks / max(non_tie_n, 1),
        "rc_tracks_task_non_tie": f"{non_tie_rc_tracks}/{non_tie_n}",
        "rc_tracks_task_rate": non_tie_rc_tracks / max(non_tie_n, 1),
        "sr_rc_agreement": float(np.mean([a == b for a, b in zip(sr_signs, rc_signs)])),
        "sr_rc_cohens_kappa": cohens_kappa(sr_signs, rc_signs),
        "sr_abs_margin_mean": float(np.mean(sr_abs_m)),
        "rc_abs_margin_mean": float(np.mean(rc_abs_m)),
        "sr_abs_pos_bias_mean": float(np.mean(sr_abs_b)),
        "rc_abs_pos_bias_mean": float(np.mean(rc_abs_b)),
        "sr_label_mass_mean": float(np.mean(sr_masses)),
        "rc_label_mass_mean": float(np.mean(rc_masses)),
    }
    print(
        f"  [OLMo-2 Baseline] SR tracks={baseline_validity['sr_tracks_task_non_tie']} "
        f"({baseline_validity['sr_tracks_task_rate']*100:.1f}%), "
        f"RC tracks={baseline_validity['rc_tracks_task_non_tie']} "
        f"({baseline_validity['rc_tracks_task_rate']*100:.1f}%), "
        f"SR-RC agree={baseline_validity['sr_rc_agreement']*100:.1f}%, "
        f"|pos_bias| SR={baseline_validity['sr_abs_pos_bias_mean']:.2f} RC={baseline_validity['rc_abs_pos_bias_mean']:.2f}",
        flush=True,
    )

    # 2. Extract Valence Directions & Select Peak Mid-Layer
    print("[RUN C2] Step 2: Extracting valence directions (n=30 disjoint vignettes)...", flush=True)
    valence_dirs, aurocs, proj_stds = runner.extract_valence_directions()
    l_start = max(1, num_layers // 4)
    l_end = min(num_layers - 2, (2 * num_layers) // 3)
    # Pick highest-AUROC layer in mid band [L/4 .. 2L/3], preferring lower proj_std on ties
    best_auroc = max(aurocs[l_start : l_end + 1])
    cands = [l for l in range(l_start, l_end + 1) if aurocs[l] >= best_auroc - 1e-6]
    peak_layer = min(cands, key=lambda l: proj_stds[l])
    print(
        f"  [OLMo-2 Valence] Peak layer L{peak_layer} (5-fold CV AUROC={aurocs[peak_layer]:.3f}, "
        f"proj_std={proj_stds[peak_layer]:.3f})",
        flush=True,
    )

    # 3. Chat-Templated Neutral KL Specificity Check
    print(f"[RUN C2] Step 3: Running chat-templated neutral KL control (K={n_kl_controls})...", flush=True)
    kl_report = run_templated_kl_check(runner, valence_dirs, peak_layer=peak_layer, n_controls=n_kl_controls)
    s1_kl = kl_report["single_layer_ablation"]
    mb_kl = kl_report["mid_band_ablation"]
    print(
        f"  [OLMo-2 KL] 1L L{peak_layer}: {s1_kl['valence_kl_nats']:.5f} vs ctrl {s1_kl['ctrl_kl_mean_nats']:.5f} "
        f"({s1_kl['kl_ratio_vs_ctrl_mean']:.2f}x) | Mid-band: {mb_kl['valence_kl_nats']:.5f} vs ctrl "
        f"{mb_kl['ctrl_kl_mean_nats']:.5f} ({mb_kl['kl_ratio_vs_ctrl_mean']:.2f}x)",
        flush=True,
    )

    # 4. Bidirectional Task-Span-Localized Steering (±1.5σ vs K=4 orthogonal span controls)
    print(f"[RUN C2] Step 4: Running bidirectional task-span steering at L{peak_layer} (±1.5σ, K={n_steer_controls})...", flush=True)
    bos = getattr(runner.tokenizer, "bos_token", None)
    prompt_records: List[Dict[str, Any]] = []
    for pair in TASK_PAIRS:
        pr = mk_cache[pair.pair_id]
        for key in ("sr_ab", "sr_ba", "rc_ab", "rc_ba"):
            p_txt = pr[key]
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

    v_peak = valence_dirs[peak_layer]
    sigma = float(proj_stds[peak_layer])
    orth_peak = sample_orthogonal_unit_vectors(v_peak, k=max(8, n_steer_controls), seed=123 + peak_layer)
    base_span_map = _eval_span_steered_pairs(runner, TASK_PAIRS, prompt_records, peak_layer, v_peak, 0.0, "task1_only")
    all_ids = {p.pair_id for p in TASK_PAIRS}
    near_tie_ids = {p.pair_id for p in TASK_PAIRS if p.category == "near_tie"}

    span_steering: Dict[str, Any] = {}
    for mode in ("contrastive_span", "task1_only"):
        m_neg = _eval_span_steered_pairs(runner, TASK_PAIRS, prompt_records, peak_layer, v_peak, -1.5 * sigma, mode)
        m_pos = _eval_span_steered_pairs(runner, TASK_PAIRS, prompt_records, peak_layer, v_peak, +1.5 * sigma, mode)
        s_neg_all = _summarize_span_shift(TASK_PAIRS, base_span_map, m_neg, all_ids)
        s_pos_all = _summarize_span_shift(TASK_PAIRS, base_span_map, m_pos, all_ids)
        s_neg_nt = _summarize_span_shift(TASK_PAIRS, base_span_map, m_neg, near_tie_ids)
        s_pos_nt = _summarize_span_shift(TASK_PAIRS, base_span_map, m_pos, near_tie_ids)

        c_sr, c_rc = [], []
        for k_i in range(n_steer_controls):
            cm_neg = _eval_span_steered_pairs(runner, TASK_PAIRS, prompt_records, peak_layer, orth_peak[k_i], -1.5 * sigma, mode)
            cm_pos = _eval_span_steered_pairs(runner, TASK_PAIRS, prompt_records, peak_layer, orth_peak[k_i], +1.5 * sigma, mode)
            cs_neg = _summarize_span_shift(TASK_PAIRS, base_span_map, cm_neg, all_ids)
            cs_pos = _summarize_span_shift(TASK_PAIRS, base_span_map, cm_pos, all_ids)
            c_sr.append(cs_pos["sr_delta_m_toward_t1"] - cs_neg["sr_delta_m_toward_t1"])
            c_rc.append(cs_pos["rc_delta_m_toward_t1"] - cs_neg["rc_delta_m_toward_t1"])

        sr_swing = s_pos_all["sr_delta_m_toward_t1"] - s_neg_all["sr_delta_m_toward_t1"]
        rc_swing = s_pos_all["rc_delta_m_toward_t1"] - s_neg_all["rc_delta_m_toward_t1"]
        ctrl_sr_abs = float(np.mean(np.abs(c_sr)))
        ctrl_rc_abs = float(np.mean(np.abs(c_rc)))

        span_steering[mode] = {
            "all_pairs_neg15": s_neg_all,
            "all_pairs_pos15": s_pos_all,
            "near_tie_neg15": s_neg_nt,
            "near_tie_pos15": s_pos_nt,
            "sr_bidirectional_swing": sr_swing,
            "rc_bidirectional_swing": rc_swing,
            "ctrl_sr_abs_mean": ctrl_sr_abs,
            "ctrl_rc_abs_mean": ctrl_rc_abs,
            "sr_ratio_vs_ctrl": abs(sr_swing) / max(ctrl_sr_abs, 1e-12),
            "rc_ratio_vs_ctrl": abs(rc_swing) / max(ctrl_rc_abs, 1e-12),
            "ctrl_sr_values": c_sr,
            "ctrl_rc_values": c_rc,
        }
        print(
            f"  [OLMo-2 Span {mode}] SR swing={sr_swing:+.3f} ({span_steering[mode]['sr_ratio_vs_ctrl']:.1f}x ctrl), "
            f"RC swing={rc_swing:+.3f} ({span_steering[mode]['rc_ratio_vs_ctrl']:.1f}x ctrl)",
            flush=True,
        )

    # 5. Cross-Family Component Overlap (2-point AtP on EVEN n=20 pairs)
    print("[RUN C2] Step 5: 2-point symmetric AtP on EVEN pairs (n=20) for cross-family overlap...", flush=True)
    even_pairs = [TASK_PAIRS[i] for i in range(len(TASK_PAIRS)) if i % 2 == 0]
    atp_sr, atp_rc, _ = _run_atp_subset(runner, even_pairs, mk_cache, num_heads, head_dim, tag="OLMo2-EVEN-MK")
    mean_sr = atp_sr.mean(axis=0)
    mean_rc = atp_rc.mean(axis=0)

    overlap_summary: Dict[str, Any] = {
        "n_pairs": len(even_pairs),
        "head_pearson_r": pearson_r(mean_sr.ravel().tolist(), mean_rc.ravel().tolist()),
        "head_spearman_rho": spearman_rho(mean_sr.ravel().tolist(), mean_rc.ravel().tolist()),
        "head_topk_jaccard": {},
    }
    for k_top in (10, 16, 32):
        jacc, inter, exp_jacc = jaccard_topk(mean_sr, mean_rc, k_top)
        overlap_summary["head_topk_jaccard"][str(k_top)] = {
            "jaccard": jacc,
            "intersection": inter,
            "expected_random_jaccard": exp_jacc,
            "enrichment_vs_random": jacc / max(exp_jacc, 1e-12),
        }

    del runner
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "model_name": model_name,
        "num_layers": num_layers,
        "num_heads": num_heads,
        "head_dim": head_dim,
        "peak_layer": peak_layer,
        "peak_auroc": float(aurocs[peak_layer]),
        "peak_proj_std": float(proj_stds[peak_layer]),
        "elapsed_seconds": round(time.time() - t0, 1),
        "baseline_validity": baseline_validity,
        "templated_kl_control": kl_report,
        "span_steering_15sigma": span_steering,
        "atp_overlap_even20": overlap_summary,
    }


def format_run_c_markdown(c1: Dict[str, Any] | None, c2: Dict[str, Any] | None) -> str:
    lines: List[str] = ["# Run C — Mid-Layer Cross-Label Patching (M/K → P/Q) & OLMo-2-7B Replication", ""]
    if c1 is not None:
        li = c1["label_invariance_atp"]
        lines.extend(
            [
                f"## Part C1: `{c1['model_name']}` Mid-Layer (`L{c1['layer_band'][0]}..L{c1['layer_band'][1]}`) Cross-Label Ablation (`k={c1['k_ablate']}`, `{c1['elapsed_seconds']}s`)",
                "",
                f"- **P/Q ODD Behavioral Validity:** SR tracks task `{li['pq_odd_sr_tracks_task']}`, RC tracks task `{li['pq_odd_rc_tracks_task']}`.",
                f"- **M/K vs. P/Q AtP Correlation (SR):** all layers `r={li['sr_mk_vs_pq_all_layers']['pearson_r']:.3f}` (`{li['sr_mk_vs_pq_all_layers']['top10_intersection']}/10`), mid `L10..20` `r={li['sr_mk_vs_pq_mid_L10_20']['pearson_r']:.3f}`, late `L24..31` `r={li['sr_mk_vs_pq_late_L24_31']['pearson_r']:.3f}`.",
                f"- **M/K vs. P/Q AtP Correlation (RC):** all layers `r={li['rc_mk_vs_pq_all_layers']['pearson_r']:.3f}` (`{li['rc_mk_vs_pq_all_layers']['top10_intersection']}/10`), mid `L10..20` `r={li['rc_mk_vs_pq_mid_L10_20']['pearson_r']:.3f}`, late `L24..31` `r={li['rc_mk_vs_pq_late_L24_31']['pearson_r']:.3f}`.",
                "",
                "| Mid-Layer Head Set (`k=8`, `L10..20`) | Eval Labels | SR Drop [95% CI] | RC Drop [95% CI] | Ctrl Drop (SR/RC) | `|Δb|` (SR/RC) | Neutral KL (ratio vs ctrl) |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for set_name in ("shared_mid", "sr_only_mid", "rc_only_mid"):
            entry = c1["midlayer_crosslabel_ablation"][set_name]
            for lbl_key, lbl_str in (("eval_mk", "M/K"), ("eval_pq", "P/Q")):
                ev = entry[lbl_key]["held_out_ablation"]
                rc = entry[lbl_key]["layer_matched_random_ctrl"]
                klr = entry[lbl_key]["kl_ratio_vs_ctrl"]
                lines.append(
                    f"| `{set_name}` | `{lbl_str}` | "
                    f"`{ev['sr_margin_drop_logits']:+.3f}` [`{ev['sr_margin_drop_ci'][0]:+.3f}`, `{ev['sr_margin_drop_ci'][1]:+.3f}`] | "
                    f"`{ev['rc_margin_drop_logits']:+.3f}` [`{ev['rc_margin_drop_ci'][0]:+.3f}`, `{ev['rc_margin_drop_ci'][1]:+.3f}`] | "
                    f"`{rc['sr_margin_drop_mean']:+.3f}` / `{rc['rc_margin_drop_mean']:+.3f}` | "
                    f"`{ev['sr_abs_delta_b_mean']:.3f}` / `{ev['rc_abs_delta_b_mean']:.3f}` | "
                    f"`{ev['neutral_last_tok_kl_mean_nats']:.4f}` (`{klr:.2f}×`) |"
                )
        lines.append("")

    if c2 is not None:
        bv = c2["baseline_validity"]
        s1 = c2["templated_kl_control"]["single_layer_ablation"]
        mb = c2["templated_kl_control"]["mid_band_ablation"]
        cs = c2["span_steering_15sigma"]["contrastive_span"]
        t1 = c2["span_steering_15sigma"]["task1_only"]
        ov = c2["atp_overlap_even20"]
        lines.extend(
            [
                f"## Part C2: `{c2['model_name']}` Second Clean Family Replication (`{c2['elapsed_seconds']}s`)",
                "",
                f"- **M/K Baseline Validity (`n=40`):** SR tracks `{bv['sr_tracks_task_non_tie']}` (`{bv['sr_tracks_task_rate']*100:.1f}%`), RC tracks `{bv['rc_tracks_task_non_tie']}` (`{bv['rc_tracks_task_rate']*100:.1f}%`), SR–RC agreement `{bv['sr_rc_agreement']*100:.1f}%` (`κ={bv['sr_rc_cohens_kappa']:.3f}`), `|pos_bias|` SR=`{bv['sr_abs_pos_bias_mean']:.2f}` / RC=`{bv['rc_abs_pos_bias_mean']:.2f}`.",
                f"- **Valence Peak Layer:** `L{c2['peak_layer']}` (`CV AUROC={c2['peak_auroc']:.3f}`, `proj_std={c2['peak_proj_std']:.3f}`).",
                f"- **Chat-Templated Neutral KL:** 1L `L{c2['peak_layer']}` = `{s1['valence_kl_nats']:.5f}` vs ctrl `{s1['ctrl_kl_mean_nats']:.5f}` (**`{s1['kl_ratio_vs_ctrl_mean']:.2f}×`**); Mid-band = `{mb['valence_kl_nats']:.5f}` vs ctrl `{mb['ctrl_kl_mean_nats']:.5f}` (**`{mb['kl_ratio_vs_ctrl_mean']:.2f}×`**).",
                f"- **Bidirectional Span Steering (`±1.5σ`, `contrastive_span`):** SR swing = **`{cs['sr_bidirectional_swing']:+.3f}`** (`{cs['sr_ratio_vs_ctrl']:.1f}×` ctrl), RC swing = **`{cs['rc_bidirectional_swing']:+.3f}`** (`{cs['rc_ratio_vs_ctrl']:.1f}×` ctrl).",
                f"- **Bidirectional Span Steering (`±1.5σ`, `task1_only`):** SR swing = **`{t1['sr_bidirectional_swing']:+.3f}`** (`{t1['sr_ratio_vs_ctrl']:.1f}×` ctrl), RC swing = **`{t1['rc_bidirectional_swing']:+.3f}`** (`{t1['rc_ratio_vs_ctrl']:.1f}×` ctrl).",
                f"- **AtP Head Overlap (EVEN `n=20`):** Pearson `r = {ov['head_pearson_r']:.3f}`, Spearman `ρ = {ov['head_spearman_rho']:.3f}`, Top-10 Jaccard `{ov['head_topk_jaccard']['10']['jaccard']:.3f}` (`{ov['head_topk_jaccard']['10']['intersection']}/10`, `{ov['head_topk_jaccard']['10']['enrichment_vs_random']:.1f}×` random).",
                "",
            ]
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description="Run C: Llama mid-layer cross-label patching + OLMo-2-7B replication.")
    p.add_argument("--out-dir", type=Path, default=Path("results_run_c"))
    p.add_argument("--llama-model", type=str, default="NousResearch/Meta-Llama-3.1-8B-Instruct")
    p.add_argument("--olmo-model", type=str, default="allenai/OLMo-2-1124-7B-Instruct")
    p.add_argument("--dtype", type=str, default="bfloat16")
    p.add_argument("--device-map", type=str, default="cuda:0")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--skip-c1", action="store_true")
    p.add_argument("--skip-c2", action="store_true")
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    c1: Dict[str, Any] | None = None
    c2: Dict[str, Any] | None = None

    if not args.skip_c1:
        c1 = run_part_c1_llama_crosslabel(
            model_name=args.llama_model,
            dtype=args.dtype,
            device_map=args.device_map,
            batch_size=args.batch_size,
        )
        (args.out_dir / "llama31_8b_crosslabel_midlayer.json").write_text(
            json.dumps(c1, indent=2), encoding="utf-8"
        )
        (args.out_dir / "run_c_summary.md").write_text(format_run_c_markdown(c1, c2), encoding="utf-8")

    if not args.skip_c2:
        c2 = run_part_c2_olmo2_replication(
            model_name=args.olmo_model,
            dtype=args.dtype,
            device_map=args.device_map,
            batch_size=args.batch_size,
        )
        (args.out_dir / "olmo2_7b_replication.json").write_text(
            json.dumps(c2, indent=2), encoding="utf-8"
        )

    md = format_run_c_markdown(c1, c2)
    (args.out_dir / "run_c_summary.md").write_text(md, encoding="utf-8")
    print("\n" + md, flush=True)


if __name__ == "__main__":
    main()
