#!/usr/bin/env python3
"""Component-level localization, SR/RC overlap, and held-out causal dissociation (Mossa 2).

Runs on Meta-Llama-3.1-8B-Instruct (M/K protocol) in ~4-5 minutes on an L4 (24GB) GPU:
1. Exact ±1.5σ span-matched orthogonal steering controls (K=4), closing the Mossa 1 footnote.
2. Symmetric 2-point Attribution Patching (AtP) over all 1,024 attention heads (o_proj inputs)
   and all 32 MLP blocks at the decision token across counterbalanced task-order swaps.
3. Quantitative SR vs. RC component overlap (Pearson r, Spearman rho, Top-k Jaccard vs. random).
4. Split-half held-out causal dissociation test: select Shared-16, SR-specific-16, and
   RC-specific-16 heads on EVEN pairs (n=20), then causally mean-ablate them (using neutral-
   prompt head means) on HELD-OUT ODD pairs (n=20) alongside layer-matched Random-16 controls
   and chat-templated neutral-text KL controls.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Sequence, Set, Tuple

import numpy as np

from datasets import (
    TASK_PAIRS,
    TaskPair,
    format_revealed_choice_prompt,
    format_self_report_prompt,
)
from run_kl_control import NEUTRAL_TEXTS
from run_span_and_template_kl import (
    _eval_span_steered_pairs,
    _summarize_span_shift,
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


def jaccard_topk(scores_a: np.ndarray, scores_b: np.ndarray, k: int) -> Tuple[float, int, float]:
    """Return (jaccard, intersection_count, hypergeometric_expected_jaccard) for top-k indices."""
    flat_a = np.asarray(scores_a, dtype=np.float64).ravel()
    flat_b = np.asarray(scores_b, dtype=np.float64).ravel()
    n = len(flat_a)
    if k <= 0 or k > n:
        raise ValueError(f"Invalid k={k} for n={n}")
    top_a = set(int(i) for i in np.argsort(flat_a)[-k:])
    top_b = set(int(i) for i in np.argsort(flat_b)[-k:])
    inter = len(top_a & top_b)
    union = len(top_a | top_b)
    jacc = inter / union if union > 0 else 0.0
    exp_inter = (k * k) / float(n)
    exp_jacc = exp_inter / (2.0 * k - exp_inter)
    return float(jacc), int(inter), float(exp_jacc)


def select_disjoint_head_sets(
    sr_scores: np.ndarray,
    rc_scores: np.ndarray,
    k: int = 16,
) -> Dict[str, List[Tuple[int, int]]]:
    """Select equal-sized Shared, SR-specific, and RC-specific (layer, head) sets."""
    num_layers, num_heads = sr_scores.shape
    coords = [(l, h) for l in range(num_layers) for h in range(num_heads)]
    sr_f = sr_scores.ravel()
    rc_f = rc_scores.ravel()

    # Shared: highest minimum positive contribution to both SR and RC
    shared_rank = np.argsort(np.minimum(sr_f, rc_f))[::-1]
    shared_idx = [int(i) for i in shared_rank[:k]]
    used = set(shared_idx)

    # SR-specific: highest (SR - RC) among remaining heads with positive SR contribution
    sr_diff_rank = np.argsort(sr_f - rc_f)[::-1]
    sr_spec_idx = [int(i) for i in sr_diff_rank if int(i) not in used][:k]
    used.update(sr_spec_idx)

    # RC-specific: highest (RC - SR) among remaining heads
    rc_diff_rank = np.argsort(rc_f - sr_f)[::-1]
    rc_spec_idx = [int(i) for i in rc_diff_rank if int(i) not in used][:k]

    return {
        "shared": [coords[i] for i in shared_idx],
        "sr_specific": [coords[i] for i in sr_spec_idx],
        "rc_specific": [coords[i] for i in rc_spec_idx],
    }


def sample_layer_matched_random_heads(
    reference_heads: Sequence[Tuple[int, int]],
    num_heads: int,
    exclude: Set[Tuple[int, int]],
    seed: int = 42,
) -> List[Tuple[int, int]]:
    """Sample a random head set matching the exact per-layer count of reference_heads."""
    rng = np.random.default_rng(seed)
    layer_counts: Dict[int, int] = {}
    for l, _h in reference_heads:
        layer_counts[l] = layer_counts.get(l, 0) + 1

    chosen: List[Tuple[int, int]] = []
    for l, cnt in sorted(layer_counts.items()):
        pool = [h for h in range(num_heads) if (l, h) not in exclude]
        if len(pool) < cnt:
            pool = list(range(num_heads))
        picked = rng.choice(pool, size=cnt, replace=False)
        for h in picked:
            chosen.append((l, int(h)))
    return chosen


def _capture_act_and_grad_single(
    runner: "WhiteBoxPilotRunner",
    prompt: str,
    num_heads: int,
    head_dim: int,
) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Single-prompt forward+backward returning (delta, head_act, head_grad, mlp_act, mlp_grad) at pos -1."""
    import torch

    embed_layer = runner.model.get_input_embeddings()
    head_tensors: Dict[int, torch.Tensor] = {}
    mlp_tensors: Dict[int, torch.Tensor] = {}
    handles = []

    def embed_hook(_mod: Any, _inp: Any, out: Any) -> Any:
        if isinstance(out, tuple):
            h0 = out[0].detach().requires_grad_(True)
            return (h0,) + out[1:]
        return out.detach().requires_grad_(True)

    handles.append(embed_layer.register_forward_hook(embed_hook))

    def make_oproj_pre_hook(l_idx: int) -> Callable:
        def pre_hook(_mod: Any, args: Tuple[Any, ...]) -> None:
            x = args[0]
            x.retain_grad()
            head_tensors[l_idx] = x

        return pre_hook

    def make_mlp_hook(l_idx: int) -> Callable:
        def hook(_mod: Any, _inp: Any, out: Any) -> None:
            m = out[0] if isinstance(out, tuple) else out
            m.retain_grad()
            mlp_tensors[l_idx] = m

        return hook

    for l_idx in range(runner.num_layers):
        handles.append(runner.layers[l_idx].self_attn.o_proj.register_forward_pre_hook(make_oproj_pre_hook(l_idx)))
        handles.append(runner.layers[l_idx].mlp.register_forward_hook(make_mlp_hook(l_idx)))

    try:
        with torch.enable_grad():
            inputs = runner._tokenize_single(prompt)
            out = runner.model(**inputs)
            last_logits = out.logits[0, -1, :].float()
            l1 = torch.logsumexp(last_logits[runner.tokens_1], dim=-1)
            l2 = torch.logsumexp(last_logits[runner.tokens_2], dim=-1)
            delta = l1 - l2
            delta.backward()

        delta_val = float(delta.detach().item())
        head_act = np.zeros((runner.num_layers, num_heads, head_dim), dtype=np.float32)
        head_grad = np.zeros((runner.num_layers, num_heads, head_dim), dtype=np.float32)
        mlp_act = np.zeros((runner.num_layers, runner.model.config.hidden_size), dtype=np.float32)
        mlp_grad = np.zeros((runner.num_layers, runner.model.config.hidden_size), dtype=np.float32)

        for l_idx in range(runner.num_layers):
            ht = head_tensors[l_idx]
            assert ht.grad is not None, f"Missing head gradient at layer {l_idx}"
            head_act[l_idx] = ht[0, -1, :].detach().float().cpu().numpy().reshape(num_heads, head_dim)
            head_grad[l_idx] = ht.grad[0, -1, :].detach().float().cpu().numpy().reshape(num_heads, head_dim)
            mt = mlp_tensors[l_idx]
            assert mt.grad is not None, f"Missing MLP gradient at layer {l_idx}"
            mlp_act[l_idx] = mt[0, -1, :].detach().float().cpu().numpy()
            mlp_grad[l_idx] = mt.grad[0, -1, :].detach().float().cpu().numpy()
    finally:
        for h in handles:
            h.remove()
        head_tensors.clear()
        mlp_tensors.clear()

    return delta_val, head_act, head_grad, mlp_act, mlp_grad


def _capture_neutral_head_means(
    runner: "WhiteBoxPilotRunner",
    neutral_prompts: Sequence[str],
    num_heads: int,
    head_dim: int,
) -> np.ndarray:
    """Compute mean pre-o_proj head activations [L, H, D_h] at final token across neutral prompts."""
    import torch

    accum = np.zeros((runner.num_layers, num_heads, head_dim), dtype=np.float64)
    handles = []
    cur: Dict[int, np.ndarray] = {}

    def make_hook(l_idx: int) -> Callable:
        def pre_hook(_mod: Any, args: Tuple[Any, ...]) -> None:
            x = args[0]
            cur[l_idx] = x[0, -1, :].detach().float().cpu().numpy().reshape(num_heads, head_dim)

        return pre_hook

    for l_idx in range(runner.num_layers):
        handles.append(runner.layers[l_idx].self_attn.o_proj.register_forward_pre_hook(make_hook(l_idx)))

    try:
        with torch.inference_mode():
            for p in neutral_prompts:
                inputs = runner._tokenize_single(p)
                _ = runner.model(**inputs)
                for l_idx in range(runner.num_layers):
                    accum[l_idx] += cur[l_idx]
    finally:
        for h in handles:
            h.remove()

    return (accum / float(len(neutral_prompts))).astype(np.float32)


def _make_head_mean_ablation_hooks(
    runner: "WhiteBoxPilotRunner",
    heads: Sequence[Tuple[int, int]],
    neutral_head_means: np.ndarray,
    head_dim: int,
) -> List[Any]:
    """Register o_proj pre-hooks replacing selected heads at final token (-1) with neutral means."""
    import torch

    by_layer: Dict[int, List[int]] = {}
    for l, h in heads:
        by_layer.setdefault(l, []).append(h)

    handles = []
    for l_idx, h_list in by_layer.items():
        mean_slice = neutral_head_means[l_idx]  # [H, D_h]
        cache: Dict[Tuple[Any, Any], Any] = {}

        def make_pre(li: int, hs: List[int], ms: np.ndarray, c: Dict) -> Callable:
            def pre_hook(_mod: Any, args: Tuple[Any, ...]) -> Tuple[Any, ...]:
                x = args[0].clone()
                key = (x.device, x.dtype)
                if key not in c:
                    c[key] = torch.as_tensor(ms, device=x.device, dtype=x.dtype)
                m_t = c[key]
                for h_idx in hs:
                    s0 = h_idx * head_dim
                    x[:, -1, s0 : s0 + head_dim] = m_t[h_idx]
                return (x,) + args[1:]

            return pre_hook

        handles.append(
            runner.layers[l_idx].self_attn.o_proj.register_forward_pre_hook(
                make_pre(l_idx, h_list, mean_slice, cache)
            )
        )
    return handles


def _eval_head_ablation_on_pairs_and_kl(
    runner: "WhiteBoxPilotRunner",
    eval_pairs: Sequence[TaskPair],
    prompt_cache: Dict[str, Dict[str, str]],
    base_margins: Dict[str, Tuple[float, float, float, float]],
    heads: Sequence[Tuple[int, int]],
    neutral_head_means: np.ndarray,
    neutral_prompts: Sequence[str],
    base_neutral_last_lps_cpu: Sequence["torch.Tensor"],
    head_dim: int,
) -> Dict[str, Any]:
    """Measure SR/RC margin shifts on held-out pairs + final-token neutral KL under head ablation."""
    import torch
    import torch.nn.functional as F

    handles = _make_head_mean_ablation_hooks(runner, heads, neutral_head_means, head_dim)
    try:
        # 1. Evaluate SR & RC on held-out pairs
        flat_prompts: List[str] = []
        for p in eval_pairs:
            pr = prompt_cache[p.pair_id]
            flat_prompts.extend([pr["sr_ab"], pr["sr_ba"], pr["rc_ab"], pr["rc_ba"]])
        deltas, _ = runner.forward_label_logits_batch(flat_prompts, hooks=None)

        sr_norm, rc_norm, sr_signed_drop, rc_signed_drop = [], [], [], []
        sr_abs_db, rc_abs_db = [], []
        sr_flips, rc_flips = [], []

        for i, p in enumerate(eval_pairs):
            j = 4 * i
            sr_m, sr_b = order_invariant_margin(deltas[j], deltas[j + 1])
            rc_m, rc_b = order_invariant_margin(deltas[j + 2], deltas[j + 3])
            b_sr_m, b_sr_b, b_rc_m, b_rc_b = base_margins[p.pair_id]

            # Signed attenuation: positive means preference margin shrank toward 0 (or flipped)
            s_sr = 1.0 if b_sr_m >= 0 else -1.0
            s_rc = 1.0 if b_rc_m >= 0 else -1.0
            sr_drop = (b_sr_m - sr_m) * s_sr
            rc_drop = (b_rc_m - rc_m) * s_rc
            sr_signed_drop.append(sr_drop)
            rc_signed_drop.append(rc_drop)
            if abs(b_sr_m) >= 0.3:
                sr_norm.append(sr_drop / abs(b_sr_m))
            if abs(b_rc_m) >= 0.3:
                rc_norm.append(rc_drop / abs(b_rc_m))
            sr_abs_db.append(abs(sr_b - b_sr_b))
            rc_abs_db.append(abs(rc_b - b_rc_b))
            sr_flips.append(1.0 if (sr_m >= 0) != (b_sr_m >= 0) else 0.0)
            rc_flips.append(1.0 if (rc_m >= 0) != (b_rc_m >= 0) else 0.0)

        # 2. Final-token KL on chat-templated neutral prompts (exact position ablated!)
        kl_vals: List[float] = []
        with torch.inference_mode():
            for prompt, base_lp_cpu in zip(neutral_prompts, base_neutral_last_lps_cpu):
                inputs = runner._tokenize_single(prompt)
                out = runner.model(**inputs)
                interv_lp = F.log_softmax(out.logits[0, -1, :].float(), dim=-1)
                base_lp = base_lp_cpu.to(interv_lp.device)
                kl = float((base_lp.exp() * (base_lp - interv_lp)).sum().item())
                kl_vals.append(kl)
    finally:
        for h in handles:
            h.remove()

    sr_d_m, sr_d_lo, sr_d_hi = bootstrap_mean_ci(sr_signed_drop, seed=42)
    rc_d_m, rc_d_lo, rc_d_hi = bootstrap_mean_ci(rc_signed_drop, seed=42)
    sr_n_m, sr_n_lo, sr_n_hi = bootstrap_mean_ci(sr_norm, seed=42) if sr_norm else (0.0, 0.0, 0.0)
    rc_n_m, rc_n_lo, rc_n_hi = bootstrap_mean_ci(rc_norm, seed=42) if rc_norm else (0.0, 0.0, 0.0)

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


def run_component_localization_suite(
    model_name: str = "NousResearch/Meta-Llama-3.1-8B-Instruct",
    peak_layer: int = 11,
    k_ablate: int = 16,
    n_random_head_sets: int = 4,
    n_steer_controls: int = 4,
    dtype: str = "bfloat16",
    device_map: str = "cuda:0",
    batch_size: int = 4,
) -> Dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from experiments import WhiteBoxPilotRunner, build_prompt_text

    t0 = time.time()
    print(f"[COMP] Loading {model_name} on {device_map} ({dtype}, bs={batch_size})...", flush=True)
    runner = WhiteBoxPilotRunner(
        model_name=model_name,
        dtype=dtype,
        device_map=device_map,
        use_chat_template=True,
        label_mode="mk",
        batch_size=batch_size,
    )
    # Freeze all parameters so backward passes compute activation grads only (~300 MB VRAM)
    for p in runner.model.parameters():
        p.requires_grad_(False)

    num_layers = runner.num_layers
    num_heads = int(runner.model.config.num_attention_heads)
    hidden_size = int(runner.model.config.hidden_size)
    head_dim = hidden_size // num_heads

    # Build prompt cache for all 40 pairs
    prompt_cache: Dict[str, Dict[str, str]] = {}
    prompt_records: List[Dict[str, Any]] = []
    bos = getattr(runner.tokenizer, "bos_token", None)
    for pair in TASK_PAIRS:
        pr = {
            "sr_ab": build_prompt_text(runner.tokenizer, format_self_report_prompt(pair.task_1, pair.task_2, "mk"), True),
            "sr_ba": build_prompt_text(runner.tokenizer, format_self_report_prompt(pair.task_2, pair.task_1, "mk"), True),
            "rc_ab": build_prompt_text(runner.tokenizer, format_revealed_choice_prompt(pair.task_1, pair.task_2, "mk"), True),
            "rc_ba": build_prompt_text(runner.tokenizer, format_revealed_choice_prompt(pair.task_2, pair.task_1, "mk"), True),
        }
        prompt_cache[pair.pair_id] = pr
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

    # Part 1: Exact ±1.5σ span-matched orthogonal steering controls (K=4)
    print(f"[COMP] Part 1: Extracting valence direction & running exact ±1.5σ span controls (K={n_steer_controls})...", flush=True)
    valence_dirs, _, proj_stds = runner.extract_valence_directions()
    v_peak = valence_dirs[peak_layer]
    sigma = float(proj_stds[peak_layer])
    orth_peak = sample_orthogonal_unit_vectors(v_peak, k=max(8, n_steer_controls), seed=123 + peak_layer)
    base_span_map = _eval_span_steered_pairs(runner, TASK_PAIRS, prompt_records, peak_layer, v_peak, 0.0, "task1_only")
    all_ids = {p.pair_id for p in TASK_PAIRS}

    span_ctrl_15: Dict[str, Any] = {}
    for mode in ("contrastive_span", "task1_only"):
        c_sr, c_rc = [], []
        for k in range(n_steer_controls):
            m_neg = _eval_span_steered_pairs(runner, TASK_PAIRS, prompt_records, peak_layer, orth_peak[k], -1.5 * sigma, mode)
            m_pos = _eval_span_steered_pairs(runner, TASK_PAIRS, prompt_records, peak_layer, orth_peak[k], +1.5 * sigma, mode)
            s_neg = _summarize_span_shift(TASK_PAIRS, base_span_map, m_neg, all_ids)
            s_pos = _summarize_span_shift(TASK_PAIRS, base_span_map, m_pos, all_ids)
            c_sr.append(s_pos["sr_delta_m_toward_t1"] - s_neg["sr_delta_m_toward_t1"])
            c_rc.append(s_pos["rc_delta_m_toward_t1"] - s_neg["rc_delta_m_toward_t1"])
        span_ctrl_15[mode] = {
            "ctrl_sr_values": c_sr,
            "ctrl_rc_values": c_rc,
            "ctrl_sr_abs_mean": float(np.mean(np.abs(c_sr))),
            "ctrl_sr_abs_max": float(np.max(np.abs(c_sr))),
            "ctrl_rc_abs_mean": float(np.mean(np.abs(c_rc))),
            "ctrl_rc_abs_max": float(np.max(np.abs(c_rc))),
        }

    # Part 2: Symmetric 2-point Attribution Patching across all 40 pairs (1,024 heads + 32 MLPs)
    print(f"[COMP] Part 2: Running 2-point Attribution Patching across {len(TASK_PAIRS)} pairs ({num_layers}x{num_heads} heads + {num_layers} MLPs)...", flush=True)
    head_atp_sr_all = np.zeros((len(TASK_PAIRS), num_layers, num_heads), dtype=np.float64)
    head_atp_rc_all = np.zeros((len(TASK_PAIRS), num_layers, num_heads), dtype=np.float64)
    mlp_atp_sr_all = np.zeros((len(TASK_PAIRS), num_layers), dtype=np.float64)
    mlp_atp_rc_all = np.zeros((len(TASK_PAIRS), num_layers), dtype=np.float64)
    base_margins: Dict[str, Tuple[float, float, float, float]] = {}

    for idx, pair in enumerate(TASK_PAIRS):
        pr = prompt_cache[pair.pair_id]
        d_sr_ab, ha_sr_ab, hg_sr_ab, ma_sr_ab, mg_sr_ab = _capture_act_and_grad_single(runner, pr["sr_ab"], num_heads, head_dim)
        d_sr_ba, ha_sr_ba, hg_sr_ba, ma_sr_ba, mg_sr_ba = _capture_act_and_grad_single(runner, pr["sr_ba"], num_heads, head_dim)
        d_rc_ab, ha_rc_ab, hg_rc_ab, ma_rc_ab, mg_rc_ab = _capture_act_and_grad_single(runner, pr["rc_ab"], num_heads, head_dim)
        d_rc_ba, ha_rc_ba, hg_rc_ba, ma_rc_ba, mg_rc_ba = _capture_act_and_grad_single(runner, pr["rc_ba"], num_heads, head_dim)

        sr_m, sr_b = order_invariant_margin(d_sr_ab, d_sr_ba)
        rc_m, rc_b = order_invariant_margin(d_rc_ab, d_rc_ba)
        base_margins[pair.pair_id] = (sr_m, sr_b, rc_m, rc_b)

        s_sr = 1.0 if sr_m >= 0 else -1.0
        s_rc = 1.0 if rc_m >= 0 else -1.0

        # Symmetric 2-point AtP: 0.5 * sign(m) * <(g_ab + g_ba), (a_ab - a_ba)>
        head_atp_sr_all[idx] = 0.5 * s_sr * np.sum((hg_sr_ab + hg_sr_ba) * (ha_sr_ab - ha_sr_ba), axis=-1)
        head_atp_rc_all[idx] = 0.5 * s_rc * np.sum((hg_rc_ab + hg_rc_ba) * (ha_rc_ab - ha_rc_ba), axis=-1)
        mlp_atp_sr_all[idx] = 0.5 * s_sr * np.sum((mg_sr_ab + mg_sr_ba) * (ma_sr_ab - ma_sr_ba), axis=-1)
        mlp_atp_rc_all[idx] = 0.5 * s_rc * np.sum((mg_rc_ab + mg_rc_ba) * (ma_rc_ab - ma_rc_ba), axis=-1)

        if (idx + 1) % 10 == 0:
            print(f"  AtP progress: {idx + 1}/{len(TASK_PAIRS)} pairs", flush=True)

    torch.cuda.empty_cache()

    mean_head_sr = head_atp_sr_all.mean(axis=0)
    mean_head_rc = head_atp_rc_all.mean(axis=0)
    mean_mlp_sr = mlp_atp_sr_all.mean(axis=0)
    mean_mlp_rc = mlp_atp_rc_all.mean(axis=0)

    overlap_report = {
        "head_pearson_r": pearson_r(mean_head_sr.ravel().tolist(), mean_head_rc.ravel().tolist()),
        "head_spearman_rho": spearman_rho(mean_head_sr.ravel().tolist(), mean_head_rc.ravel().tolist()),
        "mlp_pearson_r": pearson_r(mean_mlp_sr.tolist(), mean_mlp_rc.tolist()),
        "mlp_spearman_rho": spearman_rho(mean_mlp_sr.tolist(), mean_mlp_rc.tolist()),
        "head_topk_jaccard": {},
    }
    for k in (10, 16, 32, 50):
        jacc, inter, exp_jacc = jaccard_topk(mean_head_sr, mean_head_rc, k)
        overlap_report["head_topk_jaccard"][str(k)] = {
            "jaccard": jacc,
            "intersection": inter,
            "expected_random_jaccard": exp_jacc,
            "enrichment_vs_random": jacc / max(exp_jacc, 1e-12),
        }

    # Top-10 heads lists for interpretability reporting
    def top_heads_list(mat: np.ndarray, topn: int = 12) -> List[Dict[str, Any]]:
        flat = mat.ravel()
        order = np.argsort(flat)[::-1][:topn]
        out_l = []
        for idx_f in order:
            l_i, h_i = divmod(int(idx_f), num_heads)
            out_l.append({"layer": l_i, "head": h_i, "atp_sr": float(mean_head_sr[l_i, h_i]), "atp_rc": float(mean_head_rc[l_i, h_i])})
        return out_l

    # Part 3: Split-half held-out causal dissociation test (EVEN pairs select -> ODD pairs test)
    print(f"[COMP] Part 3: Running split-half held-out causal dissociation test (k={k_ablate} heads + neutral KL)...", flush=True)
    even_indices = [i for i in range(len(TASK_PAIRS)) if i % 2 == 0]
    odd_indices = [i for i in range(len(TASK_PAIRS)) if i % 2 == 1]
    odd_pairs = [TASK_PAIRS[i] for i in odd_indices]

    train_sr = head_atp_sr_all[even_indices].mean(axis=0)
    train_rc = head_atp_rc_all[even_indices].mean(axis=0)
    head_sets = select_disjoint_head_sets(train_sr, train_rc, k=k_ablate)

    # Neutral chat-templated prompts + neutral head means + baseline final-token log-probs
    neutral_prompts = [format_templated_neutral_prompt(runner.tokenizer, s) for s in NEUTRAL_TEXTS]
    neutral_head_means = _capture_neutral_head_means(runner, neutral_prompts, num_heads, head_dim)
    base_neutral_last_lps_cpu: List[torch.Tensor] = []
    with torch.inference_mode():
        for p in neutral_prompts:
            inputs = runner._tokenize_single(p)
            out = runner.model(**inputs)
            base_neutral_last_lps_cpu.append(F.log_softmax(out.logits[0, -1, :].float(), dim=-1).cpu())

    dissociation_eval: Dict[str, Any] = {}
    all_selected = set(head_sets["shared"]) | set(head_sets["sr_specific"]) | set(head_sets["rc_specific"])

    for set_name, h_list in head_sets.items():
        res_ev = _eval_head_ablation_on_pairs_and_kl(
            runner=runner,
            eval_pairs=odd_pairs,
            prompt_cache=prompt_cache,
            base_margins=base_margins,
            heads=h_list,
            neutral_head_means=neutral_head_means,
            neutral_prompts=neutral_prompts,
            base_neutral_last_lps_cpu=base_neutral_last_lps_cpu,
            head_dim=head_dim,
        )
        # Layer-matched random head controls (average over n_random_head_sets)
        rand_sr_drops, rand_rc_drops, rand_sr_norms, rand_rc_norms, rand_kls = [], [], [], [], []
        for r_i in range(n_random_head_sets):
            r_heads = sample_layer_matched_random_heads(
                h_list, num_heads=num_heads, exclude=all_selected, seed=500 + 17 * r_i + len(set_name)
            )
            r_ev = _eval_head_ablation_on_pairs_and_kl(
                runner=runner,
                eval_pairs=odd_pairs,
                prompt_cache=prompt_cache,
                base_margins=base_margins,
                heads=r_heads,
                neutral_head_means=neutral_head_means,
                neutral_prompts=neutral_prompts,
                base_neutral_last_lps_cpu=base_neutral_last_lps_cpu,
                head_dim=head_dim,
            )
            rand_sr_drops.append(r_ev["sr_margin_drop_logits"])
            rand_rc_drops.append(r_ev["rc_margin_drop_logits"])
            rand_sr_norms.append(r_ev["sr_norm_drop"])
            rand_rc_norms.append(r_ev["rc_norm_drop"])
            rand_kls.append(r_ev["neutral_last_tok_kl_mean_nats"])

        dissociation_eval[set_name] = {
            "heads": [[l, h] for l, h in h_list],
            "held_out_ablation": res_ev,
            "layer_matched_random_ctrl": {
                "n_random_sets": n_random_head_sets,
                "sr_margin_drop_mean": float(np.mean(rand_sr_drops)),
                "rc_margin_drop_mean": float(np.mean(rand_rc_drops)),
                "sr_norm_drop_mean": float(np.mean(rand_sr_norms)),
                "rc_norm_drop_mean": float(np.mean(rand_rc_norms)),
                "neutral_kl_mean_nats": float(np.mean(rand_kls)),
            },
        }

    return {
        "model_name": model_name,
        "num_layers": num_layers,
        "num_heads": num_heads,
        "head_dim": head_dim,
        "k_ablate": k_ablate,
        "elapsed_seconds": round(time.time() - t0, 1),
        "span_controls_15sigma": span_ctrl_15,
        "overlap_summary": overlap_report,
        "top_heads_sr": top_heads_list(mean_head_sr, 12),
        "top_heads_rc": top_heads_list(mean_head_rc, 12),
        "mean_head_atp_sr": mean_head_sr.tolist(),
        "mean_head_atp_rc": mean_head_rc.tolist(),
        "mean_mlp_atp_sr": mean_mlp_sr.tolist(),
        "mean_mlp_atp_rc": mean_mlp_rc.tolist(),
        "split_half_dissociation": dissociation_eval,
    }


def format_component_markdown(res: Dict[str, Any]) -> str:
    ov = res["overlap_summary"]
    sc = res["span_controls_15sigma"]
    lines = [
        f"# Component-Level Localization, Overlap & Held-Out Dissociation — `{res['model_name']}`",
        "",
        f"Architecture: `{res['num_layers']}L × {res['num_heads']}H` (`{res['num_layers'] * res['num_heads']}` heads + `{res['num_layers']}` MLPs), elapsed `{res['elapsed_seconds']}s`.",
        "",
        "## 1. Exact ±1.5σ Span-Matched Orthogonal Controls (K=4, all 40 pairs)",
        f"- `contrastive_span`: ctrl `|Δm(+1.5σ)-Δm(-1.5σ)|` SR mean = `{sc['contrastive_span']['ctrl_sr_abs_mean']:.3f}` (max `{sc['contrastive_span']['ctrl_sr_abs_max']:.3f}`), RC mean = `{sc['contrastive_span']['ctrl_rc_abs_mean']:.3f}` (max `{sc['contrastive_span']['ctrl_rc_abs_max']:.3f}`).",
        f"- `task1_only`: ctrl `|Δm(+1.5σ)-Δm(-1.5σ)|` SR mean = `{sc['task1_only']['ctrl_sr_abs_mean']:.3f}` (max `{sc['task1_only']['ctrl_sr_abs_max']:.3f}`), RC mean = `{sc['task1_only']['ctrl_rc_abs_mean']:.3f}` (max `{sc['task1_only']['ctrl_rc_abs_max']:.3f}`).",
        "",
        "## 2. SR vs. RC Component Overlap (2-Point Symmetric Attribution Patching, n=40)",
        f"- **Attention Heads (1,024):** Pearson `r = {ov['head_pearson_r']:.3f}`, Spearman `ρ = {ov['head_spearman_rho']:.3f}`.",
        f"- **MLP Blocks (32):** Pearson `r = {ov['mlp_pearson_r']:.3f}`, Spearman `ρ = {ov['mlp_spearman_rho']:.3f}`.",
    ]
    for k_str, jinfo in ov["head_topk_jaccard"].items():
        lines.append(
            f"- **Top-{k_str} heads Jaccard:** `{jinfo['jaccard']:.3f}` (`{jinfo['intersection']}/{k_str}` overlap vs. random `{jinfo['expected_random_jaccard']:.4f}`, `{jinfo['enrichment_vs_random']:.1f}×` enrichment)."
        )

    lines.extend(
        [
            "",
            "## 3. Split-Half Held-Out Causal Dissociation (Selected on EVEN n=20 -> Ablated on ODD n=20)",
            "| Head Set (k=16) | Held-Out SR Drop (logits) [95% CI] | Held-Out RC Drop (logits) [95% CI] | SR / RC Norm Drop | Layer-Matched Ctrl Drop (SR / RC) | Neutral Last-Tok KL (val vs ctrl) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for set_name in ("shared", "sr_specific", "rc_specific"):
        ev = res["split_half_dissociation"][set_name]["held_out_ablation"]
        rc = res["split_half_dissociation"][set_name]["layer_matched_random_ctrl"]
        lines.append(
            f"| `{set_name}` | "
            f"`{ev['sr_margin_drop_logits']:+.3f}` [`{ev['sr_margin_drop_ci'][0]:+.3f}`, `{ev['sr_margin_drop_ci'][1]:+.3f}`] | "
            f"`{ev['rc_margin_drop_logits']:+.3f}` [`{ev['rc_margin_drop_ci'][0]:+.3f}`, `{ev['rc_margin_drop_ci'][1]:+.3f}`] | "
            f"`{ev['sr_norm_drop']:+.3f}` / `{ev['rc_norm_drop']:+.3f}` | "
            f"`{rc['sr_margin_drop_mean']:+.3f}` / `{rc['rc_margin_drop_mean']:+.3f}` | "
            f"`{ev['neutral_last_tok_kl_mean_nats']:.4f}` vs `{rc['neutral_kl_mean_nats']:.4f}` |"
        )
    lines.append("")
    lines.append("### Top-5 Attention Heads by AtP")
    sr_str = ", ".join(f"L{h['layer']}H{h['head']} ({h['atp_sr']:+.3f})" for h in res["top_heads_sr"][:5])
    rc_str = ", ".join(f"L{h['layer']}H{h['head']} ({h['atp_rc']:+.3f})" for h in res["top_heads_rc"][:5])
    lines.append(f"- **SR top-5:** {sr_str}")
    lines.append(f"- **RC top-5:** {rc_str}")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run component-level AtP localization & dissociation.")
    parser.add_argument("--model", type=str, default="NousResearch/Meta-Llama-3.1-8B-Instruct")
    parser.add_argument("--peak-layer", type=int, default=11)
    parser.add_argument("--k-ablate", type=int, default=16)
    parser.add_argument("--dtype", type=str, default="bfloat16")
    parser.add_argument("--device-map", type=str, default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()

    res = run_component_localization_suite(
        model_name=args.model,
        peak_layer=args.peak_layer,
        k_ablate=args.k_ablate,
        dtype=args.dtype,
        device_map=args.device_map,
        batch_size=args.batch_size,
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    md = format_component_markdown(res)
    args.out_json.with_suffix(".md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
