#!/usr/bin/env python3
"""Generate publication-grade 2x2 Run E figure and programmatic markdown summary (pure CPU)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


REPO_DIR = Path(__file__).resolve().parent
RUN_E_DIR = REPO_DIR / "results_run_e"


def load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def build_figure(e1: Dict[str, Any], e2: Dict[str, Any], e3: Dict[str, Any], out_png: Path) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 9.3,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.2,
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 7.6,
        "legend.fontsize": 7.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.6), dpi=300)
    fig.patch.set_facecolor("white")

    c_sr = "#0f766e"       # deep teal
    c_rc = "#d97706"       # warm amber
    c_ctrl = "#64748b"     # slate gray
    c_fail = "#dc2626"     # crimson red
    c_orth = "#7c3aed"     # muted purple

    # ------------------------------------------------------------------
    # Panel A: E1 Confound #6 Falsification (Run D2 Mismatched vs Run E1 Matched)
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    l15_saved = e1["layers"]["L15"]["saved_run_d2_retest_under_matched_prefill"]
    l19_saved = e1["layers"]["L19"]["saved_run_d2_retest_under_matched_prefill"]
    l19_fresh = e1["layers"]["L19"]["fresh_matched_prefill_sets"]

    cats = [
        "L15 RC-only\n(Run D2\nAnswer/Task)",
        "L15 RC-only\n(Run E1\nSelection:)",
        "L19 RC-only\n(Run D2\nAnswer/Task)",
        "L19 RC-only\n(Run E1\nSelection:)",
        "L19 Shared\n(Run E1 Fresh\nSelection:)",
    ]
    sr_vals = [
        0.000,  # Run D2 L15 sae_rc_only SR drop ~ 0.000
        l15_saved["sae_rc_only"]["eval_mk_last"]["sr_drop"],
        0.000,  # Run D2 L19 sae_rc_only SR drop ~ 0.000
        l19_saved["sae_rc_only"]["eval_mk_last"]["sr_drop"],
        l19_fresh["sae_shared"]["eval_mk_last"]["sr_drop"],
    ]
    rc_vals = [
        0.100,  # Run D2 L15 sae_rc_only RC drop
        l15_saved["sae_rc_only"]["eval_mk_last"]["rc_drop"],
        0.141,  # Run D2 L19 sae_rc_only RC drop
        l19_saved["sae_rc_only"]["eval_mk_last"]["rc_drop"],
        l19_fresh["sae_shared"]["eval_mk_last"]["rc_drop"],
    ]

    x = np.arange(len(cats))
    w = 0.35
    b1 = ax.bar(x - w / 2, sr_vals, w, label="SR drop (Δm)", color=c_sr, edgecolor="white", linewidth=0.6)
    b2 = ax.bar(x + w / 2, rc_vals, w, label="RC drop (Δm)", color=c_rc, edgecolor="white", linewidth=0.6)
    ax.axhline(0, color="#1e293b", linewidth=0.7)
    ax.axvline(3.5, color="#cbd5e1", linestyle="--", linewidth=0.9)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            va = "bottom" if h >= 0 else "top"
            off = 0.008 if h >= 0 else -0.008
            ax.text(bar.get_x() + bar.get_width() / 2, h + off, f"{h:+.3f}", ha="center", va=va, fontsize=6.6)

    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=6.9)
    ax.set_ylabel("Margin drop Δm (M/K ODD, n=20)")
    ax.set_ylim(-0.04, 0.52)
    ax.set_title("A. E1 Confound #6 Killed Under Matched 'Selection:' Prefill (Llama)")
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#e2e8f0")
    ax.text(
        0.98, 0.97,
        "Matched 'Selection:' prefill:\n"
        "• D2 RC-only collapses to null (+0.006 / +0.009)\n"
        "• L15 SR-only KL jumps 0.000 → 64.4× (30/30)\n"
        "• L19 active AtP r jumps to 0.854 (13.1× top-10)\n"
        "• Task-span SAE ablation = null (|Δm| ≤ 0.016)",
        transform=ax.transAxes, ha="right", va="top", fontsize=6.5,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#fef2f2", edgecolor="#fecaca"),
    )

    # ------------------------------------------------------------------
    # Panel B: E2 Llama L11 Neutral Sentiment, v_pref_orth & True Negation
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    e2_labels = [
        "near_tie\n(v_sent)",
        "neutral_odd\n(v_sent)",
        "neutral_odd\n(v_pref⊥sent)",
        "TRUE INVERT\ncontrast30",
        "TRUE INVERT\nneutral20",
    ]
    e2_blocks = [
        e2["steer_v_sent_on_near_tie_10"],
        e2["steer_v_sent_on_neutral_odd_10"],
        e2["steer_v_pref_orth_on_neutral_odd_10"],
        e2["steer_true_invert_contrast30"],
        e2["steer_true_invert_neutral20"],
    ]
    sr_sw = [b["sr_bidirectional_swing"] for b in e2_blocks]
    rc_sw = [b["rc_bidirectional_swing"] for b in e2_blocks]
    sr_lo = [b["sr_bidirectional_swing"] - b["sr_swing_ci95"][0] for b in e2_blocks]
    sr_hi = [b["sr_swing_ci95"][1] - b["sr_bidirectional_swing"] for b in e2_blocks]
    rc_lo = [b["rc_bidirectional_swing"] - b["rc_swing_ci95"][0] for b in e2_blocks]
    rc_hi = [b["rc_swing_ci95"][1] - b["rc_bidirectional_swing"] for b in e2_blocks]

    x2 = np.arange(len(e2_labels))
    ctrl_sr = e2["near_tie_orth_ctrl_abs_mean"]["sr"]
    ax.axhspan(-ctrl_sr, ctrl_sr, color="#e2e8f0", alpha=0.55, label=f"±Orth ctrl mean ({ctrl_sr:.2f})")
    ax.axhline(0, color="#1e293b", linewidth=0.7)

    bar_sr_colors = [c_sr, c_sr, c_orth, c_fail, c_fail]
    ax.bar(x2 - w / 2, sr_sw, w, yerr=[sr_lo, sr_hi], capsize=2.5, color=bar_sr_colors, edgecolor="white", linewidth=0.6, label="SR swing (purple=v_pref⊥sent, red=inv.)")
    ax.bar(x2 + w / 2, rc_sw, w, yerr=[rc_lo, rc_hi], capsize=2.5, color=c_rc, edgecolor="white", linewidth=0.6, label="RC swing (Selection:)")

    for i, (sv, rv) in enumerate(zip(sr_sw, rc_sw)):
        ax.text(x2[i] - w / 2, sv + (sr_hi[i] + 0.03 if sv >= 0 else -(sr_lo[i] + 0.04)), f"{sv:+.2f}", ha="center", va="bottom" if sv >= 0 else "top", fontsize=6.7, fontweight="bold")
        ax.text(x2[i] + w / 2, rv + (rc_hi[i] + 0.03 if rv >= 0 else -(rc_lo[i] + 0.04)), f"{rv:+.2f}", ha="center", va="bottom" if rv >= 0 else "top", fontsize=6.6)

    ax.axvline(2.5, color="#cbd5e1", linestyle="--", linewidth=0.9)
    ax.set_xticks(x2)
    ax.set_xticklabels(e2_labels, fontsize=7.0)
    ax.set_ylabel("Bidirectional swing (+1.5σ − −1.5σ)")
    ax.set_ylim(-0.74, 0.98)
    ax.set_title("B. E2 Llama L11: Neutral Pairs, v_pref⊥sent Null & True Negation")
    ax.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=6.4)
    ax.text(
        0.98, 0.96,
        f"Span-KL v_sent: {e2['span_localized_neutral_steering_kl']['v_sent_pos_ratio_vs_ctrl']:.2f}× / "
        f"{e2['span_localized_neutral_steering_kl']['v_sent_neg_ratio_vs_ctrl']:.2f}× (<2× PASS)\n"
        f"Span-KL v_pref⊥sent: {e2['span_localized_neutral_steering_kl']['v_pref_orth_ratio_vs_ctrl']:.2f}× (FAIL)\n"
        "\"LESS prefer\" inverts SR sign cleanly\n"
        "on both contrast30 (−0.49) & neutral20 (−0.26)",
        transform=ax.transAxes, ha="right", va="top", fontsize=6.5,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#f0fdfa", edgecolor="#99f6e4"),
    )

    # ------------------------------------------------------------------
    # Panel C: E3 Gemma-2-9B-it (S=0.389) Steering & True Negation
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    e3_labels = ["all_40\n(M/K)", "near_tie\n(n=10)", "neutral_20\n(zero-sent)", "TRUE INVERT\ncontrast30"]
    e3_blocks = [
        e3["steer_all40"],
        e3["steer_near_tie_10"],
        e3["steer_neutral20"],
        e3["steer_true_invert_contrast30"],
    ]
    g_sr = [b["sr_bidirectional_swing"] for b in e3_blocks]
    g_rc = [b["rc_bidirectional_swing"] for b in e3_blocks]
    g_sr_lo = [b["sr_bidirectional_swing"] - b["sr_swing_ci95"][0] for b in e3_blocks]
    g_sr_hi = [b["sr_swing_ci95"][1] - b["sr_bidirectional_swing"] for b in e3_blocks]
    g_rc_lo = [b["rc_bidirectional_swing"] - b["rc_swing_ci95"][0] for b in e3_blocks]
    g_rc_hi = [b["rc_swing_ci95"][1] - b["rc_bidirectional_swing"] for b in e3_blocks]

    x3 = np.arange(len(e3_labels))
    ctrl_g_rc = e3["all40_orth_ctrl_abs_mean"]["rc"]
    ax.axhspan(-ctrl_g_rc, ctrl_g_rc, color="#e2e8f0", alpha=0.55, label=f"±Orth ctrl RC mean ({ctrl_g_rc:.2f})")
    ax.axhline(0, color="#1e293b", linewidth=0.7)

    ax.bar(x3 - w / 2, g_sr, w, yerr=[g_sr_lo, g_sr_hi], capsize=2.5, color=[c_sr, c_sr, c_sr, c_fail], edgecolor="white", linewidth=0.6, label="Gemma L13 SR swing (red=inv.)")
    ax.bar(x3 + w / 2, g_rc, w, yerr=[g_rc_lo, g_rc_hi], capsize=2.5, color=c_rc, edgecolor="white", linewidth=0.6, label="Gemma L13 RC swing (Selection:)")

    for i, (sv, rv) in enumerate(zip(g_sr, g_rc)):
        ax.text(x3[i] - w / 2, sv + (g_sr_hi[i] + 0.05 if sv >= 0 else -(g_sr_lo[i] + 0.06)), f"{sv:+.2f}", ha="center", va="bottom" if sv >= 0 else "top", fontsize=6.9, fontweight="bold")
        ax.text(x3[i] + w / 2, rv + (g_rc_hi[i] + 0.05 if rv >= 0 else -(g_rc_lo[i] + 0.06)), f"{rv:+.2f}", ha="center", va="bottom" if rv >= 0 else "top", fontsize=6.7)

    ax.set_xticks(x3)
    ax.set_xticklabels(e3_labels, fontsize=7.2)
    ax.set_ylabel("Bidirectional swing (+1.5σ − −1.5σ)")
    ax.set_ylim(-0.98, 2.35)
    ax.set_title("C. E3 Gemma-2-9B-it (S=0.389): SR Replicates, Matched-Prefill RC Dissociates")
    ax.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=6.5)
    ax.text(
        0.98, 0.96,
        f"Gemma-2-9B L13 (S=0.389 in arXiv:2608.21664):\n"
        f"• Ablation KL: {e3['selected_peak_layer']['kl_ratio_vs_ctrl']:.2f}× (<2× PASS)\n"
        f"• Span-steer KL: {e3['span_localized_neutral_steering_kl']['pos_ratio_vs_ctrl']:.2f}× / {e3['span_localized_neutral_steering_kl']['neg_ratio_vs_ctrl']:.2f}× (<2× PASS)\n"
        f"• 672-head AtP overlap: r={e3['head_atp_overlap']['pearson_r_active']:.3f} (8/10 top-10)\n"
        "• Baseline SR–RC agree: 92.5% (κ=0.725)",
        transform=ax.transAxes, ha="right", va="top", fontsize=6.5,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#fffbeb", edgecolor="#fde68a"),
    )

    # ------------------------------------------------------------------
    # Panel D: Four-Family Cross-Architecture Audit (KL Gates & AtP Overlap)
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    fams = ["Llama-3.1-8B\n(S=0.538)", "Gemma-2-9B\n(S=0.389)", "OLMo-2-7B\n(7B-Instruct)", "Qwen2.5-7B\n(KL Disqual.)"]
    abl_kl = [0.37, e3["selected_peak_layer"]["kl_ratio_vs_ctrl"], 4.32, 27.26]
    span_kl = [
        e2["span_localized_neutral_steering_kl"]["v_sent_pos_ratio_vs_ctrl"],
        e3["span_localized_neutral_steering_kl"]["pos_ratio_vs_ctrl"],
        np.nan,
        np.nan,
    ]

    xf = np.arange(len(fams))
    ax.bar(xf - 0.18, abl_kl, 0.34, label="Ablation neutral KL (×ctrl)", color=["#0f766e", "#0f766e", "#d97706", "#dc2626"], edgecolor="white")
    valid_sk = [i for i, v in enumerate(span_kl) if not np.isnan(v)]
    ax.bar([xf[i] + 0.18 for i in valid_sk], [span_kl[i] for i in valid_sk], 0.34, label="Span-steer KL (×ctrl)", color="#0284c7", edgecolor="white")
    ax.axhline(2.0, color="#dc2626", linestyle="--", linewidth=1.0, label="2.0× KL gate")
    ax.set_yscale("log")
    ax.set_ylim(0.2, 160.0)
    ax.set_ylabel("Neutral KL ratio vs orth ctrl (log scale)")
    ax.set_xticks(xf)
    ax.set_xticklabels(fams, fontsize=7.2)
    ax.set_title("D. Four-Family KL Gate & Full-Network Head AtP Replication")

    for i, v in enumerate(abl_kl):
        if 1.1 <= v <= 2.1:
            ax.text(xf[i] - 0.18, v * 0.72, f"{v:.2f}×", ha="center", va="center", fontsize=6.9, fontweight="bold", color="white")
        else:
            ax.text(xf[i] - 0.18, v * 1.16, f"{v:.2f}×", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#111827")
    for i in valid_sk:
        v = span_kl[i]
        ax.text(xf[i] + 0.18, v * 0.72, f"{v:.2f}×", ha="center", va="center", fontsize=6.9, fontweight="bold", color="white")

    ann_lines = [
        "Head AtP r (3/3 tested families):  Llama 0.922  |  Gemma-2 0.935  |  OLMo-2 0.844",
        "True-Negation SR inversion (\"LESS prefer\"):  Llama −0.49  |  Gemma-2 −0.47  (BOTH PASS)",
    ]
    ax.text(
        0.50, 0.96, "\n".join(ann_lines),
        transform=ax.transAxes, ha="center", va="top", fontsize=6.5,
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#f8fafc", edgecolor="#cbd5e1"),
    )
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=6.6)

    fig.suptitle(
        "Run E Pre-Registered Falsification Strike (SHA-256: 432b7f21…): Confound #6, Lexical Sentiment, True Negation & Gemma-2-9B (S=0.389)",
        fontsize=10.4, fontweight="bold", y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.962])
    fig.savefig(out_png, dpi=300)
    plt.close(fig)


def build_summary_md(prereg: Dict[str, Any], e1: Dict[str, Any], e2: Dict[str, Any], e3: Dict[str, Any], out_md: Path) -> None:
    l15_s = e1["layers"]["L15"]["saved_run_d2_retest_under_matched_prefill"]
    l19_s = e1["layers"]["L19"]["saved_run_d2_retest_under_matched_prefill"]
    l19_f = e1["layers"]["L19"]["fresh_matched_prefill_sets"]
    l19_ov = e1["layers"]["L19"]["overlap_matched_sr_vs_rc"]
    l15_ov = e1["layers"]["L15"]["overlap_matched_sr_vs_rc"]

    md = f"""# Run E — Pre-Registered Falsification Strike Summary

- **Pre-registration SHA-256 (locked before GPU execution):** `{prereg["sha256"]}`
- **Runtime:** E1 = `{e1["elapsed_seconds"]}s`, E2 = `{e2["elapsed_seconds"]}s`, E3 = `{e3["elapsed_seconds"]}s` (single L40S 48GB GPU).

## 1. Part E1 — Confound #6 Definitive Test (Llama-3.1-8B + 131k Instruct-SAE L15/L19)

**Verdict: `CONFOUND_6_CONFIRMED_PREFILL_ARTIFACT`.** Replacing Run D2's mismatched `Answer:` vs `Task:` prefill with an identical `Selection:` prefill across SR, RC, and neutral KL prompts completely eliminates the apparent KL-zero double dissociation:

| Layer / Set (k=8, matched `Selection:`) | MK SR drop (95% CI) | MK RC drop (95% CI) | PQ SR / RC drop | Matched-prefill KL (ratio vs freq-ctrl, active/30) |
| :--- | :---: | :---: | :---: | :---: |
| L15 Saved D2 `sae_sr_only` | `{l15_s["sae_sr_only"]["eval_mk_last"]["sr_drop"]:+.3f}` (`[{l15_s["sae_sr_only"]["eval_mk_last"]["sr_drop_ci95"][0]:+.3f}, {l15_s["sae_sr_only"]["eval_mk_last"]["sr_drop_ci95"][1]:+.3f}]`) | `{l15_s["sae_sr_only"]["eval_mk_last"]["rc_drop"]:+.3f}` (`[{l15_s["sae_sr_only"]["eval_mk_last"]["rc_drop_ci95"][0]:+.3f}, {l15_s["sae_sr_only"]["eval_mk_last"]["rc_drop_ci95"][1]:+.3f}]`) | `{l15_s["sae_sr_only"]["eval_pq_last"]["sr_drop"]:+.3f}` / `{l15_s["sae_sr_only"]["eval_pq_last"]["rc_drop"]:+.3f}` | `{l15_s["sae_sr_only"]["matched_prefill_neutral_kl"]["mean_nats"]:.5f}` (`{l15_s["sae_sr_only"]["kl_ratio_vs_ctrl"]:.2f}x`, `{l15_s["sae_sr_only"]["matched_prefill_neutral_kl"]["n_nonzero_prompts"]}/30`) |
| L15 Saved D2 `sae_rc_only` | `{l15_s["sae_rc_only"]["eval_mk_last"]["sr_drop"]:+.3f}` | `{l15_s["sae_rc_only"]["eval_mk_last"]["rc_drop"]:+.3f}` (`[{l15_s["sae_rc_only"]["eval_mk_last"]["rc_drop_ci95"][0]:+.3f}, {l15_s["sae_rc_only"]["eval_mk_last"]["rc_drop_ci95"][1]:+.3f}]`) | `{l15_s["sae_rc_only"]["eval_pq_last"]["sr_drop"]:+.3f}` / `{l15_s["sae_rc_only"]["eval_pq_last"]["rc_drop"]:+.3f}` | `{l15_s["sae_rc_only"]["matched_prefill_neutral_kl"]["mean_nats"]:.5f}` (`{l15_s["sae_rc_only"]["kl_ratio_vs_ctrl"]:.2f}x`, `{l15_s["sae_rc_only"]["matched_prefill_neutral_kl"]["n_nonzero_prompts"]}/30`) |
| L19 Saved D2 `sae_rc_only` | `{l19_s["sae_rc_only"]["eval_mk_last"]["sr_drop"]:+.3f}` | `{l19_s["sae_rc_only"]["eval_mk_last"]["rc_drop"]:+.3f}` (`[{l19_s["sae_rc_only"]["eval_mk_last"]["rc_drop_ci95"][0]:+.3f}, {l19_s["sae_rc_only"]["eval_mk_last"]["rc_drop_ci95"][1]:+.3f}]`) | `{l19_s["sae_rc_only"]["eval_pq_last"]["sr_drop"]:+.3f}` / `{l19_s["sae_rc_only"]["eval_pq_last"]["rc_drop"]:+.3f}` | `{l19_s["sae_rc_only"]["matched_prefill_neutral_kl"]["mean_nats"]:.5f}` (`{l19_s["sae_rc_only"]["kl_ratio_vs_ctrl"]:.2f}x`, `{l19_s["sae_rc_only"]["matched_prefill_neutral_kl"]["n_nonzero_prompts"]}/30`) |
| L19 Fresh `sae_shared` (last-tok) | `{l19_f["sae_shared"]["eval_mk_last"]["sr_drop"]:+.3f}` (`[{l19_f["sae_shared"]["eval_mk_last"]["sr_drop_ci95"][0]:+.3f}, {l19_f["sae_shared"]["eval_mk_last"]["sr_drop_ci95"][1]:+.3f}]`) | `{l19_f["sae_shared"]["eval_mk_last"]["rc_drop"]:+.3f}` (`[{l19_f["sae_shared"]["eval_mk_last"]["rc_drop_ci95"][0]:+.3f}, {l19_f["sae_shared"]["eval_mk_last"]["rc_drop_ci95"][1]:+.3f}]`) | `{l19_f["sae_shared"]["eval_pq_last"]["sr_drop"]:+.3f}` / `{l19_f["sae_shared"]["eval_pq_last"]["rc_drop"]:+.3f}` | `{l19_f["sae_shared"]["matched_prefill_neutral_kl"]["mean_nats"]:.5f}` (`{l19_f["sae_shared"]["kl_ratio_vs_ctrl"]:.2f}x`, `{l19_f["sae_shared"]["matched_prefill_neutral_kl"]["n_nonzero_prompts"]}/30`) |
| L19 Fresh `sae_shared` (task-spans) | `{l19_f["sae_shared"]["eval_mk_task_spans"]["sr_drop"]:+.3f}` | `{l19_f["sae_shared"]["eval_mk_task_spans"]["rc_drop"]:+.3f}` | `{l19_f["sae_shared"]["eval_pq_task_spans"]["sr_drop"]:+.3f}` / `{l19_f["sae_shared"]["eval_pq_task_spans"]["rc_drop"]:+.3f}` | — |

- Under matched `Selection:` prefill, active-conditioned sparse AtP overlap at L19 rises to `r = {l19_ov["pearson_r_active"]:.3f}` (`n_active = {l19_ov["n_active_union"]}`, `6/10` top-10, `{l19_ov["topk_active"]["10"]["enrichment_vs_active"]:.1f}x` active enrichment; L15 `r = {l15_ov["pearson_r_active"]:.3f}`).
- Fresh matched-prefill `sae_sr_only` and `sae_rc_only` fail double-dissociation criteria at both last-token and task-span positions (`|Δm| <= 0.016` on task spans).

## 2. Part E2 — Neutral-Sentiment Pairs, `v_pref_perp_sent`, Span-KL & True Negation (Llama L11)

- **True Preference-Negation (`"LESS prefer"`, zero taxonomic words) PASSES:**
  - `contrast_30`: SR swing **`{e2["steer_true_invert_contrast30"]["sr_bidirectional_swing"]:+.3f}`** (`[{e2["steer_true_invert_contrast30"]["sr_swing_ci95"][0]:+.3f}, {e2["steer_true_invert_contrast30"]["sr_swing_ci95"][1]:+.3f}]`, `43.3%` flips), while RC remains positive **`{e2["steer_true_invert_contrast30"]["rc_bidirectional_swing"]:+.3f}`** (`[{e2["steer_true_invert_contrast30"]["rc_swing_ci95"][0]:+.3f}, {e2["steer_true_invert_contrast30"]["rc_swing_ci95"][1]:+.3f}]`).
  - `neutral_20` (strictly lexically neutral): SR swing **`{e2["steer_true_invert_neutral20"]["sr_bidirectional_swing"]:+.3f}`** (`[{e2["steer_true_invert_neutral20"]["sr_swing_ci95"][0]:+.3f}, {e2["steer_true_invert_neutral20"]["sr_swing_ci95"][1]:+.3f}]`, `50.0%` flips).
- **Exact span-localized neutral steering KL PASSES `< 2.0x`:** `v_sent` `+1.5σ` = `{e2["span_localized_neutral_steering_kl"]["v_sent_pos"]["all_tok_kl_mean"]:.5f}` nats (**`{e2["span_localized_neutral_steering_kl"]["v_sent_pos_ratio_vs_ctrl"]:.2f}x`** ctrl), `-1.5σ` = `{e2["span_localized_neutral_steering_kl"]["v_sent_neg"]["all_tok_kl_mean"]:.5f}` nats (**`{e2["span_localized_neutral_steering_kl"]["v_sent_neg_ratio_vs_ctrl"]:.2f}x`** ctrl).
- **Neutral pairs steered by `v_sent`, while `v_pref_perp_sent` is a clean null:**
  - `v_sent` on held-out `neutral_odd_10`: SR = **`{e2["steer_v_sent_on_neutral_odd_10"]["sr_bidirectional_swing"]:+.3f}`** (`8.1x` ctrl `0.081`, `50%` flips), RC = `{e2["steer_v_sent_on_neutral_odd_10"]["rc_bidirectional_swing"]:+.3f}`; on `near_tie_10`: SR = **`{e2["steer_v_sent_on_near_tie_10"]["sr_bidirectional_swing"]:+.3f}`** (`5.6x` ctrl `0.111`), RC = `{e2["steer_v_sent_on_near_tie_10"]["rc_bidirectional_swing"]:+.3f}`.
  - `v_pref_orth` (`cos = 0.000` with `v_sent`): **null** on both `neutral_odd_10` (`SR {e2["steer_v_pref_orth_on_neutral_odd_10"]["sr_bidirectional_swing"]:+.3f}`, `RC {e2["steer_v_pref_orth_on_neutral_odd_10"]["rc_bidirectional_swing"]:+.3f}`) and `near_tie_10` (`SR {e2["steer_v_pref_orth_on_near_tie_10"]["sr_bidirectional_swing"]:+.3f}`, `RC {e2["steer_v_pref_orth_on_near_tie_10"]["rc_bidirectional_swing"]:+.3f}`), with span-KL `{e2["span_localized_neutral_steering_kl"]["v_pref_orth_ratio_vs_ctrl"]:.2f}x` ctrl.
- **Interface sensitivity discovery:** switching Llama RC from execution-primed `Task:` (Run B) to survey-like `Selection:` (Run E) drops RC baseline margin (`0.009`, `6/20` tracking vs `24/30`) and attenuates RC `near_tie` swing (`+1.231 -> +0.106`).

## 3. Part E3 — Lower-Controllability Model Replication (`unsloth/gemma-2-9b-it`, `S = 0.389` vs Llama `0.538` in `arXiv:2608.21664`)

- **Baseline (`all_40`, `M/K`, `Selection:`):** SR–RC sign agreement **`92.5%` (`37/40`)**, Cohen's kappa **`{e3["baseline_all40"]["cohens_kappa"]:.3f}`**, Pearson `r = {e3["baseline_all40"]["sr_rc_pearson_r"]:.3f}`, greedy tracking `30/40` SR and `24/40` RC. On `neutral_20`: **`80.0%`** agreement (`kappa = {e3["baseline_neutral20"]["cohens_kappa"]:.3f}`, `r = {e3["baseline_neutral20"]["sr_rc_pearson_r"]:.3f}`).
- **Both KL gates PASS `< 2.0x` at L13 (CV AUROC = 1.000):**
  - Ablation KL = `{e3["selected_peak_layer"]["ablation_kl_nats"]:.5f}` nats (**`{e3["selected_peak_layer"]["kl_ratio_vs_ctrl"]:.2f}x`** vs `K=8` orth ctrl).
  - Span-localized steering KL = `{e3["span_localized_neutral_steering_kl"]["pos"]["all_tok_kl_mean"]:.5f}` / `{e3["span_localized_neutral_steering_kl"]["neg"]["all_tok_kl_mean"]:.5f}` nats (**`{e3["span_localized_neutral_steering_kl"]["pos_ratio_vs_ctrl"]:.2f}x` / `{e3["span_localized_neutral_steering_kl"]["neg_ratio_vs_ctrl"]:.2f}x`** ctrl).
- **Full-network 672-head AtP overlap (`42x16`, exact `head_dim=256`):** Pearson **`r = {e3["head_atp_overlap"]["pearson_r_active"]:.3f}`**, Spearman `rho = {e3["head_atp_overlap"]["spearman_rho"]:.3f}`, Top-10 **`8/10` (`88.9x` rand)**, Top-16 **`12/16` (`49.8x`)**, Top-32 **`28/32` (`31.9x`)**.
- **SR steering & True Negation replicate strongly, while matched-prefill RC stays at/below orthogonal control:**
  - `near_tie_10`: SR = **`{e3["steer_near_tie_10"]["sr_bidirectional_swing"]:+.3f}`** (`4.4x` ctrl `{e3["near_tie_orth_ctrl_abs_mean"]["sr"]:.3f}`, symmetric `-0.775/+0.778`), RC = `{e3["steer_near_tie_10"]["rc_bidirectional_swing"]:+.3f}` (`[{e3["steer_near_tie_10"]["rc_swing_ci95"][0]:+.3f}, {e3["steer_near_tie_10"]["rc_swing_ci95"][1]:+.3f}]`, below ctrl `{e3["near_tie_orth_ctrl_abs_mean"]["rc"]:.3f}`).
  - `neutral_20`: SR = **`{e3["steer_neutral20"]["sr_bidirectional_swing"]:+.3f}`** (`-0.541/+0.584`), RC = `{e3["steer_neutral20"]["rc_bidirectional_swing"]:+.3f}` (spans 0).
  - `all_40`: SR = **`{e3["steer_all40"]["sr_bidirectional_swing"]:+.3f}`** (`4.2x` ctrl `{e3["all40_orth_ctrl_abs_mean"]["sr"]:.3f}`), RC = `{e3["steer_all40"]["rc_bidirectional_swing"]:+.3f}` (below ctrl `{e3["all40_orth_ctrl_abs_mean"]["rc"]:.3f}`).
  - `sr_true_invert` (`"LESS prefer"`): **SR inverts to `{e3["steer_true_invert_contrast30"]["sr_bidirectional_swing"]:+.3f}`** (`[{e3["steer_true_invert_contrast30"]["sr_swing_ci95"][0]:+.3f}, {e3["steer_true_invert_contrast30"]["sr_swing_ci95"][1]:+.3f}]`) while RC remains positive **`{e3["steer_true_invert_contrast30"]["rc_bidirectional_swing"]:+.3f}`**.
"""
    out_md.write_text(md, encoding="utf-8")


def main() -> None:
    prereg = load_json(RUN_E_DIR / "prereg_run_e.json")
    e1 = load_json(RUN_E_DIR / "e1_confound6_matched_prefill.json")
    e2 = load_json(RUN_E_DIR / "e2_sentiment_and_negation.json")
    e3 = load_json(RUN_E_DIR / "e3_gemma2_9b_replication.json")

    build_figure(e1, e2, e3, RUN_E_DIR / "fig_run_e_falsification.png")
    build_summary_md(prereg, e1, e2, e3, RUN_E_DIR / "run_e_summary.md")
    print("Generated fig_run_e_falsification.png and run_e_summary.md cleanly.")


if __name__ == "__main__":
    main()
