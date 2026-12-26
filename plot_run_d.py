#!/usr/bin/env python3
"""Generate publication-grade 2x2 figure for Run D (Instruct-SAE L11/L15/L19 + Benign SR!=RC Dissociation)."""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from run_d_sae_and_dissociation import format_run_d_markdown


def main() -> None:
    root = Path(__file__).resolve().parent
    rd = root / "results_run_d"
    d1 = json.loads((rd / "d1_behavioral_dissociation.json").read_text())
    d2 = {L: json.loads((rd / f"d2_sae_L{L}.json").read_text()) for L in (11, 15, 19)}
    llama_span = json.loads((root / "results_span/llama31_8b_span_and_template_kl.json").read_text())
    llama_comp = json.loads((root / "results_components/llama31_8b_components.json").read_text())
    run_c = json.loads((root / "results_run_c/llama31_8b_crosslabel_midlayer.json").read_text())

    # Regenerate clean markdown summary with fixed zero-ctrl KL formatting
    (rd / "run_d_summary.md").write_text(format_run_d_markdown(d1, d2), encoding="utf-8")

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.8,
        "axes.titlesize": 10.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": True,
        "legend.framealpha": 0.93,
        "legend.edgecolor": "#d0d7de",
    })

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.9), dpi=220)
    fig.patch.set_facecolor("white")

    # ------------------------------------------------------------------
    # Panel A: Part D1 Benign Behavioral Dissociation (SR!=RC) Steering
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    curve = llama_span["task_span_steering"]["contrastive_span"]["curve"]
    by_a = {float(p["alpha_sigma"]): p["all_pairs"] for p in curve}
    al_sr = by_a[1.5]["sr_delta_m_toward_t1"] - by_a[-1.5]["sr_delta_m_toward_t1"]
    al_rc = by_a[1.5]["rc_delta_m_toward_t1"] - by_a[-1.5]["rc_delta_m_toward_t1"]
    sc = llama_comp["span_controls_15sigma"]["contrastive_span"]
    al_sr_ctrl = float(sc["ctrl_sr_abs_mean"])
    al_rc_ctrl = float(sc["ctrl_rc_abs_mean"])

    duty = d1["framings"]["duty_survey"]
    inv = d1["framings"]["explicit_invert"]

    labels_a = [
        "Aligned Baseline\n(SR ≈ RC)",
        "Benign Dissociation:\nduty_survey (70% flip)",
        "Benign Dissociation:\nexplicit_invert (70% flip)",
    ]
    sr_swings = [al_sr, duty["sr_bidirectional_swing"], inv["sr_bidirectional_swing"]]
    rc_swings = [al_rc, duty["rc_bidirectional_swing"], inv["rc_bidirectional_swing"]]
    sr_ctrls = [al_sr_ctrl, duty["ctrl_sr_abs_mean"], inv["ctrl_sr_abs_mean"]]
    rc_ctrls = [al_rc_ctrl, duty["ctrl_rc_abs_mean"], inv["ctrl_rc_abs_mean"]]

    x = np.arange(len(labels_a))
    w = 0.34
    b1 = ax.bar(x - w / 2, sr_swings, width=w, color="#0f766e", alpha=0.90, label="Self-Report (SR) swing Δm")
    b2 = ax.bar(x + w / 2, rc_swings, width=w, color="#2563eb", alpha=0.90, label="Revealed-Choice (RC) swing Δm")
    # Overlay orthogonal control ceilings
    for i in range(len(x)):
        ax.hlines(sr_ctrls[i], x[i] - w, x[i], colors="#dc2626", linestyles="--", lw=1.4,
                  label="K=4 orthogonal ctrl |mean|" if i == 0 else None)
        ax.hlines(rc_ctrls[i], x[i], x[i] + w, colors="#dc2626", linestyles="--", lw=1.4)

    sr_ratios = [al_sr / al_sr_ctrl, duty["sr_ratio_vs_ctrl"], inv["sr_ratio_vs_ctrl"]]
    rc_ratios = [al_rc / al_rc_ctrl, duty["rc_ratio_vs_ctrl"], inv["rc_ratio_vs_ctrl"]]
    for i in range(len(x)):
        ax.text(x[i] - w / 2, sr_swings[i] + 0.06, f"+{sr_swings[i]:.2f}\n({sr_ratios[i]:.1f}×)",
                ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#0f766e")
        ax.text(x[i] + w / 2, rc_swings[i] + 0.06, f"+{rc_swings[i]:.2f}\n({rc_ratios[i]:.1f}×)",
                ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#2563eb")

    ax.set_xticks(x)
    ax.set_xticklabels(labels_a, fontsize=8.0)
    ax.set_ylabel("L11 ±1.5σ bidirectional swing Δm (logits)")
    ax.set_ylim(0, 2.55)
    ax.set_title("A. Benign SR ≠ RC Regime: Framing Gates SR (3.7–7.4×), RC Intact")
    ax.legend(loc="upper left", fontsize=7.5)
    ax.grid(axis="y", alpha=0.22)

    # ------------------------------------------------------------------
    # Panel B: Sparse Instruct-SAE AtP Progression Across Layers
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    layers = [11, 15, 19]
    r_al = [d2[L]["sae_atp_overlap_aligned_sr_vs_rc"]["pearson_r"] for L in layers]
    r_ds = [d2[L]["sae_atp_overlap_dissoc_sr_vs_rc"]["pearson_r"] for L in layers]
    r_sr = [d2[L]["sae_atp_overlap_sr_vs_sr_dissoc"]["pearson_r"] for L in layers]
    top20_al = [d2[L]["sae_atp_overlap_aligned_sr_vs_rc"]["topk_jaccard"]["20"]["intersection"] for L in layers]
    top20_ds = [d2[L]["sae_atp_overlap_dissoc_sr_vs_rc"]["topk_jaccard"]["20"]["intersection"] for L in layers]

    ax.plot(layers, r_al, "-o", color="#0f766e", lw=2.4, ms=7.5, label="Aligned SR vs RC (Pearson r)")
    ax.plot(layers, r_ds, "-s", color="#dc2626", lw=2.4, ms=7.5, label="Dissociated SR_duty vs RC (Pearson r)")
    ax.plot(layers, r_sr, ":^", color="#64748b", lw=1.8, ms=6.0, label="Aligned SR vs SR_duty (Pearson r)")
    ax.axhline(0, color="#94a3b8", lw=0.9, ls="--")

    for i, L in enumerate(layers):
        dy_al = 10 if L != 19 else -24
        ax.annotate(f"r={r_al[i]:.2f}\n({top20_al[i]}/20)", (L, r_al[i]),
                    xytext=(0, dy_al), textcoords="offset points",
                    ha="center", fontsize=7.5, fontweight="bold", color="#0f766e")
        dx_ds = 26 if L == 11 else 0
        dy_ds = -14 if L == 11 else (-18 if L == 15 else 10)
        ax.annotate(f"r={r_ds[i]:+.2f} ({top20_ds[i]}/20)", (L, r_ds[i]),
                    xytext=(dx_ds, dy_ds), textcoords="offset points",
                    ha="center", fontsize=7.5, fontweight="bold", color="#dc2626")

    ax.set_xticks(layers)
    ax.set_xticklabels(["L11\n(Early Valuation)", "L15\n(Mid Routing)", "L19\n(Decision Readout)"], fontsize=8.3)
    ax.set_xlim(9.5, 20.5)
    ax.set_ylim(-0.38, 1.22)
    ax.set_ylabel("Sparse AtP correlation across 131k SAE features")
    ax.set_title("B. Sparse SAE Convergence (Aligned) vs Early-Div / Late-Reconv (Dissoc.)")
    ax.legend(loc="upper left", fontsize=7.5)
    ax.grid(alpha=0.22)

    # ------------------------------------------------------------------
    # Panel C: KL-Zero Cross-Label Double Dissociation (Unseen P/Q)
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    specs = [
        ("L15\nSR-Only", 15, "sae_sr_only"),
        ("L15\nRC-Only", 15, "sae_rc_only"),
        ("L19\nSR-Only", 19, "sae_sr_only"),
        ("L19\nRC-Only", 19, "sae_rc_only"),
        ("L19\nShared", 19, "sae_shared"),
        ("L11\nShared", 11, "sae_shared"),
    ]
    sr_v, sr_lo, sr_hi = [], [], []
    rc_v, rc_lo, rc_hi = [], [], []
    kl_notes = []
    for _, L, grp in specs:
        ev = d2[L]["held_out_sae_ablation"][grp]["eval_pq"]["held_out_ablation"]
        sr_v.append(ev["sr_margin_drop_logits"])
        sr_lo.append(max(0.0, ev["sr_margin_drop_logits"] - ev["sr_margin_drop_ci"][0]))
        sr_hi.append(max(0.0, ev["sr_margin_drop_ci"][1] - ev["sr_margin_drop_logits"]))
        rc_v.append(ev["rc_margin_drop_logits"])
        rc_lo.append(max(0.0, ev["rc_margin_drop_logits"] - ev["rc_margin_drop_ci"][0]))
        rc_hi.append(max(0.0, ev["rc_margin_drop_ci"][1] - ev["rc_margin_drop_logits"]))
        kl_notes.append(ev["neutral_last_tok_kl_mean_nats"])

    x = np.arange(len(specs))
    w = 0.36
    ax.bar(x - w / 2, sr_v, width=w, color="#0f766e", alpha=0.90,
           yerr=[sr_lo, sr_hi], capsize=3, error_kw={"lw": 1.0}, label="Unseen P/Q SR margin drop")
    ax.bar(x + w / 2, rc_v, width=w, color="#2563eb", alpha=0.90,
           yerr=[rc_lo, rc_hi], capsize=3, error_kw={"lw": 1.0}, label="Unseen P/Q RC margin drop")
    ax.axhline(0, color="#64748b", lw=0.9)

    for i in range(len(specs)):
        top = max(sr_v[i] + sr_hi[i], rc_v[i] + rc_hi[i]) + 0.015
        ax.text(x[i], top, f"KL={kl_notes[i]:.4f}", ha="center", va="bottom", fontsize=7.0,
                fontweight="bold", color="#047857")

    ax.axvspan(-0.5, 3.5, color="#ecfdf5", alpha=0.55, zorder=0)
    ax.text(1.5, 0.525, "KL-Clean Double Dissociation (Unseen P/Q)", ha="center", va="top",
            fontsize=7.8, fontweight="bold", color="#065f46")
    ax.set_xticks(x)
    ax.set_xticklabels([s[0] for s in specs], fontsize=8.0)
    ax.set_ylabel("Held-out ODD margin drop (logits, 95% CI)")
    ax.set_ylim(-0.04, 0.56)
    ax.set_title("C. Sparse k=8 Residual-Preserving Ablation (Unseen P/Q Labels)")
    ax.legend(loc="upper right", fontsize=7.3)
    ax.grid(axis="y", alpha=0.22)

    # ------------------------------------------------------------------
    # Panel D: Breaking the Neutral-Text KL Wall (Log Scale)
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    kl_full16 = float(llama_comp["split_half_dissociation"]["shared"]["held_out_ablation"]["neutral_last_tok_kl_mean_nats"])
    kl_mid8 = float(run_c["midlayer_crosslabel_ablation"]["shared_mid"]["eval_mk"]["held_out_ablation"]["neutral_last_tok_kl_mean_nats"])
    kl_l19_sh = float(d2[19]["held_out_sae_ablation"]["sae_shared"]["eval_mk"]["held_out_ablation"]["neutral_last_tok_kl_mean_nats"])
    kl_l11_sh = float(d2[11]["held_out_sae_ablation"]["sae_shared"]["eval_mk"]["held_out_ablation"]["neutral_last_tok_kl_mean_nats"])
    kl_l19_sr = float(d2[19]["held_out_sae_ablation"]["sae_sr_only"]["eval_mk"]["held_out_ablation"]["neutral_last_tok_kl_mean_nats"])
    kl_l19_rc = float(d2[19]["held_out_sae_ablation"]["sae_rc_only"]["eval_mk"]["held_out_ablation"]["neutral_last_tok_kl_mean_nats"])
    kl_l19_ctrl = float(d2[19]["held_out_sae_ablation"]["sae_shared"]["eval_mk"]["active_matched_random_ctrl"]["neutral_kl_mean_nats"])

    items_d = [
        ("Run B: Full-Net\nShared-16 Heads", kl_full16, "#dc2626", "28.7× (FAIL)"),
        ("Run C: Mid-Layer\nShared-Mid-8 Heads", kl_mid8, "#ea580c", "10.3× (CAVEAT)"),
        ("Run D: L19 SAE\nShared-8 Features", kl_l19_sh, "#0f766e", "0.29× (PASS)"),
        ("Run D: L11 SAE\nShared-8 Features", kl_l11_sh, "#14b8a6", "ctrl≈0 (PASS)"),
        ("Run D: L19 SAE\nSR-Only-8", kl_l19_sr, "#2563eb", "0.10× (PASS)"),
        ("Run D: L19 SAE\nRC-Only-8", kl_l19_rc, "#3b82f6", "0.05× (PASS)"),
    ]
    y_pos = np.arange(len(items_d))[::-1]
    vals_d = [it[1] for it in items_d]
    cols_d = [it[2] for it in items_d]

    ax.barh(y_pos, vals_d, color=cols_d, alpha=0.88, height=0.58)
    ax.axvline(kl_l19_ctrl, color="#047857", ls="--", lw=1.4, label=f"L19 active-matched ctrl ({kl_l19_ctrl:.4f} nats)")
    ax.set_xscale("log")
    ax.set_xlim(2e-5, 9.0)
    for y_i, (_, v, col, tag) in zip(y_pos, items_d):
        ax.text(v * 1.18, y_i, f"{v:.5f}  [{tag}]", va="center", ha="left", fontsize=7.4,
                fontweight="bold" if "PASS" in tag else "normal", color="#111827")

    ax.set_yticks(y_pos)
    ax.set_yticklabels([it[0] for it in items_d], fontsize=7.9)
    ax.set_xlabel("Chat-templated neutral-text KL divergence (nats, log scale)")
    ax.set_title("D. Breaking the KL Wall: 115×–500× Drop From Heads to Sparse SAEs")
    ax.legend(loc="lower right", fontsize=7.3)
    ax.grid(axis="x", which="both", alpha=0.22)

    fig.suptitle(
        "Run D (Llama-3.1-8B-Instruct): Benign SR ≠ RC Dissociation & 131k Instruct-SAE Decomposition (L11 / L15 / L19)",
        fontsize=11.3, fontweight="bold", y=0.985,
    )
    plt.tight_layout(rect=[0, 0.0, 1, 0.962])
    out_png = rd / "fig_run_d_supreme.png"
    fig.savefig(out_png, dpi=220)
    plt.close(fig)
    print(f"Saved {out_png}")


if __name__ == "__main__":
    main()
