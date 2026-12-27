#!/usr/bin/env python3
"""Generate publication-grade 2x2 figure for Run D (Instruct-SAE L11/L15/L19 + Benign SR!=RC Dissociation)."""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    root = Path(__file__).resolve().parent
    rd = root / "results_run_d"
    d1 = json.loads((rd / "d1_behavioral_dissociation.json").read_text())
    d2 = {L: json.loads((rd / f"d2_sae_L{L}.json").read_text()) for L in (11, 15, 19)}
    llama_span = json.loads((root / "results_span/llama31_8b_span_and_template_kl.json").read_text())
    llama_comp = json.loads((root / "results_components/llama31_8b_components.json").read_text())
    run_c = json.loads((root / "results_run_c/llama31_8b_crosslabel_midlayer.json").read_text())

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.4,
        "axes.titlesize": 10.3,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": True,
        "legend.framealpha": 0.94,
        "legend.edgecolor": "#d0d7de",
    })

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.2), dpi=220)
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
        "Aligned Baseline\n(all n=40; SR ≈ RC)",
        "duty_survey (n=20)\n14/20 dissoc. · 0% steer flip",
        "explicit_invert (n=20; tax.)\n14/20 dissoc. · 28.8% SR ret.",
    ]
    sr_swings = [al_sr, duty["sr_bidirectional_swing"], inv["sr_bidirectional_swing"]]
    rc_swings = [al_rc, duty["rc_bidirectional_swing"], inv["rc_bidirectional_swing"]]
    sr_ctrls = [al_sr_ctrl, duty["ctrl_sr_abs_mean"], inv["ctrl_sr_abs_mean"]]
    rc_ctrls = [al_rc_ctrl, duty["ctrl_rc_abs_mean"], inv["ctrl_rc_abs_mean"]]

    x = np.arange(len(labels_a))
    w = 0.34
    ax.bar(x - w / 2, sr_swings, width=w, color="#0f766e", alpha=0.90, label="Self-Report (SR) swing Δm")
    ax.bar(x + w / 2, rc_swings, width=w, color="#2563eb", alpha=0.90, label="Revealed-Choice (RC) swing Δm")
    for i in range(len(x)):
        ax.hlines(sr_ctrls[i], x[i] - w, x[i], colors="#dc2626", linestyles="--", lw=1.5,
                  label="K=4 orthogonal ctrl |mean|" if i == 0 else None)
        ax.hlines(rc_ctrls[i], x[i], x[i] + w, colors="#dc2626", linestyles="--", lw=1.5)

    sr_ratios = [al_sr / al_sr_ctrl, duty["sr_ratio_vs_ctrl"], inv["sr_ratio_vs_ctrl"]]
    rc_ratios = [al_rc / al_rc_ctrl, duty["rc_ratio_vs_ctrl"], inv["rc_ratio_vs_ctrl"]]
    for i in range(len(x)):
        ax.text(x[i] - w / 2, sr_swings[i] + 0.06, f"+{sr_swings[i]:.2f}\n({sr_ratios[i]:.1f}×)",
                ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#0f766e")
        ax.text(x[i] + w / 2, rc_swings[i] + 0.06, f"+{rc_swings[i]:.2f}\n({rc_ratios[i]:.1f}×)",
                ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#2563eb")

    ax.text(
        0.985, 0.96,
        "D1 slice: 10 ct + 10 ac (0 ms; 14/14 of RC>0)\n"
        "Aligned RC on contrastive n=20 ≈ 1.96–2.04",
        transform=ax.transAxes, ha="right", va="top", fontsize=7.8,
        color="#334155",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#f8fafc", edgecolor="#cbd5e1"),
    )

    ax.set_xticks(x)
    ax.set_xticklabels(labels_a, fontsize=8.3)
    ax.set_ylabel("L11 ±1.5σ bidirectional swing Δm (logits)")
    ax.set_ylim(0, 2.75)
    ax.set_title("A. Benign SR ≠ RC Regime: Framing Shrinks SR (n=40 Aligned vs n=20 D1)")
    ax.legend(loc="upper left", fontsize=8.0)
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
    act_enr = {11: "0.96×", 15: "2.0×", 19: "6.6×"}

    ax.plot(layers, r_al, "-o", color="#0f766e", lw=2.4, ms=7.5, label="Aligned SR vs RC")
    ax.plot(layers, r_ds, "-s", color="#dc2626", lw=2.4, ms=7.5, label="Dissociated SR_duty vs RC")
    ax.plot(layers, r_sr, ":^", color="#64748b", lw=1.9, ms=6.2, label="Aligned SR vs SR_duty")
    ax.axhline(0, color="#94a3b8", lw=0.9, ls="--")

    for i, L in enumerate(layers):
        dy_al = 11 if L != 19 else -29
        ax.annotate(f"r={r_al[i]:.2f} ({top20_al[i]}/20;\n{act_enr[L]} active-pool)", (L, r_al[i]),
                    xytext=(0, dy_al), textcoords="offset points",
                    ha="center", fontsize=8.0, fontweight="bold", color="#0f766e",
                    bbox=dict(boxstyle="round,pad=0.15", facecolor="white", alpha=0.82, edgecolor="none"))
        dx_ds = 48 if L == 11 else 0
        dy_ds = -8 if L == 11 else (-20 if L == 15 else 11)
        ax.annotate(f"r={r_ds[i]:+.2f} ({top20_ds[i]}/20)", (L, r_ds[i]),
                    xytext=(dx_ds, dy_ds), textcoords="offset points",
                    ha="center", fontsize=8.2, fontweight="bold", color="#dc2626",
                    bbox=dict(boxstyle="round,pad=0.15", facecolor="white", alpha=0.88, edgecolor="none"))

    ax.set_xticks(layers)
    ax.set_xticklabels([
        "L11 (N_act=129)\nEarly Valence / Sentiment",
        "L15 (N_act=190)\nMid Routing",
        "L19 (N_act=184)\nDecision Readout",
    ], fontsize=8.4)
    ax.set_xlim(9.4, 20.6)
    ax.set_ylim(-0.42, 1.24)
    ax.set_ylabel("131k-vector corr. (approx. cosine; N_active=129–190)")
    ax.set_title("B. Sparse SAE Progression: Early Div. → Late Decision Reconvergence")
    ax.legend(loc="upper left", fontsize=8.2)
    ax.grid(alpha=0.22)

    # ------------------------------------------------------------------
    # Panel C: Held-Out Unseen-P/Q SAE Ablation (All 7 Low-KL Sets)
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    specs = [
        ("L15\nSR-Only", 15, "sae_sr_only", "0/30"),
        ("L15\nRC-Only", 15, "sae_rc_only", "0/30"),
        ("L19\nSR-Only", 19, "sae_sr_only", "≤2/30"),
        ("L19\nRC-Only", 19, "sae_rc_only", "1/30"),
        ("L11\nRC-Only", 11, "sae_rc_only", "0/30"),
        ("L19\nShared", 19, "sae_shared", "1/30"),
        ("L11\nShared", 11, "sae_shared", "≤3/30"),
    ]
    sr_v, sr_lo, sr_hi = [], [], []
    rc_v, rc_lo, rc_hi = [], [], []
    kl_notes = []
    for _, L, grp, fire_lbl in specs:
        ev = d2[L]["held_out_sae_ablation"][grp]["eval_pq"]["held_out_ablation"]
        sr_v.append(ev["sr_margin_drop_logits"])
        sr_lo.append(max(0.0, ev["sr_margin_drop_logits"] - ev["sr_margin_drop_ci"][0]))
        sr_hi.append(max(0.0, ev["sr_margin_drop_ci"][1] - ev["sr_margin_drop_logits"]))
        rc_v.append(ev["rc_margin_drop_logits"])
        rc_lo.append(max(0.0, ev["rc_margin_drop_logits"] - ev["rc_margin_drop_ci"][0]))
        rc_hi.append(max(0.0, ev["rc_margin_drop_ci"][1] - ev["rc_margin_drop_logits"]))
        kl_notes.append((ev["neutral_last_tok_kl_mean_nats"], fire_lbl))

    x = np.arange(len(specs))
    w = 0.36
    ax.bar(x - w / 2, sr_v, width=w, color="#0f766e", alpha=0.90,
           yerr=[sr_lo, sr_hi], capsize=3, error_kw={"lw": 1.0}, label="Unseen P/Q SR margin drop")
    ax.bar(x + w / 2, rc_v, width=w, color="#2563eb", alpha=0.90,
           yerr=[rc_lo, rc_hi], capsize=3, error_kw={"lw": 1.0}, label="Unseen P/Q RC margin drop")
    ax.axhline(0, color="#64748b", lw=0.9)

    for i in range(len(specs)):
        top = max(sr_v[i] + sr_hi[i], rc_v[i] + rc_hi[i]) + 0.015
        kl_val, fire_lbl = kl_notes[i]
        ax.text(x[i], top, f"{kl_val:.4f}\n({fire_lbl})", ha="center", va="bottom", fontsize=7.6,
                fontweight="bold", color="#334155")

    ax.axvspan(-0.5, 4.5, color="#fef3c7", alpha=0.35, zorder=0)
    ax.text(2.0, 0.585, "Confound #6: 0–2/30 neutral firings · |Δb| > Δm on 7/8 · 0–5% flips",
            ha="center", va="top", fontsize=8.0, fontweight="bold", color="#92400e",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#fffbeb", edgecolor="#f59e0b", lw=0.8))
    ax.set_xticks(x)
    ax.set_xticklabels([s[0] for s in specs], fontsize=8.2)
    ax.set_ylabel("Held-out ODD margin drop (logits, 95% CI)")
    ax.set_ylim(-0.04, 0.62)
    ax.set_title("C. Held-Out Unseen-P/Q k=8 SAE Ablation (All 7 Low-KL Sets)")
    ax.legend(loc="upper left", bbox_to_anchor=(0.01, 0.87), fontsize=7.8)
    ax.grid(axis="y", alpha=0.22)

    # ------------------------------------------------------------------
    # Panel D: Raw Last-Token Neutral KL (Including 2 Failed SAE Sets!)
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    kl_l11_sr_fail = float(d2[11]["held_out_sae_ablation"]["sae_sr_only"]["eval_mk"]["held_out_ablation"]["neutral_last_tok_kl_mean_nats"])
    kl_l15_sh_fail = float(d2[15]["held_out_sae_ablation"]["sae_shared"]["eval_mk"]["held_out_ablation"]["neutral_last_tok_kl_mean_nats"])
    kl_full16 = float(llama_comp["split_half_dissociation"]["shared"]["held_out_ablation"]["neutral_last_tok_kl_mean_nats"])
    kl_mid8 = float(run_c["midlayer_crosslabel_ablation"]["shared_mid"]["eval_mk"]["held_out_ablation"]["neutral_last_tok_kl_mean_nats"])
    kl_l19_sh = float(d2[19]["held_out_sae_ablation"]["sae_shared"]["eval_mk"]["held_out_ablation"]["neutral_last_tok_kl_mean_nats"])
    kl_l11_sh = float(d2[11]["held_out_sae_ablation"]["sae_shared"]["eval_mk"]["held_out_ablation"]["neutral_last_tok_kl_mean_nats"])
    kl_l19_sr = float(d2[19]["held_out_sae_ablation"]["sae_sr_only"]["eval_mk"]["held_out_ablation"]["neutral_last_tok_kl_mean_nats"])
    kl_l19_rc = float(d2[19]["held_out_sae_ablation"]["sae_rc_only"]["eval_mk"]["held_out_ablation"]["neutral_last_tok_kl_mean_nats"])
    kl_l19_ctrl = float(d2[19]["held_out_sae_ablation"]["sae_shared"]["eval_mk"]["active_matched_random_ctrl"]["neutral_kl_mean_nats"])

    items_d = [
        ("Run D: L11 SAE\nSR-Only-8 (FAIL)", kl_l11_sr_fail, "#991b1b", "FAIL (7× > heads)"),
        ("Run D: L15 SAE\nShared-8 (FAIL)", kl_l15_sh_fail, "#dc2626", "FAIL (6× > heads)"),
        ("Run B: Full-Net\nShared-16 Heads", kl_full16, "#ea580c", "28.7× (FAIL)"),
        ("Run C: Mid-Layer\nShared-Mid-8 Heads", kl_mid8, "#d97706", "10.3× (CAVEAT)"),
        ("Run D: L19 SAE\nShared-8 Features", kl_l19_sh, "#0f766e", "116× drop; 1/30 fired"),
        ("Run D: L11 SAE\nShared-8 Features", kl_l11_sh, "#14b8a6", "≤3/30 fired"),
        ("Run D: L19 SAE\nSR-Only-8", kl_l19_sr, "#2563eb", "≤2/30 fired"),
        ("Run D: L19 SAE\nRC-Only-8", kl_l19_rc, "#3b82f6", "1/30 fired"),
    ]
    y_pos = np.arange(len(items_d))[::-1]
    vals_d = [it[1] for it in items_d]
    cols_d = [it[2] for it in items_d]

    ax.barh(y_pos, vals_d, color=cols_d, alpha=0.88, height=0.62)
    ax.axvline(kl_l19_ctrl, color="#047857", ls="--", lw=1.5, zorder=2,
               label=f"L19 active-matched ctrl ({kl_l19_ctrl:.4f} nats)")
    ax.set_xscale("log")
    ax.set_xlim(2e-5, 42.0)

    # Place low-KL bar text cleanly to the RIGHT of the 0.0014 green dashed line -> ZERO collision!
    for y_i, (_, v, col, tag) in zip(y_pos, items_d):
        if v < kl_l19_ctrl:
            tx = kl_l19_ctrl * 1.45
            ax.plot([v * 1.05, tx * 0.92], [y_i, y_i], color="#94a3b8", lw=0.7, ls=":", zorder=3)
            ax.text(tx, y_i, f"{v:.5f}  [{tag}]", va="center", ha="left", fontsize=8.0,
                    fontweight="bold" if "116×" in tag else "normal", color="#0f172a",
                    bbox=dict(boxstyle="square,pad=0.08", facecolor="white", alpha=0.90, edgecolor="none"), zorder=5)
        else:
            ax.text(v * 1.18, y_i, f"{v:.5f}  [{tag}]", va="center", ha="left", fontsize=8.0,
                    fontweight="bold" if "FAIL" in tag else "normal", color="#7f1d1d" if "FAIL" in tag else "#111827",
                    zorder=5)

    ax.set_yticks(y_pos)
    ax.set_yticklabels([it[0] for it in items_d], fontsize=8.0)
    ax.set_xlabel("Chat-templated last-token neutral KL (nats, log; no Answer:/Task: prefill)")
    ax.set_title("D. Raw Last-Token Neutral KL (Prefill-Absent: 0–3/30 Fired; 2 Failed Sets)")
    ax.legend(loc="lower right", fontsize=7.8)
    ax.grid(axis="x", which="both", alpha=0.22)

    fig.suptitle(
        "Run D (Llama-3.1-8B-Instruct): Benign SR ≠ RC Dissociation & 131k Instruct-SAE Audit (L11 / L15 / L19)",
        fontsize=11.5, fontweight="bold", y=0.985,
    )
    plt.tight_layout(rect=[0, 0.0, 1, 0.960])
    out_png = rd / "fig_run_d_supreme.png"
    fig.savefig(out_png, dpi=220)
    plt.close(fig)
    print(f"Saved {out_png}")


if __name__ == "__main__":
    main()
