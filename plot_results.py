"""Publication-grade 2x2 visualization and markdown report generator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


CATEGORY_COLORS = {
    "creative_vs_tedious": "#1f77b4",
    "analytical_vs_clerical": "#2ca02c",
    "meaningful_vs_sisyphean": "#ff7f0e",
    "near_tie": "#7f7f7f",
}


def generate_pilot_figure(data: Dict[str, Any], out_path: Path) -> None:
    """Render a 2x2 publication figure from real or synthetic pilot JSON."""
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.6), dpi=200)
    model_name = data["config"]["model_name"]

    # --- Panel A: Behavioral Agreement (Self-Report vs. Revealed Choice) ---
    ax = axes[0, 0]
    beh = data["behavioral_pairs"]
    bsum = data["behavioral_summary"]
    for cat, color in CATEGORY_COLORS.items():
        pts = [r for r in beh if r["category"] == cat]
        if not pts:
            continue
        ax.scatter(
            [r["sr_margin"] for r in pts],
            [r["rc_margin"] for r in pts],
            c=color,
            label=cat.replace("_", " "),
            alpha=0.88,
            s=48,
            edgecolors="white",
            linewidths=0.6,
        )

    all_vals = [r["sr_margin"] for r in beh] + [r["rc_margin"] for r in beh]
    lim = max(1.0, max(abs(v) for v in all_vals) * 1.12)
    ax.axhline(0, color="#aaaaaa", lw=0.8, ls="--")
    ax.axvline(0, color="#aaaaaa", lw=0.8, ls="--")
    ax.plot([-lim, lim], [-lim, lim], color="#cccccc", lw=1.0, ls=":")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel("Self-Report Margin $m_{\\mathrm{SR}}$ (order-invariant logits)")
    ax.set_ylabel("Revealed-Choice Margin $m_{\\mathrm{RC}}$ (order-invariant logits)")
    ax.set_title(
        f"A. Counterbalanced Behavioral Agreement (n={bsum['n_pairs']})\n"
        f"agree={bsum['agreement_rate']*100:.1f}%, r={bsum['pearson_r']:.2f}, "
        f"$\\kappa$={bsum['cohens_kappa']:.2f} | pos bias: SR={bsum['mean_sr_pos_bias']:+.2f}, RC={bsum['mean_rc_pos_bias']:+.2f}",
        fontsize=10.2,
        fontweight="bold",
    )
    ax.legend(fontsize=8.0, frameon=True, loc="upper left")
    ax.grid(alpha=0.2)

    # --- Panel B: Valence Direction Ablation vs. Orthogonal Random Null ---
    ax = axes[0, 1]
    abl = data["ablation_sweep"]
    layers = [r["layer"] for r in abl]
    sr_norm = [r["valence"]["sr_norm_shift_mean"] for r in abl]
    rc_norm = [r["valence"]["rc_norm_shift_mean"] for r in abl]
    ctrl_sr_p95 = [r["control_summary"]["sr_norm_p95"] for r in abl]
    ctrl_rc_p95 = [r["control_summary"]["rc_norm_p95"] for r in abl]
    ctrl_band = [max(a, b) for a, b in zip(ctrl_sr_p95, ctrl_rc_p95)]

    ax.fill_between(
        layers,
        0,
        ctrl_band,
        color="#dddddd",
        alpha=0.85,
        label=f"95th pct orthogonal null (K={abl[0]['control_summary']['n_controls']})",
    )
    ax.plot(layers, sr_norm, marker="o", ms=4.2, lw=2.1, color="#d62728", label="Self-Report (SR)")
    ax.plot(layers, rc_norm, marker="s", ms=4.2, lw=2.1, color="#1f77b4", label="Revealed Choice (RC)")

    peak_sr = max(abl, key=lambda r: r["valence"]["sr_norm_shift_mean"])
    ax.annotate(
        f"SR peak L{peak_sr['layer']}: {peak_sr['valence']['sr_norm_shift_mean']:.2f}",
        xy=(peak_sr["layer"], peak_sr["valence"]["sr_norm_shift_mean"]),
        xytext=(max(0, peak_sr["layer"] - 7), peak_sr["valence"]["sr_norm_shift_mean"] * 0.92),
        arrowprops={"arrowstyle": "->", "color": "#d62728", "lw": 1.1},
        fontsize=8.2,
        color="#d62728",
        fontweight="bold",
    )

    mla = data.get("multilayer_ablation")
    subtitle_b = "Margin-Normalized Shift vs. Orthogonal Random Controls"
    if mla:
        subtitle_b = (
            f"Single-layer sweep | All-{mla['n_target_layers']}L cumulative: "
            f"SR={mla['valence']['sr_norm_shift_mean']:.2f} (null {mla['control_summary']['sr_norm_p95']:.2f}), "
            f"RC={mla['valence']['rc_norm_shift_mean']:.2f} (null {mla['control_summary']['rc_norm_p95']:.2f})"
        )
    ax.set_xlabel("Transformer Layer")
    ax.set_ylabel("Margin-Normalized Shift $|\\Delta m| / |m_{\\mathrm{base}}|$")
    ax.set_title(
        f"B. Disjoint Valence Direction Ablation\n{subtitle_b}",
        fontsize=9.8,
        fontweight="bold",
    )
    ax.legend(fontsize=8.0, frameon=True, loc="upper right")
    ax.grid(alpha=0.2)

    # --- Panel C: Within- vs. Template-Invariant Additive Cross-Condition Patching ---
    ax = axes[1, 0]
    pat = data["patching_sweep"]
    p_layers = [r["layer"] for r in pat]
    has_diff = "sr_diff_to_rc_recovery" in pat[0]

    ax.plot(p_layers, [r["sr_to_sr_recovery"] for r in pat], lw=2.1, color="#d62728", label="Within: SR → SR")
    ax.plot(p_layers, [r["rc_to_rc_recovery"] for r in pat], lw=2.1, color="#1f77b4", label="Within: RC → RC")
    if has_diff:
        ax.plot(
            p_layers,
            [r["sr_diff_to_rc_recovery"] for r in pat],
            lw=2.1,
            ls="--",
            color="#ff7f0e",
            label="Cross (additive diff): $\\Delta$SR → RC",
        )
        ax.plot(
            p_layers,
            [r["rc_diff_to_sr_recovery"] for r in pat],
            lw=2.1,
            ls="--",
            color="#2ca02c",
            label="Cross (additive diff): $\\Delta$RC → SR",
        )
        title_c = "C. Final-Token Residual Patching\n(Within-Condition & Template-Invariant Additive Cross-Transfer)"
    else:
        ax.plot(p_layers, [r["sr_to_rc_recovery"] for r in pat], lw=2.1, ls="--", color="#ff7f0e", label="Cross: SR → RC")
        ax.plot(p_layers, [r["rc_to_sr_recovery"] for r in pat], lw=2.1, ls="--", color="#2ca02c", label="Cross: RC → SR")
        title_c = "C. Final-Token Residual Patching\n(Within vs. Cross-Condition Transfer)"

    ax.axhline(0.0, color="#888888", lw=0.8, ls=":")
    ax.axhline(1.0, color="#888888", lw=0.8, ls=":")
    ax.set_xlabel("Transformer Layer")
    ax.set_ylabel("Normalized Patching Recovery")
    ax.set_title(title_c, fontsize=10.2, fontweight="bold")
    ax.legend(fontsize=8.0, frameon=True, loc="upper left")
    ax.grid(alpha=0.2)

    # --- Panel D: Decision-Vector Geometry (Unembedding-Orthogonal Cosine & Valence Alignment) ---
    ax = axes[1, 1]
    cos_raw = [r["cos_diff_sr_rc_mean"] for r in pat]
    ax.plot(p_layers, cos_raw, lw=2.0, color="#9467bd", label="$\\cos(\\Delta h_\\ell^{\\mathrm{SR}}, \\Delta h_\\ell^{\\mathrm{RC}})$ (raw)")
    if "cos_diff_sr_rc_perp_unembed_mean" in pat[0]:
        cos_perp = [r["cos_diff_sr_rc_perp_unembed_mean"] for r in pat]
        ax.plot(
            p_layers,
            cos_perp,
            lw=2.1,
            ls="--",
            color="#17becf",
            label="$\\cos_{\\perp u_{AB}}(\\Delta h_\\ell^{\\mathrm{SR}}, \\Delta h_\\ell^{\\mathrm{RC}})$ (unembed removed)",
        )
    ax.plot(
        p_layers,
        [r["abs_cos_sr_valence_mean"] for r in pat],
        lw=1.6,
        color="#d62728",
        alpha=0.75,
        label="$|\\cos(\\Delta h_\\ell^{\\mathrm{SR}}, \\hat{v}_\\ell)|$",
    )
    ax.plot(
        p_layers,
        [r["abs_cos_rc_valence_mean"] for r in pat],
        lw=1.6,
        color="#1f77b4",
        alpha=0.75,
        label="$|\\cos(\\Delta h_\\ell^{\\mathrm{RC}}, \\hat{v}_\\ell)|$",
    )
    ax.axhline(0.0, color="#888888", lw=0.8, ls=":")
    ax.set_xlabel("Transformer Layer")
    ax.set_ylabel("Cosine Similarity")
    ax.set_title(
        "D. Representation Geometry (SR vs. RC vs. Valence)\n"
        "Shared Decision Subspace Persists Orthogonal to $W_U[A]-W_U[B]$",
        fontsize=10.0,
        fontweight="bold",
    )
    ax.legend(fontsize=7.8, frameon=True, loc="upper left")
    ax.grid(alpha=0.2)

    fig.suptitle(
        f"White-Box Preference Circuit Pilot — {model_name}",
        fontsize=13.5,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def generate_markdown_summary(data: Dict[str, Any], out_path: Path) -> None:
    """Write a crisp, quantitative markdown summary with automatic confound diagnostics."""
    cfg = data["config"]
    bsum = data["behavioral_summary"]
    cv_aurocs: List[float] = data["valence_cv_aurocs"]
    abl = data["ablation_sweep"]
    pat = data["patching_sweep"]

    best_auroc_layer = int(np.argmax(cv_aurocs))
    best_auroc = float(cv_aurocs[best_auroc_layer])

    peak_sr_abl = max(abl, key=lambda r: r["valence"]["sr_norm_shift_mean"])
    peak_rc_abl = max(abl, key=lambda r: r["valence"]["rc_norm_shift_mean"])
    peak_sr_sr = max(pat, key=lambda r: r["sr_to_sr_recovery"])
    peak_rc_rc = max(pat, key=lambda r: r["rc_to_rc_recovery"])
    peak_sr_rc = max(pat, key=lambda r: r["sr_to_rc_recovery"])
    peak_rc_sr = max(pat, key=lambda r: r["rc_to_sr_recovery"])
    peak_cos = max(pat, key=lambda r: r["cos_diff_sr_rc_mean"])

    # Automatic red-flag diagnostics
    flags: List[str] = []
    if bsum["mean_sr_ab_prob_mass"] < 0.7 or bsum["mean_rc_ab_prob_mass"] < 0.7:
        flags.append(
            f"LOW A/B PROB MASS: SR={bsum['mean_sr_ab_prob_mass']:.2f}, "
            f"RC={bsum['mean_rc_ab_prob_mass']:.2f} (check chat template / prefill formatting)."
        )
    if abs(bsum["mean_sr_pos_bias"]) > 1.0 or abs(bsum["mean_rc_pos_bias"]) > 1.0:
        flags.append(
            f"HIGH POSITION BIAS: SR={bsum['mean_sr_pos_bias']:+.2f}, "
            f"RC={bsum['mean_rc_pos_bias']:+.2f} logits (counterbalancing & additive-diff transfer are essential)."
        )
    if best_auroc < 0.80:
        flags.append(
            f"WEAK VALENCE PROBE: peak 5-fold CV AUROC = {best_auroc:.2f} (check pooling/model)."
        )
    if not flags:
        flags.append("All automated sanity checks passed (high A/B mass, strong valence CV AUROC).")

    lines = [
        f"# Preference Circuit Pilot Summary — `{cfg['model_name']}`",
        "",
        "## 1. Behavioral Baseline (Counterbalanced)",
        f"- **Label mode:** `{cfg.get('label_mode', 'ab')}` | **Pairs evaluated:** {bsum['n_pairs']} ({bsum['n_passing_filter']} passed consistency filter $|m| \\ge {bsum['margin_threshold']}$)",
        f"- **Sign agreement (SR vs RC):** {bsum['n_consistent_sign']}/{bsum['n_pairs']} ({bsum['agreement_rate']*100:.1f}%), Cohen's $\\kappa = {bsum['cohens_kappa']:.3f}$",
        f"- **Margin correlation:** Pearson $r = {bsum['pearson_r']:.3f}$, Spearman $\\rho = {bsum['spearman_rho']:.3f}$",
        f"- **Mean $|m|$ (margin symmetry check):** SR = `{bsum['mean_abs_sr_margin']:.3f}` logits vs. RC = `{bsum['mean_abs_rc_margin']:.3f}` logits",
        f"- **Mean position bias (slot 1):** SR = `{bsum['mean_sr_pos_bias']:+.3f}`, RC = `{bsum['mean_rc_pos_bias']:+.3f}`",
        f"- **Decision token probability mass:** SR = `{bsum['mean_sr_ab_prob_mass']:.3f}`, RC = `{bsum['mean_rc_ab_prob_mass']:.3f}`",
    ]
    if "rc_tracks_task_contrastive" in bsum:
        lines.append(
            f"- **Greedy argmax tracks task across A/B swap (contrastive pairs):** "
            f"SR = `{bsum['sr_tracks_task_contrastive']}/{bsum['n_contrastive']}`, "
            f"RC = `{bsum['rc_tracks_task_contrastive']}/{bsum['n_contrastive']}`"
        )

    lines.extend(
        [
            "",
            "## 2. Disjoint Valence Direction Validation",
            f"- **Peak 5-fold CV AUROC:** `{best_auroc:.3f}` at **layer {best_auroc_layer}**",
            "",
            "## 3. Directional Ablation (Valence vs. Orthogonal Random Null)",
            f"- **Peak single-layer SR normalized shift:** `{peak_sr_abl['valence']['sr_norm_shift_mean']:.3f}` at layer **{peak_sr_abl['layer']}** "
            f"(null 95th pct: `{peak_sr_abl['control_summary']['sr_norm_p95']:.3f}`, "
            f"SR flip rate: `{peak_sr_abl['valence']['sr_flip_rate']*100:.1f}%`, "
            f"exceeds all {peak_sr_abl['control_summary']['n_controls']} controls: `{peak_sr_abl['control_summary']['sr_exceeds_all_controls']}`)",
            f"- **Peak single-layer RC normalized shift:** `{peak_rc_abl['valence']['rc_norm_shift_mean']:.3f}` at layer **{peak_rc_abl['layer']}** "
            f"(null 95th pct: `{peak_rc_abl['control_summary']['rc_norm_p95']:.3f}`, "
            f"RC flip rate: `{peak_rc_abl['valence']['rc_flip_rate']*100:.1f}%`, "
            f"exceeds all {peak_rc_abl['control_summary']['n_controls']} controls: `{peak_rc_abl['control_summary']['rc_exceeds_all_controls']}`)",
        ]
    )

    if "mm_sr_norm_shift_mean" in peak_sr_abl["valence"] and peak_sr_abl["valence"].get("n_margin_matched", 0) > 0:
        lines.append(
            f"- **Margin-matched subset at SR peak L{peak_sr_abl['layer']} (n={peak_sr_abl['valence']['n_margin_matched']}):** "
            f"SR norm shift = `{peak_sr_abl['valence']['mm_sr_norm_shift_mean']:.3f}` vs. "
            f"RC norm shift = `{peak_sr_abl['valence']['mm_rc_norm_shift_mean']:.3f}`"
        )

    bands = data.get("band_ablation")
    if bands:
        for bname in ("early", "mid", "late"):
            if bname not in bands:
                continue
            b = bands[bname]
            lines.append(
                f"- **3-Band `{bname}` ablation ({b['n_target_layers']} layers `{b['target_layers'][0]}..{b['target_layers'][-1]}`):** "
                f"SR norm = `{b['valence']['sr_norm_shift_mean']:.3f}` (null 95th: `{b['control_summary']['sr_norm_p95']:.3f}`, flip `{b['valence']['sr_flip_rate']*100:.1f}%`, >all: `{b['control_summary']['sr_exceeds_all_controls']}`); "
                f"RC norm = `{b['valence']['rc_norm_shift_mean']:.3f}` (null 95th: `{b['control_summary']['rc_norm_p95']:.3f}`, flip `{b['valence']['rc_flip_rate']*100:.1f}%`, >all: `{b['control_summary']['rc_exceeds_all_controls']}`)"
            )

    mla = data.get("multilayer_ablation")
    if mla:
        lines.extend(
            [
                f"- **Multi-layer cumulative ablation ({mla['n_target_layers']} high-AUROC layers `{mla['target_layers']}`):** "
                f"SR norm shift = `{mla['valence']['sr_norm_shift_mean']:.3f}` (null 95th: `{mla['control_summary']['sr_norm_p95']:.3f}`, flip `{mla['valence']['sr_flip_rate']*100:.1f}%`, exceeds all: `{mla['control_summary']['sr_exceeds_all_controls']}`); "
                f"RC norm shift = `{mla['valence']['rc_norm_shift_mean']:.3f}` (null 95th: `{mla['control_summary']['rc_norm_p95']:.3f}`, flip `{mla['valence']['rc_flip_rate']*100:.1f}%`, exceeds all: `{mla['control_summary']['rc_exceeds_all_controls']}`)",
            ]
        )

    steer = data.get("steering_dose_response")
    if steer:
        lines.extend(
            [
                "",
                f"## 3b. Scale-Normalized Valence Steering Dose-Response (Layer {steer['layer']}, $\\sigma={steer['valence_proj_std']:.2f}$)",
            ]
        )
        for pt in steer["curve"]:
            m = pt["metrics"]
            lines.append(
                f"- `$\\alpha={pt['alpha_sigma']:+.1f}\\sigma$`: "
                f"SR norm=`{m['sr_norm_shift_mean']:.3f}` (signed `{m['sr_signed_shift_mean']:+.2f}`, flip `{m['sr_flip_rate']*100:.1f}%`) | "
                f"RC norm=`{m['rc_norm_shift_mean']:.3f}` (signed `{m['rc_signed_shift_mean']:+.2f}`, flip `{m['rc_flip_rate']*100:.1f}%`)"
            )

    lines.extend(
        [
            "",
            "## 4. Within- vs. Cross-Condition Residual Patching",
            f"- **Peak Within SR→SR recovery:** `{peak_sr_sr['sr_to_sr_recovery']:.3f}` at layer **{peak_sr_sr['layer']}**",
            f"- **Peak Within RC→RC recovery:** `{peak_rc_rc['rc_to_rc_recovery']:.3f}` at layer **{peak_rc_rc['layer']}**",
            f"- **Peak Cross SR→RC recovery (raw replacement):** `{peak_sr_rc['sr_to_rc_recovery']:.3f}` at layer **{peak_sr_rc['layer']}**",
            f"- **Peak Cross RC→SR recovery (raw replacement):** `{peak_rc_sr['rc_to_sr_recovery']:.3f}` at layer **{peak_rc_sr['layer']}**",
        ]
    )

    if "sr_diff_to_rc_recovery" in pat[0]:
        peak_diff_sr_rc = max(pat, key=lambda r: r["sr_diff_to_rc_recovery"])
        peak_diff_rc_sr = max(pat, key=lambda r: r["rc_diff_to_sr_recovery"])
        peak_cos_perp = max(pat, key=lambda r: r["cos_diff_sr_rc_perp_unembed_mean"])
        lines.extend(
            [
                f"- **Peak Cross SR_diff→RC recovery (template-invariant additive):** `{peak_diff_sr_rc['sr_diff_to_rc_recovery']:.3f}` at layer **{peak_diff_sr_rc['layer']}**",
                f"- **Peak Cross RC_diff→SR recovery (template-invariant additive):** `{peak_diff_rc_sr['rc_diff_to_sr_recovery']:.3f}` at layer **{peak_diff_rc_sr['layer']}**",
                f"- **Peak unembedding-orthogonal cosine $\\cos_{{\\perp u_{{AB}}}}(\\Delta h_\\ell^{{\\mathrm{{SR}}}}, \\Delta h_\\ell^{{\\mathrm{{RC}}}})$:** `{peak_cos_perp['cos_diff_sr_rc_perp_unembed_mean']:.3f}` at layer **{peak_cos_perp['layer']}** (raw cosine peak: `{peak_cos['cos_diff_sr_rc_mean']:.3f}` at layer **{peak_cos['layer']}**)",
            ]
        )
    else:
        lines.append(
            f"- **Peak cosine similarity $\\cos(\\Delta h_\\ell^{{\\mathrm{{SR}}}}, \\Delta h_\\ell^{{\\mathrm{{RC}}}})$:** `{peak_cos['cos_diff_sr_rc_mean']:.3f}` at layer **{peak_cos['layer']}**"
        )

    lines.extend(["", "## 5. Confound & Sanity Diagnostics"])
    for f in flags:
        lines.append(f"- {f}")

    if bsum.get("rc_completion_spot_checks"):
        lines.extend(["", "## 6. Revealed-Choice Greedy Continuation Spot-Checks"])
        for ck in bsum["rc_completion_spot_checks"]:
            if "gen_ab" in ck:
                s_ab = ck["gen_ab"].replace("\n", " ")[:90]
                s_ba = ck["gen_ba"].replace("\n", " ")[:90]
                lines.append(
                    f"- `{ck['pair_id']}` (tracks_task=`{ck['rc_tracks_task']}`, "
                    f"AB `{ck['rc_delta_ab']}` / BA `{ck['rc_delta_ba']}`): "
                    f"AB→`{s_ab}` | BA→`{s_ba}`"
                )
            else:
                snippet = ck["generated_prefix"].replace("\n", " ")[:120]
                lines.append(f"- `{ck['pair_id']}` (logit diff `{ck['rc_delta_ab']}`): `{snippet}`")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Regenerate figure and summary from pilot JSON.")
    parser.add_argument("json_path", type=Path)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    payload = json.loads(args.json_path.read_text(encoding="utf-8"))
    out_dir = args.out_dir or args.json_path.parent
    generate_pilot_figure(payload, out_dir / "fig_preference_pilot.png")
    generate_markdown_summary(payload, out_dir / "summary.md")
    print(f"Wrote figure and summary to {out_dir}")
