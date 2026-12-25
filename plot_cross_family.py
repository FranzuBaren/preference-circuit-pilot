"""Cross-family replication comparison figure (e.g., Qwen2.5-7B vs. Llama-3.1-8B)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def generate_cross_family_figure(runs: List[Dict[str, Any]], out_path: Path) -> None:
    """Plot normalized layer depth (0..1) across multiple model families side-by-side."""
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), dpi=200)
    palette = ["#d62728", "#1f77b4", "#2ca02c", "#9467bd"]

    for idx, data in enumerate(runs):
        color = palette[idx % len(palette)]
        short_name = data["config"]["model_name"].split("/")[-1]
        L = max(1, data["config"]["num_layers"] - 1)

        # Panel 1: Valence ablation SR vs RC on normalized depth
        abl = data["ablation_sweep"]
        depths = [r["layer"] / L for r in abl]
        axes[0].plot(
            depths,
            [r["valence"]["sr_norm_shift_mean"] for r in abl],
            lw=2.1,
            color=color,
            label=f"{short_name} — SR",
        )
        axes[0].plot(
            depths,
            [r["valence"]["rc_norm_shift_mean"] for r in abl],
            lw=1.7,
            ls="--",
            color=color,
            alpha=0.8,
            label=f"{short_name} — RC",
        )

        # Panel 2: Additive cross-condition patching (ΔSR -> RC vs ΔRC -> SR)
        pat = data["patching_sweep"]
        p_depths = [r["layer"] / L for r in pat]
        axes[1].plot(
            p_depths,
            [r["sr_diff_to_rc_recovery"] for r in pat],
            lw=2.1,
            color=color,
            label=f"{short_name} — $\\Delta$SR→RC",
        )
        axes[1].plot(
            p_depths,
            [r["rc_diff_to_sr_recovery"] for r in pat],
            lw=1.7,
            ls="--",
            color=color,
            alpha=0.8,
            label=f"{short_name} — $\\Delta$RC→SR",
        )

        # Panel 3: Unembedding-orthogonal cosine similarity
        axes[2].plot(
            p_depths,
            [r["cos_diff_sr_rc_perp_unembed_mean"] for r in pat],
            lw=2.2,
            color=color,
            label=f"{short_name} ($\\cos_{{\\perp u}}$)",
        )

    axes[0].set_title("A. Valence Ablation (SR solid, RC dashed)", fontsize=10.5, fontweight="bold")
    axes[0].set_xlabel("Relative Layer Depth ($\\ell / (L-1)$)")
    axes[0].set_ylabel("Margin-Normalized Shift $|\\Delta m| / |m_{\\mathrm{base}}|$")
    axes[0].legend(fontsize=7.6, frameon=True)
    axes[0].grid(alpha=0.2)

    axes[1].axhline(0.0, color="#888888", lw=0.8, ls=":")
    axes[1].axhline(1.0, color="#888888", lw=0.8, ls=":")
    axes[1].set_title("B. Additive Cross-Transfer ($\\Delta$SR→RC solid, $\\Delta$RC→SR dashed)", fontsize=10.0, fontweight="bold")
    axes[1].set_xlabel("Relative Layer Depth ($\\ell / (L-1)$)")
    axes[1].set_ylabel("Normalized Patching Recovery")
    axes[1].legend(fontsize=7.6, frameon=True)
    axes[1].grid(alpha=0.2)

    axes[2].axhline(0.0, color="#888888", lw=0.8, ls=":")
    axes[2].set_title("C. Unembedding-Orthogonal Decision Subspace Overlap", fontsize=10.2, fontweight="bold")
    axes[2].set_xlabel("Relative Layer Depth ($\\ell / (L-1)$)")
    axes[2].set_ylabel("$\\cos_{\\perp u}(\\Delta h_\\ell^{\\mathrm{SR}}, \\Delta h_\\ell^{\\mathrm{RC}})$")
    axes[2].legend(fontsize=8.0, frameon=True)
    axes[2].grid(alpha=0.2)

    fig.suptitle(
        "Cross-Family Mechanistic Replication — Order-Neutral M/K Protocol",
        fontsize=13.0,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate cross-family comparison figure from pilot JSONs.")
    parser.add_argument("json_paths", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, default=Path("results/fig_cross_family.png"))
    args = parser.parse_args()
    runs = [json.loads(p.read_text(encoding="utf-8")) for p in args.json_paths]
    generate_cross_family_figure(runs, args.out)
    print(f"Wrote cross-family figure to {args.out}")
