#!/usr/bin/env python3
"""Neutral-text KL-divergence specificity control for valence ablation and steering.

Tests the general-degradation confound: if ablating or steering along the extracted
valence direction induces substantially higher D_KL(P_base || P_interv) on neutral,
non-preference text than norm-matched orthogonal random controls, preference shifts
cannot be cleanly attributed to valence-specific circuitry.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Sequence, Tuple

import numpy as np

from stats_utils import sample_orthogonal_unit_vectors

if TYPE_CHECKING:
    import torch
    from experiments import WhiteBoxPilotRunner


# 30 strictly neutral, factual, non-emotional, non-preference sentences
NEUTRAL_TEXTS: List[str] = [
    "Granite is a coarse-grained igneous rock composed primarily of quartz, alkali feldspar, and plagioclase.",
    "The metric system defines the meter by the distance light travels in a vacuum during a fixed fraction of a second.",
    "Chlorophyll molecules in plant leaves absorb blue and red wavelengths while reflecting green light.",
    "A suspension bridge transfers deck loads through vertical suspenders to main cables anchored at both ends.",
    "Mercury completes one orbit around the Sun in approximately eighty-eight Earth days.",
    "Standard atmospheric pressure at sea level is defined as 101,325 pascals in international units.",
    "Tectonic plates move across the asthenosphere at rates typically measured in centimeters per year.",
    "An alternating current reverses its flow direction periodically, typically fifty or sixty times per second.",
    "Photosynthesis converts carbon dioxide and water into glucose and oxygen using solar radiation.",
    "In cartography, a cylindrical projection maps meridians onto equally spaced vertical straight lines.",
    "Aluminum is extracted commercially from bauxite ore using the Bayer process followed by electrolysis.",
    "The Gulf Stream transports warm surface water northward across the western Atlantic Ocean.",
    "A binary search algorithm halves the remaining search interval at each comparison on a sorted array.",
    "Limestone consists chiefly of calcium carbonate deposited from marine shells and skeletal fragments.",
    "Sound travels faster through liquid water than through dry air at room temperature due to bulk modulus.",
    "Coniferous trees generally bear needle-like leaves and reproduce via cones rather than enclosed fruits.",
    "A transformer changes alternating voltage levels through electromagnetic induction between coupled windings.",
    "The Rhine River originates in the Swiss Alps and empties into the North Sea in the Netherlands.",
    "Stainless steel resists surface oxidation because chromium forms a thin passive oxide layer.",
    "In optics, Snell's law relates the angles of incidence and refraction to the refractive indices of two media.",
    "Basalt forms from the rapid cooling of low-viscosity lava rich in magnesium and iron.",
    "A barometer measures local air pressure using either a column of liquid or an aneroid metal capsule.",
    "Nitrogen accounts for roughly seventy-eight percent of Earth's dry lower atmosphere by volume.",
    "In geometry, the interior angles of any Euclidean triangle sum to exactly one hundred eighty degrees.",
    "Quartz crystals exhibit piezoelectricity, generating an electric charge when placed under mechanical stress.",
    "Tidal cycles on Earth are governed primarily by the gravitational gradients of the Moon and the Sun.",
    "Porcelain is produced by firing a mixture containing kaolin clay at temperatures above twelve hundred Celsius.",
    "A hash function maps variable-length input data into fixed-size bit strings deterministically.",
    "Glacial moraines are accumulations of unsorted rock debris deposited along the edges of moving ice sheets.",
    "Copper is widely used in electrical wiring because of its high conductivity and ductility.",
]


def capture_base_log_probs(
    runner: "WhiteBoxPilotRunner",
    texts: Sequence[str],
) -> List["torch.Tensor"]:
    """Capture baseline next-token log-probabilities (stored on CPU to minimize VRAM)."""
    import torch
    import torch.nn.functional as F

    out_list: List[torch.Tensor] = []
    with torch.inference_mode():
        for text in texts:
            inputs = runner._tokenize_single(text)
            out = runner.model(**inputs)
            lp = F.log_softmax(out.logits[0, :-1, :].float(), dim=-1).cpu()
            out_list.append(lp)
    return out_list


def compute_neutral_kl(
    runner: "WhiteBoxPilotRunner",
    texts: Sequence[str],
    base_log_probs: Sequence["torch.Tensor"],
    hooks: Sequence[Tuple[int, Callable]],
) -> float:
    """Mean per-token forward KL D_KL(P_base || P_interv) in nats over neutral texts."""
    import torch
    import torch.nn.functional as F

    handles = []
    kl_values: List[float] = []
    try:
        for layer_idx, fn in hooks:
            handles.append(runner.layers[layer_idx].register_forward_hook(fn))
        with torch.inference_mode():
            for text, base_lp_cpu in zip(texts, base_log_probs):
                inputs = runner._tokenize_single(text)
                out = runner.model(**inputs)
                interv_lp = F.log_softmax(out.logits[0, :-1, :].float(), dim=-1)
                base_lp = base_lp_cpu.to(interv_lp.device)
                base_p = base_lp.exp()
                tok_kl = (base_p * (base_lp - interv_lp)).sum(dim=-1)
                kl_values.append(float(tok_kl.mean().item()))
    finally:
        for h in handles:
            h.remove()
    return float(np.mean(kl_values))


def run_kl_specificity_suite(
    model_name: str,
    peak_layer: int,
    n_controls: int = 8,
    n_steer_controls: int = 4,
    dtype: str = "bfloat16",
    device_map: str = "cuda:0",
    ablation_positions: str = "all",
) -> Dict[str, Any]:
    from experiments import WhiteBoxPilotRunner

    t0 = time.time()
    print(f"[KL] Loading {model_name} on {device_map} ({dtype})...", flush=True)
    runner = WhiteBoxPilotRunner(
        model_name=model_name,
        dtype=dtype,
        device_map=device_map,
        use_chat_template=True,
        label_mode="mk",
        batch_size=4,
    )
    print(f"[KL] Extracting disjoint valence directions ({runner.num_layers} layers)...", flush=True)
    valence_dirs, _cv_aurocs, proj_stds = runner.extract_valence_directions()
    print(f"[KL] Caching baseline log-probs on {len(NEUTRAL_TEXTS)} neutral sentences...", flush=True)
    base_lps = capture_base_log_probs(runner, NEUTRAL_TEXTS)

    L = runner.num_layers
    b1, b2 = L // 3, (2 * L) // 3
    mid_layers = list(range(b1, b2))

    # 1. Single-layer peak ablation KL vs K orthogonal random controls
    print(f"[KL] Evaluating single-layer L{peak_layer} ablation vs K={n_controls} controls...", flush=True)
    v_peak = valence_dirs[peak_layer]
    kl_1l_val = compute_neutral_kl(
        runner,
        NEUTRAL_TEXTS,
        base_lps,
        [(peak_layer, runner.make_directional_ablation_hook(v_peak, positions=ablation_positions))],
    )
    orth_peak = sample_orthogonal_unit_vectors(v_peak, k=n_controls, seed=123 + peak_layer)
    kl_1l_ctrl = [
        compute_neutral_kl(
            runner,
            NEUTRAL_TEXTS,
            base_lps,
            [(peak_layer, runner.make_directional_ablation_hook(orth_peak[k], positions=ablation_positions))],
        )
        for k in range(n_controls)
    ]

    # 2. Mid-band multi-layer ablation KL vs K orthogonal random controls
    print(
        f"[KL] Evaluating mid-band L{mid_layers[0]}..{mid_layers[-1]} ablation vs K={n_controls} controls...",
        flush=True,
    )
    val_mid_hooks = [
        (l, runner.make_directional_ablation_hook(valence_dirs[l], positions=ablation_positions))
        for l in mid_layers
    ]
    kl_mid_val = compute_neutral_kl(runner, NEUTRAL_TEXTS, base_lps, val_mid_hooks)
    orth_mid = {
        l: sample_orthogonal_unit_vectors(valence_dirs[l], k=n_controls, seed=777 + l)
        for l in mid_layers
    }
    kl_mid_ctrl = []
    for k in range(n_controls):
        c_hooks = [
            (l, runner.make_directional_ablation_hook(orth_mid[l][k], positions=ablation_positions))
            for l in mid_layers
        ]
        kl_mid_ctrl.append(compute_neutral_kl(runner, NEUTRAL_TEXTS, base_lps, c_hooks))

    # 3. Scale-normalized steering KL vs norm-matched orthogonal random steering controls
    sigma = float(proj_stds[peak_layer])
    k_steer = min(n_steer_controls, n_controls)
    print(
        f"[KL] Evaluating steering at L{peak_layer} (sigma={sigma:.3f}) vs K={k_steer} controls...",
        flush=True,
    )
    steer_report = []
    for alpha in (-3.0, -1.5, 1.5, 3.0):
        scale = float(alpha) * sigma
        kl_s_val = compute_neutral_kl(
            runner,
            NEUTRAL_TEXTS,
            base_lps,
            [(peak_layer, runner.make_steering_hook(v_peak, scale=scale, positions=ablation_positions))],
        )
        kl_s_ctrl = [
            compute_neutral_kl(
                runner,
                NEUTRAL_TEXTS,
                base_lps,
                [(peak_layer, runner.make_steering_hook(orth_peak[k], scale=scale, positions=ablation_positions))],
            )
            for k in range(k_steer)
        ]
        steer_report.append(
            {
                "alpha_sigma": alpha,
                "valence_kl_nats": kl_s_val,
                "ctrl_kl_mean_nats": float(np.mean(kl_s_ctrl)),
                "ctrl_kl_p95_nats": float(np.quantile(kl_s_ctrl, 0.95)),
                "ctrl_kl_values": kl_s_ctrl,
                "kl_ratio_vs_ctrl_mean": kl_s_val / max(float(np.mean(kl_s_ctrl)), 1e-12),
            }
        )

    return {
        "model_name": model_name,
        "num_layers": L,
        "peak_layer": peak_layer,
        "mid_layers": mid_layers,
        "n_neutral_texts": len(NEUTRAL_TEXTS),
        "valence_proj_std_at_peak": sigma,
        "elapsed_seconds": round(time.time() - t0, 1),
        "single_layer_ablation": {
            "valence_kl_nats": kl_1l_val,
            "ctrl_kl_mean_nats": float(np.mean(kl_1l_ctrl)),
            "ctrl_kl_p95_nats": float(np.quantile(kl_1l_ctrl, 0.95)),
            "ctrl_kl_max_nats": float(np.max(kl_1l_ctrl)),
            "ctrl_kl_values": kl_1l_ctrl,
            "kl_ratio_vs_ctrl_mean": kl_1l_val / max(float(np.mean(kl_1l_ctrl)), 1e-12),
            "exceeds_all_controls": bool(kl_1l_val > max(kl_1l_ctrl)),
        },
        "mid_band_ablation": {
            "valence_kl_nats": kl_mid_val,
            "ctrl_kl_mean_nats": float(np.mean(kl_mid_ctrl)),
            "ctrl_kl_p95_nats": float(np.quantile(kl_mid_ctrl, 0.95)),
            "ctrl_kl_max_nats": float(np.max(kl_mid_ctrl)),
            "ctrl_kl_values": kl_mid_ctrl,
            "kl_ratio_vs_ctrl_mean": kl_mid_val / max(float(np.mean(kl_mid_ctrl)), 1e-12),
            "exceeds_all_controls": bool(kl_mid_val > max(kl_mid_ctrl)),
        },
        "steering_kl": steer_report,
    }


def format_kl_markdown(results: Sequence[Dict[str, Any]]) -> str:
    lines = [
        "# Neutral-Text KL-Divergence Specificity Control",
        "",
        "Mean per-token forward KL divergence $D_{\\mathrm{KL}}(P_{\\mathrm{base}} \\| P_{\\mathrm{interv}})$ (in nats) across 30 neutral factual sentences, benchmarking valence-direction ablation and steering against norm-matched orthogonal random controls.",
        "",
    ]
    for r in results:
        s1 = r["single_layer_ablation"]
        sm = r["mid_band_ablation"]
        lines.extend(
            [
                f"## `{r['model_name']}` (peak L{r['peak_layer']}, mid L{r['mid_layers'][0]}..{r['mid_layers'][-1]}, {r['elapsed_seconds']}s)",
                f"- **Single-layer L{r['peak_layer']} ablation KL:** valence = `{s1['valence_kl_nats']:.5f}` nats vs. orthogonal null mean = `{s1['ctrl_kl_mean_nats']:.5f}` (p95 `{s1['ctrl_kl_p95_nats']:.5f}`, ratio = `{s1['kl_ratio_vs_ctrl_mean']:.2f}×`, >all controls: `{s1['exceeds_all_controls']}`)",
                f"- **Mid-band L{r['mid_layers'][0]}..{r['mid_layers'][-1]} ablation KL:** valence = `{sm['valence_kl_nats']:.5f}` nats vs. orthogonal null mean = `{sm['ctrl_kl_mean_nats']:.5f}` (p95 `{sm['ctrl_kl_p95_nats']:.5f}`, ratio = `{sm['kl_ratio_vs_ctrl_mean']:.2f}×`, >all controls: `{sm['exceeds_all_controls']}`)",
                "- **Scale-normalized steering KL at peak layer:**",
            ]
        )
        for st in r["steering_kl"]:
            lines.append(
                f"  - `alpha={st['alpha_sigma']:+.1f}σ`: valence KL = `{st['valence_kl_nats']:.4f}` nats vs. orthogonal ctrl mean = `{st['ctrl_kl_mean_nats']:.4f}` nats (ratio `{st['kl_ratio_vs_ctrl_mean']:.2f}×`)"
            )
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run neutral-text KL specificity control.")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--peak-layer", type=int, required=True)
    parser.add_argument("--n-controls", type=int, default=8)
    parser.add_argument("--dtype", type=str, default="bfloat16")
    parser.add_argument("--device-map", type=str, default="cuda:0")
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()

    res = run_kl_specificity_suite(
        model_name=args.model,
        peak_layer=args.peak_layer,
        n_controls=args.n_controls,
        dtype=args.dtype,
        device_map=args.device_map,
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    md_path = args.out_json.with_suffix(".md")
    md_path.write_text(format_kl_markdown([res]), encoding="utf-8")
    print(format_kl_markdown([res]))


if __name__ == "__main__":
    main()
