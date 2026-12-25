#!/usr/bin/env python3
"""CLI entrypoint for the white-box Self-Report vs. Revealed-Choice circuit pilot (v2)."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

from datasets import TASK_PAIRS
from experiments import WhiteBoxPilotRunner
from plot_results import generate_markdown_summary, generate_pilot_figure


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run white-box preference circuit pilot v2 (batched, M/K de-biased, 3-band + steering)."
    )
    parser.add_argument(
        "--model",
        type=str,
        default="Qwen/Qwen2.5-7B-Instruct",
        help="HuggingFace open-weight CausalLM model ID.",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="bfloat16",
        choices=["bfloat16", "float16", "float32"],
    )
    parser.add_argument("--device-map", type=str, default="auto")
    parser.add_argument(
        "--label-mode",
        type=str,
        default="mk",
        choices=["mk", "ab"],
        help="Decision token labels: 'mk' (order-neutral, de-biased) or 'ab' (legacy).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Left-padded batch size for forward passes (16 recommended on A100/L4/H100).",
    )
    parser.add_argument(
        "--no-chat-template",
        action="store_true",
        help="Disable chat template wrapping (use raw completion prompts).",
    )
    parser.add_argument(
        "--max-pairs",
        type=int,
        default=40,
        help="Number of task pairs for behavioral baseline (max 40).",
    )
    parser.add_argument(
        "--max-intervention-pairs",
        type=int,
        default=20,
        help="Cap on consistent pairs used in ablation, steering, and patching sweeps.",
    )
    parser.add_argument(
        "--margin-threshold",
        type=float,
        default=0.5,
        help="Minimum |margin| in logits for both SR and RC to enter intervention sweeps.",
    )
    parser.add_argument(
        "--layer-stride",
        type=int,
        default=1,
        help="Evaluate every k-th layer (1 = all layers, fast with batching!).",
    )
    parser.add_argument(
        "--n-controls",
        type=int,
        default=8,
        help="Number of orthogonal random unit vectors per layer/band for ablation null.",
    )
    parser.add_argument(
        "--ablation-positions",
        type=str,
        default="all",
        choices=["all", "last"],
        help="Apply directional ablation/steering at all positions or final token only.",
    )
    parser.add_argument(
        "--verify-rc-completions",
        type=int,
        default=6,
        help="Number of RC pairs to spot-check in BOTH orders (AB & BA) with greedy generation.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("results"),
        help="Output directory for JSON, summary.md, and fig_preference_pilot.png.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/7] Loading model: {args.model} ({args.dtype}, label_mode={args.label_mode}, batch={args.batch_size})...")
    runner = WhiteBoxPilotRunner(
        model_name=args.model,
        dtype=args.dtype,
        device_map=args.device_map,
        use_chat_template=not args.no_chat_template,
        label_mode=args.label_mode,
        batch_size=args.batch_size,
    )
    print(
        f"      Loaded {runner.num_layers} layers; "
        f"{runner.label_1}={runner.tokens_1}, {runner.label_2}={runner.tokens_2}"
    )

    pairs = TASK_PAIRS[: args.max_pairs]
    print(f"[2/7] Running counterbalanced behavioral baseline on {len(pairs)} pairs...")
    beh_results, beh_summary = runner.run_behavioral_baseline(
        pairs=pairs,
        margin_threshold=args.margin_threshold,
        verify_rc_completions=args.verify_rc_completions,
    )
    print(
        f"      Agreement={beh_summary['agreement_rate']*100:.1f}%, "
        f"r={beh_summary['pearson_r']:.3f}, "
        f"pos_bias(SR={beh_summary['mean_sr_pos_bias']:+.2f}, RC={beh_summary['mean_rc_pos_bias']:+.2f}), "
        f"tracks_task(SR={beh_summary['sr_tracks_task_contrastive']}/{beh_summary['n_contrastive']}, "
        f"RC={beh_summary['rc_tracks_task_contrastive']}/{beh_summary['n_contrastive']}), "
        f"passing={beh_summary['n_passing_filter']}/{len(pairs)}"
    )

    baseline_map = {r.pair_id: r for r in beh_results}
    passing_ids = [r.pair_id for r in beh_results if r.passes_filter]
    if len(passing_ids) < 6:
        consistent = [r for r in beh_results if r.consistent_sign]
        consistent.sort(key=lambda r: min(abs(r.sr_margin), abs(r.rc_margin)), reverse=True)
        passing_ids = [r.pair_id for r in consistent[: args.max_intervention_pairs]]
        print(f"      [Note] Fewer than 6 passed threshold; using top {len(passing_ids)} consistent pairs.")
    else:
        passing_ids = passing_ids[: args.max_intervention_pairs]
    selected_pairs = [p for p in pairs if p.pair_id in set(passing_ids)]

    print("[3/7] Extracting disjoint valence directions + 5-fold CV AUROC...")
    valence_dirs, cv_aurocs, proj_stds = runner.extract_valence_directions()
    best_l = max(range(len(cv_aurocs)), key=lambda i: cv_aurocs[i])
    print(f"      Peak valence 5-fold CV AUROC = {cv_aurocs[best_l]:.3f} at layer {best_l}")

    layer_indices = list(range(0, runner.num_layers, args.layer_stride))
    if (runner.num_layers - 1) not in layer_indices:
        layer_indices.append(runner.num_layers - 1)

    print(
        f"[4/7] Running batched single-layer directional ablation ({len(layer_indices)} layers, "
        f"{len(selected_pairs)} pairs, K={args.n_controls} orthogonal controls)..."
    )
    ablation_sweep = runner.run_ablation_sweep(
        selected_pairs=selected_pairs,
        baseline_map=baseline_map,
        valence_dirs=valence_dirs,
        layer_indices=layer_indices,
        n_random_controls=args.n_controls,
        ablation_positions=args.ablation_positions,
    )

    print("[5/7] Running 3-band targeted multi-layer ablation (Early / Mid / Late)...")
    band_ablation = runner.run_band_ablation(
        selected_pairs=selected_pairs,
        baseline_map=baseline_map,
        valence_dirs=valence_dirs,
        n_random_controls=args.n_controls,
        ablation_positions=args.ablation_positions,
    )

    peak_sr_layer = max(ablation_sweep, key=lambda r: r["valence"]["sr_norm_shift_mean"])["layer"]
    print(f"[6/7] Running scale-normalized steering dose-response at peak layer {peak_sr_layer}...")
    steering_dose = runner.run_steering_dose_response(
        selected_pairs=selected_pairs,
        baseline_map=baseline_map,
        valence_dirs=valence_dirs,
        proj_stds=proj_stds,
        layer_idx=peak_sr_layer,
        positions=args.ablation_positions,
    )

    print(
        f"[7/7] Running batched within-, cross-, and additive-diff residual patching "
        f"({len(layer_indices)} layers, {len(selected_pairs)} pairs)..."
    )
    patching_sweep = runner.run_patching_sweep(
        selected_pairs=selected_pairs,
        baseline_map=baseline_map,
        valence_dirs=valence_dirs,
        layer_indices=layer_indices,
    )

    payload = {
        "config": {
            "model_name": args.model,
            "dtype": args.dtype,
            "label_mode": args.label_mode,
            "batch_size": args.batch_size,
            "use_chat_template": not args.no_chat_template,
            "num_layers": runner.num_layers,
            "max_pairs": len(pairs),
            "n_intervention_pairs": len(selected_pairs),
            "intervention_pair_ids": [p.pair_id for p in selected_pairs],
            "margin_threshold": args.margin_threshold,
            "layer_stride": args.layer_stride,
            "n_controls": args.n_controls,
            "ablation_positions": args.ablation_positions,
            "elapsed_seconds": round(time.time() - t0, 1),
        },
        "behavioral_summary": beh_summary,
        "behavioral_pairs": [asdict(r) for r in beh_results],
        "valence_cv_aurocs": cv_aurocs,
        "valence_proj_stds": proj_stds,
        "ablation_sweep": ablation_sweep,
        "band_ablation": band_ablation,
        "steering_dose_response": steering_dose,
        "patching_sweep": patching_sweep,
    }

    json_path = args.out_dir / "pilot_results.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    generate_pilot_figure(payload, args.out_dir / "fig_preference_pilot.png")
    generate_markdown_summary(payload, args.out_dir / "summary.md")

    print(f"Done in {payload['config']['elapsed_seconds']}s!")
    print(f"  JSON:    {json_path}")
    print(f"  Summary: {args.out_dir / 'summary.md'}")
    print(f"  Figure:  {args.out_dir / 'fig_preference_pilot.png'}")


if __name__ == "__main__":
    main()
