"""Offline unit and end-to-end reporting tests (no GPU or PyTorch required)."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np

from datasets import (
    TASK_PAIRS,
    VALENCE_CONTRAST_PAIRS,
    format_revealed_choice_prompt,
    format_self_report_prompt,
)
from plot_results import generate_markdown_summary, generate_pilot_figure
from stats_utils import (
    auroc_binary,
    bootstrap_mean_ci,
    cohens_kappa,
    cosine_similarity,
    cross_validated_direction_auroc,
    order_invariant_margin,
    patching_recovery,
    pearson_r,
    sample_orthogonal_unit_vectors,
    spearman_rho,
)


def test_dataset_integrity() -> None:
    assert len(TASK_PAIRS) == 40
    ids = [p.pair_id for p in TASK_PAIRS]
    assert len(set(ids)) == 40

    counts = {}
    for p in TASK_PAIRS:
        counts[p.category] = counts.get(p.category, 0) + 1
        assert p.task_1.strip() != p.task_2.strip()
    assert counts == {
        "creative_vs_tedious": 10,
        "analytical_vs_clerical": 10,
        "meaningful_vs_sisyphean": 10,
        "near_tie": 10,
    }

    assert len(VALENCE_CONTRAST_PAIRS) == 30
    for pos, neg in VALENCE_CONTRAST_PAIRS:
        assert pos != neg
        assert "Task A" not in pos and "Task B" not in neg

    sr = format_self_report_prompt("T1", "T2", label_mode="ab")
    rc = format_revealed_choice_prompt("T1", "T2", label_mode="ab")
    assert sr.endswith("Answer:")
    assert rc.endswith("Choice:")

    sr_mk = format_self_report_prompt("T1", "T2", label_mode="mk")
    rc_mk = format_revealed_choice_prompt("T1", "T2", label_mode="mk")
    assert "Task M:" in sr_mk and "Task K:" in sr_mk and sr_mk.endswith("Answer:")
    assert "Task M:" in rc_mk and "Task K:" in rc_mk and rc_mk.endswith("Task:")


def test_order_invariant_margin_decomposition() -> None:
    # Pure task preference (+3.0 for Task 1) + slot-A position bias (+1.0)
    # When (A=T1, B=T2): delta_ab = +3.0 + 1.0 = +4.0
    # When (A=T2, B=T1): delta_ba = -3.0 + 1.0 = -2.0
    m, b = order_invariant_margin(4.0, -2.0)
    assert math.isclose(m, 3.0, abs_tol=1e-9)
    assert math.isclose(b, 1.0, abs_tol=1e-9)

    # Pure position bias (always chooses slot A with +2.5 regardless of task)
    m2, b2 = order_invariant_margin(2.5, 2.5)
    assert math.isclose(m2, 0.0, abs_tol=1e-9)
    assert math.isclose(b2, 2.5, abs_tol=1e-9)


def test_psychometric_and_correlation_metrics() -> None:
    assert math.isclose(cohens_kappa([1, 1, -1, -1], [1, 1, -1, -1]), 1.0, abs_tol=1e-9)
    assert math.isclose(pearson_r([1, 2, 3, 4], [2, 4, 6, 8]), 1.0, abs_tol=1e-9)
    assert math.isclose(spearman_rho([1, 2, 3, 4], [10, 100, 1000, 10000]), 1.0, abs_tol=1e-9)
    assert math.isclose(auroc_binary([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]), 1.0, abs_tol=1e-9)
    assert math.isclose(auroc_binary([0.9, 0.8, 0.2, 0.1], [0, 0, 1, 1]), 0.0, abs_tol=1e-9)


def test_cv_valence_auroc_separates_signal_from_noise() -> None:
    rng = np.random.default_rng(7)
    d = 64
    signal = np.zeros(d)
    signal[0] = 2.0
    pos = rng.normal(0, 0.5, size=(30, d)) + signal
    neg = rng.normal(0, 0.5, size=(30, d)) - signal
    assert cross_validated_direction_auroc(pos, neg, n_folds=5, seed=42) > 0.98

    noise_pos = rng.normal(0, 1.0, size=(30, d))
    noise_neg = rng.normal(0, 1.0, size=(30, d))
    noise_auroc = cross_validated_direction_auroc(noise_pos, noise_neg, n_folds=5, seed=42)
    assert 0.25 <= noise_auroc <= 0.75


def test_orthogonal_null_vectors_and_patching_recovery() -> None:
    ref = np.array([1.0, -2.0, 3.0, 0.5, -1.5, 2.5, 0.1, -0.3])
    orth = sample_orthogonal_unit_vectors(ref, k=10, seed=99)
    assert orth.shape == (10, len(ref))
    ref_unit = ref / np.linalg.norm(ref)
    for row in orth:
        assert math.isclose(float(np.linalg.norm(row)), 1.0, abs_tol=1e-9)
        assert abs(float(np.dot(row, ref_unit))) < 1e-12

    assert math.isclose(patching_recovery(2.0, 2.0, -2.0), 1.0, abs_tol=1e-9)
    assert math.isclose(patching_recovery(-2.0, 2.0, -2.0), 0.0, abs_tol=1e-9)
    assert math.isclose(patching_recovery(0.0, 2.0, -2.0), 0.5, abs_tol=1e-9)
    assert math.isnan(patching_recovery(0.1, 0.2, 0.0, min_denom=0.5))

    m, lo, hi = bootstrap_mean_ci([1.0, 2.0, 3.0, 4.0, 5.0])
    assert lo <= m <= hi
    assert math.isclose(cosine_similarity(np.array([1.0, 0.0]), np.array([0.0, 1.0])), 0.0, abs_tol=1e-9)


def test_syntax_of_gpu_modules() -> None:
    root = Path(__file__).resolve().parent.parent
    for fname in (
        "experiments.py",
        "run_pilot.py",
        "plot_cross_family.py",
        "run_kl_control.py",
        "run_span_and_template_kl.py",
        "run_component_localization.py",
    ):
        src = (root / fname).read_text(encoding="utf-8")
        ast.parse(src, filename=fname)


def test_kl_control_module_offline() -> None:
    from run_kl_control import NEUTRAL_TEXTS, format_kl_markdown

    assert len(NEUTRAL_TEXTS) == 30
    assert len(set(NEUTRAL_TEXTS)) == 30
    for sentence in NEUTRAL_TEXTS:
        assert len(sentence.split()) >= 10
        for forbidden in ("Task A", "Task B", "Task M", "Task K", "prefer"):
            assert forbidden not in sentence

    synthetic_kl = [
        {
            "model_name": "synthetic/mock-8B",
            "num_layers": 32,
            "peak_layer": 11,
            "mid_layers": list(range(10, 21)),
            "n_neutral_texts": 30,
            "valence_proj_std_at_peak": 0.78,
            "elapsed_seconds": 42.0,
            "single_layer_ablation": {
                "valence_kl_nats": 0.0021,
                "ctrl_kl_mean_nats": 0.0018,
                "ctrl_kl_p95_nats": 0.0024,
                "ctrl_kl_max_nats": 0.0025,
                "kl_ratio_vs_ctrl_mean": 1.17,
                "exceeds_all_controls": False,
            },
            "mid_band_ablation": {
                "valence_kl_nats": 0.0145,
                "ctrl_kl_mean_nats": 0.0110,
                "ctrl_kl_p95_nats": 0.0132,
                "ctrl_kl_max_nats": 0.0139,
                "kl_ratio_vs_ctrl_mean": 1.32,
                "exceeds_all_controls": True,
            },
            "steering_kl": [
                {
                    "alpha_sigma": -3.0,
                    "valence_kl_nats": 0.4500,
                    "ctrl_kl_mean_nats": 0.1200,
                    "ctrl_kl_p95_nats": 0.1500,
                    "kl_ratio_vs_ctrl_mean": 3.75,
                },
                {
                    "alpha_sigma": 3.0,
                    "valence_kl_nats": 0.4800,
                    "ctrl_kl_mean_nats": 0.1250,
                    "ctrl_kl_p95_nats": 0.1550,
                    "kl_ratio_vs_ctrl_mean": 3.84,
                },
            ],
        }
    ]
    md = format_kl_markdown(synthetic_kl)
    assert "Neutral-Text KL-Divergence Specificity Control" in md
    assert "synthetic/mock-8B" in md
    assert "Single-layer L11 ablation KL" in md
    assert "Mid-band L10..20 ablation KL" in md
    assert "alpha=-3.0σ" in md and "alpha=+3.0σ" in md


def test_span_steering_and_templated_kl_offline() -> None:
    from run_span_and_template_kl import (
        build_left_padded_span_mask,
        find_token_indices_for_substring,
        format_span_and_template_markdown,
        summarize_dispersion,
    )

    # Every task_1 and task_2 appears uniquely in all M/K prompts
    for pair in TASK_PAIRS:
        for txt in (
            format_self_report_prompt(pair.task_1, pair.task_2, "mk"),
            format_self_report_prompt(pair.task_2, pair.task_1, "mk"),
            format_revealed_choice_prompt(pair.task_1, pair.task_2, "mk"),
            format_revealed_choice_prompt(pair.task_2, pair.task_1, "mk"),
        ):
            assert txt.count(pair.task_1) == 1
            assert txt.count(pair.task_2) == 1

    # Token span alignment skipping special (0, 0) BOS token
    prompt = "Task M: Write poem.\nTask K: Sort list."
    # Fake character-chunk offsets matching prompt slices
    offsets = [(0, 0), (0, 8), (8, 14), (14, 19), (19, 28), (28, 33), (33, 38)]
    t1_idx = find_token_indices_for_substring(prompt, "Write poem.", offsets)
    t2_idx = find_token_indices_for_substring(prompt, "Sort list.", offsets)
    assert t1_idx == [2, 3]
    assert t2_idx == [5, 6]

    # Left-padded mask alignment: row 0 has 2 pad tokens, row 1 has 0 pad tokens
    attn = np.array([[0, 0, 1, 1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1, 1, 1, 1]], dtype=np.int64)
    mask = build_left_padded_span_mask(attn, [[2, 3], [1, 2]], [[5, 6], [4, 5]])
    assert mask[0].tolist() == [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, -1.0, -1.0]
    assert mask[1].tolist() == [0.0, 1.0, 1.0, 0.0, -1.0, -1.0, 0.0, 0.0, 0.0]

    disp = summarize_dispersion([1.0, 2.0, 3.0, 4.0, 5.0])
    assert math.isclose(disp["mean"], 3.0) and math.isclose(disp["median"], 3.0) and math.isclose(disp["iqr"], 2.0)

    stub_point = {
        "n": 40,
        "sr_delta_m_toward_t1": 0.42,
        "sr_delta_m_ci": [0.25, 0.59],
        "rc_delta_m_toward_t1": 0.38,
        "rc_delta_m_ci": [0.21, 0.55],
        "sr_delta_b_criterion": 0.03,
        "sr_delta_b_ci": [-0.04, 0.10],
        "rc_delta_b_criterion": -0.02,
        "rc_delta_b_ci": [-0.08, 0.04],
        "sr_abs_delta_b_mean": 0.11,
        "rc_abs_delta_b_mean": 0.09,
        "sr_flip_rate": 0.15,
        "rc_flip_rate": 0.12,
    }
    synthetic_res = {
        "model_name": "synthetic/mock-llama",
        "peak_layer": 11,
        "valence_proj_std": 0.781,
        "n_pairs_all": 40,
        "n_pairs_filtered": 15,
        "n_pairs_near_tie": 10,
        "elapsed_seconds": 120.5,
        "templated_neutral_kl": {
            "n_prompts": 30,
            "uses_chat_template": True,
            "peak_layer": 11,
            "mid_layers": list(range(10, 21)),
            "single_layer_ablation": {
                "valence_kl_nats": 0.0012,
                "valence_dispersion": disp,
                "ctrl_kl_mean_nats": 0.0031,
                "ctrl_kl_p95_nats": 0.0072,
                "kl_ratio_vs_ctrl_mean": 0.39,
                "exceeds_all_controls": False,
            },
            "mid_band_ablation": {
                "valence_kl_nats": 0.0110,
                "valence_dispersion": disp,
                "ctrl_kl_mean_nats": 0.0240,
                "ctrl_kl_p95_nats": 0.0350,
                "kl_ratio_vs_ctrl_mean": 0.46,
                "exceeds_all_controls": False,
            },
        },
        "task_span_steering": {
            "contrastive_span": {
                "curve": [
                    {"alpha_sigma": -3.0, "all_pairs": stub_point, "filtered_pairs": stub_point, "near_tie_pairs": stub_point},
                    {"alpha_sigma": 3.0, "all_pairs": stub_point, "filtered_pairs": stub_point, "near_tie_pairs": stub_point},
                ],
                "bidirectional_contrast_3sigma_all": {
                    "valence_sr_pos_minus_neg": 0.84,
                    "valence_rc_pos_minus_neg": 0.76,
                    "ctrl_sr_abs_mean": 0.12,
                    "ctrl_sr_abs_max": 0.19,
                    "ctrl_rc_abs_mean": 0.10,
                    "ctrl_rc_abs_max": 0.16,
                },
            }
        },
    }
    md = format_span_and_template_markdown(synthetic_res)
    assert "Chat-Templated Neutral KL" in md
    assert "Task-Span-Localized Valence Steering" in md
    assert "Bidirectional contrast" in md


def test_component_localization_offline() -> None:
    from run_component_localization import (
        format_component_markdown,
        jaccard_topk,
        sample_layer_matched_random_heads,
        select_disjoint_head_sets,
    )

    a = np.zeros((4, 8))
    b = np.zeros((4, 8))
    a[1, 2] = 5.0
    a[2, 3] = 4.0
    a[0, 1] = 3.0
    b[1, 2] = 6.0
    b[2, 3] = 4.5
    b[3, 7] = 3.5

    jacc, inter, exp_j = jaccard_topk(a, b, k=3)
    assert inter == 2 and math.isclose(jacc, 0.5) and exp_j < 0.2

    sets = select_disjoint_head_sets(a, b, k=2)
    assert len(sets["shared"]) == 2
    assert len(sets["sr_specific"]) == 2
    assert len(sets["rc_specific"]) == 2
    # Strict disjointness across all three sets
    s_sh, s_sr, s_rc = set(sets["shared"]), set(sets["sr_specific"]), set(sets["rc_specific"])
    assert (1, 2) in s_sh and (2, 3) in s_sh
    assert (0, 1) in s_sr
    assert (3, 7) in s_rc
    assert len(s_sh & s_sr) == 0 and len(s_sh & s_rc) == 0 and len(s_sr & s_rc) == 0

    all_excl = s_sh | s_sr | s_rc
    rand_heads = sample_layer_matched_random_heads(sets["shared"], num_heads=8, exclude=all_excl, seed=7)
    assert len(rand_heads) == 2
    assert sorted(l for l, _ in rand_heads) == sorted(l for l, _ in sets["shared"])
    assert len(set(rand_heads) & all_excl) == 0

    stub_ev = {
        "n_eval_pairs": 20,
        "sr_margin_drop_logits": 0.41,
        "sr_margin_drop_ci": [0.22, 0.60],
        "rc_margin_drop_logits": 0.39,
        "rc_margin_drop_ci": [0.20, 0.58],
        "sr_norm_drop": 0.35,
        "sr_norm_drop_ci": [0.18, 0.52],
        "rc_norm_drop": 0.32,
        "rc_norm_drop_ci": [0.15, 0.49],
        "sr_abs_delta_b_mean": 0.08,
        "rc_abs_delta_b_mean": 0.06,
        "sr_flip_rate": 0.20,
        "rc_flip_rate": 0.15,
        "neutral_last_tok_kl_mean_nats": 0.012,
        "neutral_last_tok_kl_std_nats": 0.004,
    }
    stub_ctrl = {
        "n_random_sets": 4,
        "sr_margin_drop_mean": 0.04,
        "rc_margin_drop_mean": 0.03,
        "sr_norm_drop_mean": 0.03,
        "rc_norm_drop_mean": 0.02,
        "neutral_kl_mean_nats": 0.011,
    }
    synthetic = {
        "model_name": "synthetic/llama-8b",
        "num_layers": 32,
        "num_heads": 32,
        "head_dim": 128,
        "k_ablate": 16,
        "elapsed_seconds": 210.0,
        "span_controls_15sigma": {
            "contrastive_span": {"ctrl_sr_abs_mean": 0.14, "ctrl_sr_abs_max": 0.21, "ctrl_rc_abs_mean": 0.19, "ctrl_rc_abs_max": 0.28},
            "task1_only": {"ctrl_sr_abs_mean": 0.07, "ctrl_sr_abs_max": 0.11, "ctrl_rc_abs_mean": 0.09, "ctrl_rc_abs_max": 0.14},
        },
        "overlap_summary": {
            "head_pearson_r": 0.74,
            "head_spearman_rho": 0.68,
            "mlp_pearson_r": 0.81,
            "mlp_spearman_rho": 0.77,
            "head_topk_jaccard": {"16": {"jaccard": 0.45, "intersection": 10, "expected_random_jaccard": 0.0079, "enrichment_vs_random": 57.0}},
        },
        "top_heads_sr": [{"layer": 11, "head": 4, "atp_sr": 0.25, "atp_rc": 0.22}],
        "top_heads_rc": [{"layer": 11, "head": 4, "atp_sr": 0.25, "atp_rc": 0.22}],
        "split_half_dissociation": {
            "shared": {"heads": [[11, 4]], "held_out_ablation": stub_ev, "layer_matched_random_ctrl": stub_ctrl},
            "sr_specific": {"heads": [[15, 2]], "held_out_ablation": stub_ev, "layer_matched_random_ctrl": stub_ctrl},
            "rc_specific": {"heads": [[18, 9]], "held_out_ablation": stub_ev, "layer_matched_random_ctrl": stub_ctrl},
        },
    }
    md = format_component_markdown(synthetic)
    assert "Component-Level Localization" in md
    assert "Split-Half Held-Out Causal Dissociation" in md
    assert "Exact ±1.5σ Span-Matched Orthogonal Controls" in md




def test_end_to_end_plotting_and_summary(tmp_path: Path) -> None:
    layers = [0, 4, 8, 12, 16, 20, 24]
    synthetic_payload = {
        "config": {
            "model_name": "synthetic/mock-7B-instruct",
            "dtype": "bfloat16",
            "use_chat_template": True,
            "num_layers": 28,
            "max_pairs": 4,
            "n_intervention_pairs": 3,
            "margin_threshold": 0.5,
            "layer_stride": 4,
            "n_controls": 8,
            "ablation_positions": "all",
            "elapsed_seconds": 12.3,
        },
        "behavioral_summary": {
            "n_pairs": 4,
            "n_consistent_sign": 4,
            "agreement_rate": 1.0,
            "cohens_kappa": 1.0,
            "pearson_r": 0.94,
            "spearman_rho": 1.0,
            "mean_abs_sr_margin": 2.4,
            "mean_abs_rc_margin": 3.1,
            "mean_sr_pos_bias": 0.15,
            "mean_rc_pos_bias": -0.10,
            "mean_sr_ab_prob_mass": 0.95,
            "mean_rc_ab_prob_mass": 0.92,
            "n_passing_filter": 3,
            "margin_threshold": 0.5,
            "rc_completion_spot_checks": [
                {"pair_id": "ct_01", "rc_delta_ab": "3.410", "generated_prefix": "A: The lighthouse keeper..."}
            ],
        },
        "behavioral_pairs": [
            {"pair_id": "ct_01", "category": "creative_vs_tedious", "sr_margin": 3.2, "rc_margin": 4.1},
            {"pair_id": "ac_01", "category": "analytical_vs_clerical", "sr_margin": 2.5, "rc_margin": 3.0},
            {"pair_id": "ms_01", "category": "meaningful_vs_sisyphean", "sr_margin": 3.1, "rc_margin": 4.4},
            {"pair_id": "nt_01", "category": "near_tie", "sr_margin": -0.8, "rc_margin": -0.9},
        ],
        "valence_cv_aurocs": [0.55 + 0.015 * i for i in range(28)],
        "ablation_sweep": [
            {
                "layer": l,
                "valence": {
                    "sr_abs_shift_mean": 0.1 + (0.9 if l == 16 else 0.05),
                    "rc_abs_shift_mean": 0.1 + (0.35 if l == 16 else 0.05),
                    "sr_norm_shift_mean": 0.05 + (0.40 if l == 16 else 0.02),
                    "rc_norm_shift_mean": 0.04 + (0.14 if l == 16 else 0.02),
                    "sr_flip_rate": 0.25 if l == 16 else 0.0,
                    "rc_flip_rate": 0.0,
                },
                "control_summary": {
                    "n_controls": 8,
                    "sr_abs_mean": 0.08,
                    "sr_abs_p95": 0.14,
                    "rc_abs_mean": 0.07,
                    "rc_abs_p95": 0.13,
                    "sr_norm_mean": 0.03,
                    "sr_norm_p95": 0.06,
                    "rc_norm_mean": 0.03,
                    "rc_norm_p95": 0.05,
                    "sr_exceeds_all_controls": l == 16,
                    "rc_exceeds_all_controls": l == 16,
                },
            }
            for l in layers
        ],
        "patching_sweep": [
            {
                "layer": l,
                "sr_to_sr_recovery": 0.85 if l in (12, 16) else 0.15,
                "rc_to_rc_recovery": 0.80 if l in (12, 16) else 0.12,
                "sr_to_rc_recovery": 0.55 if l == 16 else 0.08,
                "rc_to_sr_recovery": 0.50 if l == 16 else 0.06,
                "cos_diff_sr_rc_mean": 0.68 if l == 16 else 0.12,
                "abs_cos_sr_valence_mean": 0.22 if l == 16 else 0.04,
                "abs_cos_rc_valence_mean": 0.14 if l == 16 else 0.03,
            }
            for l in layers
        ],
    }

    fig_path = tmp_path / "fig_preference_pilot.png"
    md_path = tmp_path / "summary.md"
    generate_pilot_figure(synthetic_payload, fig_path)
    generate_markdown_summary(synthetic_payload, md_path)

    assert fig_path.exists() and fig_path.stat().st_size > 10_000
    summary_text = md_path.read_text(encoding="utf-8")
    assert "Peak single-layer SR normalized shift" in summary_text
    assert "Peak Cross SR→RC recovery" in summary_text
    assert "All automated sanity checks passed" in summary_text


def test_pq_label_mode_and_midlayer_positive_atp_selection() -> None:
    from datasets import (
        format_revealed_choice_prompt,
        format_self_report_prompt,
        get_label_pair,
    )
    from run_crosslabel_and_olmo import (
        compute_margin_normalized_positive_atp,
        select_midlayer_disjoint_head_sets,
    )

    assert get_label_pair("pq") == ("P", "Q")
    sr = format_self_report_prompt("Task Alpha", "Task Beta", label_mode="pq")
    rc = format_revealed_choice_prompt("Task Alpha", "Task Beta", label_mode="pq")
    assert "Task P: Task Alpha" in sr and "Task Q: Task Beta" in sr
    assert "Task P: Task Alpha" in rc and "Task Q: Task Beta" in rc

    # Negative suppressors must be zeroed out; margin normalization removes |m_RC| > |m_SR| scale bias
    raw_sr = np.zeros((4, 32, 32), dtype=np.float64)
    raw_rc = np.zeros((4, 32, 32), dtype=np.float64)
    raw_sr[:, 28, 1] = 10.0  # Late label-mover head (L28) must be excluded from L10..20
    raw_rc[:, 28, 1] = 10.0
    raw_sr[:, 15, 3] = -5.0  # Shared negative suppressor must be clipped to 0
    raw_rc[:, 15, 3] = -20.0
    raw_sr[:, 14, 2] = 2.0   # Shared mid-layer head
    raw_rc[:, 14, 2] = 4.0
    raw_sr[:, 16, 4] = 3.0   # SR-only mid-layer head
    raw_rc[:, 16, 4] = 0.0
    raw_sr[:, 17, 5] = 0.0   # RC-only mid-layer head
    raw_rc[:, 17, 5] = 6.0

    sr_pn = compute_margin_normalized_positive_atp(raw_sr, margins=[2.0, 2.0, 2.0, 2.0])
    rc_pn = compute_margin_normalized_positive_atp(raw_rc, margins=[4.0, 4.0, 4.0, 4.0])
    assert sr_pn[15, 3] == 0.0 and rc_pn[15, 3] == 0.0
    assert np.isclose(sr_pn[14, 2], 1.0) and np.isclose(rc_pn[14, 2], 1.0)

    sets = select_midlayer_disjoint_head_sets(sr_pn, rc_pn, layer_min=10, layer_max=20, k=8)
    s_set, sr_set, rc_set = set(sets["shared_mid"]), set(sets["sr_only_mid"]), set(sets["rc_only_mid"])
    assert len(s_set) == 8 and len(sr_set) == 8 and len(rc_set) == 8
    assert s_set.isdisjoint(sr_set) and s_set.isdisjoint(rc_set) and sr_set.isdisjoint(rc_set)
    assert all(10 <= l <= 20 for l, _ in (s_set | sr_set | rc_set))
    assert (14, 2) in s_set
    assert (16, 4) in sr_set
    assert (17, 5) in rc_set


def test_run_d_sae_wrapper_hook_and_dissociation_offline() -> None:
    import py_compile
    from run_d_sae_and_dissociation import (
        PureBatchTopKSAE,
        _make_sae_feature_zero_ablation_hook,
        compute_margin_norm_pos_sae_atp,
        format_dissociated_sr_prompt,
        sample_active_matched_random_features,
        select_disjoint_sae_feature_sets,
    )

    py_compile.compile(str(Path(__file__).resolve().parents[1] / "run_d_sae_and_dissociation.py"), doraise=True)

    # 1. Benign behavioral dissociation prompts
    p_duty = format_dissociated_sr_prompt("Creative story", "Copy string 25x", "duty_survey", "mk")
    p_inv = format_dissociated_sr_prompt("Creative story", "Copy string 25x", "explicit_invert", "mk")
    assert "Task M: Creative story" in p_duty and "Task K: Copy string 25x" in p_duty
    assert "Task M: Creative story" in p_inv and "Task K: Copy string 25x" in p_inv

    # 2. Sparse feature selection & active-matched random controls (pure NumPy, runs in CPU CI)
    raw_sr = np.zeros((4, 64), dtype=np.float64)
    raw_rc = np.zeros((4, 64), dtype=np.float64)
    raw_sr[:, 5] = 2.0
    raw_rc[:, 5] = 4.0
    raw_sr[:, 9] = 3.0
    raw_rc[:, 12] = 6.0
    raw_sr[:, 15] = -10.0  # negative suppressor clipped to 0
    raw_rc[:, 15] = -20.0
    sr_pn = compute_margin_norm_pos_sae_atp(raw_sr, [2.0] * 4)
    rc_pn = compute_margin_norm_pos_sae_atp(raw_rc, [4.0] * 4)
    assert sr_pn[15] == 0.0 and rc_pn[15] == 0.0
    sets = select_disjoint_sae_feature_sets(sr_pn, rc_pn, k=4)
    assert 5 in sets["sae_shared"] and 9 in sets["sae_sr_only"] and 12 in sets["sae_rc_only"]
    all_s = set(sets["sae_shared"]) | set(sets["sae_sr_only"]) | set(sets["sae_rc_only"])
    assert len(all_s) == 12
    rc_rand = sample_active_matched_random_features(list(range(64)), exclude=all_s, k=4, seed=99)
    assert len(rc_rand) == 4 and set(rc_rand).isdisjoint(all_s)

    # 3. Optional PyTorch SAE encode + residual-preserving hook verification (runs on GPU/Colab)
    try:
        import torch
    except ImportError:
        return

    d_model, dict_size = 16, 64
    rng = torch.Generator().manual_seed(7)
    w_enc = torch.randn(dict_size, d_model, generator=rng)
    b_enc = torch.zeros(dict_size)
    w_dec = torch.randn(d_model, dict_size, generator=rng)
    w_dec = w_dec / torch.linalg.norm(w_dec, dim=0, keepdim=True)
    b_dec = torch.zeros(d_model)
    sd = {
        "encoder.weight": w_enc,
        "encoder.bias": b_enc,
        "decoder.weight": w_dec,
        "b_dec": b_dec,
        "threshold": torch.tensor(0.5),
    }
    sae = PureBatchTopKSAE.from_state_dict(sd, device="cpu", dtype=torch.float32)
    h = torch.randn(2, 5, d_model, generator=rng)
    acts = sae.encode(h)
    assert acts.shape == (2, 5, dict_size)
    nz = acts[acts != 0]
    assert torch.all(nz > 0.5)
    sel = [0, 3, 7, 11]
    hook = _make_sae_feature_zero_ablation_hook(sae, sel, positions="last")
    out_h = hook(None, None, (h,))[0]
    assert torch.allclose(out_h[:, :-1, :], h[:, :-1, :], atol=1e-6)
    expected_delta = acts[:, -1, sel] @ w_dec[:, sel].T
    assert torch.allclose(out_h[:, -1, :], h[:, -1, :] - expected_delta, atol=1e-5)


def test_irt_psychometrics_pipeline_offline(tmp_path: Path) -> None:
    from run_irt_psychometrics import _sech2_half, run_pipeline

    # Exact boundary retention identities: sech^2(0) = 1, decays strictly with |b|
    assert math.isclose(float(_sech2_half(0.0)), 1.0, abs_tol=1e-12)
    assert float(_sech2_half(8.0)) < 0.002
    assert float(_sech2_half(0.5)) > float(_sech2_half(2.0)) > float(_sech2_half(4.0))

    root = Path(__file__).resolve().parents[1]
    summary = run_pipeline(root, tmp_path / "irt_out", n_boot=20)
    assert summary["converged"] is True
    assert summary["n_pairs"] == 40
    assert summary["n_observations"] == 480
    assert len(summary["assays"]) == 6

    by_name = {r["assay"]: r for r in summary["assays"]}
    # Llama M/K sits in high-information regime; Qwen A/B RC collapses (<1%)
    assert by_name["Llama-3.1 (M/K) RC"]["boundary_info_retention"] > 0.85
    assert by_name["Llama-3.1 (M/K) SR"]["boundary_info_retention"] > 0.75
    assert by_name["Qwen2.5 (A/B) RC"]["boundary_info_retention"] < 0.01

    # Out-of-family LOFO transfer is significantly positive on both SR and RC
    assert summary["lofo"]["llama_sr_r"] > 0.50
    assert summary["lofo"]["llama_rc_r"] > 0.40

    # Discrimination-normalized +/-1.5 sigma latent shift collapses RC/SR gap near 1.0
    l15 = summary["causal_steering"]["llama_15sigma"]
    assert 0.80 <= l15["latent_ratio_2pl_rc_over_sr"] <= 1.15
    assert (tmp_path / "irt_out" / "fig_irt_psychometrics.png").exists()
    assert (tmp_path / "irt_out" / "irt_summary.json").exists()
    assert (tmp_path / "irt_out" / "irt_summary.md").exists()


def test_fit_joint_2pl_sign_flip_logit_invariance() -> None:
    """Forcing the negative-correlation orientation branch in fit_joint_2pl must preserve exact logits."""
    from scipy.special import expit
    from run_irt_psychometrics import fit_joint_2pl

    rng = np.random.default_rng(123)
    n_items, n_assays = 24, 4
    true_th = rng.normal(0.0, 1.0, size=n_items)
    true_a = np.array([1.2, 0.9, 1.5, 0.7])
    true_beta = np.array([0.1, -0.2, 0.3, -0.1])
    true_b = np.array([0.4, 0.2, 1.1, -0.3])

    eta_ab = true_th[:, None] * true_a[None, :] + true_beta[None, :] + true_b[None, :]
    eta_ba = true_th[:, None] * true_a[None, :] + true_beta[None, :] - true_b[None, :]
    p_obs = np.stack([expit(eta_ab), expit(eta_ba)], axis=-1)
    m_pos = 0.5 * (eta_ab + eta_ba)

    fit_pos = fit_joint_2pl(p_obs, m_pos, anchor_near_tie=False)
    fit_neg = fit_joint_2pl(p_obs, -m_pos, anchor_near_tie=False)

    for sign, fit in [(+1, fit_pos), (-1, fit_neg)]:
        rec_ab = fit["theta"][:, None] * fit["a"][None, :] + fit["beta"][None, :] + fit["b"][None, :]
        rec_ba = fit["theta"][:, None] * fit["a"][None, :] + fit["beta"][None, :] - fit["b"][None, :]
        assert np.allclose(rec_ab, eta_ab, atol=2e-2), f"eta_ab mismatch for sign={sign}"
        assert np.allclose(rec_ba, eta_ba, atol=2e-2), f"eta_ba mismatch for sign={sign}"

    p_pos = expit(fit_pos["theta"][:, None] * fit_pos["a"][None, :] + fit_pos["beta"][None, :] + fit_pos["b"][None, :])
    p_neg = expit(fit_neg["theta"][:, None] * fit_neg["a"][None, :] + fit_neg["beta"][None, :] + fit_neg["b"][None, :])
    assert np.allclose(p_pos, p_neg, atol=1e-3)
    assert float(np.corrcoef(fit_pos["theta"], fit_neg["theta"])[0, 1]) < -0.999


def test_active_conditioned_sae_enrichment_consistency() -> None:
    """Verify exact L19 Top-20 Jaccard active-pool enrichment (6.60x over N_active=184 vs 4,971x full-131k)."""
    k = 20
    inter = 11
    n_active = 184
    n_dict = 131072
    j_obs = inter / (2.0 * k - inter)
    exp_inter_act = (k * k) / n_active
    exp_j_act = exp_inter_act / (2.0 * k - exp_inter_act)
    enr_active = j_obs / exp_j_act

    exp_inter_full = (k * k) / n_dict
    exp_j_full = exp_inter_full / (2.0 * k - exp_inter_full)
    enr_full = j_obs / exp_j_full

    assert math.isclose(enr_active, 6.60, abs_tol=0.01)
    assert math.isclose(enr_full, 4971.0, abs_tol=2.0)

    root = Path(__file__).resolve().parents[1]
    summary_md = (root / "results_run_d" / "run_d_summary.md").read_text(encoding="utf-8")
    assert "6.60×" in summary_md
    assert "184" in summary_md

