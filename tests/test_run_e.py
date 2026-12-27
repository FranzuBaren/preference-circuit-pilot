"""Offline CPU unit tests for Run E (Pre-Registered Falsification Strike)."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np

from run_e_falsification_strike import (
    NEUTRAL_SENTIMENT_PAIRS,
    build_preregistration_manifest,
    compute_active_conditioned_overlap,
    compute_prereg_sha256,
    format_matched_prefill_neutral_prompt,
    format_matched_rc_prompt,
    format_matched_sr_prompt,
    format_true_invert_sr_prompt,
    orthogonalize_unit_vector,
    sample_frequency_matched_random_features,
    validate_neutral_sentiment_pairs,
)


def test_neutral_sentiment_pairs_strict_invariants() -> None:
    assert len(NEUTRAL_SENTIMENT_PAIRS) == 20
    errs = validate_neutral_sentiment_pairs(NEUTRAL_SENTIMENT_PAIRS)
    assert errs == [], f"Neutral pair invariant violations: {errs}"


def test_matched_prefill_prompts_identical_ending_and_zero_taxonomic_negation() -> None:
    class DummyTok:
        chat_template = None

    p = NEUTRAL_SENTIMENT_PAIRS[0]
    for mode in ("mk", "pq"):
        sr = format_matched_sr_prompt(p.task_1, p.task_2, mode)
        rc = format_matched_rc_prompt(p.task_1, p.task_2, mode)
        inv = format_true_invert_sr_prompt(p.task_1, p.task_2, mode)
        neu = format_matched_prefill_neutral_prompt(DummyTok(), "Water boils at 100 C at sea level.")
        assert sr.endswith("\nSelection:")
        assert rc.endswith("\nSelection:")
        assert inv.endswith("\nSelection:")
        assert neu.endswith("\nSelection:")
        assert "LESS prefer" in inv
        for banned in ("mechanical", "clerical", "repetitive", "creative", "analytical"):
            assert banned not in inv.lower()


def test_gram_schmidt_orthogonalization_exact() -> None:
    rng = np.random.default_rng(42)
    v_sent = rng.normal(size=128)
    v_raw = 0.7 * v_sent + rng.normal(size=128)
    v_orth = orthogonalize_unit_vector(v_raw, v_sent)
    assert abs(float(np.linalg.norm(v_orth)) - 1.0) < 1e-6
    dot = float(np.dot(v_orth.astype(np.float64), v_sent / np.linalg.norm(v_sent)))
    assert abs(dot) < 1e-6


def test_frequency_matched_random_features_disjoint_and_weighted() -> None:
    counts = np.zeros(500, dtype=np.int32)
    counts[10:30] = 35  # high-frequency pool
    counts[100:300] = 1  # rare 1-hit pool
    target = [10, 11, 12, 13]
    excl = [14, 15]
    sampled = sample_frequency_matched_random_features(counts, target, excl, k=8, seed=7)
    assert len(sampled) == 8
    assert len(set(sampled)) == 8
    assert not (set(sampled) & (set(target) | set(excl)))
    # Most draws should come from the high-frequency pool matching median=35
    high_hits = sum(1 for x in sampled if counts[x] == 35)
    assert high_hits >= 5


def test_active_conditioned_overlap_no_zero_tie_break_or_131k_inflation() -> None:
    # 10,000 dims, only 100 active, only 5 positive in each (disjoint!)
    a = np.zeros(10_000, dtype=np.float64)
    b = np.zeros(10_000, dtype=np.float64)
    a[:50] = -1.0
    b[:50] = -1.0
    a[50:55] = np.linspace(0.5, 2.0, 5)
    b[55:60] = np.linspace(0.5, 2.0, 5)
    res = compute_active_conditioned_overlap(a, b, k_list=(10, 20))
    assert res["n_active_union"] == 60
    # Strict positive filter prevents trailing-zero tie-break false overlap
    assert res["topk_active"]["10"]["intersection"] == 0
    assert res["topk_active"]["20"]["intersection"] == 0
    assert res["topk_active"]["10"]["k_eff_a"] == 5
    assert res["topk_active"]["10"]["k_eff_b"] == 5


def test_preregistration_sha256_deterministic() -> None:
    m1 = build_preregistration_manifest()
    m2 = build_preregistration_manifest()
    h1 = compute_prereg_sha256(m1)
    h2 = compute_prereg_sha256(m2)
    assert h1 == h2 and len(h1) == 64


def test_run_e_module_parses_cleanly() -> None:
    src = (Path(__file__).resolve().parent.parent / "run_e_falsification_strike.py").read_text()
    ast.parse(src)


def test_run_e_saved_artifacts_match_prereg_sha256() -> None:
    import json

    run_e_dir = Path(__file__).resolve().parent.parent / "results_run_e"
    prereg = json.loads((run_e_dir / "prereg_run_e.json").read_text(encoding="utf-8"))
    expected_sha = compute_prereg_sha256(build_preregistration_manifest())
    assert prereg["sha256"] == expected_sha
    assert prereg["sha256"] == "432b7f2123a1acde0a1a6724eb53375ade44b206754f76a84845675ae64d5d49"

    e1 = json.loads((run_e_dir / "e1_confound6_matched_prefill.json").read_text(encoding="utf-8"))
    e2 = json.loads((run_e_dir / "e2_sentiment_and_negation.json").read_text(encoding="utf-8"))
    e3 = json.loads((run_e_dir / "e3_gemma2_9b_replication.json").read_text(encoding="utf-8"))

    # E1: Confound #6 confirmed under matched 'Selection:' prefill
    assert e1["layers"]["L19"]["overlap_matched_sr_vs_rc"]["pearson_r_active"] > 0.80
    assert abs(e1["layers"]["L15"]["saved_run_d2_retest_under_matched_prefill"]["sae_rc_only"]["eval_mk_last"]["rc_drop"]) < 0.03
    assert abs(e1["layers"]["L19"]["saved_run_d2_retest_under_matched_prefill"]["sae_rc_only"]["eval_mk_last"]["rc_drop"]) < 0.03

    # E2: True negation inverts SR sign cleanly; span-localized steering KL < 2.0x
    assert e2["steer_true_invert_contrast30"]["sr_swing_ci95"][1] < 0.0
    assert e2["steer_true_invert_neutral20"]["sr_swing_ci95"][1] < 0.0
    assert e2["span_localized_neutral_steering_kl"]["v_sent_pos_ratio_vs_ctrl"] < 2.0
    assert e2["span_localized_neutral_steering_kl"]["v_sent_neg_ratio_vs_ctrl"] < 2.0

    # E3: Gemma-2-9B-it (S=0.389) clears both KL gates < 2.0x, replicates AtP r > 0.90 & true negation
    assert e3["selected_peak_layer"]["passes_kl_2x"] is True
    assert e3["span_localized_neutral_steering_kl"]["pos_ratio_vs_ctrl"] < 2.0
    assert e3["span_localized_neutral_steering_kl"]["neg_ratio_vs_ctrl"] < 2.0
    assert e3["head_atp_overlap"]["pearson_r_active"] > 0.90
    assert e3["steer_true_invert_contrast30"]["sr_swing_ci95"][1] < 0.0

