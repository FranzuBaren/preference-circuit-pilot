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
