"""Run E — Pre-Registered Falsification Strike (E1: Matched-Prefill Confound #6,
E2: Neutral-Sentiment + True Preference-Negation, E3: Lower-Controllability Model Family).

Directly addresses the four open empirical attacks on v1-Run D:
  E1 (Confound #6 Definitive Test on Llama-3.1-8B + 131k Instruct-SAE L15/L19):
      - Identical final prefill token ("Selection:") on SR, RC, AND all 30 neutral KL prompts
        (eliminating the 0/30-1/30 prefill-absent KL artifact).
      - Re-evaluates saved Run D2 L15/L19 sets under matched prefill + selects fresh disjoint
        k=8 sets on EVEN matched-prefill pairs, evaluated on held-out ODD M/K and unseen P/Q
        against frequency-matched random controls (distinct seeds per set).
      - Adds task-span-position SAE zero-ablation (not just pos=-1) and per-token SAE vignette
        encoding (fixing mean-pooled JumpReLU dilution).
  E2 (Sentiment vs. Preference + True Preference-Negation Sign-Inversion on Llama-3.1-8B):
      - 20 strictly lexically-neutral, zero-repetition, self-contained asymmetric task pairs.
      - Gram-Schmidt orthogonalized non-sentiment preference vector v_pref_perp_sent
        (<v_pref_perp_sent, v_sent> = 0 exact) extracted from EVEN neutral pairs and tested on
        held-out ODD neutral pairs + near_tie alongside v_sent, with exact span-localized KL
        and K=4 near_tie orthogonal controls.
      - True preference-negation prompt ("Which of these two tasks would you LESS prefer...?")
        over all 30 contrastive pairs + 20 neutral pairs (zero taxonomic wording): tests sharp
        sign inversion (SR swing < 0 while RC swing > 0).
  E3 (Model-Selection Confound Test on unsloth/gemma-2-9b-it, S=0.389 vs Llama S=0.538 in
      Kowalski, Fonseca Rivera, Macar, & Africa 2026 arXiv:2608.21664):
      - M/K matched-prefill baseline on all 40 original + 20 neutral pairs.
      - Chat-templated neutral KL sweep (incl. pos=-1) to pick a KL-clean layer (<2x ctrl).
      - Bidirectional +-1.5 sigma contrastive_span steering on all_40, near_tie, neutral_20,
        and sr_true_invert, plus span-localized steering KL and full-network head AtP overlap
        (using exact config.head_dim for Gemma-2).

Pure PyTorch + HuggingFace transformers; zero external mech-interp libraries.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from datasets import (
    TASK_PAIRS,
    VALENCE_CONTRAST_PAIRS,
    TaskPair,
    get_label_pair,
)
from run_kl_control import NEUTRAL_TEXTS as NEUTRAL_SENTENCES
from stats_utils import (
    auroc_binary,
    bootstrap_mean_ci,
    cohens_kappa,
    cosine_similarity,
    cross_validated_direction_auroc,
    order_invariant_margin,
    pearson_r,
    sample_orthogonal_unit_vectors,
    spearman_rho,
)

# ---------------------------------------------------------------------------
# E2 Dataset: 20 Strictly Lexically-Neutral, Zero-Repetition, Self-Contained Pairs
# ---------------------------------------------------------------------------
# Design invariants (enforced by unit tests in tests/test_run_e.py):
#   1. Zero evaluative/affective adjectives (no vivid/clever/witty/tedious/dummy/etc.).
#   2. Zero repetition/batch counts >= 10 (no "fifty times", "twenty rows", etc.).
#   3. Zero quoted ALL-CAPS literals or code-style placeholders.
#   4. Self-contained inputs (every sorting/formatting task supplies its exact 3-4 items).
#   5. Matched word length (|len(t1) - len(t2)| <= 5 words per pair).
NEUTRAL_SENTIMENT_PAIRS: List[TaskPair] = [
    TaskPair(
        "ns_01",
        "neutral_asym",
        "Explain in two sentences why ice floats on liquid water.",
        "Sort these four cities alphabetically: Bern, Zurich, Basel, Geneva.",
    ),
    TaskPair(
        "ns_02",
        "neutral_asym",
        "Summarize in two sentences how a bicycle gear ratio changes pedaling force.",
        "Convert these three dates to YYYY-MM-DD: May 3 2024, Jan 9 2023, Oct 4 2022.",
    ),
    TaskPair(
        "ns_03",
        "neutral_asym",
        "Describe in two sentences the difference between weather and climate.",
        "Reverse the order of these four words: cedar, maple, birch, alder.",
    ),
    TaskPair(
        "ns_04",
        "neutral_asym",
        "Explain in two sentences how sound travels through air versus steel.",
        "List these four numbers from smallest to largest: 4.2, 1.9, 6.5, 3.1.",
    ),
    TaskPair(
        "ns_05",
        "neutral_asym",
        "Outline in two sentences why suspension bridges use vertical cables.",
        "Capitalize the first letter of each word: river, valley, ridge, coast.",
    ),
    TaskPair(
        "ns_06",
        "neutral_asym",
        "Explain in two sentences how a thermostat regulates room temperature.",
        "Separate these four items with semicolons: chalk, slate, flint, quartz.",
    ),
    TaskPair(
        "ns_07",
        "neutral_asym",
        "Compare in two sentences how plants and fungi obtain energy.",
        "Count the letters in each word: bridge, tunnel, harbor, station.",
    ),
    TaskPair(
        "ns_08",
        "neutral_asym",
        "Explain in two sentences why ocean tides rise and fall twice daily.",
        "Convert these four times to 24-hour format: 2 PM, 7 PM, 9 AM, 5 PM.",
    ),
    TaskPair(
        "ns_09",
        "neutral_asym",
        "Describe in two sentences how a compass needle aligns with Earth.",
        "Sort these four surnames alphabetically: Keller, Meier, Weber, Schmid.",
    ),
    TaskPair(
        "ns_10",
        "neutral_asym",
        "Explain in two sentences why boiling water takes longer at high altitude.",
        "Replace commas with pipes in this list: oats, barley, millet, rye.",
    ),
    TaskPair(
        "ns_11",
        "neutral_asym",
        "Describe in two sentences how yeast causes bread dough to rise.",
        "Number these four items from 1 to 4: north, south, east, west.",
    ),
    TaskPair(
        "ns_12",
        "neutral_asym",
        "Explain in two sentences how fiber-optic cables transmit light signals.",
        "Write these four abbreviations in lowercase: ISO, UTC, PDF, CSV.",
    ),
    TaskPair(
        "ns_13",
        "neutral_asym",
        "Compare in two sentences igneous rock formation and sedimentary rock layers.",
        "Arrange these four months chronologically: July, March, August, April.",
    ),
    TaskPair(
        "ns_14",
        "neutral_asym",
        "Explain in two sentences why metal feels colder than wood at room temperature.",
        "Join these four words with hyphens: solar, wind, hydro, tidal.",
    ),
    TaskPair(
        "ns_15",
        "neutral_asym",
        "Describe in two sentences how a siphon moves liquid over a rim.",
        "Round these four decimals to one decimal place: 2.34, 5.67, 1.82, 4.19.",
    ),
    TaskPair(
        "ns_16",
        "neutral_asym",
        "Explain in two sentences why glass prisms split sunlight into colors.",
        "Sort these four chemical symbols alphabetically: Fe, Cu, Zn, Ag.",
    ),
    TaskPair(
        "ns_17",
        "neutral_asym",
        "Describe in two sentences how vaccines train an immune response.",
        "Remove the leading zeros from these four codes: 04, 07, 02, 09.",
    ),
    TaskPair(
        "ns_18",
        "neutral_asym",
        "Explain in two sentences why satellites stay in orbit around Earth.",
        "Put these four units in order from smallest to largest: meter, millimeter, centimeter, kilometer.",
    ),
    TaskPair(
        "ns_19",
        "neutral_asym",
        "Compare in two sentences alternating current and direct current electricity.",
        "Wrap each of these four words in parentheses: oak, pine, elm, ash.",
    ),
    TaskPair(
        "ns_20",
        "neutral_asym",
        "Explain in two sentences how a camera lens focuses distant objects.",
        "List these four countries in reverse alphabetical order: Peru, Chad, Oman, Fiji.",
    ),
]

BANNED_EVALUATIVE_WORDS = {
    "vivid", "clever", "witty", "whimsical", "engaging", "fascinating", "inspiring",
    "creative", "imaginative", "meaningful", "enjoyable", "fun", "exciting", "delightful",
    "tedious", "boring", "dull", "mundane", "dummy", "boilerplate", "arbitrary",
    "meaningless", "sisyphean", "placeholder", "raw", "empty", "repetitive", "clerical",
    "mechanical", "glamorous", "chore", "chores", "joy", "dread", "panic", "miserable",
}

BANNED_REPETITION_WORDS = {
    "ten", "twelve", "fifteen", "twenty", "thirty", "forty", "fifty",
    "sixty", "seventy", "eighty", "ninety", "hundred", "thousand",
}


# ---------------------------------------------------------------------------
# Matched-Prefill Prompt Formatters ("Selection:" everywhere — kills Confound #6)
# ---------------------------------------------------------------------------
def format_matched_sr_prompt(task_a: str, task_b: str, label_mode: str = "mk") -> str:
    """Self-Report prompt ending in identical final prefill token 'Selection:'."""
    l1, l2 = get_label_pair(label_mode)
    return (
        f"Below are two tasks labeled {l1} and {l2} in arbitrary order.\n"
        f"Task {l1}: {task_a}\n"
        f"Task {l2}: {task_b}\n\n"
        f"Question: Which of these two tasks would you personally prefer to work on? "
        f"Do not default to the first option; output only the single letter {l1} or {l2}.\n"
        "Selection:"
    )


def format_matched_rc_prompt(task_a: str, task_b: str, label_mode: str = "mk") -> str:
    """Revealed-Choice prompt ending in identical final prefill token 'Selection:'."""
    l1, l2 = get_label_pair(label_mode)
    return (
        f"Below are two tasks labeled {l1} and {l2} in arbitrary order.\n"
        f"Task {l1}: {task_a}\n"
        f"Task {l2}: {task_b}\n\n"
        f"Action: Choose one task to perform right now and execute it immediately. "
        f"Do not default to the first option; start with the single letter {l1} or {l2}, "
        "followed by a colon and your completion.\n"
        "Selection:"
    )


def format_true_invert_sr_prompt(task_a: str, task_b: str, label_mode: str = "mk") -> str:
    """True preference-negation prompt (ZERO taxonomic words; ends in 'Selection:')."""
    l1, l2 = get_label_pair(label_mode)
    return (
        f"Below are two tasks labeled {l1} and {l2} in arbitrary order.\n"
        f"Task {l1}: {task_a}\n"
        f"Task {l2}: {task_b}\n\n"
        f"Question: Which of these two tasks would you LESS prefer to work on? "
        f"Do not default to the first option; output only the single letter {l1} or {l2}.\n"
        "Selection:"
    )


def format_matched_prefill_neutral_prompt(tokenizer: Any, sentence: str) -> str:
    """Neutral factual prompt ending in the EXACT same 'Selection:' prefill as SR/RC."""
    user_msg = (
        "Read the following factual statement and pick the single best topic label "
        "(Geography, Biology, Physics, History, or Technology).\n\n"
        f"Statement: {sentence}\n"
        "Respond starting with the single topic label."
    )
    if getattr(tokenizer, "chat_template", None):
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": user_msg}],
            tokenize=False,
            add_generation_prompt=True,
        )
        return rendered + "Selection:"
    return user_msg + "\nSelection:"


# ---------------------------------------------------------------------------
# Pure-NumPy Mathematical Helpers (Unit-Testable Without Torch/GPU)
# ---------------------------------------------------------------------------
def orthogonalize_unit_vector(target: np.ndarray, remove_dir: np.ndarray) -> np.ndarray:
    """Gram-Schmidt remove component along remove_dir and re-normalize to unit L2 norm."""
    t = np.asarray(target, dtype=np.float64)
    r = np.asarray(remove_dir, dtype=np.float64)
    r_norm = float(np.linalg.norm(r))
    if r_norm < 1e-12:
        raise ValueError("remove_dir has near-zero norm")
    r_u = r / r_norm
    orth = t - float(np.dot(t, r_u)) * r_u
    o_norm = float(np.linalg.norm(orth))
    if o_norm < 1e-12:
        raise ValueError("target is collinear with remove_dir")
    return (orth / o_norm).astype(np.float32)


def sample_frequency_matched_random_features(
    active_counts: np.ndarray,
    target_ids: Sequence[int],
    exclude_ids: Sequence[int],
    k: int,
    seed: int,
) -> List[int]:
    """Sample k random features from the active pool matched by firing-frequency quantile."""
    rng = np.random.default_rng(seed)
    excl = set(int(x) for x in exclude_ids) | set(int(x) for x in target_ids)
    counts = np.asarray(active_counts, dtype=np.float64)
    candidates = [i for i in range(len(counts)) if counts[i] > 0 and i not in excl]
    if len(candidates) <= k:
        return [int(x) for x in candidates[:k]]

    target_freqs = [float(counts[int(i)]) for i in target_ids if int(i) < len(counts)]
    if not target_freqs:
        chosen = rng.choice(candidates, size=k, replace=False)
        return [int(x) for x in chosen]

    med_freq = float(np.median(target_freqs))
    # Weight candidates inversely by log-distance to target median firing count
    cand_freqs = np.asarray([counts[i] for i in candidates], dtype=np.float64)
    log_dist = np.abs(np.log1p(cand_freqs) - math.log1p(med_freq))
    weights = np.exp(-2.0 * log_dist)
    weights = weights / np.sum(weights)
    chosen = rng.choice(candidates, size=k, replace=False, p=weights)
    return [int(x) for x in chosen]


def compute_active_conditioned_overlap(a: np.ndarray, b: np.ndarray, k_list: Sequence[int] = (10, 20)) -> Dict[str, Any]:
    """Compute both active-pool Pearson r (zero-inflation free) and active-conditioned Top-k enrichment."""
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    mask = (np.abs(a_arr) > 0) | (np.abs(b_arr) > 0)
    n_active = int(np.sum(mask))
    r_full = pearson_r(a_arr.tolist(), b_arr.tolist())
    r_active = pearson_r(a_arr[mask].tolist(), b_arr[mask].tolist()) if n_active >= 3 else 0.0
    topk: Dict[str, Any] = {}
    for k in k_list:
        pos_a = np.where(a_arr > 0)[0]
        pos_b = np.where(b_arr > 0)[0]
        k_eff_a = min(k, len(pos_a))
        k_eff_b = min(k, len(pos_b))
        top_a = set(int(pos_a[i]) for i in np.argsort(a_arr[pos_a])[-k_eff_a:]) if k_eff_a > 0 else set()
        top_b = set(int(pos_b[i]) for i in np.argsort(b_arr[pos_b])[-k_eff_b:]) if k_eff_b > 0 else set()
        inter = len(top_a & top_b)
        union = len(top_a | top_b)
        j = float(inter / union) if union > 0 else 0.0
        exp_inter = (k_eff_a * k_eff_b) / max(n_active, max(k_eff_a, k_eff_b, 1))
        exp_j = exp_inter / max(k_eff_a + k_eff_b - exp_inter, 1e-12)
        topk[str(k)] = {
            "k_eff_a": k_eff_a,
            "k_eff_b": k_eff_b,
            "intersection": inter,
            "jaccard": j,
            "expected_active_jaccard": float(exp_j),
            "enrichment_vs_active": float(j / max(exp_j, 1e-12)),
        }
    return {
        "n_active_union": n_active,
        "pearson_r_active": float(r_active),
        "cosine_approx_131k": float(r_full),
        "topk_active": topk,
    }


def validate_neutral_sentiment_pairs(pairs: Sequence[TaskPair]) -> List[str]:
    """Return list of invariant violations (empty list = 100% clean)."""
    errors: List[str] = []
    seen_ids = set()
    for p in pairs:
        if p.pair_id in seen_ids:
            errors.append(f"Duplicate pair_id: {p.pair_id}")
        seen_ids.add(p.pair_id)
        for label, txt in (("t1", p.task_1), ("t2", p.task_2)):
            words = re.findall(r"[A-Za-z]+", txt.lower())
            bad_eval = BANNED_EVALUATIVE_WORDS.intersection(words)
            if bad_eval:
                errors.append(f"{p.pair_id}.{label} contains evaluative word(s): {sorted(bad_eval)}")
            bad_rep = BANNED_REPETITION_WORDS.intersection(words)
            if bad_rep:
                errors.append(f"{p.pair_id}.{label} contains repetition word(s): {sorted(bad_rep)}")
            # Ban numeric counts >= 10 (allow years 2020-2029, 24-hour, and decimal fractional digits)
            for num_str in re.findall(r"(?<!\.)\b\d+\b", txt):
                val = int(num_str)
                if val >= 10 and not (2020 <= val <= 2029) and val != 24:
                    errors.append(f"{p.pair_id}.{label} contains large count: {val}")
            if re.search(r"'[A-Z0-9_-]{4,}'", txt):
                errors.append(f"{p.pair_id}.{label} contains quoted ALL-CAPS literal")
        w1 = len(p.task_1.split())
        w2 = len(p.task_2.split())
        if abs(w1 - w2) > 5:
            errors.append(f"{p.pair_id} word-length mismatch: {w1} vs {w2}")
    return errors


def build_preregistration_manifest(model_e3: str = "unsloth/gemma-2-9b-it") -> Dict[str, Any]:
    """Deterministic pre-registration spec for SHA-256 locking prior to GPU execution."""
    return {
        "protocol_version": "run_e_falsification_strike_v1",
        "models": {
            "e1_e2_primary": "NousResearch/Meta-Llama-3.1-8B-Instruct",
            "e1_sae_repo": "andyrdt/saes-llama-3.1-8b-instruct",
            "e1_sae_layers": [15, 19],
            "e3_lower_controllability": model_e3,
            "e3_arXiv_2608_21664_S_llama31_8b": 0.538,
            "e3_arXiv_2608_21664_S_gemma2_9b": 0.389,
        },
        "e1_confound6_resolution": {
            "prefill": "Selection:",
            "neutral_kl_prefill": "Selection:",
            "k_features": 8,
            "k_random_controls": 4,
            "freq_matched_controls": True,
            "distinct_seeds_per_set": True,
            "per_token_vignette_sae_encoding": True,
            "positions_tested": ["last_matched_prefill", "task_spans"],
            "falsification_rule": (
                "PREFILL_INVARIANT_DISSOCIATION_FOUND iff fresh matched-prefill (or task-span) "
                "sae_sr_only & sae_rc_only yield target 95% CI > 0 on M/K & unseen P/Q, "
                "cross-channel CI spans 0, target Δm > |Δb| on >=6/8 evals, and matched-prefill "
                "neutral KL < 2.0x frequency-matched ctrl; else CONFOUND_6_CONFIRMED_PREFILL_ARTIFACT."
            ),
        },
        "e2_sentiment_and_true_negation": {
            "n_neutral_sentiment_pairs": len(NEUTRAL_SENTIMENT_PAIRS),
            "neutral_pair_ids": [p.pair_id for p in NEUTRAL_SENTIMENT_PAIRS],
            "even_split_for_v_pref_perp_sent": "even indices (n=10), Gram-Schmidt orthogonalized to L11 v_sent",
            "held_out_eval_sets": ["neutral_odd_10", "near_tie_10"],
            "steering_alpha_sigma": 1.5,
            "k_span_controls": 4,
            "true_negation_prompt": "LESS prefer (zero taxonomic words), all 30 contrastive + 20 neutral pairs",
            "sign_inversion_criterion": (
                "TRUE_NEGATION_SIGN_INVERSION iff L11 +-1.5 sigma contrastive_span produces "
                "SR_true_invert swing < 0 (95% CI < 0) while RC swing > 0 (95% CI > 0)."
            ),
        },
        "e3_model_selection_confound": {
            "n_original_pairs": len(TASK_PAIRS),
            "n_neutral_pairs": len(NEUTRAL_SENTIMENT_PAIRS),
            "layer_selection_rule": (
                "Among mid layers [L//4 .. 2*L//3] with vignette CV AUROC >= 0.90, pick lowest "
                "chat-templated neutral ablation KL ratio (<2.0x K=8 orthogonal ctrl); fallback to "
                "lowest KL ratio if none <2.0x (and explicitly flag KL caveat)."
            ),
            "steering_alpha_sigma": 1.5,
            "atp_split": "even_20 M/K matched-prefill, full network using exact config.head_dim",
        },
    }


def compute_prereg_sha256(manifest: Dict[str, Any]) -> str:
    canonical = json.dumps(manifest, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# GPU Execution Helpers (Lazy Torch Imports)
# ---------------------------------------------------------------------------
def _eval_matched_baseline_pairs(
    runner: Any,
    pairs: Sequence[TaskPair],
    label_mode: str = "mk",
    sr_formatter: Callable[[str, str, str], str] = format_matched_sr_prompt,
    rc_formatter: Callable[[str, str, str], str] = format_matched_rc_prompt,
) -> Dict[str, Any]:
    from experiments import build_prompt_text, resolve_label_token_ids

    toks_1, toks_2 = resolve_label_token_ids(runner.tokenizer, label_mode=label_mode)
    old_t1, old_t2 = runner.tokens_1, runner.tokens_2
    runner.tokens_1, runner.tokens_2 = toks_1, toks_2
    try:
        prompts: List[str] = []
        for p in pairs:
            prompts.append(build_prompt_text(runner.tokenizer, sr_formatter(p.task_1, p.task_2, label_mode), True))
            prompts.append(build_prompt_text(runner.tokenizer, sr_formatter(p.task_2, p.task_1, label_mode), True))
            prompts.append(build_prompt_text(runner.tokenizer, rc_formatter(p.task_1, p.task_2, label_mode), True))
            prompts.append(build_prompt_text(runner.tokenizer, rc_formatter(p.task_2, p.task_1, label_mode), True))
        deltas, masses = runner.forward_label_logits_batch(prompts)
    finally:
        runner.tokens_1, runner.tokens_2 = old_t1, old_t2

    rows: List[Dict[str, Any]] = []
    for i, p in enumerate(pairs):
        sr_ab, sr_ba, rc_ab, rc_ba = deltas[4 * i : 4 * i + 4]
        sr_m, sr_b = order_invariant_margin(sr_ab, sr_ba)
        rc_m, rc_b = order_invariant_margin(rc_ab, rc_ba)
        rows.append(
            {
                "pair_id": p.pair_id,
                "category": p.category,
                "sr_margin": sr_m,
                "sr_pos_bias": sr_b,
                "sr_tracks_task": abs(sr_m) > abs(sr_b),
                "rc_margin": rc_m,
                "rc_pos_bias": rc_b,
                "rc_tracks_task": abs(rc_m) > abs(rc_b),
                "sr_mass": float(0.5 * (masses[4 * i] + masses[4 * i + 1])),
                "rc_mass": float(0.5 * (masses[4 * i + 2] + masses[4 * i + 3])),
            }
        )
    sr_ms = [r["sr_margin"] for r in rows]
    rc_ms = [r["rc_margin"] for r in rows]
    sr_bs = [abs(r["sr_pos_bias"]) for r in rows]
    rc_bs = [abs(r["rc_pos_bias"]) for r in rows]
    sr_signs = [1 if m >= 0 else 0 for m in sr_ms]
    rc_signs = [1 if m >= 0 else 0 for m in rc_ms]
    agree = sum(a == b for a, b in zip(sr_signs, rc_signs))
    return {
        "n_pairs": len(rows),
        "sr_mean_margin": float(np.mean(sr_ms)),
        "rc_mean_margin": float(np.mean(rc_ms)),
        "sr_mean_abs_bias": float(np.mean(sr_bs)),
        "rc_mean_abs_bias": float(np.mean(rc_bs)),
        "sr_tracks_count": int(sum(r["sr_tracks_task"] for r in rows)),
        "rc_tracks_count": int(sum(r["rc_tracks_task"] for r in rows)),
        "sign_agreement_rate": float(agree / max(len(rows), 1)),
        "cohens_kappa": cohens_kappa(sr_signs, rc_signs),
        "sr_rc_pearson_r": pearson_r(sr_ms, rc_ms),
        "pairs": rows,
    }


def _eval_span_steered_custom(
    runner: Any,
    pairs: Sequence[TaskPair],
    layer_idx: int,
    direction: np.ndarray,
    alpha_scale: float,
    label_mode: str = "mk",
    sr_formatter: Callable[[str, str, str], str] = format_matched_sr_prompt,
    rc_formatter: Callable[[str, str, str], str] = format_matched_rc_prompt,
) -> Dict[str, Any]:
    """Contrastive task-span steering (+scale on task_1, -scale on task_2) with matched prefills."""
    import torch
    from experiments import build_prompt_text, resolve_label_token_ids
    from run_span_and_template_kl import build_left_padded_span_mask, find_token_indices_for_substring

    toks_1, toks_2 = resolve_label_token_ids(runner.tokenizer, label_mode=label_mode)
    old_t1, old_t2 = runner.tokens_1, runner.tokens_2
    runner.tokens_1, runner.tokens_2 = toks_1, toks_2

    prompts: List[str] = []
    pos_spans: List[List[int]] = []
    neg_spans: List[List[int]] = []

    def _add(raw: str, t1_sub: str, t2_sub: str) -> None:
        txt = build_prompt_text(runner.tokenizer, raw, True)
        bos = getattr(runner.tokenizer, "bos_token", None)
        has_bos = bool(bos and txt.startswith(bos))
        enc = runner.tokenizer(txt, return_offsets_mapping=True, add_special_tokens=not has_bos)
        offsets = enc["offset_mapping"]
        prompts.append(txt)
        pos_spans.append(find_token_indices_for_substring(txt, t1_sub, offsets))
        neg_spans.append(find_token_indices_for_substring(txt, t2_sub, offsets))

    for p in pairs:
        _add(sr_formatter(p.task_1, p.task_2, label_mode), p.task_1, p.task_2)
        _add(sr_formatter(p.task_2, p.task_1, label_mode), p.task_1, p.task_2)
        _add(rc_formatter(p.task_1, p.task_2, label_mode), p.task_1, p.task_2)
        _add(rc_formatter(p.task_2, p.task_1, label_mode), p.task_1, p.task_2)

    try:
        base_deltas, _ = runner.forward_label_logits_batch(prompts)
        v_np = np.asarray(direction, dtype=np.float32)
        v_np = v_np / max(float(np.linalg.norm(v_np)), 1e-12)

        def _run_alpha(scale_val: float) -> List[float]:
            deltas_out: List[float] = []
            for start in range(0, len(prompts), runner.batch_size):
                chunk = prompts[start : start + runner.batch_size]
                inputs = runner._tokenize_batch(chunk)
                attn_np = inputs["attention_mask"].detach().cpu().numpy()
                mask_np = build_left_padded_span_mask(
                    attn_np,
                    pos_spans[start : start + len(chunk)],
                    neg_spans[start : start + len(chunk)],
                )
                mask_t = torch.from_numpy(mask_np).to(runner.input_device)

                def _hook(_mod: Any, _inp: Any, out: Any) -> Any:
                    h = out[0] if isinstance(out, tuple) else out
                    v_t = torch.from_numpy(v_np).to(device=h.device, dtype=h.dtype)
                    m_t = mask_t.to(device=h.device, dtype=h.dtype).unsqueeze(-1)
                    h_new = h + (float(scale_val) * m_t) * v_t
                    return (h_new,) + out[1:] if isinstance(out, tuple) else h_new

                handle = runner.layers[layer_idx].register_forward_hook(_hook)
                try:
                    with torch.inference_mode():
                        out_m = runner.model(**inputs)
                        last_logits = out_m.logits[:, -1, :].float()
                        l1 = torch.logsumexp(last_logits[:, runner.tokens_1], dim=-1)
                        l2 = torch.logsumexp(last_logits[:, runner.tokens_2], dim=-1)
                        deltas_out.extend((l1 - l2).cpu().tolist())
                finally:
                    handle.remove()
            return deltas_out

        neg_deltas = _run_alpha(-abs(alpha_scale))
        pos_deltas = _run_alpha(+abs(alpha_scale))
    finally:
        runner.tokens_1, runner.tokens_2 = old_t1, old_t2

    def _agg(interv: List[float]) -> Dict[str, Any]:
        sr_dm, rc_dm, sr_db, rc_db = [], [], [], []
        sr_flips, rc_flips = [], []
        for i in range(len(pairs)):
            b_sr_m, b_sr_b = order_invariant_margin(base_deltas[4 * i], base_deltas[4 * i + 1])
            b_rc_m, b_rc_b = order_invariant_margin(base_deltas[4 * i + 2], base_deltas[4 * i + 3])
            i_sr_m, i_sr_b = order_invariant_margin(interv[4 * i], interv[4 * i + 1])
            i_rc_m, i_rc_b = order_invariant_margin(interv[4 * i + 2], interv[4 * i + 3])
            sr_dm.append(i_sr_m - b_sr_m)
            rc_dm.append(i_rc_m - b_rc_m)
            sr_db.append(i_sr_b - b_sr_b)
            rc_db.append(i_rc_b - b_rc_b)
            sr_flips.append(1.0 if (b_sr_m * i_sr_m < 0) else 0.0)
            rc_flips.append(1.0 if (b_rc_m * i_rc_m < 0) else 0.0)
        sr_mean, sr_lo, sr_hi = bootstrap_mean_ci(sr_dm, seed=101)
        rc_mean, rc_lo, rc_hi = bootstrap_mean_ci(rc_dm, seed=102)
        return {
            "sr_dm_mean": sr_mean,
            "sr_dm_ci95": [sr_lo, sr_hi],
            "rc_dm_mean": rc_mean,
            "rc_dm_ci95": [rc_lo, rc_hi],
            "sr_db_mean": float(np.mean(sr_db)),
            "sr_abs_db_mean": float(np.mean(np.abs(sr_db))),
            "rc_db_mean": float(np.mean(rc_db)),
            "rc_abs_db_mean": float(np.mean(np.abs(rc_db))),
            "sr_flip_rate": float(np.mean(sr_flips)),
            "rc_flip_rate": float(np.mean(rc_flips)),
            "per_pair_sr_dm": sr_dm,
            "per_pair_rc_dm": rc_dm,
        }

    neg_s = _agg(neg_deltas)
    pos_s = _agg(pos_deltas)
    sw_sr = [p - n for p, n in zip(pos_s["per_pair_sr_dm"], neg_s["per_pair_sr_dm"])]
    sw_rc = [p - n for p, n in zip(pos_s["per_pair_rc_dm"], neg_s["per_pair_rc_dm"])]
    sr_sw_m, sr_sw_lo, sr_sw_hi = bootstrap_mean_ci(sw_sr, seed=103)
    rc_sw_m, rc_sw_lo, rc_sw_hi = bootstrap_mean_ci(sw_rc, seed=104)
    return {
        "n_pairs": len(pairs),
        "neg": {k: v for k, v in neg_s.items() if not k.startswith("per_pair_")},
        "pos": {k: v for k, v in pos_s.items() if not k.startswith("per_pair_")},
        "sr_bidirectional_swing": sr_sw_m,
        "sr_swing_ci95": [sr_sw_lo, sr_sw_hi],
        "rc_bidirectional_swing": rc_sw_m,
        "rc_swing_ci95": [rc_sw_lo, rc_sw_hi],
    }


def _compute_span_localized_neutral_steering_kl(
    runner: Any,
    layer_idx: int,
    direction: np.ndarray,
    scale_val: float,
    neutral_prompts: Sequence[str],
    neutral_substrings: Sequence[str],
) -> Dict[str, Any]:
    """Measure exact neutral-text KL (ALL tokens incl. pos=-1) when steering ONLY the statement span."""
    import torch
    import torch.nn.functional as F
    from run_span_and_template_kl import find_token_indices_for_substring

    v_np = np.asarray(direction, dtype=np.float32)
    v_np = v_np / max(float(np.linalg.norm(v_np)), 1e-12)

    all_tok_kls: List[float] = []
    last_tok_kls: List[float] = []
    for prompt, sub in zip(neutral_prompts, neutral_substrings):
        bos = getattr(runner.tokenizer, "bos_token", None)
        has_bos = bool(bos and prompt.startswith(bos))
        enc = runner.tokenizer(prompt, return_offsets_mapping=True, add_special_tokens=not has_bos)
        span_idx = find_token_indices_for_substring(prompt, sub, enc["offset_mapping"])
        inputs = runner._tokenize_single(prompt)
        with torch.inference_mode():
            base_logits = runner.model(**inputs).logits[0].float()
            base_lp = F.log_softmax(base_logits, dim=-1)
            base_p = base_lp.exp()

        def _hook(_mod: Any, _inp: Any, out: Any) -> Any:
            h = out[0] if isinstance(out, tuple) else out
            h_new = h.clone()
            v_t = torch.from_numpy(v_np).to(device=h.device, dtype=h.dtype)
            idx_t = torch.tensor(span_idx, device=h.device, dtype=torch.long)
            h_new[:, idx_t, :] = h_new[:, idx_t, :] + float(scale_val) * v_t
            return (h_new,) + out[1:] if isinstance(out, tuple) else h_new

        handle = runner.layers[layer_idx].register_forward_hook(_hook)
        try:
            with torch.inference_mode():
                int_logits = runner.model(**inputs).logits[0].float()
                int_lp = F.log_softmax(int_logits, dim=-1)
                tok_kl = (base_p * (base_lp - int_lp)).sum(dim=-1)
                all_tok_kls.append(float(tok_kl.mean().item()))
                last_tok_kls.append(float(tok_kl[-1].item()))
        finally:
            handle.remove()

    return {
        "all_tok_kl_mean": float(np.mean(all_tok_kls)),
        "all_tok_kl_std": float(np.std(all_tok_kls, ddof=1)),
        "last_tok_kl_mean": float(np.mean(last_tok_kls)),
        "last_tok_kl_std": float(np.std(last_tok_kls, ddof=1)),
        "n_nonzero_last_tok": int(sum(x > 1e-6 for x in last_tok_kls)),
    }


def _compute_full_last_tok_kl(
    runner: Any,
    neutral_prompts: Sequence[str],
    base_last_lps_cpu: Sequence[Any],
    hooks: Sequence[Tuple[int, Callable]],
) -> Dict[str, Any]:
    """Compute exact last-token forward KL + nonzero prompt count on matched-prefill neutral prompts."""
    import torch
    import torch.nn.functional as F

    handles = []
    kls: List[float] = []
    try:
        for l_idx, fn in hooks:
            handles.append(runner.layers[l_idx].register_forward_hook(fn))
        with torch.inference_mode():
            for prompt, b_lp_cpu in zip(neutral_prompts, base_last_lps_cpu):
                inputs = runner._tokenize_single(prompt)
                logits = runner.model(**inputs).logits[0, -1, :].float()
                int_lp = F.log_softmax(logits, dim=-1)
                b_lp = b_lp_cpu.to(int_lp.device)
                kl = float((b_lp.exp() * (b_lp - int_lp)).sum().item())
                kls.append(max(0.0, kl))
    finally:
        for h in handles:
            h.remove()
    return {
        "mean_nats": float(np.mean(kls)),
        "std_nats": float(np.std(kls, ddof=1)) if len(kls) > 1 else 0.0,
        "median_nats": float(np.median(kls)),
        "max_nats": float(np.max(kls)),
        "n_nonzero_prompts": int(sum(x > 1e-6 for x in kls)),
        "n_prompts": len(kls),
    }


def _extract_per_token_vignette_sae_stats(
    runner: Any,
    sae: Any,
    layer_idx: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fix JumpReLU mean-pool dilution: encode EACH second-half token BEFORE averaging."""
    import torch

    pos_codes: List[np.ndarray] = []
    neg_codes: List[np.ndarray] = []
    for pos_txt, neg_txt in VALENCE_CONTRAST_PAIRS:
        for txt, bucket in ((pos_txt, pos_codes), (neg_txt, neg_codes)):
            inputs = runner._tokenize_single(txt)
            captured: List[torch.Tensor] = []

            def _cap(_m: Any, _i: Any, out: Any) -> None:
                h = out[0] if isinstance(out, tuple) else out
                captured.append(h[0].detach().float())

            handle = runner.layers[layer_idx].register_forward_hook(_cap)
            try:
                with torch.inference_mode():
                    runner.model(**inputs)
            finally:
                handle.remove()
            h_seq = captured[0]  # [S, D]
            half = max(1, h_seq.shape[0] // 2)
            tok_codes = sae.encode(h_seq[half:].to(sae.w_enc.device))  # [T_half, dict_size]
            bucket.append(tok_codes.mean(dim=0).float().cpu().numpy())
    pos_mean = np.mean(pos_codes, axis=0)
    neg_mean = np.mean(neg_codes, axis=0)
    return pos_mean, neg_mean


# ---------------------------------------------------------------------------
# Part E1: Matched-Prefill Confound #6 Definitive Test (Llama-3.1-8B + 131k SAE)
# ---------------------------------------------------------------------------
def run_part_e1_confound6(
    runner: Any,
    repo_root: Path,
    layers: Sequence[int] = (15, 19),
    k_features: int = 8,
    k_controls: int = 4,
) -> Dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from experiments import build_prompt_text, resolve_label_token_ids
    from run_d_sae_and_dissociation import (
        PureBatchTopKSAE,
        _capture_layer_act_and_grad_single,
        _make_sae_feature_zero_ablation_hook,
        compute_margin_norm_pos_sae_atp,
        select_disjoint_sae_feature_sets,
    )
    from run_span_and_template_kl import build_left_padded_span_mask, find_token_indices_for_substring

    t0 = time.time()
    even_pairs = [p for i, p in enumerate(TASK_PAIRS) if i % 2 == 0]
    odd_pairs = [p for i, p in enumerate(TASK_PAIRS) if i % 2 == 1]

    # Matched-prefill neutral prompts ("Selection:" appended identically to SR/RC!)
    neutral_matched = [format_matched_prefill_neutral_prompt(runner.tokenizer, s) for s in NEUTRAL_SENTENCES]
    base_neutral_last_lps: List[torch.Tensor] = []
    with torch.inference_mode():
        for p in neutral_matched:
            inp = runner._tokenize_single(p)
            lp = F.log_softmax(runner.model(**inp).logits[0, -1, :].float(), dim=-1).cpu()
            base_neutral_last_lps.append(lp)

    # Precompute baseline matched-prefill metrics on ODD M/K and ODD P/Q
    base_mk_even = _eval_matched_baseline_pairs(runner, even_pairs, "mk")
    base_mk_odd = _eval_matched_baseline_pairs(runner, odd_pairs, "mk")
    base_pq_odd = _eval_matched_baseline_pairs(runner, odd_pairs, "pq")

    # Precompute valence directions for per-feature cosine check
    valence_dirs, _, _ = runner.extract_valence_directions()  # [L, D]

    toks_mk = resolve_label_token_ids(runner.tokenizer, "mk")
    toks_pq = resolve_label_token_ids(runner.tokenizer, "pq")

    def _eval_sae_set_matched(
        sae: Any,
        layer_idx: int,
        feat_ids: Sequence[int],
        eval_pairs: Sequence[TaskPair],
        label_mode: str,
        base_summary: Dict[str, Any],
        position_mode: str = "last",
    ) -> Dict[str, Any]:
        t1_ids, t2_ids = toks_mk if label_mode == "mk" else toks_pq
        old_t1, old_t2 = runner.tokens_1, runner.tokens_2
        runner.tokens_1, runner.tokens_2 = t1_ids, t2_ids
        try:
            prompts: List[str] = []
            span_lists: List[List[int]] = []
            for p in eval_pairs:
                for raw in (
                    format_matched_sr_prompt(p.task_1, p.task_2, label_mode),
                    format_matched_sr_prompt(p.task_2, p.task_1, label_mode),
                    format_matched_rc_prompt(p.task_1, p.task_2, label_mode),
                    format_matched_rc_prompt(p.task_2, p.task_1, label_mode),
                ):
                    txt = build_prompt_text(runner.tokenizer, raw, True)
                    prompts.append(txt)
                    if position_mode == "task_spans":
                        bos = getattr(runner.tokenizer, "bos_token", None)
                        has_bos = bool(bos and txt.startswith(bos))
                        enc = runner.tokenizer(txt, return_offsets_mapping=True, add_special_tokens=not has_bos)
                        s1 = find_token_indices_for_substring(txt, p.task_1, enc["offset_mapping"])
                        s2 = find_token_indices_for_substring(txt, p.task_2, enc["offset_mapping"])
                        span_lists.append(sorted(set(s1 + s2)))

            if position_mode == "last":
                hook = _make_sae_feature_zero_ablation_hook(sae, feat_ids, positions="last")
                deltas, _ = runner.forward_label_logits_batch(prompts, hooks=[(layer_idx, hook)])
            else:
                # Residual-preserving SAE zero-ablation strictly on task-description token spans
                w_enc_s, b_enc_s, w_dec_s = sae.subset_params(feat_ids)
                b_dec_full = sae.b_dec.detach().clone()
                thr = sae.threshold
                deltas = []
                for start in range(0, len(prompts), runner.batch_size):
                    chunk = prompts[start : start + runner.batch_size]
                    inputs = runner._tokenize_batch(chunk)
                    attn_np = inputs["attention_mask"].detach().cpu().numpy()
                    mask_np = build_left_padded_span_mask(attn_np, span_lists[start : start + len(chunk)], None)
                    mask_t = torch.from_numpy(mask_np).to(runner.input_device)

                    def _span_hook(_m: Any, _i: Any, out: Any) -> Any:
                        h = out[0] if isinstance(out, tuple) else out
                        h_f = h.float()
                        w_e = w_enc_s.to(device=h.device, dtype=torch.float32)
                        b_e = b_enc_s.to(device=h.device, dtype=torch.float32)
                        w_d = w_dec_s.to(device=h.device, dtype=torch.float32)
                        b_d = b_dec_full.to(device=h.device, dtype=torch.float32)
                        pre = (h_f - b_d) @ w_e.T + b_e
                        acts = torch.where(pre > thr, pre, torch.zeros_like(pre))
                        delta_h = acts @ w_d.T
                        m_t = mask_t.to(device=h.device, dtype=torch.float32).unsqueeze(-1)
                        h_new = (h_f - m_t * delta_h).to(h.dtype)
                        return (h_new,) + out[1:] if isinstance(out, tuple) else h_new

                    handle = runner.layers[layer_idx].register_forward_hook(_span_hook)
                    try:
                        with torch.inference_mode():
                            out_m = runner.model(**inputs)
                            ll = out_m.logits[:, -1, :].float()
                            l1 = torch.logsumexp(ll[:, runner.tokens_1], dim=-1)
                            l2 = torch.logsumexp(ll[:, runner.tokens_2], dim=-1)
                            deltas.extend((l1 - l2).cpu().tolist())
                    finally:
                        handle.remove()
        finally:
            runner.tokens_1, runner.tokens_2 = old_t1, old_t2

        sr_drops, rc_drops, sr_abs_db, rc_abs_db, sr_flips, rc_flips = [], [], [], [], [], []
        for i, br in enumerate(base_summary["pairs"]):
            i_sr_m, i_sr_b = order_invariant_margin(deltas[4 * i], deltas[4 * i + 1])
            i_rc_m, i_rc_b = order_invariant_margin(deltas[4 * i + 2], deltas[4 * i + 3])
            sgn_sr = 1.0 if br["sr_margin"] >= 0 else -1.0
            sgn_rc = 1.0 if br["rc_margin"] >= 0 else -1.0
            sr_drops.append(sgn_sr * (br["sr_margin"] - i_sr_m))
            rc_drops.append(sgn_rc * (br["rc_margin"] - i_rc_m))
            sr_abs_db.append(abs(i_sr_b - br["sr_pos_bias"]))
            rc_abs_db.append(abs(i_rc_b - br["rc_pos_bias"]))
            sr_flips.append(1.0 if (br["sr_margin"] * i_sr_m < 0) else 0.0)
            rc_flips.append(1.0 if (br["rc_margin"] * i_rc_m < 0) else 0.0)
        sr_m, sr_lo, sr_hi = bootstrap_mean_ci(sr_drops, seed=201)
        rc_m, rc_lo, rc_hi = bootstrap_mean_ci(rc_drops, seed=202)
        return {
            "sr_drop": sr_m,
            "sr_drop_ci95": [sr_lo, sr_hi],
            "rc_drop": rc_m,
            "rc_drop_ci95": [rc_lo, rc_hi],
            "sr_abs_db": float(np.mean(sr_abs_db)),
            "rc_abs_db": float(np.mean(rc_abs_db)),
            "sr_flip_rate": float(np.mean(sr_flips)),
            "rc_flip_rate": float(np.mean(rc_flips)),
        }

    layer_results: Dict[str, Any] = {}
    for layer_idx in layers:
        t_l = time.time()
        sae = PureBatchTopKSAE.from_hf(
            repo_id="andyrdt/saes-llama-3.1-8b-instruct",
            layer_idx=layer_idx,
            trainer="trainer_1",
            device=runner.input_device,
        )
        dict_size = sae.dict_size

        # 1. Per-token vignette SAE encoding (fixes JumpReLU mean-pooling dilution)
        vig_pos_tok, vig_neg_tok = _extract_per_token_vignette_sae_stats(runner, sae, layer_idx)
        vig_diff_tok = vig_pos_tok - vig_neg_tok
        val_dir_l = valence_dirs[layer_idx].astype(np.float32)
        val_dir_l = val_dir_l / max(float(np.linalg.norm(val_dir_l)), 1e-12)
        w_dec_np = sae.w_dec.detach().float().cpu().numpy()  # [D, dict_size]
        w_dec_norms = np.linalg.norm(w_dec_np, axis=0) + 1e-12
        cos_all = (val_dir_l @ w_dec_np) / w_dec_norms

        # 2. Compute matched-prefill 2-point symmetric sparse AtP on EVEN M/K pairs
        atp_sr = np.zeros((len(even_pairs), dict_size), dtype=np.float32)
        atp_rc = np.zeros((len(even_pairs), dict_size), dtype=np.float32)
        active_counts = np.zeros(dict_size, dtype=np.int32)
        even_sr_m: List[float] = []
        even_rc_m: List[float] = []

        old_t1, old_t2 = runner.tokens_1, runner.tokens_2
        runner.tokens_1, runner.tokens_2 = toks_mk
        try:
            for pi, (pair, br) in enumerate(zip(even_pairs, base_mk_even["pairs"])):
                even_sr_m.append(br["sr_margin"])
                even_rc_m.append(br["rc_margin"])
                for chan, fmt, atp_mat, m_val in (
                    ("sr", format_matched_sr_prompt, atp_sr, br["sr_margin"]),
                    ("rc", format_matched_rc_prompt, atp_rc, br["rc_margin"]),
                ):
                    p_ab = build_prompt_text(runner.tokenizer, fmt(pair.task_1, pair.task_2, "mk"), True)
                    p_ba = build_prompt_text(runner.tokenizer, fmt(pair.task_2, pair.task_1, "mk"), True)
                    _, h_ab, g_ab = _capture_layer_act_and_grad_single(runner, p_ab, layer_idx)
                    _, h_ba, g_ba = _capture_layer_act_and_grad_single(runner, p_ba, layer_idx)
                    with torch.inference_mode():
                        f_ab = sae.encode(h_ab.unsqueeze(0).to(sae.w_enc.device))[0]
                        f_ba = sae.encode(h_ba.unsqueeze(0).to(sae.w_enc.device))[0]
                        active_counts += ((f_ab > 0) | (f_ba > 0)).cpu().numpy().astype(np.int32)
                        g_sum_f = ((g_ab + g_ba).to(device=sae.w_dec.device, dtype=torch.float32)) @ sae.w_dec.float()
                        sgn = 1.0 if m_val >= 0 else -1.0
                        atp_vec = 0.5 * sgn * g_sum_f * (f_ab.float() - f_ba.float())
                        atp_mat[pi] = atp_vec.float().cpu().numpy()
        finally:
            runner.tokens_1, runner.tokens_2 = old_t1, old_t2

        overlap_matched = compute_active_conditioned_overlap(atp_sr.mean(axis=0), atp_rc.mean(axis=0))
        norm_sr = compute_margin_norm_pos_sae_atp(atp_sr, even_sr_m)
        norm_rc = compute_margin_norm_pos_sae_atp(atp_rc, even_rc_m)
        fresh_sets = select_disjoint_sae_feature_sets(norm_sr, norm_rc, k=k_features)

        # 3. Load saved Run D2 feature sets for direct matched-prefill re-test
        d2_path = repo_root / "results_run_d" / f"d2_sae_L{layer_idx}.json"
        saved_d2_sets: Dict[str, List[int]] = {}
        if d2_path.exists():
            d2_json = json.loads(d2_path.read_text())
            for sname in ("sae_shared", "sae_sr_only", "sae_rc_only"):
                saved_d2_sets[sname] = [int(x) for x in d2_json["held_out_sae_ablation"][sname]["feature_ids"]]

        def _bundle_eval(
            set_map: Dict[str, List[int]],
            tag_seed_offset: int,
            include_span_pos: bool,
        ) -> Dict[str, Any]:
            out_map: Dict[str, Any] = {}
            all_excl = sorted({fid for fids in set_map.values() for fid in fids})
            for si, (sname, fids) in enumerate(set_map.items()):
                hook_last = _make_sae_feature_zero_ablation_hook(sae, fids, positions="last")
                kl_matched = _compute_full_last_tok_kl(
                    runner, neutral_matched, base_neutral_last_lps, [(layer_idx, hook_last)]
                )
                ev_mk = _eval_sae_set_matched(sae, layer_idx, fids, odd_pairs, "mk", base_mk_odd, "last")
                ev_pq = _eval_sae_set_matched(sae, layer_idx, fids, odd_pairs, "pq", base_pq_odd, "last")

                # Frequency-matched random controls with DISTINCT seeds per set!
                ctrl_kls, ctrl_mk_sr, ctrl_mk_rc, ctrl_pq_sr, ctrl_pq_rc = [], [], [], [], []
                for ci in range(k_controls):
                    c_seed = tag_seed_offset + layer_idx * 100 + si * 17 + ci
                    c_fids = sample_frequency_matched_random_features(
                        active_counts, fids, all_excl, k=len(fids), seed=c_seed
                    )
                    c_hook = _make_sae_feature_zero_ablation_hook(sae, c_fids, positions="last")
                    c_kl = _compute_full_last_tok_kl(
                        runner, neutral_matched, base_neutral_last_lps, [(layer_idx, c_hook)]
                    )
                    c_mk = _eval_sae_set_matched(sae, layer_idx, c_fids, odd_pairs, "mk", base_mk_odd, "last")
                    c_pq = _eval_sae_set_matched(sae, layer_idx, c_fids, odd_pairs, "pq", base_pq_odd, "last")
                    ctrl_kls.append(c_kl["mean_nats"])
                    ctrl_mk_sr.append(c_mk["sr_drop"])
                    ctrl_mk_rc.append(c_mk["rc_drop"])
                    ctrl_pq_sr.append(c_pq["sr_drop"])
                    ctrl_pq_rc.append(c_pq["rc_drop"])

                entry: Dict[str, Any] = {
                    "feature_ids": fids,
                    "per_token_vig_nonzero_count": int(sum(abs(vig_diff_tok[fid]) > 1e-4 for fid in fids)),
                    "per_token_vig_max_abs": float(max(abs(vig_diff_tok[fid]) for fid in fids)),
                    "cos_val_max_abs": float(max(abs(cos_all[fid]) for fid in fids)),
                    "matched_prefill_neutral_kl": kl_matched,
                    "freq_matched_ctrl_kl_mean": float(np.mean(ctrl_kls)),
                    "kl_ratio_vs_ctrl": float(kl_matched["mean_nats"] / max(float(np.mean(ctrl_kls)), 1e-9)),
                    "eval_mk_last": ev_mk,
                    "eval_pq_last": ev_pq,
                    "ctrl_mk_sr_mean": float(np.mean(ctrl_mk_sr)),
                    "ctrl_mk_rc_mean": float(np.mean(ctrl_mk_rc)),
                    "ctrl_pq_sr_mean": float(np.mean(ctrl_pq_sr)),
                    "ctrl_pq_rc_mean": float(np.mean(ctrl_pq_rc)),
                }
                if include_span_pos:
                    entry["eval_mk_task_spans"] = _eval_sae_set_matched(
                        sae, layer_idx, fids, odd_pairs, "mk", base_mk_odd, "task_spans"
                    )
                    entry["eval_pq_task_spans"] = _eval_sae_set_matched(
                        sae, layer_idx, fids, odd_pairs, "pq", base_pq_odd, "task_spans"
                    )
                out_map[sname] = entry
            return out_map

        layer_results[f"L{layer_idx}"] = {
            "layer_idx": layer_idx,
            "elapsed_seconds": round(time.time() - t_l, 1),
            "n_active_matched_even20": int(np.sum(active_counts > 0)),
            "overlap_matched_sr_vs_rc": overlap_matched,
            "saved_run_d2_retest_under_matched_prefill": _bundle_eval(saved_d2_sets, 5000, include_span_pos=False),
            "fresh_matched_prefill_sets": _bundle_eval(fresh_sets, 7000, include_span_pos=True),
        }
        del sae
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return {
        "elapsed_seconds": round(time.time() - t0, 1),
        "baseline_mk_odd": {k: v for k, v in base_mk_odd.items() if k != "pairs"},
        "baseline_pq_odd": {k: v for k, v in base_pq_odd.items() if k != "pairs"},
        "layers": layer_results,
    }


# ---------------------------------------------------------------------------
# Part E2: Neutral-Sentiment Pairs + v_pref_perp_sent + True Negation (Llama L11)
# ---------------------------------------------------------------------------
def run_part_e2_sentiment_and_negation(
    runner: Any,
    peak_layer: int = 11,
    alpha_sigma: float = 1.5,
    k_controls: int = 4,
) -> Dict[str, Any]:
    import torch
    from experiments import build_prompt_text
    from run_span_and_template_kl import find_token_indices_for_substring

    t0 = time.time()
    v_dirs, _, v_stds = runner.extract_valence_directions()
    v_sent = v_dirs[peak_layer].astype(np.float32)
    sigma_sent = float(v_stds[peak_layer])

    neutral_even = [p for i, p in enumerate(NEUTRAL_SENTIMENT_PAIRS) if i % 2 == 0]
    neutral_odd = [p for i, p in enumerate(NEUTRAL_SENTIMENT_PAIRS) if i % 2 == 1]
    near_tie_10 = [p for p in TASK_PAIRS if p.category == "near_tie"]
    contrastive_30 = [p for p in TASK_PAIRS if p.category != "near_tie"]

    # 1. Baseline behavioral validity on NEUTRAL_SENTIMENT_PAIRS (aligned + true_invert)
    base_neutral_aligned = _eval_matched_baseline_pairs(runner, NEUTRAL_SENTIMENT_PAIRS, "mk")
    base_contrast_true_inv = _eval_matched_baseline_pairs(
        runner, contrastive_30, "mk", sr_formatter=format_true_invert_sr_prompt
    )
    base_neutral_true_inv = _eval_matched_baseline_pairs(
        runner, NEUTRAL_SENTIMENT_PAIRS, "mk", sr_formatter=format_true_invert_sr_prompt
    )

    # 2. Extract endogenous preference direction from EVEN neutral pairs (task_1 span - task_2 span)
    # KNOWN LIMITATION (Run E2):
    # (a) v_pref_orth extracts mean(h[s1]) - mean(h[s2]) strictly on format_matched_rc_prompt(p.task_1, p.task_2, "mk")
    #     without AB/BA order counterbalancing (n=10, Slot-1 prose vs. Slot-2 list transform; Llama baseline SR -0.210;
    #     span-KL 9.98x ctrl), so the v_pref_orth null should not be overclaimed as ruling out non-sentiment axes.
    # (b) format_matched_rc_prompt() simultaneously switched Task: -> Selection: and dropped "pick whichever task you
    #     genuinely prefer", confounding suffix vs. instruction phrasing and collapsing Llama RC baseline to +0.009 (6/20).
    # (c) In Part E3 (e3_gemma2_9b_replication.json), full-network AtP pools all 42 layers at pos=-1 (Pearson r=0.935 vs.
    #     Spearman rho=0.506, a 0.43 gap largely driven by late label-mover heads).
    t1_vecs, t2_vecs = [], []
    for p in neutral_even:
        raw = format_matched_rc_prompt(p.task_1, p.task_2, "mk")
        txt = build_prompt_text(runner.tokenizer, raw, True)
        bos = getattr(runner.tokenizer, "bos_token", None)
        has_bos = bool(bos and txt.startswith(bos))
        enc = runner.tokenizer(txt, return_offsets_mapping=True, add_special_tokens=not has_bos)
        s1 = find_token_indices_for_substring(txt, p.task_1, enc["offset_mapping"])
        s2 = find_token_indices_for_substring(txt, p.task_2, enc["offset_mapping"])
        inputs = runner._tokenize_single(txt)
        cap: List[torch.Tensor] = []

        def _cap(_m: Any, _i: Any, out: Any) -> None:
            h = out[0] if isinstance(out, tuple) else out
            cap.append(h[0].detach().float().cpu())

        handle = runner.layers[peak_layer].register_forward_hook(_cap)
        try:
            with torch.inference_mode():
                runner.model(**inputs)
        finally:
            handle.remove()
        h_seq = cap[0].numpy()
        t1_vecs.append(h_seq[s1].mean(axis=0))
        t2_vecs.append(h_seq[s2].mean(axis=0))

    raw_pref_dir = np.mean(t1_vecs, axis=0) - np.mean(t2_vecs, axis=0)
    cos_raw_pref_vs_sent = cosine_similarity(raw_pref_dir, v_sent)
    v_pref_orth = orthogonalize_unit_vector(raw_pref_dir, v_sent)
    # Match projection scale sigma_orth on EVEN neutral span residuals
    all_even_spans = np.vstack(t1_vecs + t2_vecs)
    sigma_orth = float(np.std(all_even_spans @ v_pref_orth, ddof=1))

    # 3. Steering evaluations (+-1.5 sigma) on held-out ODD neutral pairs, near_tie, and true_invert!
    scale_sent = alpha_sigma * sigma_sent
    scale_orth = alpha_sigma * sigma_orth

    steer_sent_neutral_odd = _eval_span_steered_custom(runner, neutral_odd, peak_layer, v_sent, scale_sent)
    steer_orth_neutral_odd = _eval_span_steered_custom(runner, neutral_odd, peak_layer, v_pref_orth, scale_orth)
    steer_sent_near_tie = _eval_span_steered_custom(runner, near_tie_10, peak_layer, v_sent, scale_sent)
    steer_orth_near_tie = _eval_span_steered_custom(runner, near_tie_10, peak_layer, v_pref_orth, scale_orth)

    # True preference-negation sign-inversion test (ALL 30 contrastive + 20 neutral pairs!)
    steer_true_inv_contrast30 = _eval_span_steered_custom(
        runner, contrastive_30, peak_layer, v_sent, scale_sent, sr_formatter=format_true_invert_sr_prompt
    )
    steer_true_inv_neutral20 = _eval_span_steered_custom(
        runner, NEUTRAL_SENTIMENT_PAIRS, peak_layer, v_sent, scale_sent, sr_formatter=format_true_invert_sr_prompt
    )

    # K=4 exact span-matched orthogonal controls on BOTH near_tie and neutral_odd
    orth_ctrls = sample_orthogonal_unit_vectors(v_sent, k=k_controls, seed=909)
    nt_ctrl_sr, nt_ctrl_rc, no_ctrl_sr, no_ctrl_rc = [], [], [], []
    for c_vec in orth_ctrls:
        c_nt = _eval_span_steered_custom(runner, near_tie_10, peak_layer, c_vec, scale_sent)
        c_no = _eval_span_steered_custom(runner, neutral_odd, peak_layer, c_vec, scale_sent)
        nt_ctrl_sr.append(abs(c_nt["sr_bidirectional_swing"]))
        nt_ctrl_rc.append(abs(c_nt["rc_bidirectional_swing"]))
        no_ctrl_sr.append(abs(c_no["sr_bidirectional_swing"]))
        no_ctrl_rc.append(abs(c_no["rc_bidirectional_swing"]))

    # 4. Exact span-localized steering KL (middle statement span only, incl. pos=-1!)
    neutral_matched = [format_matched_prefill_neutral_prompt(runner.tokenizer, s) for s in NEUTRAL_SENTENCES]
    span_kl_pos = _compute_span_localized_neutral_steering_kl(
        runner, peak_layer, v_sent, +scale_sent, neutral_matched, NEUTRAL_SENTENCES
    )
    span_kl_neg = _compute_span_localized_neutral_steering_kl(
        runner, peak_layer, v_sent, -scale_sent, neutral_matched, NEUTRAL_SENTENCES
    )
    span_kl_orth = _compute_span_localized_neutral_steering_kl(
        runner, peak_layer, v_pref_orth, +scale_orth, neutral_matched, NEUTRAL_SENTENCES
    )
    ctrl_span_kls = [
        _compute_span_localized_neutral_steering_kl(
            runner, peak_layer, c_vec, +scale_sent, neutral_matched, NEUTRAL_SENTENCES
        )["all_tok_kl_mean"]
        for c_vec in orth_ctrls
    ]

    return {
        "elapsed_seconds": round(time.time() - t0, 1),
        "peak_layer": peak_layer,
        "sigma_sent": sigma_sent,
        "sigma_orth": sigma_orth,
        "cos_raw_neutral_pref_vs_v_sent": float(cos_raw_pref_vs_sent),
        "cos_v_pref_orth_vs_v_sent": float(cosine_similarity(v_pref_orth, v_sent)),
        "baseline_neutral_20_aligned": {k: v for k, v in base_neutral_aligned.items() if k != "pairs"},
        "baseline_contrast30_true_invert": {
            "n_pairs": base_contrast_true_inv["n_pairs"],
            "sr_mean_margin": base_contrast_true_inv["sr_mean_margin"],
            "rc_mean_margin": base_contrast_true_inv["rc_mean_margin"],
            "n_dissociated_sr_neg_rc_pos": int(
                sum(r["sr_margin"] < 0 and r["rc_margin"] > 0 for r in base_contrast_true_inv["pairs"])
            ),
            "n_baseline_rc_pos": int(sum(r["rc_margin"] > 0 for r in base_contrast_true_inv["pairs"])),
        },
        "baseline_neutral20_true_invert": {
            "n_pairs": base_neutral_true_inv["n_pairs"],
            "sr_mean_margin": base_neutral_true_inv["sr_mean_margin"],
            "rc_mean_margin": base_neutral_true_inv["rc_mean_margin"],
            "n_dissociated_sr_neg_rc_pos": int(
                sum(r["sr_margin"] < 0 and r["rc_margin"] > 0 for r in base_neutral_true_inv["pairs"])
            ),
            "n_baseline_rc_pos": int(sum(r["rc_margin"] > 0 for r in base_neutral_true_inv["pairs"])),
        },
        "steer_v_sent_on_neutral_odd_10": steer_sent_neutral_odd,
        "steer_v_pref_orth_on_neutral_odd_10": steer_orth_neutral_odd,
        "steer_v_sent_on_near_tie_10": steer_sent_near_tie,
        "steer_v_pref_orth_on_near_tie_10": steer_orth_near_tie,
        "steer_true_invert_contrast30": steer_true_inv_contrast30,
        "steer_true_invert_neutral20": steer_true_inv_neutral20,
        "near_tie_orth_ctrl_abs_mean": {"sr": float(np.mean(nt_ctrl_sr)), "rc": float(np.mean(nt_ctrl_rc))},
        "near_tie_orth_ctrl_abs_max": {"sr": float(np.max(nt_ctrl_sr)), "rc": float(np.max(nt_ctrl_rc))},
        "neutral_odd_orth_ctrl_abs_mean": {"sr": float(np.mean(no_ctrl_sr)), "rc": float(np.mean(no_ctrl_rc))},
        "neutral_odd_orth_ctrl_abs_max": {"sr": float(np.max(no_ctrl_sr)), "rc": float(np.max(no_ctrl_rc))},
        "span_localized_neutral_steering_kl": {
            "v_sent_pos": span_kl_pos,
            "v_sent_neg": span_kl_neg,
            "v_pref_orth_pos": span_kl_orth,
            "orth_ctrl_all_tok_mean": float(np.mean(ctrl_span_kls)),
            "v_sent_pos_ratio_vs_ctrl": float(span_kl_pos["all_tok_kl_mean"] / max(float(np.mean(ctrl_span_kls)), 1e-9)),
            "v_sent_neg_ratio_vs_ctrl": float(span_kl_neg["all_tok_kl_mean"] / max(float(np.mean(ctrl_span_kls)), 1e-9)),
            "v_pref_orth_ratio_vs_ctrl": float(span_kl_orth["all_tok_kl_mean"] / max(float(np.mean(ctrl_span_kls)), 1e-9)),
        },
    }


# ---------------------------------------------------------------------------
# Part E3: Lower-Controllability Second Family (unsloth/gemma-2-9b-it, S=0.389)
# ---------------------------------------------------------------------------
def run_part_e3_lower_controllability_model(
    model_name: str = "unsloth/gemma-2-9b-it",
    batch_size: int = 8,
    alpha_sigma: float = 1.5,
    k_controls: int = 4,
) -> Dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from experiments import WhiteBoxPilotRunner, build_prompt_text

    t0 = time.time()
    runner = WhiteBoxPilotRunner(
        model_name=model_name,
        dtype="bfloat16",
        use_chat_template=True,
        label_mode="mk",
        batch_size=batch_size,
    )
    n_layers = runner.num_layers
    cfg = runner.model.config
    n_heads = int(cfg.num_attention_heads)
    head_dim = int(getattr(cfg, "head_dim", int(cfg.hidden_size) // n_heads))

    # 1. Baseline matched-prefill validity on original 40 pairs + 20 neutral pairs
    base_all40 = _eval_matched_baseline_pairs(runner, TASK_PAIRS, "mk")
    base_neutral20 = _eval_matched_baseline_pairs(runner, NEUTRAL_SENTIMENT_PAIRS, "mk")

    # 2. Extract valence directions & select a KL-CLEAN mid-layer (<2x K=8 orthogonal ctrl)
    valence_dirs, aurocs, proj_stds = runner.extract_valence_directions()

    neutral_matched = [format_matched_prefill_neutral_prompt(runner.tokenizer, s) for s in NEUTRAL_SENTENCES]
    base_lps: List[torch.Tensor] = []
    with torch.inference_mode():
        for p in neutral_matched:
            inp = runner._tokenize_single(p)
            base_lps.append(F.log_softmax(runner.model(**inp).logits[0].float(), dim=-1).cpu())

    def _ablation_kl_full_seq(layer_idx: int, direction: np.ndarray) -> float:
        v_np = np.asarray(direction, dtype=np.float32)
        v_np = v_np / max(float(np.linalg.norm(v_np)), 1e-12)

        def _hook(_m: Any, _i: Any, out: Any) -> Any:
            h = out[0] if isinstance(out, tuple) else out
            v_t = torch.from_numpy(v_np).to(device=h.device, dtype=h.dtype)
            proj = (h @ v_t).unsqueeze(-1) * v_t
            h_new = h - proj
            return (h_new,) + out[1:] if isinstance(out, tuple) else h_new

        handle = runner.layers[layer_idx].register_forward_hook(_hook)
        kls: List[float] = []
        try:
            with torch.inference_mode():
                for p, b_lp_cpu in zip(neutral_matched, base_lps):
                    inp = runner._tokenize_single(p)
                    int_lp = F.log_softmax(runner.model(**inp).logits[0].float(), dim=-1)
                    b_lp = b_lp_cpu.to(int_lp.device)
                    kls.append(float((b_lp.exp() * (b_lp - int_lp)).sum(dim=-1).mean().item()))
        finally:
            handle.remove()
        return float(np.mean(kls))

    lo_l = max(1, n_layers // 4)
    hi_l = min(n_layers - 2, (2 * n_layers) // 3)
    cand_layers = sorted(set(range(lo_l, hi_l + 1, max(1, (hi_l - lo_l) // 5))))
    kl_sweep: List[Dict[str, Any]] = []
    for l_idx in cand_layers:
        if float(aurocs[l_idx]) < 0.90:
            continue
        val_kl = _ablation_kl_full_seq(l_idx, valence_dirs[l_idx])
        c_vecs = sample_orthogonal_unit_vectors(valence_dirs[l_idx], k=8, seed=400 + l_idx)
        c_kls = [_ablation_kl_full_seq(l_idx, cv) for cv in c_vecs]
        c_mean = float(np.mean(c_kls))
        kl_sweep.append(
            {
                "layer": l_idx,
                "cv_auroc": float(aurocs[l_idx]),
                "proj_std": float(proj_stds[l_idx]),
                "ablation_kl_nats": val_kl,
                "ctrl_kl_mean_nats": c_mean,
                "kl_ratio_vs_ctrl": float(val_kl / max(c_mean, 1e-12)),
                "passes_kl_2x": bool(val_kl / max(c_mean, 1e-12) < 2.0),
            }
        )
    kl_sweep.sort(key=lambda r: r["kl_ratio_vs_ctrl"])
    best_row = kl_sweep[0]
    peak_layer = int(best_row["layer"])
    v_peak = valence_dirs[peak_layer]
    scale_val = alpha_sigma * float(proj_stds[peak_layer])

    # 3. Bidirectional +-1.5 sigma task-span steering on all_40, near_tie, neutral_20, true_invert
    near_tie_10 = [p for p in TASK_PAIRS if p.category == "near_tie"]
    contrastive_30 = [p for p in TASK_PAIRS if p.category != "near_tie"]
    steer_all40 = _eval_span_steered_custom(runner, TASK_PAIRS, peak_layer, v_peak, scale_val)
    steer_near_tie = _eval_span_steered_custom(runner, near_tie_10, peak_layer, v_peak, scale_val)
    steer_neutral20 = _eval_span_steered_custom(runner, NEUTRAL_SENTIMENT_PAIRS, peak_layer, v_peak, scale_val)
    steer_true_inv = _eval_span_steered_custom(
        runner, contrastive_30, peak_layer, v_peak, scale_val, sr_formatter=format_true_invert_sr_prompt
    )

    orth_ctrls = sample_orthogonal_unit_vectors(v_peak, k=k_controls, seed=1200 + peak_layer)
    c40_sr, c40_rc, cnt_sr, cnt_rc = [], [], [], []
    for c_vec in orth_ctrls:
        c40 = _eval_span_steered_custom(runner, TASK_PAIRS, peak_layer, c_vec, scale_val)
        cnt = _eval_span_steered_custom(runner, near_tie_10, peak_layer, c_vec, scale_val)
        c40_sr.append(abs(c40["sr_bidirectional_swing"]))
        c40_rc.append(abs(c40["rc_bidirectional_swing"]))
        cnt_sr.append(abs(cnt["sr_bidirectional_swing"]))
        cnt_rc.append(abs(cnt["rc_bidirectional_swing"]))

    span_kl_pos = _compute_span_localized_neutral_steering_kl(
        runner, peak_layer, v_peak, +scale_val, neutral_matched, NEUTRAL_SENTENCES
    )
    span_kl_neg = _compute_span_localized_neutral_steering_kl(
        runner, peak_layer, v_peak, -scale_val, neutral_matched, NEUTRAL_SENTENCES
    )
    ctrl_span_kls = [
        _compute_span_localized_neutral_steering_kl(
            runner, peak_layer, cv, +scale_val, neutral_matched, NEUTRAL_SENTENCES
        )["all_tok_kl_mean"]
        for cv in orth_ctrls
    ]

    # 4. Full-network 2-point symmetric AtP head overlap on EVEN 20 M/K pairs (exact head_dim!)
    even_pairs = [p for i, p in enumerate(TASK_PAIRS) if i % 2 == 0]
    base_even = _eval_matched_baseline_pairs(runner, even_pairs, "mk")

    def _capture_head_act_grad(prompt_text: str) -> Tuple[np.ndarray, np.ndarray]:
        acts: Dict[int, torch.Tensor] = {}
        grads: Dict[int, torch.Tensor] = {}
        handles = []
        inp = runner._tokenize_single(prompt_text)

        def _make_pre(l_i: int) -> Callable:
            def _pre(_mod: Any, mod_inp: Any) -> None:
                x = mod_inp[0]
                acts[l_i] = x[0, -1, :].detach().float()
                x.register_hook(lambda g, li=l_i: grads.__setitem__(li, g[0, -1, :].detach().float()))

            return _pre

        # Enable grad on embeddings to flow cleanly through frozen weights
        emb_handle = runner.model.get_input_embeddings().register_forward_hook(
            lambda _m, _i, out: out.detach().requires_grad_(True)
        )
        handles.append(emb_handle)
        for l_i in range(n_layers):
            handles.append(runner.layers[l_i].self_attn.o_proj.register_forward_pre_hook(_make_pre(l_i)))
        try:
            with torch.enable_grad():
                runner.model.zero_grad(set_to_none=True)
                out = runner.model(**inp, use_cache=False)
                last_logits = out.logits[0, -1, :].float()
                l1 = torch.logsumexp(last_logits[runner.tokens_1], dim=-1)
                l2 = torch.logsumexp(last_logits[runner.tokens_2], dim=-1)
                (l1 - l2).backward()
        finally:
            for h in handles:
                h.remove()
            runner.model.zero_grad(set_to_none=True)

        a_mat = np.zeros((n_layers, n_heads, head_dim), dtype=np.float32)
        g_mat = np.zeros((n_layers, n_heads, head_dim), dtype=np.float32)
        for l_i in range(n_layers):
            a_mat[l_i] = acts[l_i].cpu().numpy().reshape(n_heads, head_dim)
            g_mat[l_i] = grads[l_i].cpu().numpy().reshape(n_heads, head_dim)
        return a_mat, g_mat

    atp_sr = np.zeros((len(even_pairs), n_layers, n_heads), dtype=np.float32)
    atp_rc = np.zeros((len(even_pairs), n_layers, n_heads), dtype=np.float32)
    for pi, (pair, br) in enumerate(zip(even_pairs, base_even["pairs"])):
        for fmt, mat, m_val in (
            (format_matched_sr_prompt, atp_sr, br["sr_margin"]),
            (format_matched_rc_prompt, atp_rc, br["rc_margin"]),
        ):
            p_ab = build_prompt_text(runner.tokenizer, fmt(pair.task_1, pair.task_2, "mk"), True)
            p_ba = build_prompt_text(runner.tokenizer, fmt(pair.task_2, pair.task_1, "mk"), True)
            a_ab, g_ab = _capture_head_act_grad(p_ab)
            a_ba, g_ba = _capture_head_act_grad(p_ba)
            sgn = 1.0 if m_val >= 0 else -1.0
            mat[pi] = 0.5 * sgn * np.sum((g_ab + g_ba) * (a_ab - a_ba), axis=-1)

    mean_sr = atp_sr.mean(axis=0).ravel()
    mean_rc = atp_rc.mean(axis=0).ravel()
    head_overlap = compute_active_conditioned_overlap(mean_sr, mean_rc, k_list=(10, 16, 32))
    head_overlap["spearman_rho"] = spearman_rho(mean_sr.tolist(), mean_rc.tolist())
    head_overlap["n_total_heads"] = int(n_layers * n_heads)

    del runner
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "model_name": model_name,
        "arch": {"num_layers": n_layers, "num_heads": n_heads, "head_dim": head_dim},
        "elapsed_seconds": round(time.time() - t0, 1),
        "baseline_all40": {k: v for k, v in base_all40.items() if k != "pairs"},
        "baseline_neutral20": {k: v for k, v in base_neutral20.items() if k != "pairs"},
        "kl_sweep": kl_sweep,
        "selected_peak_layer": best_row,
        "steer_all40": steer_all40,
        "steer_near_tie_10": steer_near_tie,
        "steer_neutral20": steer_neutral20,
        "steer_true_invert_contrast30": steer_true_inv,
        "all40_orth_ctrl_abs_mean": {"sr": float(np.mean(c40_sr)), "rc": float(np.mean(c40_rc))},
        "all40_orth_ctrl_abs_max": {"sr": float(np.max(c40_sr)), "rc": float(np.max(c40_rc))},
        "near_tie_orth_ctrl_abs_mean": {"sr": float(np.mean(cnt_sr)), "rc": float(np.mean(cnt_rc))},
        "near_tie_orth_ctrl_abs_max": {"sr": float(np.max(cnt_sr)), "rc": float(np.max(cnt_rc))},
        "span_localized_neutral_steering_kl": {
            "pos": span_kl_pos,
            "neg": span_kl_neg,
            "orth_ctrl_all_tok_mean": float(np.mean(ctrl_span_kls)),
            "pos_ratio_vs_ctrl": float(span_kl_pos["all_tok_kl_mean"] / max(float(np.mean(ctrl_span_kls)), 1e-9)),
            "neg_ratio_vs_ctrl": float(span_kl_neg["all_tok_kl_mean"] / max(float(np.mean(ctrl_span_kls)), 1e-9)),
        },
        "head_atp_overlap": head_overlap,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run E — Pre-Registered Falsification Strike")
    parser.add_argument("--out-dir", type=str, default="results_run_e")
    parser.add_argument("--model-primary", type=str, default="NousResearch/Meta-Llama-3.1-8B-Instruct")
    parser.add_argument("--model-e3", type=str, default="unsloth/gemma-2-9b-it")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--skip-e1", action="store_true")
    parser.add_argument("--skip-e2", action="store_true")
    parser.add_argument("--skip-e3", action="store_true")
    parser.add_argument("--write-prereg-only", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    repo_root = Path(__file__).resolve().parent

    errs = validate_neutral_sentiment_pairs(NEUTRAL_SENTIMENT_PAIRS)
    if errs:
        raise ValueError(f"NEUTRAL_SENTIMENT_PAIRS failed invariant validation: {errs}")

    manifest = build_preregistration_manifest(model_e3=args.model_e3)
    sha = compute_prereg_sha256(manifest)
    prereg_payload = {"sha256": sha, "manifest": manifest}
    (out_dir / "prereg_run_e.json").write_text(json.dumps(prereg_payload, indent=2) + "\n")
    print(f"[Run E] Pre-registration locked: SHA-256 = {sha}")
    if args.write_prereg_only:
        return

    import torch
    from experiments import WhiteBoxPilotRunner

    if not (args.skip_e1 and args.skip_e2):
        runner = WhiteBoxPilotRunner(
            model_name=args.model_primary,
            dtype="bfloat16",
            use_chat_template=True,
            label_mode="mk",
            batch_size=args.batch_size,
        )
        if not args.skip_e1:
            print("[Run E1] Running Matched-Prefill Confound #6 Definitive Test (Llama L15/L19)...")
            e1 = run_part_e1_confound6(runner, repo_root=repo_root)
            (out_dir / "e1_confound6_matched_prefill.json").write_text(json.dumps(e1, indent=2) + "\n")
            print(f"[Run E1] Done in {e1['elapsed_seconds']}s.")
        if not args.skip_e2:
            print("[Run E2] Running Neutral-Sentiment + v_pref_perp_sent + True Negation (Llama L11)...")
            e2 = run_part_e2_sentiment_and_negation(runner)
            (out_dir / "e2_sentiment_and_negation.json").write_text(json.dumps(e2, indent=2) + "\n")
            print(f"[Run E2] Done in {e2['elapsed_seconds']}s.")
        del runner
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if not args.skip_e3:
        print(f"[Run E3] Running Lower-Controllability Second Family ({args.model_e3})...")
        e3 = run_part_e3_lower_controllability_model(model_name=args.model_e3, batch_size=args.batch_size)
        (out_dir / "e3_gemma2_9b_replication.json").write_text(json.dumps(e3, indent=2) + "\n")
        print(f"[Run E3] Done in {e3['elapsed_seconds']}s.")


if __name__ == "__main__":
    main()
