"""Pure-NumPy statistical, geometric, and causal-metric helpers (unit-tested offline)."""

from __future__ import annotations

import math
from typing import Iterable, List, Sequence, Tuple

import numpy as np


def order_invariant_margin(delta_ab: float, delta_ba: float) -> Tuple[float, float]:
    """Decompose counterbalanced logit diffs into true task preference and position bias.

    Parameters
    ----------
    delta_ab : float
        logit(A) - logit(B) when (A=Task1, B=Task2). Positive favors Task 1.
    delta_ba : float
        logit(A) - logit(B) when (A=Task2, B=Task1). Positive favors Task 2 (slot A).

    Returns
    -------
    (preference_margin, position_bias)
        preference_margin = 0.5 * (delta_ab - delta_ba)  [positive favors Task 1]
        position_bias     = 0.5 * (delta_ab + delta_ba)  [positive favors slot A]
    """
    pref_margin = 0.5 * (delta_ab - delta_ba)
    pos_bias = 0.5 * (delta_ab + delta_ba)
    return float(pref_margin), float(pos_bias)


def cohens_kappa(labels_a: Sequence[int], labels_b: Sequence[int]) -> float:
    """Compute binary Cohen's kappa for labels in {-1, +1} or {0, 1}."""
    if len(labels_a) != len(labels_b) or len(labels_a) == 0:
        return float("nan")
    a = np.asarray(labels_a)
    b = np.asarray(labels_b)
    n = len(a)
    p_obs = float(np.mean(a == b))
    classes = set(a.tolist()) | set(b.tolist())
    p_exp = sum(float(np.mean(a == c)) * float(np.mean(b == c)) for c in classes)
    if abs(1.0 - p_exp) < 1e-12:
        return 1.0 if abs(1.0 - p_obs) < 1e-12 else 0.0
    return (p_obs - p_exp) / (1.0 - p_exp)


def pearson_r(x: Sequence[float], y: Sequence[float]) -> float:
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if len(xa) < 2 or np.std(xa) < 1e-12 or np.std(ya) < 1e-12:
        return float("nan")
    return float(np.corrcoef(xa, ya)[0, 1])


def _average_ranks(arr: np.ndarray) -> np.ndarray:
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(len(arr), dtype=np.float64)
    sorted_vals = arr[order]
    i = 0
    while i < len(arr):
        j = i
        while j + 1 < len(arr) and sorted_vals[j + 1] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    return ranks


def spearman_rho(x: Sequence[float], y: Sequence[float]) -> float:
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if len(xa) < 2:
        return float("nan")
    return pearson_r(_average_ranks(xa), _average_ranks(ya))


def auroc_binary(scores: Sequence[float], labels: Sequence[int]) -> float:
    """Compute exact Mann-Whitney U AUROC (labels in {0, 1})."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = _average_ranks(s)
    sum_pos_ranks = float(np.sum(ranks[y == 1]))
    u = sum_pos_ranks - n_pos * (n_pos + 1) / 2.0
    return u / (n_pos * n_neg)


def cross_validated_direction_auroc(
    pos_acts: np.ndarray,
    neg_acts: np.ndarray,
    n_folds: int = 5,
    seed: int = 42,
) -> float:
    """5-fold CV AUROC of difference-of-means direction on matched positive/negative pairs.

    Splits by pair index so paired vignettes never leak across train and validation folds.
    """
    assert pos_acts.shape == neg_acts.shape
    n = pos_acts.shape[0]
    rng = np.random.default_rng(seed)
    indices = rng.permutation(n)
    folds = np.array_split(indices, min(n_folds, n))

    all_scores: List[float] = []
    all_labels: List[int] = []
    for val_idx in folds:
        if len(val_idx) == 0:
            continue
        train_mask = np.ones(n, dtype=bool)
        train_mask[val_idx] = False
        diff = pos_acts[train_mask].mean(axis=0) - neg_acts[train_mask].mean(axis=0)
        norm = float(np.linalg.norm(diff))
        if norm < 1e-12:
            continue
        unit_dir = diff / norm
        val_pos = pos_acts[val_idx] @ unit_dir
        val_neg = neg_acts[val_idx] @ unit_dir
        all_scores.extend(val_pos.tolist())
        all_labels.extend([1] * len(val_pos))
        all_scores.extend(val_neg.tolist())
        all_labels.extend([0] * len(val_neg))
    return auroc_binary(all_scores, all_labels)


def sample_orthogonal_unit_vectors(
    ref_vec: np.ndarray,
    k: int,
    seed: int = 0,
) -> np.ndarray:
    """Sample k deterministic unit vectors strictly orthogonal to ref_vec."""
    ref = np.asarray(ref_vec, dtype=np.float64)
    ref = ref / np.linalg.norm(ref)
    d = ref.shape[0]
    rng = np.random.default_rng(seed)
    out = np.zeros((k, d), dtype=np.float64)
    for i in range(k):
        v = rng.standard_normal(d)
        v = v - float(np.dot(v, ref)) * ref
        norm = float(np.linalg.norm(v))
        while norm < 1e-12:
            v = rng.standard_normal(d)
            v = v - float(np.dot(v, ref)) * ref
            norm = float(np.linalg.norm(v))
        out[i] = v / norm
    return out


def cosine_similarity(u: np.ndarray, v: np.ndarray) -> float:
    un = float(np.linalg.norm(u))
    vn = float(np.linalg.norm(v))
    if un < 1e-12 or vn < 1e-12:
        return float("nan")
    return float(np.dot(u, v) / (un * vn))


def patching_recovery(
    delta_patched: float,
    delta_clean: float,
    delta_corrupted: float,
    min_denom: float = 0.5,
) -> float:
    """Normalized activation patching recovery: 0 = corrupted baseline, 1 = full clean recovery."""
    denom = delta_clean - delta_corrupted
    if abs(denom) < min_denom:
        return float("nan")
    return float((delta_patched - delta_corrupted) / denom)


def bootstrap_mean_ci(
    values: Iterable[float],
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Return (mean, ci_low, ci_high) via percentile bootstrap, ignoring NaNs."""
    arr = np.asarray([v for v in values if not math.isnan(v)], dtype=np.float64)
    if len(arr) == 0:
        return float("nan"), float("nan"), float("nan")
    mean = float(np.mean(arr))
    if len(arr) == 1:
        return mean, mean, mean
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo = float(np.quantile(means, alpha / 2.0))
    hi = float(np.quantile(means, 1.0 - alpha / 2.0))
    return mean, lo, hi
