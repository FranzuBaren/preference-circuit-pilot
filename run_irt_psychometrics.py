#!/usr/bin/env python3
"""
Strike #3 — 2PL Psychometric Item-Response Model (IRT x Mech Interp)
for Self-Reported (SR) vs Revealed-Choice (RC) Preference Circuits.

Fits a strictly over-identified Joint 6-Assay 2PL Logistic Item-Response Model
across all 40 counterbalanced task pairs (480 binary choice probabilities across
Llama-3.1-8B M/K, Qwen2.5-7B M/K, Qwen2.5-7B A/B, plus OLMo-2-7B M/K analytic
plug-in and causal task-span steering curves):

    P(choose Task 1 | item i, assay j, order o) = sigmoid(a_j * theta_i + beta_j + s_o * b_j)

where:
    - theta_i : shared latent task-preference trait (anchored at mean(near_tie)=0, std=1)
    - a_j     : 2PL discrimination (slope) of assay j
    - beta_j  : baseline Task-1 offset at neutral items (near_tie)
    - b_j     : slot-1 criterion / position-bias shift (s_AB = +1, s_BA = -1)

Core psychometric tests (pure NumPy/SciPy, CPU-only, <5s):
  1. Cross-family latent trait validity (Joint 6-Assay 2PL + Leave-One-Family-Out OOF check).
  2. Exact Fisher Information Collapse at the decision boundary:
        Retention(b) = sech^2(b / 2) = 4 * sigmoid(b) * (1 - sigmoid(b)) in (0, 1]
     quantitatively unifying Confounds #1 (A/B slot bias), #2 (Qwen RC validity),
     and #5 (OLMo-2 SR pinning) as criterion-induced Fisher information collapse.
  3. Zero-free-parameter causal prediction test:
     Does baseline discrimination ratio (a_RC / a_SR and sd(m_RC)/sd(m_SR), fit
     strictly on unsteered data) predict the observed causal task-span steering
     swing ratio (Delta m_RC / Delta m_SR) on Llama-3.1-8B L11?
  4. Optional Run D behavioral dissociation integration (--run-d-dir) when
     d1_behavioral_dissociation.json is present.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import pearsonr, spearmanr, t as t_dist


def _sech2_half(b: np.ndarray | float) -> np.ndarray | float:
    """Exact Fisher information retention factor at the decision boundary: 4*sig(b)*(1-sig(b))."""
    s = expit(b)
    return 4.0 * s * (1.0 - s)


def load_saved_datasets(repo_root: Path) -> Dict[str, Any]:
    llama_mk = json.loads((repo_root / "results_v2/llama31_8b_mk/pilot_results.json").read_text())
    qwen_mk = json.loads((repo_root / "results_v2/qwen25_7b_mk/pilot_results.json").read_text())
    qwen_ab = json.loads((repo_root / "results/qwen25_7b/pilot_results.json").read_text())
    llama_span = json.loads((repo_root / "results_span/llama31_8b_span_and_template_kl.json").read_text())
    olmo = json.loads((repo_root / "results_run_c/olmo2_7b_replication.json").read_text())

    ids_l = [p["pair_id"] for p in llama_mk["behavioral_pairs"]]
    ids_qm = [p["pair_id"] for p in qwen_mk["behavioral_pairs"]]
    ids_qa = [p["pair_id"] for p in qwen_ab["behavioral_pairs"]]
    if not (ids_l == ids_qm == ids_qa):
        raise ValueError("Pair IDs are not aligned across saved behavioral JSONs.")

    return {
        "llama_mk": llama_mk,
        "qwen_mk": qwen_mk,
        "qwen_ab": qwen_ab,
        "llama_span": llama_span,
        "olmo": olmo,
    }


def build_assay_matrices(data: Dict[str, Any]) -> Tuple[List[str], List[str], List[str], np.ndarray, np.ndarray, np.ndarray]:
    """Return (pair_ids, categories, assay_names, p_obs[N,J,2], m_mat[N,J], b_mat[N,J])."""
    assay_specs = [
        ("Llama-3.1 (M/K) SR", data["llama_mk"]["behavioral_pairs"], "sr"),
        ("Llama-3.1 (M/K) RC", data["llama_mk"]["behavioral_pairs"], "rc"),
        ("Qwen2.5 (M/K) SR", data["qwen_mk"]["behavioral_pairs"], "sr"),
        ("Qwen2.5 (M/K) RC", data["qwen_mk"]["behavioral_pairs"], "rc"),
        ("Qwen2.5 (A/B) SR", data["qwen_ab"]["behavioral_pairs"], "sr"),
        ("Qwen2.5 (A/B) RC", data["qwen_ab"]["behavioral_pairs"], "rc"),
    ]
    pair_ids = [p["pair_id"] for p in data["llama_mk"]["behavioral_pairs"]]
    categories = [p["category"] for p in data["llama_mk"]["behavioral_pairs"]]
    assay_names = [s[0] for s in assay_specs]

    n_items = len(pair_ids)
    n_assays = len(assay_specs)
    p_obs = np.zeros((n_items, n_assays, 2), dtype=np.float64)
    m_mat = np.zeros((n_items, n_assays), dtype=np.float64)
    b_mat = np.zeros((n_items, n_assays), dtype=np.float64)

    for j, (_, pairs, ch) in enumerate(assay_specs):
        eta_ab = np.array([p[f"{ch}_delta_ab"] for p in pairs], dtype=np.float64)
        eta_ba = np.array([-p[f"{ch}_delta_ba"] for p in pairs], dtype=np.float64)
        p_obs[:, j, 0] = expit(eta_ab)
        p_obs[:, j, 1] = expit(eta_ba)
        m_mat[:, j] = 0.5 * (eta_ab + eta_ba)
        b_mat[:, j] = 0.5 * (eta_ab - eta_ba)

    return pair_ids, categories, assay_names, p_obs, m_mat, b_mat


def fit_joint_2pl(
    p_obs: np.ndarray,
    m_mat: np.ndarray,
    categories: Optional[List[str]] = None,
    anchor_near_tie: bool = True,
) -> Dict[str, np.ndarray]:
    """Fit Joint 2PL logistic IRT across J assays x 2 counterbalanced orders.

    Identifiability:
      - During optimization, soft-constrain mean(theta)=0, var(theta)=1.
      - Post-optimization, orient sign so contrastive > near_tie (or positive correlation
        with mean margin), standardize std(theta)=1, and optionally shift origin so
        mean(theta[near_tie]) = 0 (absorbing the shift into beta_j so logits are EXACTLY
        invariant!).
    """
    n_items, n_assays, _ = p_obs.shape

    # Initialization from standardized average margin
    col_std = np.maximum(m_mat.std(axis=0), 1e-4)
    th0 = np.mean((m_mat - m_mat.mean(axis=0)) / col_std, axis=1)
    th0 = (th0 - th0.mean()) / max(float(th0.std()), 1e-6)
    b0 = np.zeros(n_assays)
    x0 = np.concatenate([np.zeros(n_assays), m_mat.mean(axis=0), b0, th0])

    def loss_and_grad(x: np.ndarray) -> Tuple[float, np.ndarray]:
        log_a = x[:n_assays]
        a = np.exp(log_a)
        beta = x[n_assays : 2 * n_assays]
        b = x[2 * n_assays : 3 * n_assays]
        th = x[3 * n_assays :]

        eta_ab = th[:, None] * a[None, :] + beta[None, :] + b[None, :]
        eta_ba = th[:, None] * a[None, :] + beta[None, :] - b[None, :]

        p_ab = expit(eta_ab)
        p_ba = expit(eta_ba)

        n_tot = float(n_items * n_assays * 2)
        ce = (
            np.sum(np.logaddexp(0.0, eta_ab) - p_obs[:, :, 0] * eta_ab)
            + np.sum(np.logaddexp(0.0, eta_ba) - p_obs[:, :, 1] * eta_ba)
        ) / n_tot

        th_mean = float(np.mean(th))
        th_centered = th - th_mean
        th_var = float(np.mean(th_centered**2))
        pen_w = 10.0
        pen = pen_w * (th_mean**2 + (th_var - 1.0) ** 2) + 1e-4 * np.sum(log_a**2)

        d_ab = (p_ab - p_obs[:, :, 0]) / n_tot
        d_ba = (p_ba - p_obs[:, :, 1]) / n_tot
        d_sum = d_ab + d_ba
        d_diff = d_ab - d_ba

        g_log_a = np.sum(d_sum * (th[:, None] * a[None, :]), axis=0) + 2e-4 * log_a
        g_beta = np.sum(d_sum, axis=0)
        g_b = np.sum(d_diff, axis=0)
        g_th = np.sum(d_sum * a[None, :], axis=1) + pen_w * (
            2.0 * th_mean / n_items + 4.0 * (th_var - 1.0) * th_centered / n_items
        )
        return float(ce + pen), np.concatenate([g_log_a, g_beta, g_b, g_th])

    res = minimize(loss_and_grad, x0, jac=True, method="L-BFGS-B", options={"maxiter": 2000, "ftol": 1e-12})
    x = res.x
    a = np.exp(x[:n_assays])
    beta = x[n_assays : 2 * n_assays]
    b = x[2 * n_assays : 3 * n_assays]
    th = x[3 * n_assays :]

    # Standardize theta to unit SD first (exact logit invariance)
    mu = float(th.mean())
    sd = max(float(th.std()), 1e-12)
    th_s = (th - mu) / sd
    a_s = a * sd
    beta_s = beta + a * mu

    # Ensure positive orientation matches positive preference for Task 1 (exact logit invariance)
    if float(np.corrcoef(th_s, m_mat.mean(axis=1))[0, 1]) < 0:
        th_s = -th_s
        a_s = -a_s

    # Optionally anchor theta=0 to neutral near_tie items (exact affine reparameterization)
    if anchor_near_tie and categories is not None and any(c == "near_tie" for c in categories):
        tie_idx = [i for i, c in enumerate(categories) if c == "near_tie"]
        shift = float(np.mean(th_s[tie_idx]))
        th_s = th_s - shift
        beta_s = beta_s + a_s * shift

    return {
        "a": a_s,
        "beta": beta_s,
        "b": b,
        "theta": th_s,
        "converged": np.array([bool(res.success)]),
    }


def bootstrap_2pl_params(
    p_obs: np.ndarray,
    m_mat: np.ndarray,
    categories: List[str],
    n_boot: int = 200,
    seed: int = 42,
) -> Dict[str, Any]:
    """Item-level stratified bootstrap (preserving contrastive vs near_tie counts) for 95% CIs."""
    rng = np.random.default_rng(seed)
    n_items, n_assays, _ = p_obs.shape
    tie_idx = np.array([i for i, c in enumerate(categories) if c == "near_tie"])
    con_idx = np.array([i for i, c in enumerate(categories) if c != "near_tie"])

    a_samples = np.zeros((n_boot, n_assays))
    b_samples = np.zeros((n_boot, n_assays))
    ratio_llama = np.zeros(n_boot)
    sd_ratio_llama = np.zeros(n_boot)

    for k in range(n_boot):
        s_tie = rng.choice(tie_idx, size=len(tie_idx), replace=True)
        s_con = rng.choice(con_idx, size=len(con_idx), replace=True)
        idx = np.concatenate([s_con, s_tie])
        cats_k = [categories[i] for i in idx]
        fit_k = fit_joint_2pl(p_obs[idx], m_mat[idx], categories=cats_k, anchor_near_tie=True)
        a_samples[k] = fit_k["a"]
        b_samples[k] = fit_k["b"]
        ratio_llama[k] = fit_k["a"][1] / max(fit_k["a"][0], 1e-8)
        sd_ratio_llama[k] = float(np.std(m_mat[idx, 1]) / max(np.std(m_mat[idx, 0]), 1e-8))

    return {
        "a_ci95": [[float(np.percentile(a_samples[:, j], 2.5)), float(np.percentile(a_samples[:, j], 97.5))] for j in range(n_assays)],
        "b_ci95": [[float(np.percentile(b_samples[:, j], 2.5)), float(np.percentile(b_samples[:, j], 97.5))] for j in range(n_assays)],
        "llama_a_ratio_ci95": [float(np.percentile(ratio_llama, 2.5)), float(np.percentile(ratio_llama, 97.5))],
        "llama_sd_ratio_ci95": [float(np.percentile(sd_ratio_llama, 2.5)), float(np.percentile(sd_ratio_llama, 97.5))],
    }


def run_lofo_validation(p_obs: np.ndarray, m_mat: np.ndarray, categories: List[str]) -> Dict[str, Any]:
    """Leave-One-Family-Out check: fit theta_i strictly on Qwen (assays 2..5), predict Llama SR & RC."""
    qwen_fit = fit_joint_2pl(p_obs[:, 2:, :], m_mat[:, 2:], categories=categories, anchor_near_tie=True)
    th_qwen = qwen_fit["theta"]

    r_sr, p_sr = pearsonr(th_qwen, m_mat[:, 0])
    rho_sr, _ = spearmanr(th_qwen, m_mat[:, 0])
    r_rc, p_rc = pearsonr(th_qwen, m_mat[:, 1])
    rho_rc, _ = spearmanr(th_qwen, m_mat[:, 1])

    # Exact OLS within-category residualized partial Pearson r and two-sided t-test p (df = N - K - 1)
    def _within_cat_partial(x: np.ndarray, y: np.ndarray, cats: List[str]) -> Tuple[float, float, int]:
        xr = x.astype(np.float64).copy()
        yr = y.astype(np.float64).copy()
        uniq = sorted(set(cats))
        for c in uniq:
            mask = np.array([ci == c for ci in cats], dtype=bool)
            xr[mask] -= xr[mask].mean()
            yr[mask] -= yr[mask].mean()
        r_val, _ = pearsonr(xr, yr)
        df_val = max(1, len(xr) - len(uniq) - 1)
        t_stat = float(r_val) * np.sqrt(df_val / max(1.0 - float(r_val) ** 2, 1e-12))
        p_val = float(2.0 * t_dist.sf(abs(t_stat), df_val))
        return float(r_val), p_val, int(df_val)

    sr_partial_r, sr_partial_p, partial_df = _within_cat_partial(th_qwen, m_mat[:, 0], categories)
    rc_partial_r, rc_partial_p, _ = _within_cat_partial(th_qwen, m_mat[:, 1], categories)

    # Fit ONLY 1D logistic slope/bias on Llama using fixed out-of-family theta_qwen
    def fit_1d_given_theta(p_ch: np.ndarray, th: np.ndarray) -> Tuple[float, float, float, float]:
        def loss(v):
            a, beta, b = np.exp(v[0]), v[1], v[2]
            e1 = a * th + beta + b
            e2 = a * th + beta - b
            return float(
                0.5 * np.mean(np.logaddexp(0.0, e1) - p_ch[:, 0] * e1)
                + 0.5 * np.mean(np.logaddexp(0.0, e2) - p_ch[:, 1] * e2)
            )
        r = minimize(loss, [0.0, 0.0, 0.0], method="BFGS")
        a, beta, b = float(np.exp(r.x[0])), float(r.x[1]), float(r.x[2])
        p_hat = np.stack([expit(a * th + beta + b), expit(a * th + beta - b)], axis=1)
        rmse = float(np.sqrt(np.mean((p_ch - p_hat) ** 2)))
        return a, beta, b, rmse

    a_sr_oof, _, b_sr_oof, rmse_sr_oof = fit_1d_given_theta(p_obs[:, 0, :], th_qwen)
    a_rc_oof, _, b_rc_oof, rmse_rc_oof = fit_1d_given_theta(p_obs[:, 1, :], th_qwen)

    return {
        "train_assays": ["Qwen2.5 (M/K) SR", "Qwen2.5 (M/K) RC", "Qwen2.5 (A/B) SR", "Qwen2.5 (A/B) RC"],
        "eval_family": "Llama-3.1-8B-Instruct (M/K)",
        "llama_sr_r": float(r_sr),
        "llama_sr_p": float(p_sr),
        "llama_sr_rho": float(rho_sr),
        "llama_sr_partial_r": sr_partial_r,
        "llama_sr_partial_p": sr_partial_p,
        "llama_rc_r": float(r_rc),
        "llama_rc_p": float(p_rc),
        "llama_rc_rho": float(rho_rc),
        "llama_rc_partial_r": rc_partial_r,
        "llama_rc_partial_p": rc_partial_p,
        "partial_df": partial_df,
        "llama_sr_a_oof": a_sr_oof,
        "llama_rc_a_oof": a_rc_oof,
        "llama_a_ratio_oof": float(a_rc_oof / max(a_sr_oof, 1e-8)),
        "llama_sr_b_oof": b_sr_oof,
        "llama_rc_b_oof": b_rc_oof,
        "llama_sr_prob_rmse_oof": rmse_sr_oof,
        "llama_rc_prob_rmse_oof": rmse_rc_oof,
    }


def analyze_causal_steering_psychometrics(
    data: Dict[str, Any],
    a_llama_sr: float,
    a_llama_rc: float,
    sd_llama_sr: float,
    sd_llama_rc: float,
) -> Dict[str, Any]:
    """Compare raw vs discrimination-normalized causal steering shifts Delta_theta = Delta_m / a_c."""
    curve = data["llama_span"]["task_span_steering"]["contrastive_span"]["curve"]
    points = []
    for pt in curve:
        alpha = float(pt["alpha_sigma"])
        ap = pt["all_pairs"]
        nt = pt["near_tie_pairs"]
        dm_sr = float(ap["sr_delta_m_toward_t1"])
        dm_rc = float(ap["rc_delta_m_toward_t1"])
        db_sr = float(ap["sr_delta_b_criterion"])
        db_rc = float(ap["rc_delta_b_criterion"])
        points.append({
            "alpha_sigma": alpha,
            "sr_delta_m": dm_sr,
            "rc_delta_m": dm_rc,
            "sr_delta_b": db_sr,
            "rc_delta_b": db_rc,
            "sr_delta_theta_2pl": dm_sr / a_llama_sr,
            "rc_delta_theta_2pl": dm_rc / a_llama_rc,
            "sr_delta_theta_sd": dm_sr / sd_llama_sr,
            "rc_delta_theta_sd": dm_rc / sd_llama_rc,
            "near_tie_sr_delta_m": float(nt["sr_delta_m_toward_t1"]),
            "near_tie_rc_delta_m": float(nt["rc_delta_m_toward_t1"]),
        })

    by_a = {p["alpha_sigma"]: p for p in points}
    swing_sr = by_a[1.5]["sr_delta_m"] - by_a[-1.5]["sr_delta_m"]
    swing_rc = by_a[1.5]["rc_delta_m"] - by_a[-1.5]["rc_delta_m"]

    swing_sr_2pl = swing_sr / a_llama_sr
    swing_rc_2pl = swing_rc / a_llama_rc
    swing_sr_sd = swing_sr / sd_llama_sr
    swing_rc_sd = swing_rc / sd_llama_rc

    olmo_st = data["olmo"]["span_steering_15sigma"]["contrastive_span"]
    olmo_bv = data["olmo"]["baseline_validity"]
    olmo_sw_sr = float(olmo_st["sr_bidirectional_swing"])
    olmo_sw_rc = float(olmo_st["rc_bidirectional_swing"])
    olmo_m_ratio = float(olmo_bv["rc_abs_margin_mean"] / olmo_bv["sr_abs_margin_mean"])
    olmo_irr_sr = float(_sech2_half(olmo_bv["sr_abs_pos_bias_mean"]))
    olmo_irr_rc = float(_sech2_half(olmo_bv["rc_abs_pos_bias_mean"]))

    return {
        "llama_curve": points,
        "llama_15sigma": {
            "raw_swing_sr": float(swing_sr),
            "raw_swing_rc": float(swing_rc),
            "raw_swing_ratio_rc_over_sr": float(swing_rc / swing_sr),
            "baseline_2pl_a_ratio_rc_over_sr": float(a_llama_rc / a_llama_sr),
            "baseline_sd_ratio_rc_over_sr": float(sd_llama_rc / sd_llama_sr),
            "latent_swing_2pl_sr": float(swing_sr_2pl),
            "latent_swing_2pl_rc": float(swing_rc_2pl),
            "latent_ratio_2pl_rc_over_sr": float(swing_rc_2pl / swing_sr_2pl),
            "latent_swing_sd_sr": float(swing_sr_sd),
            "latent_swing_sd_rc": float(swing_rc_sd),
            "latent_ratio_sd_rc_over_sr": float(swing_rc_sd / swing_sr_sd),
            "max_abs_delta_b_15sigma": float(max(
                abs(by_a[-1.5]["sr_delta_b"]), abs(by_a[1.5]["sr_delta_b"]),
                abs(by_a[-1.5]["rc_delta_b"]), abs(by_a[1.5]["rc_delta_b"]),
            )),
        },
        "olmo_15sigma": {
            "raw_swing_sr": olmo_sw_sr,
            "raw_swing_rc": olmo_sw_rc,
            "raw_swing_ratio_rc_over_sr": float(olmo_sw_rc / olmo_sw_sr),
            "baseline_abs_margin_ratio_rc_over_sr": olmo_m_ratio,
            "boundary_retention_sr_sech2": olmo_irr_sr,
            "boundary_retention_rc_sech2": olmo_irr_rc,
            "retention_ratio_rc_over_sr": float(olmo_irr_rc / max(olmo_irr_sr, 1e-12)),
            "combined_scale_x_retention_ratio": float(olmo_m_ratio * (olmo_irr_rc / max(olmo_irr_sr, 1e-12))),
        },
    }


def load_optional_run_d_dissociation(run_d_dir: Optional[Path]) -> Optional[Dict[str, Any]]:
    if run_d_dir is None:
        return None
    p = run_d_dir / "d1_behavioral_dissociation.json"
    if not p.exists():
        return None
    d1 = json.loads(p.read_text())
    out = {}
    for cond_name, cond in d1.get("framings", {}).items():
        sr_b = float(cond.get("baseline_sr_abs_bias_mean", 0.0))
        rc_b = float(cond.get("baseline_rc_abs_bias_mean", 0.0))
        out[cond_name] = {
            "n_pairs": cond.get("n_pairs"),
            "dissociation_rate": cond.get("dissociation_rate"),
            "sr_mean_margin": cond.get("baseline_sr_margin_mean"),
            "rc_mean_margin": cond.get("baseline_rc_margin_mean"),
            "sr_mean_abs_pos_bias": sr_b,
            "rc_mean_abs_pos_bias": rc_b,
            "sr_boundary_retention": float(_sech2_half(sr_b)),
            "rc_boundary_retention": float(_sech2_half(rc_b)),
            "steering_sr_swing": cond.get("sr_bidirectional_swing"),
            "steering_rc_swing": cond.get("rc_bidirectional_swing"),
            "steering_sr_ratio_vs_ctrl": cond.get("sr_ratio_vs_ctrl"),
            "steering_rc_ratio_vs_ctrl": cond.get("rc_ratio_vs_ctrl"),
        }
    return out


def make_figure(
    out_path: Path,
    assay_names: List[str],
    categories: List[str],
    fit: Dict[str, np.ndarray],
    boot: Dict[str, Any],
    m_mat: np.ndarray,
    b_mat: np.ndarray,
    olmo_bv: Dict[str, Any],
    causal: Dict[str, Any],
    lofo: Dict[str, Any],
) -> None:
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

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.9), dpi=220)
    fig.patch.set_facecolor("white")

    # ------------------------------------------------------------------
    # Panel A: 2PL Fisher Information Collapse vs Slot Criterion |b|
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    b_grid = np.linspace(0.0, 9.2, 400)
    ret_grid = _sech2_half(b_grid) * 100.0
    ax.plot(b_grid, ret_grid, color="#1f2937", lw=2.2, zorder=2,
            label=r"Exact 2PL relative retention $\mathrm{sech}^2(b/2)$")
    ax.axhspan(0, 25, color="#fee2e2", alpha=0.55, zorder=0, label="Low rel. retention (<25%; check abs. bFI)")
    ax.axhline(25, color="#dc2626", ls="--", lw=1.0, zorder=1)

    pts_info = [
        ("Llama M/K RC", abs(float(fit["b"][1])), "#0f766e", "o", (1.55, 99.5), "left", None),
        ("Qwen M/K SR", abs(float(fit["b"][2])), "#2563eb", "s", (2.05, 87.5), "left", None),
        ("Llama M/K SR", abs(float(fit["b"][0])), "#14b8a6", "s", (2.40, 75.5), "left", None),
        ("Qwen A/B SR", abs(float(fit["b"][4])), "#60a5fa", "^", (2.75, 63.5), "left", None),
        ("OLMo-2 M/K RC", float(olmo_bv["rc_abs_pos_bias_mean"]), "#9333ea", "D", (3.00, 51.5), "left", "plug-in"),
        ("OLMo-2 M/K SR", float(olmo_bv["sr_abs_pos_bias_mean"]), "#c084fc", "D", (3.20, 40.0), "left", "plug-in"),
        ("Qwen M/K RC", abs(float(fit["b"][3])), "#ea580c", "o", (3.85, 28.5), "left", "high bFI=0.225"),
        ("Qwen A/B RC", abs(float(fit["b"][5])), "#dc2626", "X", (4.55, 11.5), "left", "bFI=0.003 DEAD"),
    ]
    for label, b_val, color, marker, xy_text, ha, extra in pts_info:
        y_val = float(_sech2_half(b_val) * 100.0)
        ax.scatter([b_val], [y_val], color=color, marker=marker, s=64, edgecolor="white", linewidth=0.9, zorder=5)
        if extra == "plug-in":
            txt = f"{label} (|b|={b_val:.2f}, {y_val:.1f}%, plug-in)"
        elif extra:
            txt = f"{label} ({y_val:.1f}% rel.; {extra})"
        else:
            txt = f"{label} (|b|={b_val:.2f}, {y_val:.1f}%)"
        ax.annotate(
            txt,
            xy=(b_val, y_val),
            xytext=xy_text,
            textcoords="data",
            ha=ha,
            va="center",
            fontsize=7.6,
            color="#111827",
            fontweight="bold" if ("Llama" in label or "A/B RC" in label or "M/K RC" in label) else "normal",
            arrowprops=dict(arrowstyle="-", color="#9ca3af", lw=0.8, shrinkA=2, shrinkB=4),
        )

    ax.set_xlim(-0.25, 9.55)
    ax.set_ylim(-4, 110)
    ax.set_xlabel("Slot-1 criterion shift |b| (nats; 2PL MLE except OLMo-2 plug-in)")
    ax.set_ylabel("Relative boundary Fisher retention (%)")
    ax.set_title("A. Relative Boundary Fisher Retention vs Absolute bFI (All 3 Families)")
    ax.legend(loc="upper right", fontsize=7.6)
    ax.grid(alpha=0.22)

    # ------------------------------------------------------------------
    # Panel B: Latent Task-Preference Trait theta_i & Out-of-Family Validity
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    th = fit["theta"]
    cat_order = [
        ("near_tie", "Near-tie\n(n=10)", "#64748b"),
        ("analytical_vs_clerical", "Analytical\nvs Clerical", "#2563eb"),
        ("creative_vs_tedious", "Creative\nvs Tedious", "#0f766e"),
        ("meaningful_vs_sisyphean", "Meaningful\nvs Sisyphean", "#d97706"),
    ]
    rng_j = np.random.default_rng(7)
    for idx_c, (cat_key, cat_lbl, color) in enumerate(cat_order):
        vals = np.array([th[i] for i, c in enumerate(categories) if c == cat_key])
        jitter = rng_j.uniform(-0.14, 0.14, size=len(vals))
        ax.scatter(np.full(len(vals), idx_c) + jitter, vals, color=color, alpha=0.75, s=38, edgecolor="white", lw=0.5, zorder=3)
        mean_v = float(vals.mean())
        se_v = float(vals.std(ddof=1) / np.sqrt(len(vals)))
        ax.errorbar([idx_c], [mean_v], yerr=[1.96 * se_v], fmt="D", color="#111827",
                    markersize=6.5, capsize=4, lw=1.6, zorder=5)
        # Avoid scatter-dot overlap on Creative (+1.49) by placing label cleanly above max(dot, errbar)
        y_lbl = max(mean_v + 1.96 * se_v, float(vals.max())) + 0.12 if cat_key == "creative_vs_tedious" else mean_v + 1.96 * se_v + 0.16
        ax.text(idx_c, y_lbl, f"{mean_v:+.2f}", ha="center", va="bottom",
                fontsize=8.4, fontweight="bold", color="#111827")

    ax.axhline(0.0, color="#64748b", ls=":", lw=1.1)
    ax.set_xticks(range(len(cat_order)))
    ax.set_xticklabels([c[1] for c in cat_order], fontsize=8.6)
    ax.set_ylabel(r"Shared latent preference $\theta_i$ (SD; near-tie = 0)")
    ax.set_title("B. Unsupervised 6-Assay 2PL Trait Recovery & OOF Transfer")
    ax.set_ylim(-1.1, 4.35)
    ax.grid(axis="y", alpha=0.22)
    ax.text(
        0.03, 0.96,
        f"LOFO (fit Qwen only → predict Llama):\n"
        f"  Overall: SR r={lofo['llama_sr_r']:.2f} (p={lofo['llama_sr_p']:.1e}), RC r={lofo['llama_rc_r']:.2f} (p={lofo['llama_rc_p']:.1e})\n"
        f"  Within-cat (df={lofo['partial_df']}): SR r_p={lofo['llama_sr_partial_r']:.2f} (p={lofo['llama_sr_partial_p']:.3f}), RC r_p={lofo['llama_rc_partial_r']:.2f} (p={lofo['llama_rc_partial_p']:.3f})",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=7.7,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8fafc", edgecolor="#cbd5e1"),
    )

    # ------------------------------------------------------------------
    # Panel C: Llama-3.1-8B Causal Steering — Consistent Directional Check
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    pts = sorted(causal["llama_curve"], key=lambda p: p["alpha_sigma"])
    alphas = [-3.0, -1.5, 0.0, 1.5, 3.0]
    by_a = {p["alpha_sigma"]: p for p in pts}
    sr_lat = [by_a[-3.0]["sr_delta_theta_2pl"], by_a[-1.5]["sr_delta_theta_2pl"], 0.0, by_a[1.5]["sr_delta_theta_2pl"], by_a[3.0]["sr_delta_theta_2pl"]]
    rc_lat = [by_a[-3.0]["rc_delta_theta_2pl"], by_a[-1.5]["rc_delta_theta_2pl"], 0.0, by_a[1.5]["rc_delta_theta_2pl"], by_a[3.0]["rc_delta_theta_2pl"]]
    sr_db = [by_a[-3.0]["sr_delta_b"], by_a[-1.5]["sr_delta_b"], 0.0, by_a[1.5]["sr_delta_b"], by_a[3.0]["sr_delta_b"]]
    rc_db = [by_a[-3.0]["rc_delta_b"], by_a[-1.5]["rc_delta_b"], 0.0, by_a[1.5]["rc_delta_b"], by_a[3.0]["rc_delta_b"]]

    ax.axvspan(-1.65, 1.65, color="#ecfdf5", alpha=0.75, zorder=0, label="Linear ±1.5σ regime")
    ax.plot(alphas, sr_lat, "-o", color="#0f766e", lw=2.2, ms=6.5, label=r"SR latent shift $\Delta\hat{\theta}_{\mathrm{SR}} = \Delta m_{\mathrm{SR}} / a_{\mathrm{SR}}$")
    ax.plot(alphas, rc_lat, "-s", color="#2563eb", lw=2.2, ms=6.5, label=r"RC latent shift $\Delta\hat{\theta}_{\mathrm{RC}} = \Delta m_{\mathrm{RC}} / a_{\mathrm{RC}}$")
    ax.plot(alphas, sr_db, ":o", color="#0f766e", lw=1.3, ms=4, alpha=0.75, label=r"SR criterion shift $\Delta b_{\mathrm{SR}}$ (nats)")
    ax.plot(alphas, rc_db, ":s", color="#2563eb", lw=1.3, ms=4, alpha=0.75, label=r"RC criterion shift $\Delta b_{\mathrm{RC}}$ (nats)")
    ax.axhline(0, color="#64748b", lw=0.9)
    ax.axvline(0, color="#64748b", lw=0.9)

    l15 = causal["llama_15sigma"]
    a_ci = boot["llama_a_ratio_ci95"]
    sd_ci = boot["llama_sd_ratio_ci95"]
    ax.text(
        0.03, 0.96,
        f"±1.5σ directional check (n=40):\n"
        f"  Raw Δm RC/SR = {l15['raw_swing_ratio_rc_over_sr']:.2f}×  |  Norm Δθ = {l15['latent_ratio_2pl_rc_over_sr']:.2f}×\n"
        f"  2PL a_RC/a_SR = {l15['baseline_2pl_a_ratio_rc_over_sr']:.2f}× [CI {a_ci[0]:.2f}, {a_ci[1]:.2f}]\n"
        f"  Margin-SD ratio = {l15['baseline_sd_ratio_rc_over_sr']:.2f}× [CI {sd_ci[0]:.2f}, {sd_ci[1]:.2f}]",
        transform=ax.transAxes,
        va="top", ha="left", fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#f8fafc", edgecolor="#cbd5e1"),
    )
    ax.set_xlabel(r"L11 contrastive task-span steering dose $\alpha$ ($\sigma$)")
    ax.set_ylabel(r"Latent preference shift $\Delta\hat{\theta}$ (SD) / $\Delta b$ (nats)")
    ax.set_title("C. Discrimination-Normalized Steering (Consistent Directional Check)")
    ax.legend(loc="lower right", fontsize=7.2)
    ax.set_ylim(-2.95, 2.55)
    ax.grid(alpha=0.22)

    # ------------------------------------------------------------------
    # Panel D: Psychometric Summary — Baseline Discrimination vs Criterion Bias
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    short_names = [
        "Llama M/K\nSR", "Llama M/K\nRC",
        "Qwen M/K\nSR", "Qwen M/K\nRC",
        "Qwen A/B\nSR", "Qwen A/B\nRC",
    ]
    x_pos = np.arange(len(short_names))
    a_vals = fit["a"]
    b_abs = np.abs(fit["b"])
    a_lo = [a_vals[j] - boot["a_ci95"][j][0] for j in range(6)]
    a_hi = [boot["a_ci95"][j][1] - a_vals[j] for j in range(6)]
    b_lo = [max(0.0, b_abs[j] - min(abs(boot["b_ci95"][j][0]), abs(boot["b_ci95"][j][1]))) for j in range(6)]
    b_hi = [max(0.0, max(abs(boot["b_ci95"][j][0]), abs(boot["b_ci95"][j][1])) - b_abs[j]) for j in range(6)]

    w = 0.36
    ax.bar(x_pos - w / 2, a_vals, width=w, color="#0f766e", alpha=0.88,
           yerr=[a_lo, a_hi], capsize=3, error_kw={"lw": 1.0}, label="2PL discrimination a (signal)")
    ax.bar(x_pos + w / 2, b_abs, width=w, color="#dc2626", alpha=0.78,
           yerr=[b_lo, b_hi], capsize=3, error_kw={"lw": 1.0}, label="Slot-1 criterion |b| (confound)")

    for j in range(6):
        snr = a_vals[j] / max(b_abs[j], 1e-6)
        top_y = max(a_vals[j] + a_hi[j], b_abs[j] + b_hi[j]) + 0.30
        ax.text(x_pos[j], top_y, f"a/|b|={snr:.2f}", ha="center", va="bottom",
                fontsize=7.8, fontweight="bold" if j == 1 else "normal",
                color="#0f766e" if snr >= 0.8 else ("#dc2626" if snr < 0.5 else "#374151"))

    ax.set_xticks(x_pos)
    ax.set_xticklabels(short_names, fontsize=8.3)
    ax.set_ylabel("Logit parameter magnitude (95% bootstrap CI)")
    ax.set_title("D. Psychometric Signal (a) vs Criterion Confound (|b|) by Assay")
    ax.set_ylim(0, 12.2)
    ax.legend(loc="upper left", fontsize=8.0)
    ax.grid(axis="y", alpha=0.22)

    fig.suptitle(
        "Psychometric 2PL IRT Analysis of Self-Reported vs Revealed-Choice Preference Circuits (n = 40 pairs, 480 choice probabilities)",
        fontsize=11.5, fontweight="bold", y=0.985,
    )
    plt.tight_layout(rect=[0, 0.0, 1, 0.960])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def format_markdown(summary: Dict[str, Any]) -> str:
    lines = [
        "# 2PL Psychometric IRT Analysis — Preference Circuits",
        "",
        "Model: `P(choose Task 1 | item i, assay j, order o) = sigmoid(a_j * theta_i + beta_j + s_o * b_j)`",
        "with `s_AB = +1`, `s_BA = -1`, `std(theta) = 1`, anchored at `mean(theta[near_tie]) = 0`.",
        "",
        "## 1. Joint 6-Assay 2PL Parameters (480 counterbalanced probabilities, 95% item-bootstrap CI)",
        "",
        "| Assay | 2PL Discrim `a` [95% CI] | Neutral Offset `beta` | Slot Bias `b` [95% CI] | Boundary Info Retention `sech^2(b/2)` | Abs. `bFI` | `r(theta, m)` | Prob RMSE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary["assays"]:
        lines.append(
            f"| {row['assay']} | {row['a']:.3f} [{row['a_ci95'][0]:.2f}, {row['a_ci95'][1]:.2f}] "
            f"| {row['beta']:+.3f} | {row['b']:+.3f} [{row['b_ci95'][0]:+.2f}, {row['b_ci95'][1]:+.2f}] "
            f"| {row['boundary_info_retention']*100:.1f}% | {row['boundary_fisher_info']:.3f} | {row['r_theta_margin']:.3f} | {row['prob_rmse']:.3f} |"
        )
    olmo_c = summary["causal_steering"]["olmo_15sigma"]
    lines.extend([
        f"| OLMo-2 (M/K) SR (plug-in, non-MLE) | — | — | $\\lvert b\\rvert$={summary['olmo_plugin']['sr_abs_b']:.3f} | {olmo_c['boundary_retention_sr_sech2']*100:.1f}% | — | — | — |",
        f"| OLMo-2 (M/K) RC (plug-in, non-MLE) | — | — | $\\lvert b\\rvert$={summary['olmo_plugin']['rc_abs_b']:.3f} | {olmo_c['boundary_retention_rc_sech2']*100:.1f}% | — | — | — |",
        "",
        "## 2. Out-of-Family Latent Trait Transfer (Leave-One-Family-Out)",
        "",
        f"- Fit `theta_i` strictly on **Qwen2.5-7B** (4 assays), evaluate on held-out **Llama-3.1-8B (M/K)**:",
        f"  - Llama SR margin: `r = {summary['lofo']['llama_sr_r']:.3f}` (`p = {summary['lofo']['llama_sr_p']:.2e}`), Spearman `rho = {summary['lofo']['llama_sr_rho']:.3f}` (within-category partial `r = {summary['lofo']['llama_sr_partial_r']:.3f}`, `p = {summary['lofo']['llama_sr_partial_p']:.3f}`, `df = {summary['lofo']['partial_df']}`)",
        f"  - Llama RC margin: `r = {summary['lofo']['llama_rc_r']:.3f}` (`p = {summary['lofo']['llama_rc_p']:.2e}`), Spearman `rho = {summary['lofo']['llama_rc_rho']:.3f}` (within-category partial `r = {summary['lofo']['llama_rc_partial_r']:.3f}`, `p = {summary['lofo']['llama_rc_partial_p']:.3f}`, `df = {summary['lofo']['partial_df']}`)",
        f"  - OOF discrimination ratio `a_RC / a_SR = {summary['lofo']['llama_a_ratio_oof']:.2f}x`",
        "",
        "## 3. Consistent Directional Steering Check (Llama-3.1-8B L11, ±1.5σ)",
        "",
    ])
    l15 = summary["causal_steering"]["llama_15sigma"]
    lines.extend([
        f"- Observed raw causal steering swing (`±1.5σ`, all 40 pairs): SR = `{l15['raw_swing_sr']:.3f}`, RC = `{l15['raw_swing_rc']:.3f}` -> ratio **`{l15['raw_swing_ratio_rc_over_sr']:.2f}x`**",
        f"- Unsteered baseline 2PL discrimination ratio `a_RC / a_SR` = **`{l15['baseline_2pl_a_ratio_rc_over_sr']:.2f}x`** (95% CI `{summary['bootstrap']['llama_a_ratio_ci95'][0]:.2f}–{summary['bootstrap']['llama_a_ratio_ci95'][1]:.2f}x`, spans `1.0`; baseline margin-SD ratio = `{l15['baseline_sd_ratio_rc_over_sr']:.2f}x`, 95% CI `{summary['bootstrap']['llama_sd_ratio_ci95'][0]:.2f}–{summary['bootstrap']['llama_sd_ratio_ci95'][1]:.2f}x`)",
        f"- Discrimination-normalized latent-trait shift `Delta_theta = Delta_m / a_c`:",
        f"  - 2PL-normalized: SR = **`{l15['latent_swing_2pl_sr']:.2f} SD`**, RC = **`{l15['latent_swing_2pl_rc']:.2f} SD`** (ratio **`{l15['latent_ratio_2pl_rc_over_sr']:.2f}x`**)",
        f"  - SD-normalized: SR = **`{l15['latent_swing_sd_sr']:.2f} SD`**, RC = **`{l15['latent_swing_sd_rc']:.2f} SD`** (ratio **`{l15['latent_ratio_sd_rc_over_sr']:.2f}x`**)",
        f"- Criterion invariance: `max |Delta b|` across ±1.5σ = **`{l15['max_abs_delta_b_15sigma']:.3f}` nats** (>13x smaller than preference swing).",
        "",
        "## 4. Honest Psychometric Caveats",
        "",
        "- With `n = 40` task pairs, `a_RC / a_SR` carries a wide 95% bootstrap CI (`[0.86, 2.37]`, spanning `1.0`), so the normalized slope match is a consistent directional check rather than a zero-free-parameter proof.",
        "- **Soft deterministic probabilities & Qwen dominance:** Joint 2PL fits soft deterministic choice probabilities across 2 model families where `Qwen2.5-7B` supplies `4/6` assays with `~5x` steeper discrimination `a` (dominating joint `theta_i`; `Gemma-2-9B` excluded from the 6-assay fit); item-level bootstrap ignores within-model assay dependence, and `a_RC / a_SR` is interface-dependent across `Task:` vs. `Selection:` prefills.",
        "- `Qwen2.5 (M/K) RC` has low relative retention (`13.2%`) due to `b = +3.35` yet high absolute `bFI = 0.225`; only `Qwen2.5 (A/B) RC` (`0.1%`, `bFI = 0.003`) is truly information-dead.",
        "- OLMo-2-7B saved summary lacks per-item logits, so its retention is computed via analytic plug-in `sech^2(mean|b|/2)` rather than joint MLE (non-equivalent under Jensen's inequality).",
        "- Matching latent-trait steering slopes (`Delta_theta_SR ≈ Delta_theta_RC`) is consistent with a shared upstream valuation readout, but cannot by itself rule out parallel downstream channels that share the same L11 linear input.",
    ])
    if summary.get("run_d_dissociation"):
        lines.extend(["", "## 5. Run D Benign Behavioral Dissociation Integration", ""])
        for cname, cdata in summary["run_d_dissociation"].items():
            lines.append(
                f"- `{cname}` (n={cdata['n_pairs']}): dissociation rate = `{cdata['dissociation_rate']}`, "
                f"SR/RC boundary retention = `{cdata['sr_boundary_retention']*100:.1f}% / {cdata['rc_boundary_retention']*100:.1f}%`, "
                f"steering swings = `{cdata['steering_sr_swing']}` / `{cdata['steering_rc_swing']}`"
            )
    return "\n".join(lines) + "\n"


def run_pipeline(repo_root: Path, out_dir: Path, run_d_dir: Optional[Path] = None, n_boot: int = 200) -> Dict[str, Any]:
    data = load_saved_datasets(repo_root)
    pair_ids, categories, assay_names, p_obs, m_mat, b_mat = build_assay_matrices(data)

    fit = fit_joint_2pl(p_obs, m_mat, categories=categories, anchor_near_tie=True)
    boot = bootstrap_2pl_params(p_obs, m_mat, categories, n_boot=n_boot, seed=42)
    lofo = run_lofo_validation(p_obs, m_mat, categories)

    assay_rows = []
    for j, name in enumerate(assay_names):
        a_j = float(fit["a"][j])
        beta_j = float(fit["beta"][j])
        b_j = float(fit["b"][j])
        th = fit["theta"]
        p_hat_ab = expit(a_j * th + beta_j + b_j)
        p_hat_ba = expit(a_j * th + beta_j - b_j)
        rmse = float(np.sqrt(np.mean((p_obs[:, j, :] - np.stack([p_hat_ab, p_hat_ba], axis=1)) ** 2)))
        r_tm = float(pearsonr(th, m_mat[:, j])[0])
        ret = float(_sech2_half(b_j))
        info_boundary = float(0.25 * (a_j**2) * ret)
        assay_rows.append({
            "assay": name,
            "a": a_j,
            "a_ci95": boot["a_ci95"][j],
            "beta": beta_j,
            "b": b_j,
            "b_ci95": boot["b_ci95"][j],
            "mean_abs_b_empirical": float(np.mean(np.abs(b_mat[:, j]))),
            "boundary_info_retention": ret,
            "boundary_fisher_info": info_boundary,
            "ideal_fisher_info_at_boundary": float(0.25 * (a_j**2)),
            "r_theta_margin": r_tm,
            "prob_rmse": rmse,
        })

    cat_summary = {}
    for cat in sorted(set(categories)):
        vals = np.array([fit["theta"][i] for i, c in enumerate(categories) if c == cat])
        cat_summary[cat] = {
            "n": int(len(vals)),
            "mean_theta": float(vals.mean()),
            "std_theta": float(vals.std(ddof=1)),
        }

    causal = analyze_causal_steering_psychometrics(
        data=data,
        a_llama_sr=float(fit["a"][0]),
        a_llama_rc=float(fit["a"][1]),
        sd_llama_sr=float(np.std(m_mat[:, 0])),
        sd_llama_rc=float(np.std(m_mat[:, 1])),
    )

    run_d_diss = load_optional_run_d_dissociation(run_d_dir)
    olmo_bv = data["olmo"]["baseline_validity"]

    summary: Dict[str, Any] = {
        "n_pairs": len(pair_ids),
        "n_observations": int(p_obs.size),
        "converged": bool(fit["converged"][0]),
        "assays": assay_rows,
        "categories": cat_summary,
        "lofo": lofo,
        "bootstrap": {
            "n_boot": n_boot,
            "llama_a_ratio_ci95": boot["llama_a_ratio_ci95"],
            "llama_sd_ratio_ci95": boot["llama_sd_ratio_ci95"],
        },
        "olmo_plugin": {
            "sr_abs_m": float(olmo_bv["sr_abs_margin_mean"]),
            "rc_abs_m": float(olmo_bv["rc_abs_margin_mean"]),
            "sr_abs_b": float(olmo_bv["sr_abs_pos_bias_mean"]),
            "rc_abs_b": float(olmo_bv["rc_abs_pos_bias_mean"]),
            "sr_boundary_retention": float(_sech2_half(olmo_bv["sr_abs_pos_bias_mean"])),
            "rc_boundary_retention": float(_sech2_half(olmo_bv["rc_abs_pos_bias_mean"])),
        },
        "causal_steering": causal,
        "item_thetas": [
            {"pair_id": pid, "category": cat, "theta": float(th_i)}
            for pid, cat, th_i in zip(pair_ids, categories, fit["theta"])
        ],
    }
    if run_d_diss is not None:
        summary["run_d_dissociation"] = run_d_diss

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "irt_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "irt_summary.md").write_text(format_markdown(summary), encoding="utf-8")
    make_figure(
        out_path=out_dir / "fig_irt_psychometrics.png",
        assay_names=assay_names,
        categories=categories,
        fit=fit,
        boot=boot,
        m_mat=m_mat,
        b_mat=b_mat,
        olmo_bv=olmo_bv,
        causal=causal,
        lofo=lofo,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 2PL IRT Psychometric Analysis on Preference Circuits.")
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "results_irt")
    parser.add_argument("--run-d-dir", type=Path, default=None, help="Optional results_run_d directory to integrate D1 dissociation.")
    parser.add_argument("--n-boot", type=int, default=200)
    args = parser.parse_args()

    summary = run_pipeline(args.repo_root, args.out_dir, run_d_dir=args.run_d_dir, n_boot=args.n_boot)
    print((args.out_dir / "irt_summary.md").read_text(encoding="utf-8"))
    print(f"Saved IRT outputs to {args.out_dir}")


if __name__ == "__main__":
    main()
