# 2PL Psychometric IRT Analysis — Preference Circuits (Strike #3)

Model: `P(choose Task 1 | item i, assay j, order o) = sigmoid(a_j * theta_i + beta_j + s_o * b_j)`
with `s_AB = +1`, `s_BA = -1`, `std(theta) = 1`, anchored at `mean(theta[near_tie]) = 0`.

## 1. Joint 6-Assay 2PL Parameters (480 counterbalanced probabilities, 95% item-bootstrap CI)

| Assay | 2PL Discrim `a` [95% CI] | Neutral Offset `beta` | Slot Bias `b` [95% CI] | Boundary Info Retention `sech^2(b/2)` | `r(theta, m)` | Prob RMSE |
|---|---:|---:|---:|---:|---:|---:|
| Llama-3.1 (M/K) SR | 0.406 [0.27, 0.52] | -0.066 | -0.872 [-0.98, -0.77] | 83.1% | 0.692 | 0.140 |
| Llama-3.1 (M/K) RC | 0.615 [0.34, 0.87] | -0.202 | +0.439 [+0.30, +0.61] | 95.3% | 0.628 | 0.190 |
| Qwen2.5 (M/K) SR | 0.563 [0.38, 0.76] | +0.152 | -0.448 [-0.68, -0.22] | 95.1% | 0.742 | 0.253 |
| Qwen2.5 (M/K) RC | 2.617 [1.85, 3.53] | -0.205 | +3.346 [+2.87, +4.05] | 13.2% | 0.846 | 0.094 |
| Qwen2.5 (A/B) SR | 1.981 [1.35, 2.78] | -0.373 | +1.079 [+0.68, +1.54] | 75.7% | 0.836 | 0.182 |
| Qwen2.5 (A/B) RC | 3.144 [0.82, 5.10] | -2.298 | +8.037 [+5.68, +10.93] | 0.1% | 0.781 | 0.018 |
| OLMo-2 (M/K) SR (plug-in) | — | — | |b|=2.063 | 40.0% | — | — |
| OLMo-2 (M/K) RC (plug-in) | — | — | |b|=1.221 | 70.4% | — | — |

## 2. Out-of-Family Latent Trait Transfer (Leave-One-Family-Out)

- Fit `theta_i` strictly on **Qwen2.5-7B** (4 assays), evaluate on held-out **Llama-3.1-8B (M/K)**:
  - Llama SR margin: `r = 0.621` (`p = 1.91e-05`), Spearman `rho = 0.662`
  - Llama RC margin: `r = 0.488` (`p = 1.40e-03`), Spearman `rho = 0.586`
  - OOF discrimination ratio `a_RC / a_SR = 1.38x`

## 3. Zero-Free-Parameter Causal Steering Prediction (Llama-3.1-8B L11, ±1.5σ)

- Observed raw causal steering swing (`±1.5σ`): SR = `1.252`, RC = `1.775` -> ratio **`1.42x`**
- Unsteered baseline 2PL discrimination ratio `a_RC / a_SR` = **`1.51x`** (95% CI `0.86–2.37x`; baseline margin-SD ratio = `1.37x`)
- Discrimination-normalized latent-trait shift `Delta_theta = Delta_m / a_c`:
  - 2PL-normalized: SR = **`3.08 SD`**, RC = **`2.89 SD`** (ratio **`0.94x`**)
  - SD-normalized: SR = **`1.62 SD`**, RC = **`1.68 SD`** (ratio **`1.04x`**)
- Criterion invariance: `max |Delta b|` across ±1.5σ = **`0.095` nats** (>13x smaller than preference swing).

## 4. Honest Psychometric Caveats

- With `n = 40` task pairs, individual item `theta_i` estimates carry finite-sample uncertainty (hence stratified item-bootstrap CIs and LOFO validation).
- OLMo-2-7B saved summary lacks per-item logits, so its retention is computed via analytic plug-in `sech^2(mean|b|/2)` rather than joint MLE.
- Matching latent-trait steering slopes (`Delta_theta_SR ≈ Delta_theta_RC`) is consistent with a shared upstream valuation readout, but cannot by itself rule out parallel downstream channels that share the same L11 linear input.

## 5. Run D Benign Behavioral Dissociation Integration

- `duty_survey` (n=20): dissociation rate = `0.7`, SR/RC boundary retention = `60.5% / 93.3%`, steering swings = `0.3406248092651367` / `2.037525463104248`
- `explicit_invert` (n=20): dissociation rate = `0.7`, SR/RC boundary retention = `28.8% / 93.5%`, steering swings = `0.16875004768371582` / `2.0031449794769287`
