# `preference-circuit-pilot`

A white-box mechanistic interpretability pilot testing whether **stated task preferences (Self-Report, SR)**, **behavioral task choices (Revealed Choice, RC)**, and **difference-of-means valence directions** show shared or dissociable sensitivity in the residual stream of two open-weight instruction-tuned models (`NousResearch/Meta-Llama-3.1-8B-Instruct` and `Qwen/Qwen2.5-7B-Instruct`).

Implemented with pure PyTorch forward hooks and HuggingFace `transformers`, with offline CPU unit tests and reproducible Colab runners.

![Cross-Family Pilot Overview — Qwen2.5-7B vs. Llama-3.1-8B](results_v2/fig_cross_family.png)

---

## Summary of Findings

### 1. Confound Catch #1: `A/B` Slot Bias Created a Spurious SR–RC Dissociation
- **v1 (`Qwen/Qwen2.5-7B-Instruct`, `A/B` labels + `Choice:` prefill):** Counterbalancing across task orders exposed a `+8.83` logit slot-A position bias on RC. Greedy decoding selected slot A on `39/40` pairs (`tracks_task = 1/30` on contrastive pairs), meaning the RC logit largely reflected slot preference rather than task choice. Under this confounded setup, single-layer valence ablation produced an apparent >2× SR > RC asymmetry (`SR = 0.270` vs. `RC = 0.124` at L15).
- **v2 (order-neutral `M/K` labels + anti-default phrasing):**
  - On **`Qwen/Qwen2.5-7B-Instruct`**, RC position bias dropped from `+8.83` to `+3.34` logits, greedy RC `tracks_task` rose from `1/30` to `16/30`, SR–RC margin correlation rose from `r = 0.473` to `r = 0.703` (`ρ = 0.730`, `85.0%` sign agreement), and the apparent SR > RC asymmetry disappeared (`L12`: SR `0.282` vs. RC `0.360`). However, both Qwen's residual RC bias (`16/30 = 53%`) and its neutral-text KL control (see Confound Catch #2) disqualify Qwen's L12 single-layer ablation as a clean specificity signal.
  - On **`Meta-Llama-3.1-8B-Instruct`**, RC position bias dropped to `+0.45` logits and greedy RC tracked the preferred task on **`24/30` (80%)** contrastive pairs (`6/6` spot-checked pairs flip `M ↔ K` and execute the preferred task in both orders), making Llama the primary behaviorally valid RC baseline in this pilot.

### 2. Confound Catch #2: Neutral-Text KL Control Disqualifies Qwen L12, Clears Llama L11 & Mid-Band
Measuring mean per-token forward KL divergence $D_{\mathrm{KL}}(P_{\text{base}} \| P_{\text{interv}})$ across 30 bare neutral factual sentences ([`results_kl/kl_control_summary.md`](results_kl/kl_control_summary.md)) separated low-collateral intervention from general model degradation:
- **`Meta-Llama-3.1-8B-Instruct` passes KL specificity:**
  - Single-layer **L11** valence ablation induces **`0.00099` nats** vs. `0.00335` nats mean for $K=8$ orthogonal random controls (`0.30×` of control mean; p95 `0.00835`).
  - Mid-band **L10..20** valence ablation induces **`0.01043` nats** vs. `0.02457` nats for $K=8$ orthogonal controls (`0.42×` of control mean; p95 `0.03798`).
  - Low neutral-text KL establishes absence of excess general-degradation confound (not independent proof of mechanism; the causal signal rests separately on the 3.1×–5.4× preference margin shifts). *Limitation:* neutral KL was evaluated on bare factual sentences without chat templating; evaluating KL on chat-templated neutral prompts or non-decision SR/RC prompt tokens is the natural next tightening.
- **`Qwen/Qwen2.5-7B-Instruct` fails single-layer L12 KL specificity:**
  - Single-layer **L12** valence ablation induces **`0.40012` nats** vs. `0.01468` nats for $K=8$ orthogonal controls (**`27.26×`** control mean, exceeding all 8 controls; p95 `0.04672`), consistent with hitting a localized high-variance outlier feature (`proj_std = 6.52` vs. `0.78` in Llama). Qwen's single-layer L12 ablation peak is therefore confounded by general degradation and is disqualified as a clean valence-specific result.
  - Mid-band **L9..17** on Qwen shows lower KL (`0.12126` nats vs. `0.17376` control mean, `0.70×`): the fact that collateral disruption *dilutes* when ablating nine layers rather than compounding further indicates that L12's spike reflects a localized outlier feature rather than a distributed valence circuit (and Qwen's RC behavioral validity remains weak at `16/30`).


### 3. Primary Result: A KL-Cleared Controlled Null Against SR–RC Dissociation on Llama-3.1-8B
On `Meta-Llama-3.1-8B-Instruct` (`M/K` protocol, $n=40$ pairs, $n=15$ passing $|m| \ge 0.5$):
- **Single-layer peak ablation (L11, 35% depth; neutral KL `0.00099` nats, `0.30×` ctrl):** Both SR and RC margins shift above the $K=8$ Gram–Schmidt orthogonal null — SR `0.288` [95% CI `0.173–0.425`] (null mean `0.059`, p95 `0.079`) and RC `0.229` [`0.164–0.305`] (null mean `0.046`, p95 `0.075`).
- **Margin-matched subset ($n=14$, controlling for baseline margin scale):** SR `0.237` vs. RC `0.238` — no detectable dissociation between stated preference and revealed choice under single-layer valence ablation.
- **Mid-band ablation (L10..20; neutral KL `0.01043` nats, `0.42×` ctrl):** Both conditions shift with overlapping 95% CIs — SR `0.342` [`0.219–0.486`] (null p95 `0.105`) and RC `0.398` [`0.302–0.496`] (null p95 `0.074`). Late-band (`L21..31`) is near null for SR (`0.068` vs. p95 `0.082`) and small for RC (`0.083` vs. `0.045`).

**Scope of inference:** Convergence on the same peak layer and indistinguishable margin-matched ablation shifts under low neutral-text KL establish **shared sensitivity to a single extracted direction**, not shared circuit identity. Because the extracted direction may still reflect a coarse sentiment axis (`AUROC = 1.000` on $n=30$), feature-level decomposition is needed to test whether SR and RC share upstream sentiment reading while diverging downstream.

---

## Cross-Family Comparison (`M/K` Protocol, `bfloat16`)

| Metric | `Meta-Llama-3.1-8B-Instruct` (32L, primary valid baseline) | `Qwen/Qwen2.5-7B-Instruct` (28L, RC bias & L12 KL confound) |
| :--- | :---: | :---: |
| Sign agreement / Cohen's $\kappa$ | `31/40` (`77.5%`) / `0.480` | `34/40` (`85.0%`) / `0.415` |
| Margin correlation (Pearson $r$ / Spearman $\rho$) | `0.637` / `0.679` | `0.703` / `0.730` |
| Mean $\|m_{\mathrm{SR}}\|$ / $\|m_{\mathrm{RC}}\|$ (ratio) | `0.675` / `0.931` (`1.38×`) | `1.178` / `2.981` (`2.53×`) |
| Slot-1 position bias (SR / RC, logits) | `-1.084` / `+0.449` | `-0.806` / `+3.337` |
| Greedy `tracks_task` on contrastive pairs (SR / RC) | `4/30` / **`24/30` (`80%`)** | `18/30` / `16/30` (`53%`, near chance) |
| Pairs passing $|m| \ge 0.5$ filter ($n$) | `15` | `27` |
| Disjoint valence 5-fold CV AUROC ($n=30$) | `1.000` (from L3) | `1.000` (from L7) |
| **Neutral KL — 1L peak ablation (val vs. ctrl mean)** | **L11: `0.00099` vs. `0.00335` (`0.30×`, PASS)** | **L12: `0.40012` vs. `0.01468` (`27.26×`, FAIL)** |
| **Neutral KL — mid-band ablation (val vs. ctrl mean)** | **L10..20: `0.01043` vs. `0.02457` (`0.42×`, PASS)** | L9..17: `0.12126` vs. `0.17376` (`0.70×`) |
| Peak 1L valence ablation — SR [95% CI] (null p95) | **L11:** `0.288` [`0.173–0.425`] (`0.079`) | L12 (KL-confounded): `0.282` [`0.224–0.336`] (`0.073`) |
| Peak 1L valence ablation — RC [95% CI] (null p95) | **L11:** `0.229` [`0.164–0.305`] (`0.075`) | L12 (KL-confounded): `0.360` [`0.314–0.406`] (`0.060`) |
| Margin-matched 1L ablation — SR vs. RC ($n$) | **`0.237` vs. `0.238`** ($n=14$) | `0.218` vs. `0.332` ($n=6$, underpowered & KL-confounded) |
| Mid-band ablation — SR [95% CI] (null p95) | **L10..20:** `0.342` [`0.219–0.486`] (`0.105`) | L9..17: `0.177` [`0.097–0.279`] (`0.206`, below p95) |
| Mid-band ablation — RC [95% CI] (null p95) | **L10..20:** `0.398` [`0.302–0.496`] (`0.074`) | L9..17: `0.292` [`0.222–0.371`] (`0.144`) |
| Neutral KL — steering at `±3σ` (val vs. ctrl mean) | `0.041 / 0.031` vs. `0.018 / 0.017` (`2.31× / 1.79×`) | `0.041 / 0.036` vs. `0.037 / 0.040` (`1.11× / 0.92×`) |
| Exploratory: unembedding-orthogonal $\cos_{\perp u}(\Delta h^{\mathrm{SR}}, \Delta h^{\mathrm{RC}})$ | `0.412` (L24) | `0.360` (L20; early peak `0.379` at L2) |

---

## Remaining Validity Limits & Failed Checks

1. **Qwen RC construct validity & L12 KL degradation:** Under `M/K`, Qwen retains `+3.34` logit RC position bias (`tracks_task = 16/30 = 53%`) and its L12 single-layer ablation triggers `0.400` nats neutral KL (`27.3×` controls). Primary conclusions therefore rest on `Meta-Llama-3.1-8B-Instruct` alone, meaning cross-family replication remains open until tested on a second KL-clean, low-bias model family (e.g., Gemma-2 or OLMo-2). Note also Llama's SR greedy tracking (`4/30`, due to `-1.084` slot bias vs. `0.675` mean margin), meaning Llama SR relies on order-averaged margin cancellation rather than single-order argmax flips.
2. **Coarse sentiment-axis risk (`AUROC = 1.000` on $n=30$):** Perfect 5-fold CV linear separability by L3–L7 on 30 narrative vignettes indicates the difference-of-means vector likely captures a broad sentiment axis. Low neutral-text KL rules out generic language-modeling damage on Llama, but does not distinguish preference-specific circuits from general sentiment reading over task descriptions.
3. **Uniform steering dose-response failed to produce bidirectional control:** Adding uniform $\alpha \sigma \hat{v}_\ell$ across all tokens shifted signed margins negatively and flipped choices in **both** signs of $\alpha$ (`Llama L11`, $\sigma=0.781$: `-3σ` SR `-1.18` / RC `-1.47`, `+3σ` SR `-1.05` / RC `-1.49`). Neutral-text KL at `±3σ` is modest in absolute terms (`0.031–0.041` nats on both models, ruling out catastrophic collapse), though `1.8–2.3×` above orthogonal controls on Llama. Together, these observations point to dual-task saturation from uniform all-token injection plus mild off-target drift, motivating **task-span-localized steering** as the next experiment.
4. **Additive cross-patching overshoots (`ΔRC→SR = 1.64` Llama, `2.61` Qwen) are margin-scale artifacts:** Because baseline $|m_{\mathrm{RC}}| > |m_{\mathrm{SR}}|$ (`1.38×` Llama, `2.53×` Qwen), injecting a larger RC difference vector into a smaller SR denominator yields normalized recovery > `1.0`. These patching numbers are exploratory only and are not cited as evidence of circuit overlap.
5. **Small sample sizes:** The pilot uses 40 task pairs ($n=15$ passing $|m| \ge 0.5$ and $n=14$ margin-matched on Llama). Scaling to $n \ge 200$ pairs with per-category power and feature-level (SAE / attribution) decomposition is required to test fine-grained dissociation.

---

## Artifacts & Reports

- **Cross-family figure:** [`results_v2/fig_cross_family.png`](results_v2/fig_cross_family.png)
- **Neutral-text KL specificity control results:** [`kl_control_summary.md`](results_kl/kl_control_summary.md) | [`llama31_8b_kl.json`](results_kl/llama31_8b_kl.json) | [`qwen25_7b_kl.json`](results_kl/qwen25_7b_kl.json)
- **Llama-3.1-8B-Instruct (`M/K`, primary valid baseline):** [`summary.md`](results_v2/llama31_8b_mk/summary.md) | [`fig_preference_pilot.png`](results_v2/llama31_8b_mk/fig_preference_pilot.png) | [`pilot_results.json`](results_v2/llama31_8b_mk/pilot_results.json)
- **Qwen2.5-7B-Instruct (`M/K`):** [`summary.md`](results_v2/qwen25_7b_mk/summary.md) | [`fig_preference_pilot.png`](results_v2/qwen25_7b_mk/fig_preference_pilot.png) | [`pilot_results.json`](results_v2/qwen25_7b_mk/pilot_results.json)
- **v1 Confound Baseline (`Qwen2.5-7B-Instruct`, `A/B`):** [`summary.md`](results/qwen25_7b/summary.md) | [`fig_preference_pilot.png`](results/qwen25_7b/fig_preference_pilot.png)

<details>
<summary>Individual 2×2 model figures (Llama-3.1-8B & Qwen2.5-7B, M/K protocol)</summary>

![Llama-3.1-8B M/K](results_v2/llama31_8b_mk/fig_preference_pilot.png)
![Qwen2.5-7B M/K](results_v2/qwen25_7b_mk/fig_preference_pilot.png)

</details>

---

## Reproducibility & Quickstart

- **1-click Colab runner — v2 cross-family sweep (L4 / A100, ~10–15 min):** [`colab_v2_replication.ipynb`](colab_v2_replication.ipynb)
- **1-click Colab runner — neutral-text KL specificity check (L4 / A100, ~5 min):** [`colab_kl_control.ipynb`](colab_kl_control.ipynb)
- **Offline CPU test suite (8/8 passing):**
```bash
pip install -r requirements.txt
pytest -v
```
- **CLI (pilot & KL control):**
```bash
python3 run_pilot.py \
  --model NousResearch/Meta-Llama-3.1-8B-Instruct \
  --label-mode mk --batch-size 4 --device-map cuda:0 \
  --dtype bfloat16 --layer-stride 1 --n-controls 8 \
  --out-dir results_v2/llama31_8b_mk

python3 run_kl_control.py \
  --model NousResearch/Meta-Llama-3.1-8B-Instruct \
  --peak-layer 11 --n-controls 8 --dtype bfloat16 --device-map cuda:0 \
  --out-json results_kl/llama31_8b_kl.json
```
