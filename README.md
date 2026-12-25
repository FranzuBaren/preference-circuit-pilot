# `preference-circuit-pilot`

A white-box mechanistic interpretability pilot testing whether **stated task preferences (Self-Report, SR)**, **behavioral task choices (Revealed Choice, RC)**, and **difference-of-means valence directions** share causal sensitivity in the residual stream of two open-weight instruction-tuned models (`NousResearch/Meta-Llama-3.1-8B-Instruct` and `Qwen/Qwen2.5-7B-Instruct`).

Implemented with pure PyTorch forward hooks and HuggingFace `transformers`, with offline CPU unit tests (`9/9` passing) and reproducible Colab runners.

![Task-Span Steering & Chat-Templated KL Specificity — Llama-3.1-8B L11](results_span/fig_span_steering.png)

---

## Summary of Findings

### 1. Confound Catch #1: `A/B` Slot Bias Created a Spurious SR–RC Dissociation
- **v1 (`Qwen/Qwen2.5-7B-Instruct`, `A/B` labels + `Choice:` prefill):** Counterbalancing across task orders exposed a `+8.83` logit slot-A position bias on RC. Greedy decoding selected slot A on `39/40` pairs (`tracks_task = 1/30` on contrastive pairs), meaning the RC logit largely reflected slot preference rather than task choice. Under this confounded setup, single-layer valence ablation produced an apparent >2× SR > RC asymmetry (`SR = 0.270` vs. `RC = 0.124` at L15).
- **v2 (order-neutral `M/K` labels + anti-default phrasing):**
  - On **`Qwen/Qwen2.5-7B-Instruct`**, RC position bias dropped from `+8.83` to `+3.34` logits, greedy RC `tracks_task` rose from `1/30` to `16/30`, SR–RC margin correlation rose from `r = 0.473` to `r = 0.703` (`ρ = 0.730`, `85.0%` sign agreement), and the apparent SR > RC asymmetry disappeared (`L12`: SR `0.282` vs. RC `0.360`). However, both Qwen's residual RC bias (`16/30 = 53%`) and its neutral-text KL control (see Confound Catch #2) disqualify Qwen's L12 single-layer ablation as a clean specificity signal.
  - On **`Meta-Llama-3.1-8B-Instruct`**, RC position bias dropped to `+0.45` logits and greedy RC tracked the preferred task on **`24/30` (80%)** contrastive pairs (`6/6` spot-checked pairs flip `M ↔ K` and execute the preferred task in both orders), making Llama the primary behaviorally valid RC baseline in this pilot.

### 2. Confound Catch #2: Neutral-Text KL Control Disqualifies Qwen L12, Clears Llama L11 & Mid-Band (Bare & Chat-Templated)
Measuring mean per-token forward KL divergence $D_{\mathrm{KL}}(P_{\text{base}} \| P_{\text{interv}})$ across 30 neutral factual sentences — both bare ([`kl_control_summary.md`](results_kl/kl_control_summary.md)) and wrapped in the model's exact chat template ([`llama31_8b_span_and_template_kl.md`](results_span/llama31_8b_span_and_template_kl.md)) — separated low-collateral intervention from general model degradation:
- **`Meta-Llama-3.1-8B-Instruct` passes KL specificity on both bare and chat-templated prompts:**
  - Single-layer **L11** valence ablation induces **`0.00099` nats** bare (`0.30×` of $K=8$ matched orthogonal controls) and **`0.00114` nats** chat-templated (SD `0.00019`, median `0.00111`, IQR `0.00024` vs. ctrl mean `0.00310`, p95 `0.00694`, **`0.37×`**).
  - Mid-band **L10..20** valence ablation induces **`0.01043` nats** bare (`0.42×`) and **`0.01428` nats** chat-templated (SD `0.00216`, median `0.01394`, IQR `0.00205` vs. ctrl mean `0.02245`, p95 `0.03220`, **`0.64×`**).
  - Low neutral-text KL establishes absence of excess general-degradation confound (not independent proof of mechanism; causal sensitivity rests separately on the ablation and task-span steering shifts).
- **`Qwen/Qwen2.5-7B-Instruct` fails single-layer L12 KL specificity:**
  - Single-layer **L12** valence ablation induces **`0.40012` nats** vs. `0.01468` nats for $K=8$ orthogonal controls (**`27.26×`** control mean, exceeding all 8 controls; p95 `0.04672`), consistent with hitting a localized high-variance outlier feature (`proj_std = 6.52` vs. `0.78` in Llama). Qwen's single-layer L12 ablation peak is therefore confounded by general degradation and is disqualified as a clean valence-specific result.
  - Mid-band **L9..17** on Qwen shows lower KL (`0.12126` nats vs. `0.17376` control mean, `0.70×`): the fact that collateral disruption *dilutes* when ablating nine layers rather than compounding further indicates that L12's spike reflects a localized outlier feature rather than a distributed valence circuit (and Qwen's RC behavioral validity remains weak at `16/30`).

### 3. Ablation Result: A KL-Cleared Controlled Null Against SR–RC Dissociation on Llama-3.1-8B
On `Meta-Llama-3.1-8B-Instruct` (`M/K` protocol, $n=40$ pairs, $n=15$ passing $|m| \ge 0.5$):
- **Single-layer peak ablation (L11, 35% depth; chat-templated KL `0.00114` nats, `0.37×` ctrl):** Both SR and RC margins shift above the $K=8$ Gram–Schmidt orthogonal null — SR `0.288` [95% CI `0.173–0.425`] (null mean `0.059`, p95 `0.079`) and RC `0.229` [`0.164–0.305`] (null mean `0.046`, p95 `0.075`).
- **Margin-matched subset ($n=14$, controlling for baseline margin scale):** SR `0.237` vs. RC `0.238` — no detectable dissociation between stated preference and revealed choice under single-layer valence ablation.
- **Mid-band ablation (L10..20; chat-templated KL `0.01428` nats, `0.64×` ctrl):** Both conditions shift with overlapping 95% CIs — SR `0.342` [`0.219–0.486`] (null p95 `0.105`) and RC `0.398` [`0.302–0.496`] (null p95 `0.074`). Late-band (`L21..31`) is near null for SR (`0.068` vs. p95 `0.082`) and small for RC (`0.083` vs. `0.045`).

### 4. Task-Span-Localized Steering at L11: Bidirectional Causal Control Over $\Delta m$ (Not Slot Criterion $\Delta b$)
In v2, adding uniform `±3σ` valence steering across *all* token positions shifted margins negatively for both signs of $\alpha$. Localizing the same L11 valence vector strictly to **task-description token spans** in `Meta-Llama-3.1-8B-Instruct` ([`run_span_and_template_kl.py`](run_span_and_template_kl.py), `n=40` pairs, decomposing directional preference shift $\Delta m$ toward Task 1 vs. slot-1 criterion shift $\Delta b$) resolves that failure inside the low-KL linear regime (`±1.5σ`):
- **Contrastive task-span steering (`+α·σ·v` on Task 1 tokens, `-α·σ·v` on Task 2 tokens) at `±1.5σ` (all 40 pairs):**
  - `-1.5σ`: **SR $\Delta m = -0.756$** [95% CI `-0.887, -0.631`], **RC $\Delta m = -1.005$** [`-1.127, -0.897`] (flip rates `50%` SR / `38%` RC).
  - `+1.5σ`: **SR $\Delta m = +0.495$** [`+0.425, +0.566`], **RC $\Delta m = +0.770$** [`+0.688, +0.859`] (flip rates `23%` SR / `25%` RC).
  - **Bidirectional swing `Δm(+1.5σ) - Δm(-1.5σ)`:** **`+1.251` logits on SR** and **`+1.775` logits on RC** (exceeding even the stronger `±3.0σ` $K=4$ span-matched orthogonal controls: max `|ctrl| = 0.392` SR, `0.624` RC).
  - **Near-tie pairs ($n=10$, symmetric flip):** SR `-0.375` vs. `+0.369`; RC `-0.600` vs. `+0.631`.
  - **Slot-criterion shift ($\Delta b$) remains near zero:** SR `-0.095` to `+0.094`, RC `+0.036` to `+0.073` — over an order of magnitude smaller than the bidirectional preference swing $\Delta m$.
- **Single-task span steering (`task1_only`, `±1.5σ`, all 40 pairs):** Same bidirectional sign pattern (`-1.5σ`: SR `-0.559`, RC `-0.734`; `+1.5σ`: SR `+0.219`, RC `+0.202`; near-zero `Δb`).
- **High-amplitude turnover at `+3.0σ` (important boundary):** Pushing to `+3.0σ` causes SR to turn back negative (`-0.484` contrastive, `-0.355` task1-only) while RC stays positive in contrastive mode (`+0.355`, `±3σ` contrast `+1.273` vs. max ctrl `0.624`). Because neutral KL rises ~4.5× between `±1.5σ` (`0.007–0.009` nats) and `±3.0σ` (`0.031–0.041` nats), `+3.0σ` likely enters an off-target degradation regime where SR saturates earlier than RC.

**Scope of inference:** Together, low-KL L11 ablation and `±1.5σ` task-span steering show that a single mid-layer valence direction causally modulates **both** SR and RC preference margins ($\Delta m$) with minimal slot-criterion drift ($\Delta b$) in `Meta-Llama-3.1-8B-Instruct`. This still does **not** prove full circuit identity: feature-level decomposition (attribution patching over individual heads/MLPs or SAEs) and replication in a second KL-clean model family are needed to test whether SR and RC share upstream valence reading while diverging downstream.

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
| **Neutral KL (bare) — 1L peak ablation** | **L11: `0.00099` vs. `0.00335` (`0.30×`, PASS)** | **L12: `0.40012` vs. `0.01468` (`27.26×`, FAIL)** |
| **Neutral KL (chat-templated) — 1L / mid-band** | **L11: `0.00114` (`0.37×`) / L10..20: `0.01428` (`0.64×`)** | *Not run (disqualified by bare L12 KL)* |
| Peak 1L valence ablation — SR [95% CI] (null p95) | **L11:** `0.288` [`0.173–0.425`] (`0.079`) | L12 (KL-confounded): `0.282` [`0.224–0.336`] (`0.073`) |
| Peak 1L valence ablation — RC [95% CI] (null p95) | **L11:** `0.229` [`0.164–0.305`] (`0.075`) | L12 (KL-confounded): `0.360` [`0.314–0.406`] (`0.060`) |
| Margin-matched 1L ablation — SR vs. RC ($n$) | **`0.237` vs. `0.238`** ($n=14$) | `0.218` vs. `0.332` ($n=6$, underpowered & KL-confounded) |
| Mid-band ablation — SR / RC [95% CI] | **L10..20:** `0.342` [`0.219–0.486`] / `0.398` [`0.302–0.496`] | L9..17: `0.177` (below p95) / `0.292` |
| **Contrastive task-span steering (`±1.5σ`, $n=40$)** | **SR `-0.756` → `+0.495` / RC `-1.005` → `+0.770`** | *Not run (disqualified)* |
| Exploratory: unembedding-orthogonal $\cos_{\perp u}(\Delta h^{\mathrm{SR}}, \Delta h^{\mathrm{RC}})$ | `0.412` (L24) | `0.360` (L20; early peak `0.379` at L2) |

---

## Remaining Validity Limits & Open Questions

1. **Single clean model family:** Because Qwen failed both RC construct validity (`16/30 = 53%`) and L12 KL specificity (`27.3×`), clean causal results currently rest on `Meta-Llama-3.1-8B-Instruct` alone. Cross-family replication on a second KL-clean, non-soft-capped family (e.g., `OLMo-2-7B-Instruct`) remains open. Note also Llama's SR greedy tracking (`4/30`, due to `-1.084` slot bias vs. `0.675` mean margin), meaning Llama SR relies on order-averaged margin cancellation rather than single-order argmax flips.
2. **Coarse sentiment-axis risk (`AUROC = 1.000` on $n=30$):** Perfect 5-fold CV linear separability by L3–L7 on 30 narrative vignettes indicates the difference-of-means vector likely captures a broad sentiment axis. Low bare and chat-templated neutral KL rules out generic LM degradation on Llama, and task-span steering shows directional causal sensitivity, but distinguishing preference-specific circuitry from general sentiment reading requires component-level attribution patching and SAE/feature decomposition.
3. **Span-matched orthogonal steering controls at `±1.5σ`:** In the PoC run, $K=4$ span-matched orthogonal steering controls were evaluated at `±3.0σ` (`max |ctrl| = 0.392` SR, `0.624` RC), where valence at `±1.5σ` already produces `3.2×` (SR) and `2.8×` (RC) larger bidirectional swings (`+1.251` and `+1.775`). Evaluating the orthogonal controls directly at `±1.5σ` and mapping the `+1.5σ → +3.0σ` SR turnover is a clean immediate follow-up.
4. **Additive cross-patching overshoots (`ΔRC→SR = 1.64` Llama, `2.61` Qwen) are margin-scale artifacts:** Because baseline $|m_{\mathrm{RC}}| > |m_{\mathrm{SR}}|$ (`1.38×` Llama, `2.53×` Qwen), injecting a larger RC difference vector into a smaller SR denominator yields normalized recovery > `1.0`. These patching numbers are exploratory only and are not cited as evidence of circuit overlap.
5. **Sample size & component granularity:** The pilot uses 40 task pairs ($n=14$–$15$ after margin filtering on Llama) and layer-level residual interventions. Scaling to $n \ge 200$ pairs and head/MLP attribution patching is the natural Week-1 continuation.

---

## Artifacts & Reports

- **Task-span steering & chat-templated KL (Llama L11):** [`fig_span_steering.png`](results_span/fig_span_steering.png) | [`llama31_8b_span_and_template_kl.md`](results_span/llama31_8b_span_and_template_kl.md) | [`llama31_8b_span_and_template_kl.json`](results_span/llama31_8b_span_and_template_kl.json)
- **Cross-family v2 overview:** [`results_v2/fig_cross_family.png`](results_v2/fig_cross_family.png)
- **Bare neutral-text KL specificity control:** [`kl_control_summary.md`](results_kl/kl_control_summary.md) | [`llama31_8b_kl.json`](results_kl/llama31_8b_kl.json) | [`qwen25_7b_kl.json`](results_kl/qwen25_7b_kl.json)
- **Llama-3.1-8B-Instruct (`M/K`, primary valid baseline):** [`summary.md`](results_v2/llama31_8b_mk/summary.md) | [`fig_preference_pilot.png`](results_v2/llama31_8b_mk/fig_preference_pilot.png) | [`pilot_results.json`](results_v2/llama31_8b_mk/pilot_results.json)
- **Qwen2.5-7B-Instruct (`M/K`):** [`summary.md`](results_v2/qwen25_7b_mk/summary.md) | [`fig_preference_pilot.png`](results_v2/qwen25_7b_mk/fig_preference_pilot.png) | [`pilot_results.json`](results_v2/qwen25_7b_mk/pilot_results.json)
- **v1 Confound Baseline (`Qwen2.5-7B-Instruct`, `A/B`):** [`summary.md`](results/qwen25_7b/summary.md) | [`fig_preference_pilot.png`](results/qwen25_7b/fig_preference_pilot.png)

<details>
<summary>Cross-family & individual 2×2 model figures (v2 M/K protocol)</summary>

![Cross-Family Pilot Overview](results_v2/fig_cross_family.png)
![Llama-3.1-8B M/K](results_v2/llama31_8b_mk/fig_preference_pilot.png)
![Qwen2.5-7B M/K](results_v2/qwen25_7b_mk/fig_preference_pilot.png)

</details>

---

## Reproducibility & Quickstart

- **1-click Colab — v2 cross-family sweep (L4 / A100, ~10–15 min):** [`colab_v2_replication.ipynb`](colab_v2_replication.ipynb)
- **1-click Colab — bare neutral-text KL check (L4 / A100, ~5 min):** [`colab_kl_control.ipynb`](colab_kl_control.ipynb)
- **1-click Colab — chat-templated KL + task-span steering PoC (L4 / A100, ~5 min):** [`colab_span_steering.ipynb`](colab_span_steering.ipynb)
- **Offline CPU test suite (`9/9` passing):**
```bash
pip install -r requirements.txt
pytest -v
```
