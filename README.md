# `preference-circuit-pilot`

[![Offline Verification CI](https://github.com/FranzuBaren/preference-circuit-pilot/actions/workflows/ci.yml/badge.svg)](https://github.com/FranzuBaren/preference-circuit-pilot/actions/workflows/ci.yml)

A white-box mechanistic interpretability pilot testing whether **stated task preferences (Self-Report, SR)**, **behavioral task choices (Revealed Choice, RC)**, and **difference-of-means valence directions** share causal mechanisms in open-weight instruction-tuned models (`NousResearch/Meta-Llama-3.1-8B-Instruct` and `Qwen/Qwen2.5-7B-Instruct`).

Implemented with pure PyTorch forward/backward hooks and HuggingFace `transformers`, with offline CPU unit tests (`10/10` passing) and 1-click Colab runners.

### At-a-Glance Verdict

| Check | Result | Status |
| :--- | :--- | :---: |
| **1. Label-bias audit (`A/B → M/K`)** | `A/B` RC had `+8.83` slot-A bias (`1/30` task-tracking), producing a spurious >2× SR–RC gap. Order-neutral `M/K` clears `Llama-3.1-8B` (`24/30`, `80%`); `Qwen2.5-7B` remains bias-limited (`16/30`, `53%`). | Confound caught |
| **2. Neutral-text KL specificity** | `Llama-3.1-8B` L11 clears bare (`0.30×`) and chat-templated (`0.37×`) $K=8$ orthogonal controls. `Qwen2.5-7B` L12 hits `0.400` nats (`27.26×` ctrl, `proj_std = 6.52`). | Llama PASS · Qwen DISQUALIFIED |
| **3. Layer ablation (`Llama` L11)** | Above orthogonal null on both SR (`0.288`) and RC (`0.229`); margin-matched ($n=14$): **SR `0.237` vs. RC `0.238`**. | Controlled null (no dissociation) |
| **4. Task-span steering (`Llama` L11, `±1.5σ`)** | Bidirectional swing on preference margin $\Delta m$: **SR `+1.251` (`8.6×` ctrl)**, **RC `+1.775` (`7.8×` ctrl)**; slot-criterion shift `Δb ≈ 0` (`< 0.10` logits); symmetric near-ties. | Clean positive causal signal |
| **5. Component AtP & split-half ablation** | Across `1,024` heads: **`r = 0.922`**, **`9/10` top-10 overlap** (`#1 L17H24`). Held-out `Shared-16` fails KL (`28.7×` ctrl, `L24–L31` label-mover entanglement); raw `SR − RC` AtP selected shared suppressors. | Overlap positive · Dissociation OPEN |

![Component-Level Localization, Overlap & Held-Out Dissociation — Llama-3.1-8B](results_components/fig_component_localization.png)

---

## Summary of Findings

### 1. Confound Catch #1: `A/B` Slot Bias Created a Spurious SR–RC Dissociation
- **v1 (`Qwen/Qwen2.5-7B-Instruct`, `A/B` labels + `Choice:` prefill):** Counterbalancing across task orders exposed a `+8.83` logit slot-A position bias on RC. Greedy decoding selected slot A on `39/40` pairs (`tracks_task = 1/30` on contrastive pairs), meaning the RC logit largely reflected slot preference rather than task choice. Under this confounded setup, single-layer valence ablation produced an apparent >2× SR > RC asymmetry (`SR = 0.270` vs. `RC = 0.124` at L15).
- **v2 (order-neutral `M/K` labels + anti-default phrasing):**
  - On **`Qwen/Qwen2.5-7B-Instruct`**, RC position bias dropped from `+8.83` to `+3.34` logits, greedy RC `tracks_task` rose from `1/30` to `16/30`, SR–RC margin correlation rose from `r = 0.473` to `r = 0.703` (`ρ = 0.730`, `85.0%` sign agreement), and the apparent SR > RC asymmetry disappeared (`L12`: SR `0.282` vs. RC `0.360`). However, both Qwen's residual RC bias (`16/30 = 53%`) and its neutral-text KL control (Confound Catch #2) disqualify Qwen's L12 single-layer ablation as a clean specificity signal.
  - On **`Meta-Llama-3.1-8B-Instruct`**, RC position bias dropped to `+0.45` logits and greedy RC tracked the preferred task on **`24/30` (80%)** contrastive pairs (`6/6` spot-checked pairs flip `M ↔ K` and execute the preferred task in both orders), making Llama the primary behaviorally valid RC baseline in this pilot.

### 2. Confound Catch #2: Neutral-Text KL Control Disqualifies Qwen L12, Clears Llama L11 & Mid-Band (Bare & Chat-Templated)
Measuring mean per-token forward KL divergence $D_{\mathrm{KL}}(P_{\text{base}} \| P_{\text{interv}})$ across 30 neutral factual sentences — both bare ([`kl_control_summary.md`](results_kl/kl_control_summary.md)) and wrapped in the model's exact chat template ([`llama31_8b_span_and_template_kl.md`](results_span/llama31_8b_span_and_template_kl.md)) — separated low-collateral intervention from general model degradation:
- **`Meta-Llama-3.1-8B-Instruct` passes KL specificity on both bare and chat-templated prompts:**
  - Single-layer **L11** valence ablation induces **`0.00099` nats** bare (`0.30×` of $K=8$ matched orthogonal controls) and **`0.00114` nats** chat-templated (SD `0.00019`, median `0.00111`, IQR `0.00024` vs. ctrl mean `0.00310`, p95 `0.00694`, **`0.37×`**).
  - Mid-band **L10..20** valence ablation induces **`0.01043` nats** bare (`0.42×`) and **`0.01428` nats** chat-templated (SD `0.00216`, median `0.01394`, IQR `0.00205` vs. ctrl mean `0.02245`, p95 `0.03220`, **`0.64×`**).
  - Low neutral-text KL establishes absence of excess general-degradation confound (not independent proof of mechanism; causal sensitivity rests separately on the ablation and task-span steering shifts).
- **`Qwen/Qwen2.5-7B-Instruct` fails single-layer L12 KL specificity:**
  - Single-layer **L12** valence ablation induces **`0.40012` nats** vs. `0.01468` nats for $K=8$ orthogonal controls (**`27.26×`** control mean, exceeding all 8 controls; p95 `0.04672`), consistent with hitting a localized high-variance outlier feature (`proj_std = 6.52` vs. `0.78` in Llama). Qwen's single-layer L12 ablation peak is therefore confounded by general degradation and is disqualified as a clean valence-specific result.
  - Mid-band **L9..17** on Qwen shows lower KL (`0.12126` nats vs. `0.17376` control mean, `0.70×`): collateral disruption *diluting* across nine layers rather than compounding further indicates that L12's spike reflects a localized outlier feature rather than a distributed valence circuit.

### 3. Layer-Level Ablation: A KL-Cleared Controlled Null Against SR–RC Dissociation on Llama-3.1-8B
On `Meta-Llama-3.1-8B-Instruct` (`M/K` protocol, $n=40$ pairs, $n=15$ passing $|m| \ge 0.5$):
- **Single-layer peak ablation (L11, 35% depth; chat-templated KL `0.00114` nats, `0.37×` ctrl):** Both SR and RC margins shift above the $K=8$ Gram–Schmidt orthogonal null — SR `0.288` [95% CI `0.173–0.425`] (null mean `0.059`, p95 `0.079`) and RC `0.229` [`0.164–0.305`] (null mean `0.046`, p95 `0.075`).
- **Margin-matched subset ($n=14$, controlling for baseline margin scale):** SR `0.237` vs. RC `0.238` — no detectable dissociation under single-layer valence ablation.
- **Mid-band ablation (L10..20; chat-templated KL `0.01428` nats, `0.64×` ctrl):** Overlapping 95% CIs — SR `0.342` [`0.219–0.486`] (null p95 `0.105`) and RC `0.398` [`0.302–0.496`] (null p95 `0.074`). Late-band (`L21..31`) is near null for SR (`0.068` vs. p95 `0.082`) and small for RC (`0.083` vs. `0.045`).

### 4. Task-Span-Localized Steering at L11: Bidirectional Causal Control Over $\Delta m$ (Not Slot Criterion $\Delta b$)
In v2, adding uniform `±3σ` valence steering across *all* token positions shifted margins negatively for both signs of $\alpha$. Localizing the L11 valence vector strictly to **task-description token spans** in `Meta-Llama-3.1-8B-Instruct` ([`run_span_and_template_kl.py`](run_span_and_template_kl.py), `n=40` pairs, decomposing directional preference shift $\Delta m$ toward Task 1 vs. slot-1 criterion shift $\Delta b$) recovers clean bidirectional control inside the low-KL linear regime (`±1.5σ`):

![Task-Span Steering & Chat-Templated KL Specificity — Llama-3.1-8B L11](results_span/fig_span_steering.png)

- **Contrastive task-span steering (`+α·σ·v` on Task 1 tokens, `-α·σ·v` on Task 2 tokens) at `±1.5σ` (all 40 pairs):**
  - `-1.5σ`: **SR $\Delta m = -0.756$** [95% CI `-0.887, -0.631`], **RC $\Delta m = -1.005$** [`-1.127, -0.897`] (flip rates `50%` SR / `38%` RC).
  - `+1.5σ`: **SR $\Delta m = +0.495$** [`+0.425, +0.566`], **RC $\Delta m = +0.770$** [`+0.688, +0.859`] (flip rates `23%` SR / `25%` RC).
  - **Bidirectional swing `Δm(+1.5σ) - Δm(-1.5σ)` vs. exact `±1.5σ` $K=4$ span-matched orthogonal controls:** **SR = `+1.251`** vs. ctrl mean `0.146` (max `0.205`, **`8.6×` ctrl mean**); **RC = `+1.775`** vs. ctrl mean `0.228` (max `0.338`, **`7.8×` ctrl mean**).
  - **Near-tie pairs ($n=10$, symmetric flip):** SR `-0.375` vs. `+0.369`; RC `-0.600` vs. `+0.631`.
  - **Slot-criterion shift ($\Delta b$) stays near zero:** SR `-0.095` to `+0.094`, RC `+0.036` to `+0.073` (>10× smaller than the preference swing $\Delta m$).
- **Single-task span steering (`task1_only`, `±1.5σ`, all 40 pairs):** Same bidirectional pattern — SR `+0.778` swing (`-0.559` → `+0.219`) vs. ctrl mean `0.065` (max `0.092`, **`12.0×`**); RC `+0.936` (`-0.734` → `+0.202`) vs. ctrl mean `0.110` (max `0.150`, **`8.5×`**).
- **High-amplitude turnover at `+3.0σ`:** Pushing to `+3.0σ` turns SR negative (`-0.484` contrastive) while RC remains positive (`+0.355`), coinciding with a ~4.5× neutral-KL jump (`0.007–0.009` → `0.031–0.041` nats).

### 5. Component-Level Localization, Overlap & Split-Half Held-Out Dissociation (`Llama-3.1-8B`, 1,024 Heads + 32 MLPs)
Using 2-point symmetric Attribution Patching (AtP) over order swaps `(M=T1, K=T2) ↔ (M=T2, K=T1)` at the decision token across all 40 pairs ([`run_component_localization.py`](run_component_localization.py), [`llama31_8b_components.md`](results_components/llama31_8b_components.md)):
- **High component overlap downstream of L11 (L14–L31):**
  - Across all **1,024 attention heads**, SR and RC AtP correlate at **Pearson `r = 0.922`** (Spearman `ρ = 0.339`, reflecting ~950 near-zero heads). **Top-10 overlap is `9/10` (`Jaccard = 0.818`, `166.7×` random)**, Top-16 is `12/16` (`J = 0.600`), Top-32 is `26/32` (`J = 0.684`), and Top-50 is `38/50` (`J = 0.613`). Both conditions share the same top heads: `L17H24` (`SR +0.402`, `RC +0.506`), `L22H19`, `L15H8`, `L14H5`, `L24H27`, `L18H28`, `L30H27`, `L15H11`, `L31H1`.
  - Across all **32 MLP blocks**, `r = 0.885` (`ρ = 0.648`), with an exploratory depth shift worth probing under margin-normalized AtP (mid-late `L18–20` higher on SR; very-late `L27–29` higher on RC; `L31` strongly negative on both).
- **Split-half held-out causal dissociation (selected on EVEN $n=20$ → mean-ablated on ODD $n=20$ using neutral-prompt head means):**
  - **`Shared-16` (`L14–L31`, 1.6% of heads — KL-confounded):** Held-out SR drop `+0.747` logits [95% CI `+0.433, +1.077`] (vs. layer-matched `Random-16` `+0.005`) and RC drop `+1.120` logits [`+0.653, +1.620`] (vs. ctrl `+0.011`). **Critical caveat (same KL standard as Qwen L12):** `Shared-16` ablation induces **`0.198` vs. `0.007` nats** neutral last-token KL (**`28.7×` control**) alongside large slot-prior drift (`|Δb| = 5.10` SR / `3.45` RC) because final-token AtP blends mid-layer preference-routing heads (`L14–L18`) with late-layer label-mover heads (`L24–L31`). These drops are therefore **not** clean evidence of a verified shared preference circuit.
  - **`RC-specific-16`:** Held-out null on both SR (`-0.012` [`-0.112, +0.091`]) and RC (`-0.091` [`-0.269, +0.088`]), low KL (`0.039` nats).
  - **`SR-specific-16` (Confound Catch #3 — unnormalized AtP difference selects shared suppressors):** Because `|m_RC| > |m_SR|` (`1.38×`), ranking by unnormalized `AtP_SR - AtP_RC` selected shared negative-AtP **suppressor heads** (`L30H25`, `L20H14`, `L15H10`), whose held-out ablation amplified *both* SR (`-0.300`) and RC (`-0.869`) margins rather than selectively degrading SR.

**Scope of inference:** The cleanest positive causal signal in this pilot is **task-span-localized valence steering at L11 (`±1.5σ`)**, which bidirectionally moves $\Delta m$ (`8.6×` SR / `7.8×` RC over exact span-matched orthogonal controls) with near-zero $\Delta b$ under low bare and chat-templated KL. On components, **localization and overlap show strong signal (`r = 0.922`, `9/10` top-10 heads), while clean causal dissociation remains open**: separating mid-layer preference computation (`L14–L18`) from late-layer label-copying (`L24–L31`) via **cross-label-pair patching (`M/K → P/Q`)** and **margin-normalized positive-only AtP** is the direct Week-1 test.

---

## Cross-Family Summary (`M/K` Protocol, `bfloat16`)

| Metric | `Meta-Llama-3.1-8B-Instruct` (32L, primary valid baseline) | `Qwen/Qwen2.5-7B-Instruct` (28L, RC bias & L12 KL confound) |
| :--- | :---: | :---: |
| Sign agreement / Cohen's $\kappa$ | `31/40` (`77.5%`) / `0.480` | `34/40` (`85.0%`) / `0.415` |
| Margin correlation (Pearson $r$ / Spearman $\rho$) | `0.637` / `0.679` | `0.703` / `0.730` |
| Slot-1 position bias / greedy `tracks_task` (SR \| RC) | `-1.08` (`4/30`) \| **`+0.45` (`24/30`, 80%)** | `-0.81` (`18/30`) \| `+3.34` (`16/30`, 53%) |
| **Neutral KL (bare / chat-templated) — 1L peak** | **L11: `0.00099` (`0.30×`) / `0.00114` (`0.37×`) PASS** | **L12: `0.40012` (`27.26×`) FAIL** |
| Peak 1L ablation — margin-matched SR vs. RC ($n$) | **`0.237` vs. `0.238`** ($n=14$) | `0.218` vs. `0.332` ($n=6$, KL-confounded) |
| **Task-span steering (`±1.5σ`, $n=40$, contrastive)** | **SR `+1.251` (`8.6×` ctrl) / RC `+1.775` (`7.8×` ctrl), `Δb ≈ 0`** | *Not run (disqualified)* |
| **Component AtP overlap (1,024 heads / 32 MLPs)** | **`r = 0.922` (`9/10` top-10, `J=0.82`) / `r = 0.885`** | *Not run (disqualified)* |
| Split-half held-out ablation (`Shared-16`, $n=20$) | SR `+0.747` / RC `+1.120` *(KL-confounded: `28.7×` ctrl, `|Δb|=3.5–5.1`)* | *Not run (disqualified)* |

---

## Remaining Validity Limits & Open Questions

1. **Single clean model family:** Because Qwen failed both RC construct validity (`53%`) and L12 KL specificity (`27.3×`), all clean causal and component results rest on `Meta-Llama-3.1-8B-Instruct`. Replicating on a second KL-clean, non-soft-capped family (e.g., `OLMo-2-7B-Instruct`) remains open. Note also Llama's SR greedy tracking (`4/30`, due to `-1.084` slot bias vs. `0.675` mean margin), meaning Llama SR relies on order-averaged margin cancellation rather than single-order argmax flips.
2. **Label-mover entanglement & KL failure in `Shared-16` (`L24–L31`):** Held-out `Shared-16` ablation violates our own KL specificity bar (`0.198` vs. `0.007` = `28.7×` ctrl) with large `|Δb|` (`3.5–5.1`), showing that final-token AtP captures late-layer label-mover heads alongside mid-layer preference heads (`L14–L18`). Isolating `L14–L18` heads and testing cross-label-pair patching (`M/K → P/Q`) is required before claiming clean component-level dissociation or shared preference circuitry.
3. **Unnormalized AtP difference confound (`SR-specific-16`):** When `|m_RC| > |m_SR|`, raw `AtP_SR - AtP_RC` selects shared suppressor heads (`L30H25`, `L20H14`) rather than SR-exclusive circuits; future dissociation searches must normalize per-condition AtP by baseline margin scale and restrict to positive contributors.
4. **Coarse sentiment-axis risk (`AUROC = 1.000` on $n=30$):** Low bare and chat-templated neutral KL plus bidirectional `±1.5σ` task-span steering show genuine causal valence sensitivity, but distinguishing preference-specific features from broad sentiment reading requires SAE / feature-level decomposition.
5. **Sample size & additive cross-patching:** The pilot uses 40 task pairs ($n=20$ held-out split-half). Additive cross-patching overshoots (`ΔRC→SR = 1.64` Llama, `2.61` Qwen) are margin-scale ratio artifacts and are treated strictly as exploratory diagnostics.

---

## Artifacts & Reports

- **Component localization & held-out dissociation (Llama 32L×32H):** [`fig_component_localization.png`](results_components/fig_component_localization.png) | [`llama31_8b_components.md`](results_components/llama31_8b_components.md) | [`llama31_8b_components.json`](results_components/llama31_8b_components.json)
- **Task-span steering & chat-templated KL (Llama L11):** [`fig_span_steering.png`](results_span/fig_span_steering.png) | [`llama31_8b_span_and_template_kl.md`](results_span/llama31_8b_span_and_template_kl.md) | [`llama31_8b_span_and_template_kl.json`](results_span/llama31_8b_span_and_template_kl.json)
- **Bare neutral-text KL specificity control:** [`kl_control_summary.md`](results_kl/kl_control_summary.md) | [`llama31_8b_kl.json`](results_kl/llama31_8b_kl.json) | [`qwen25_7b_kl.json`](results_kl/qwen25_7b_kl.json)
- **v2 Cross-family pilot:** [`fig_cross_family.png`](results_v2/fig_cross_family.png) | [`Llama summary`](results_v2/llama31_8b_mk/summary.md) | [`Qwen summary`](results_v2/qwen25_7b_mk/summary.md)
- **v1 Confound baseline (`Qwen2.5-7B`, `A/B`):** [`summary.md`](results/qwen25_7b/summary.md)

---

## Reproducibility & Quickstart

- **1-click Colab — v2 cross-family sweep (L4 / A100, ~10–15 min):** [`colab_v2_replication.ipynb`](colab_v2_replication.ipynb)
- **1-click Colab — bare neutral-text KL check (L4 / A100, ~5 min):** [`colab_kl_control.ipynb`](colab_kl_control.ipynb)
- **1-click Colab — chat-templated KL + task-span steering PoC (L4 / A100, ~5 min):** [`colab_span_steering.ipynb`](colab_span_steering.ipynb)
- **1-click Colab — component AtP localization & held-out dissociation (L4 / A100, ~5 min):** [`colab_component_localization.ipynb`](colab_component_localization.ipynb)
- **Offline CPU test suite (`10/10` passing):**
```bash
pip install -r requirements.txt
pytest -v
```
