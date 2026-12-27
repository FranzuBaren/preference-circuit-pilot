# `preference-circuit-pilot`

[![Offline Verification CI](https://github.com/FranzuBaren/preference-circuit-pilot/actions/workflows/ci.yml/badge.svg)](https://github.com/FranzuBaren/preference-circuit-pilot/actions/workflows/ci.yml)
[![Technical Note PDF](https://img.shields.io/badge/Technical%20Note-4--Page%20PDF-0f766e.svg)](note_preference_circuit_pilot.pdf)

> **4-Page Technical Note:** [**Do Self-Reports, Choices, and Valence Directions Share Circuits? Six Confound Audits, 2PL IRT Psychometrics, and 131k Instruct-SAE Decomposition (`note_preference_circuit_pilot.pdf`)**](note_preference_circuit_pilot.pdf)

A white-box mechanistic interpretability pilot testing whether **stated task preferences (Self-Report, SR)**, **behavioral task choices (Revealed Choice, RC)**, and **coarse lexical valence/sentiment directions** share causal mechanisms across three open-weight instruction-tuned model families (`NousResearch/Meta-Llama-3.1-8B-Instruct` as primary valid family with a low-margin SR caveat, `allenai/OLMo-2-1124-7B-Instruct` as a caveated secondary directional check, and `Qwen/Qwen2.5-7B-Instruct` disqualified by KL), combining **2PL IRT psychometrics**, **benign behavioral dissociation (`SR ≠ RC`)**, and **131k-feature Instruct-SAE sparse attribution & residual-preserving zero-ablation** (`andyrdt/saes-llama-3.1-8b-instruct`).

Implemented with pure PyTorch forward/backward hooks and HuggingFace `transformers`, with offline CPU unit tests (`15/15` passing; pure-Python/NumPy & IRT checks, with PyTorch SAE hook paths verified on GPU/Colab) and 1-click Colab L4/A100 runners.

### At-a-Glance Verdict

| Check | Verified Result | Status |
| :--- | :--- | :---: |
| **1. Label-bias audit (`A/B`, `P/Q` vs. `M/K`)** | Alphabetical labels induce severe slot-1 priming (`A/B` Qwen RC `1/30`, `+8.83`; `P/Q` Llama SR `1/20`). Reverse-alphabetical `M/K` clears `Llama-3.1-8B` RC (`24/30`, `80%`, though SR remains low-margin at `4/30`, $a/\lvert b\rvert=0.47$); `Qwen2.5-7B` (`16/30`, `53%`) and `OLMo-2-7B` (`0/30` SR, `7/30` RC) remain position-bias-limited. | Confound caught |
| **2. Neutral-text KL specificity** | `Llama-3.1-8B` L11 **ablation** clears bare (`0.30×`) and chat-templated (`0.37×`) $K=8$ orthogonal controls (L11 full-prompt **steering** KL is `1.51×–2.31×`). `Qwen2.5-7B` L12 explodes (`0.400` nats, `27.26×`, `proj_std = 6.52`). `OLMo-2-7B` L8 fails KL (`0.00544` nats, `4.32×`; mid-band `7.44×`). | Llama PASS (abl.) · Qwen DISQ. · OLMo-2 FAIL/CAVEAT |
| **3. Layer ablation (`Llama` L11)** | Above orthogonal null on both SR (`0.288`) and RC (`0.229`; `0.00` 1L flip rate); margin-matched ($n=14$): **SR `0.237` vs. RC `0.238`**. | Controlled null (no dissociation) |
| **4. Task-span steering (`±1.5σ`, lead `near_tie` proof)** | **Lead confound-free causal proof (`Llama` L11 `near_tie`, `n=10`, `contrastive_span ±1.5σ`):** symmetric 1:1 bidirectional control — **SR `-0.375 [-0.45, -0.30] / +0.369 [+0.28, +0.46]`**, **RC `-0.600 [-0.73, -0.49] / +0.631 [+0.51, +0.77]`**, **`40%–50%` margin sign-flip rates**, `Δb ≈ 0`. All-40 `Llama` L11: SR `+1.252` (`8.6×`) / RC `+1.775` (`7.8×`) (`+3.0σ` collapses SR to `-0.484`). Secondary check `OLMo-2` L8 (KL/tracking caveats): SR `+0.223` (`3.4×` mean, `1.17×` worst) / RC `+0.929` (`17.2×`). | **Confound-free `near_tie` causal proof + secondary check** |
| **5. Full-network AtP overlap (Llama + OLMo-2 check)** | **`Llama` (1,024 heads):** **`r = 0.922`**, **`9/10` top-10** (`#1 L17H24`); **`OLMo-2` (secondary check):** **`r = 0.844`** (`ρ = 0.190`), **`7/10` top-10** (`109.7×`). Full-network `Shared-16` failed KL (`28.7×`); raw `SR − RC` selected suppressors. | **High head overlap (late-layer KL caveat)** |
| **6. Run C: Mid-layer (`L10–20`) cross-label (`M/K → P/Q`)** | Mid-layer AtP is highly label-invariant (**`r = 0.982` SR / `0.992` RC**, `9/10` overlap). Positive-only margin-normalized `Shared-Mid-8` transfers 1:1 from `M/K` (`+0.631`/`+0.622`) to `P/Q` (`+0.656`/`+0.647`), cutting KL `4.4×` (`0.198 → 0.0451` nats, still `10.3×` ctrl) with residual criterion shifts ($\lvert\Delta b\rvert > \Delta m$: `1.51/0.73` `M/K`, `2.27/1.68` `P/Q`). | **Label-invariant mid-layer core (KL & $\lvert\Delta b\rvert$ caveats)** |
| **7. 2PL IRT Psychometric Model (`IRT × Mech Interp`)** | Joint 6-assay 2PL (`480` probs) recovers a cross-family trait $\theta_i$ (LOFO Qwen→Llama: `SR r=0.621, RC r=0.488`; within-category `SR r_partial=0.371 p=0.024`, `RC r_partial=0.313 p=0.059`; contrastive `n=30` `r=0.481/0.379`). Boundary retention $\mathrm{sech}^2(b/2)$: `Llama M/K` **`83.1% / 95.3%`**, `Qwen M/K RC` `13.2%` rel. (`bFI=0.225` high), `Qwen A/B RC` **`0.1%` (`bFI=0.003`, dead)**. Consistent directional steering check: `a_RC/a_SR = 1.51× [0.86, 2.37]` (spans `1.0`) & `sd_RC/sd_SR = 1.37× [1.07, 1.81]` track the `1.42×` raw steering ratio (`0.94× / 1.04×` normalized). | **Consistent psychometric check (CIs & bFI calibrated)** |
| **8. Run D: Benign `SR ≠ RC` & 131k Instruct-SAE (`L11/L15/L19`)** | **D1 (`10 ct + 10 ac`, `0 ms`):** Dissociates `14/20` (`14/14` of `RC > 0`) pairs; L11 steering preserves RC (`+2.04/+2.00`) while shrinking SR (`+0.34/+0.17`; `explicit_invert` is taxonomic, `28.8%` SR retention, `0%` flips). **D2:** Sparse `k=8` ablation cuts raw last-token KL `116×` (`0.0451 → 0.00039` nats) and isolates cross-label `L15/L19` double dissociation — **invalidated as separate valuation by Confound #6** (prefill-absent `0/30–1/30` neutral firings; $\lvert\Delta b\rvert > \Delta m$ on `7/8` evals; `31/32` features have `0.000` vignette diff; active-pool L19 enrichment `6.6×`; full audit in §8). | **Readout/syntax separation (Confound #6 audit)** |

![Run D — Benign SR ≠ RC Dissociation & 131k Instruct-SAE Audit (Llama-3.1-8B L11/L15/L19)](results_run_d/fig_run_d_supreme.png)

---

## Summary of Findings

### 1. Confound Catch #1: Alphabetical Label Priming (`A/B` and `P/Q` vs. Reverse-Alphabetical `M/K`)
- **v1 (`Qwen/Qwen2.5-7B-Instruct`, `A/B` labels + `Choice:` prefill):** Counterbalancing across task orders exposed a `+8.83` logit slot-A position bias on RC (`tracks_task = 1/30`), creating a spurious >2× SR > RC gap (`0.270` vs. `0.124`).
- **v2 (reverse-alphabetical `M/K` labels + anti-default phrasing):**
  - On **`Meta-Llama-3.1-8B-Instruct`**, RC position bias dropped to `+0.45` logits and greedy RC tracked the preferred task on **`24/30` (80%)** contrastive pairs (`6/6` spot-checked pairs flip `M ↔ K` and execute the preferred task in both orders), making Llama the primary behaviorally valid RC baseline — **with an explicit SR caveat:** Llama SR retains low-margin tracking (`4/30` greedy tracks, `mean|b_i| = 1.08`, 2PL signal-to-confound `a/|b| = 0.47`), and on `analytical_vs_clerical` Llama M/K has negative mean RC (`-0.144`) and `0/10` SR tracking.
  - On **`Qwen/Qwen2.5-7B-Instruct`**, RC bias dropped (`+8.83 → +3.34`), `tracks_task` rose (`1/30 → 16/30`, `53%`), and the apparent SR > RC gap vanished (`0.282` vs. `0.360`), though residual bias and L12 KL disqualify Qwen.
- **Run C confirmation (`P/Q` vs. `M/K` on Llama):** Switching Llama from reverse-alphabetical `M/K` to alphabetical `P/Q` dropped ODD-pair SR `tracks_task` to `1/20` (RC `10/20`), confirming that *alphabetical ordering itself* (`A→B`, `P→Q`) drives slot-1 priming, whereas reverse-alphabetical (`M→K`) suppresses it.

### 2. Confound Catch #2: Neutral-Text KL Control Across Three Families (Bare & Chat-Templated)
Measuring mean per-token forward KL divergence $D_{\mathrm{KL}}(P_{\text{base}} \| P_{\text{interv}})$ across 30 neutral factual sentences ([`kl_control_summary.md`](results_kl/kl_control_summary.md), [`llama31_8b_span_and_template_kl.md`](results_span/llama31_8b_span_and_template_kl.md), [`run_c_summary.md`](results_run_c/run_c_summary.md)):
- **`Meta-Llama-3.1-8B-Instruct` PASS (Ablation) / CAVEAT (Steering):** Single-layer **L11 ablation** induces **`0.00099` nats** bare (`0.30×` of $K=8$ orthogonal controls) and **`0.00114` nats** chat-templated (SD `0.00019`, **`0.37×`**); mid-band **L10..20** induces `0.01043` bare (`0.42×`) and `0.01428` templated (`0.64×`). However, **L11 full-prompt steering KL** exceeds orthogonal controls (`+1.5σ: 0.00708 nats / 1.51×`, `-1.5σ: 0.00896 nats / 1.88×`, `+3.0σ: 1.79×`, `-3.0σ: 2.31×`), underscoring why steering is localized strictly to task-description spans at `±1.5σ`.
- **`Qwen/Qwen2.5-7B-Instruct` FAIL (DISQUALIFIED):** Single-layer **L12** induces **`0.40012` nats** vs. `0.01468` ctrl (**`27.26×`**, `proj_std = 6.52` vs. `0.78` in Llama), diluting to `0.12126` nats (`0.70×`) when spread over `L9..17` — confirming a localized high-norm outlier rather than a distributed valence circuit.
- **`allenai/OLMo-2-1124-7B-Instruct` FAIL / SECONDARY CAVEAT:** Single-layer **L8** (`proj_std = 0.855`) has lower raw KL (**`0.00544` nats** templated vs. Qwen L12 `0.40012` bare, `74×` lower raw nats) but **fails the KL ratio gate** against tight orthogonal controls (`0.00126` nats, ratio **`4.32×`**; mid-band `0.04237` vs. `0.00569`, **`7.44×`**). Combined with `0/30` SR tracking (`κ = 0.119`), OLMo-2 is treated strictly as a **caveated secondary directional check**, not an independent valid replication.

### 3. Layer-Level Ablation: A KL-Cleared Controlled Null Against SR–RC Dissociation on Llama-3.1-8B
On `Meta-Llama-3.1-8B-Instruct` (`M/K` protocol, $n=40$ pairs, $n=15$ passing $|m| \ge 0.5$):
- **Single-layer L11 (ablation KL `0.37×` ctrl):** SR `0.288` [`0.173–0.425`] (null p95 `0.079`), RC `0.229` [`0.164–0.305`] (null p95 `0.075`), with `0.00` greedy flip rate. **Margin-matched ($n=14$): SR `0.237` vs. RC `0.238`** — no detectable dissociation.
- **Mid-band L10..20 (ablation KL `0.64×` ctrl):** Overlapping 95% CIs — SR `0.342` [`0.219–0.486`] vs. RC `0.398` [`0.302–0.496`].

### 4. Task-Span-Localized Steering (`±1.5σ`): Lead Confound-Free `near_tie` Causal Proof & Construct-Validity Audit
**Construct-validity framing:** Because the 30-vignette difference-of-means probe achieves `CV AUROC = 1.000` continuously from **Layer 3 through Layer 29** on Llama (and `27/30` contrastive Task 2s include repetition counts `≥10` vs. `1/30` Task 1, with `17/30` quoted/ALL-CAPS strings vs. `0/30` Task 1), we label the L11 direction a **coarse lexical valence/sentiment direction** rather than a pure intrinsic-preference axis. Localizing `±1.5σ` steering strictly to **task-description token spans** ([`run_span_and_template_kl.py`](run_span_and_template_kl.py), [`run_crosslabel_and_olmo.py`](run_crosslabel_and_olmo.py)) isolates causal control cleanly:

![Task-Span Steering & Chat-Templated KL Specificity — Llama-3.1-8B L11](results_span/fig_span_steering.png)

- **Lead Confound-Free Causal Proof — `Meta-Llama-3.1-8B-Instruct` `near_tie` (`n=10`, `contrastive_span ±1.5σ`):** Balanced `near_tie` pairs neutralize both task-pair repetition/RLHF confounds and baseline ceiling saturation, while applying equal-norm `±1.5σ` to both Task 1 and Task 2 cancels generic norm degradation — yielding **symmetric 1:1 bidirectional steering** with tight 95% CIs and **`40%–50%` order-debiased margin sign-flip rates**:
  - **SR:** `-0.375` [`-0.450, -0.300`] (`50%` flips) / `+0.369` [`+0.281, +0.456`] (`50%` flips), swing `+0.744`, `Δb = -0.15 / -0.06`.
  - **RC:** `-0.600` [`-0.725, -0.488`] (`40%` flips) / `+0.631` [`+0.512, +0.769`] (`50%` flips), swing `+1.231`, `Δb = -0.09 / -0.03`.
- **All-40 pairs (`Llama-3.1-8B`, L11, `±1.5σ`):**
  - `contrastive_span`: SR swing **`+1.252`** (`1.25156`; `-0.756` → `+0.495`, **`8.6×`** exact `±1.5σ` $K=4$ orthogonal controls `0.146`), RC swing **`+1.775`** (`-1.005` → `+0.770`, **`7.8×`** ctrl `0.228`); `Δb` near zero (`-0.095..+0.094`, >10× smaller than $\Delta m$).
  - `task1_only`: SR **`+0.778`** (`12.0×` ctrl), RC **`+0.936`** (`8.5×` ctrl; asymmetric on `near_tie`: `-0.244/+0.112` SR, `-0.456/+0.181` RC, reflecting one-sided norm perturbation). At `+3.0σ`, `contrastive_span` collapses SR negative (`-0.484`) as steering KL rises (`1.79–2.31×`).
- **Caveated Secondary Directional Check — `allenai/OLMo-2-1124-7B-Instruct` (L8, `±1.5σ`, all 40 pairs — Run C2):**
  - `contrastive_span`: SR swing **`+0.223`** (`-0.139` → `+0.084`, `3.4×` mean ctrl `0.066`, though only `1.17×` worst random ctrl `-0.191`), RC swing **`+0.929`** (`-0.486` → `+0.443`, **`17.2×`** ctrl `0.054`), with symmetric near-ties (`-0.294/+0.266` RC) and near-zero near-tie `Δb` (`-0.013/-0.016`). `task1_only`: SR `+0.106` (`3.3×`), RC `+0.392` (`6.4×`).
  - **SDT/IRT diagnostic on OLMo-2's `4.2×` RC > SR asymmetry:** Because OLMo-2 fails both KL (`4.32×`) and baseline tracking (`0/30` SR, `7/30` RC, `mean|b_i| = 2.06` vs. `1.22`), criterion pinning explains why RC swings `4.2×` more than SR — illustrating why baseline bias & margin matching are mandatory before claiming circuit dissociation.

### 5. Component-Level Localization & Full-Network Overlap (`Llama` Primary + `OLMo-2` Secondary Check, 1,024 Heads)
Using 2-point symmetric Attribution Patching (AtP) over order swaps `(M=T1, K=T2) ↔ (M=T2, K=T1)`:
- **`Meta-Llama-3.1-8B-Instruct` ($n=40$ pairs, [`llama31_8b_components.md`](results_components/llama31_8b_components.md)):** Across all **1,024 heads**, SR and RC correlate at **Pearson `r = 0.922`** (`ρ = 0.339`), **Top-10 overlap = `9/10` (`J = 0.818`, `166.7×` random)**, sharing `#1 L17H24`, `L22H19`, `L15H8`, `L14H5`, `L24H27`, `L18H28`, `L30H27`, `L15H11`, `L31H1`; across 32 MLPs, `r = 0.885`. However, full-network `Shared-16` failed our KL bar (`0.198` vs. `0.007` nats = `28.7×`, `|Δb| = 3.5–5.1`, late `L24–31` label-mover entanglement), and raw `AtP_SR - AtP_RC` selected shared negative suppressors (Confound Catch #3).
- **`allenai/OLMo-2-1124-7B-Instruct` ($n=20$ EVEN pairs, Run C2 secondary check):** Directional head overlap — **Pearson `r = 0.844`** (rank `ρ = 0.190`), **Top-10 overlap = `7/10` (`J = 0.538`, `109.7×` random)**, Top-16 = `12/16` (`76.2×`), Top-32 = `21/32` (`30.8×`), subject to OLMo-2's KL and baseline-tracking caveats.

![Component-Level Localization, Overlap & Held-Out Dissociation — Llama-3.1-8B](results_components/fig_component_localization.png)

### 6. Run C — Mid-Layer (`L10–20`) Positive-Only Margin-Normalized AtP & Cross-Label Transfer (`M/K → P/Q`)
To resolve both Run B confounds (`L24–31` label-mover entanglement and unnormalized negative-suppressor selection), Run C1 ([`run_crosslabel_and_olmo.py`](run_crosslabel_and_olmo.py), [`run_c_summary.md`](results_run_c/run_c_summary.md)) restricts head selection strictly to **`L10–L20` (`k=8` heads)** using **margin-normalized positive-only AtP** on EVEN `M/K` pairs (`n=20`), and evaluates held-out causal ablation on ODD pairs (`n=20`) under **both `M/K` and unseen `P/Q` labels**:
- **High mid-layer label-invariance (`M/K` vs. `P/Q` on ODD pairs):** `L10–20` Pearson **`r = 0.982` (SR)** and **`r = 0.992` (RC)** (`9/10` top-10 overlap for both), exceeding late layers `L24–31` (`r = 0.940 / 0.964`).
- **Negative-suppressor confound eliminated:** All three mid-layer sets (`shared_mid`, `sr_only_mid`, `rc_only_mid`) produce positive held-out drops (zero negative reversals).
- **`Shared-Mid-8` (`L17H24, L15H8, L14H5, L18H28, L14H4, L15H11, L17H26, L16H28`) transfers 1:1 across unseen labels:**
  - Held-out **`M/K`**: SR drop **`+0.631` [`+0.422, +0.869`]** (`95.7%` norm drop), RC drop **`+0.622` [`+0.394, +0.866`]** (`65.2%` norm drop) vs. layer-matched `Random-8` `+0.009 / -0.084`.
  - Unseen **`P/Q`**: SR drop **`+0.656` [`+0.434, +0.884`]** (`98.3%` norm drop), RC drop **`+0.647` [`+0.381, +0.916`]** (`60.0%` norm drop) vs. ctrl `+0.020 / -0.049`.
  - **Candid KL & criterion-shift caveats:** Cutting `L24–31` reduced neutral KL `4.4×` (`0.198 → 0.0451` nats) and `|Δb|` `3.4–4.7×` (`5.10 → 1.51` SR, `3.45 → 0.73` RC on `M/K`), yet **`0.0451` vs. `0.0044` (`10.3×` ctrl)** fails a strict `2×` KL bar and **`|Δb| > Δm`** persists (`1.51/0.73` on `M/K`, `2.27/1.68` on `P/Q`, partly from patching `\n\n` neutral head means into `:` positions) — motivating SAE feature decomposition next.
- **Dissociation remains absent in `SR-Only-Mid-8` and only suggestive in KL-clean `RC-Only-Mid-8`:**
  - `sr_only_mid` (`3.43×` KL) still ablates SR and RC identically (`+0.131` vs. `+0.128` on `M/K`; `+0.203` vs. `+0.216` on `P/Q`).
  - `rc_only_mid` **passes the `< 2×` KL bar (`0.0070` vs. `0.0039` nats = `1.78×` ctrl, `|Δb| = 0.31/0.48`)**, showing matched small drops on `M/K` (`+0.103` SR vs. `+0.131` RC) and a slightly RC-weighted drop on `P/Q` (`+0.116` [`+0.028, +0.209`] RC vs. `+0.075` [`-0.025, +0.184`] SR; norm drop `+0.134` RC vs. `-0.013` SR).

### 7. 2PL IRT Psychometric Analysis (`IRT × Mech Interp`)
Fitting a strictly over-identified **Joint 6-Assay 2PL Logistic Item-Response Model** ([`run_irt_psychometrics.py`](run_irt_psychometrics.py), [`irt_summary.md`](results_irt/irt_summary.md)) across all `40` counterbalanced task pairs (`480` order-specific choice probabilities: `Llama M/K`, `Qwen M/K`, `Qwen A/B`), $P(\text{Task 1} \mid i, j, o) = \sigma(a_j \theta_i + \beta_j + s_o b_j)$ anchored at $\operatorname{mean}(\theta_{\text{near-tie}}) = 0$:

![2PL IRT Psychometric Analysis — Fisher Information Retention, LOFO Trait Recovery & Directional Steering Check](results_irt/fig_irt_psychometrics.png)

- **Criterion-induced Fisher information retention (relative vs. absolute `bFI`):** At the decision boundary, a slot-1 bias $b$ reduces relative Fisher information by exact factor $\operatorname{sech}^2(b/2) \in (0, 1]$, while absolute boundary Fisher info is $I(\theta^*) = \frac{1}{4}a^2\operatorname{sech}^2(b/2)$. `Llama-3.1-8B (M/K)` retains **`83.1%` (SR, `bFI = 0.034`)** and **`95.3%` (RC, `bFI = 0.090`)**. **`Qwen2.5-7B (A/B) RC` is truly information-dead (`0.1%`, `b = +8.04`, `bFI = 0.003`)**, whereas **`Qwen2.5-7B (M/K) RC` has low *relative* retention (`13.2%`, `b = +3.35`) but high *absolute* `bFI = 0.225`** (due to steep `a = 2.62`, supplying `40.1%` of total Joint-2PL Fisher info). **OLMo-2 plug-in caveat:** `OLMo-2 (M/K)` values (`40.0%` SR / `70.4%` RC) use plug-in $\operatorname{sech}^2(\operatorname{mean}|b_i|/2)$ rather than 2PL MLE $\operatorname{sech}^2(b_{\text{MLE}}/2)$, which is not 1:1 comparable under Jensen's inequality (inflection at $x^* = \ln(2+\sqrt{3}) \approx 1.317$).
- **Cross-family trait recovery & category-confounding decomposition (LOFO validated):** Without category labels, $\theta_i$ orders categories (`near_tie = 0.00`, `analytical = +1.01`, `creative = +1.49`, `meaningful = +1.85`), and $\theta_i$ fit strictly on **Qwen2.5-7B** predicts held-out **Llama-3.1-8B** margins (`SR r = 0.621`, $p = 1.9\times 10^{-5}$; `RC r = 0.488`, $p = 1.4\times 10^{-3}$). Controlling for the 4 category means (`df = 35`), **`SR r_partial = 0.371` (`p = 0.024`)** remains significant, **`RC r_partial = 0.313` (`p = 0.059`)** is borderline, and on the `n=30` contrastive subset both stay significant (`SR r = 0.481, p = 0.007`; `RC r = 0.379, p = 0.039`; `near_tie SR r = 0.634, p = 0.049`).
- **Consistent directional steering check (not zero-free-parameter proof):** The unsteered baseline 2PL discrimination ratio on Llama ($a_{\text{RC}} / a_{\text{SR}} = 1.51\times$, **95% CI `[0.86, 2.37]`, spanning `1.0`**; OOF `1.38×`) and the non-IRT margin-SD ratio (**`sd_RC / sd_SR = 1.37×`, 95% CI `[1.07, 1.81]`**, excluding `1.0`) both align directionally with the observed raw `±1.5σ` causal steering ratio (`1.42×`). Expressed in normalized units, SR and RC slopes align (`3.08` vs. `2.89 SD`, `0.94×` via 2PL; `1.62` vs. `1.68 SD`, `1.04×` via SD) with `max |Δb| = 0.095` nats.

### 8. Run D — Benign `SR ≠ RC` Dissociation & 131k Instruct-SAE Decomposition (`L11 / L15 / L19`)
Using `andyrdt/saes-llama-3.1-8b-instruct` (BatchTopK, `131,072` features per layer, Apache-2.0) with **residual-preserving zero-ablation** ($h' = h - \mathbf{a}_S W_{\text{dec},S}^\top$, zero SAE reconstruction error) ([`run_d_sae_and_dissociation.py`](run_d_sae_and_dissociation.py), [`run_d_summary.md`](results_run_d/run_d_summary.md)):
- **Part D1 (Benign Behavioral Dissociation, `n=20` slice = `10 ct + 10 ac`, `0 ms`):** Both benign framings dissociate `SR < 0` from `RC > 0` on **`14/20` (`70%`)** pairs — i.e., **`14/14` (`100%`) of pairs with baseline `RC > 0`** (the 6 non-dissociated pairs already had `RC < 0`). `duty_survey` (`m_SR = -3.04`, `m_RC = +0.57`, SR/RC boundary retention `60.5% / 93.3%`) asks for the methodical/responsible task, whereas `explicit_invert` (`m_SR = -4.56`, `m_RC = +0.55`, **SR boundary retention `28.8%`**, `|b| = 2.47`) uses **taxonomic classification wording** (*"more mechanical, repetitive, or clerical task"*) rather than true preference negation. Under `L11 ±1.5σ` task-span steering, **RC coupling stays strong** (`+2.038` [`7.7×` ctrl] and `+2.003` [`7.5×` ctrl] — matching the `n=20` contrastive aligned baseline of `~1.96–2.04`, whereas the `3.7–7.4×` SR gating ratio divides `n=40` all-pairs SR `1.252` by `n=20` D1), while SR shifts shrink to `+0.341` (`3.8×`) and `+0.169` (`1.1×`, noise floor) with `0%` SR flips and `-1.5σ` criterion shifts exceeding margin shifts (`|Δb| = 0.247` vs. `Δm = -0.084` on `duty_survey`; `0.312` vs. `+0.012` on `explicit_invert`). Non-inversion (`+0.169`) under taxonomic wording motivates true preference-negation prompts next.
- **Part D2 — Sparse AtP Layer Progression (`131k-vector correlation ≈ cosine`; Active-Pool `N_active = 129 / 190 / 184`):**
  - Because only `129` (L11), `190` (L15), and `184` (L19) features ever fire at `pos = -1`, Top-20 enrichment must be computed over the **active pool** (NOT zero-inflated `131,072`): aligned `SR ↔ RC` rises across depth from **`L11` `r = 0.265` (`3/20`, `0.96×` active-pool)** → **`L15` `r = 0.587` (`4/20`, `2.00×`)** → **`L19` `r = 0.833` (`11/20`, `6.60×` over `N_active=184`)**.
  - Dissociated `SR_duty ↔ RC` diverges early (`L11` **`r = -0.145`**, `L15` **`r = +0.001`**) and **re-converges at `L19` (`r = +0.943`, `8/20`)** — matching `SR_aligned ↔ SR_duty` (`r = 0.932`), showing `L19` decision-token features encode *answer selection* rather than upstream preference polarity.
- **Part D2 — Residual-Preserving `k=8` Ablation on Held-Out ODD Pairs (`n=20`) — All 7 Low-KL Sets (Forensic Exhibit Audited Under Confound #6):**

| Layer & Sparse Set (`k=8`) | `M/K` SR Drop [95% CI] | `M/K` RC Drop [95% CI] | Unseen `P/Q` SR Drop | Unseen `P/Q` RC Drop | $\lvert\Delta b\rvert$ (`P/Q`) | Last-Tok Neutral KL (`× ctrl`, firings) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`L15 sae_sr_only`** | `+0.166` [`+0.103, +0.247`] | `+0.019` [`-0.006, +0.047`] | `+0.113` [`+0.053, +0.178`] | `+0.016` [`-0.003, +0.034`] | `0.31 / 0.04` | `0.00000` (`0/30` fired) |
| **`L15 sae_rc_only`** | `+0.000` [`+0.000, +0.000`] | `+0.100` [`+0.041, +0.162`] | `+0.003` [`+0.000, +0.009`] | `+0.075` [`+0.028, +0.125`] | `0.00 / 0.11` | `0.00000` (`0/30` fired) |
| **`L19 sae_sr_only`** | `+0.150` [`+0.094, +0.216`] | `+0.019` [`-0.003, +0.041`] | `+0.131` [`+0.072, +0.200`] | `+0.006` [`-0.012, +0.025`] | `0.34 / 0.05` | `0.00013` (`0.10×`, `≤2/30`) |
| **`L19 sae_rc_only`** | `+0.019` [`+0.000, +0.037`] | `+0.141` [`+0.097, +0.181`] | `+0.000` [`-0.019, +0.019`] | `+0.125` [`+0.066, +0.184`] | `0.03 / 0.14` | `0.00007` (`0.05×`, `1/30`) |
| **`L19 sae_shared`** | `+0.547` [`+0.384, +0.716`] | `+0.347` [`+0.197, +0.506`] | `+0.150` [`+0.087, +0.219`] | `+0.094` [`+0.038, +0.156`] | `0.10 / 0.35` | `0.00039` (`0.29×`, `1/30`; `116×` < heads) |
| **`L11 sae_shared`** | `+0.116` [`+0.053, +0.178`] | `+0.264` [`+0.152, +0.378`] | `+0.097` [`+0.028, +0.166`] | `+0.299` [`+0.177, +0.430`] | `0.13 / 0.24` | `0.00016` (`≤3/30` fired) |
| **`L11 sae_rc_only`** | `+0.028` [`+0.003, +0.056`] | `+0.088` [`+0.031, +0.144`] | `+0.006` [`-0.013, +0.028`] | `+0.094` [`+0.041, +0.156`] | `0.04 / 0.14` | `0.00000` (`0/30` fired) |

- **Candid Audit & Confound Catch #6 (Why We Do Not Claim Separate Valuation Circuits or Unconditional Zero-KL):**
  - **Prefill-absent neutral-KL artifact (`0/30–1/30` firings):** Neutral chat-templated prompts end at `<|end_header_id|>\n\n` without an `Answer:`/`Task:` prefill, whereas SR/RC prompts end in `:`. Consequently, `L15 sae_sr_only`, `L15 sae_rc_only`, and `L11 sae_rc_only` fire on **`0/30`** neutral prompts (`0.00000` nats), and `L19 sae_shared` (`116×` raw last-token KL drop `0.0451 → 0.00039` nats) and `L19 sae_rc_only` fire on **`1/30`** neutral prompts. The two broadly firing sets explode `6–7×` *worse* than dense heads and are explicitly disqualified: `L11 sae_sr_only` (`0.323` nats) and `L15 sae_shared` (`0.283` nats).
  - **Criterion-shift, flip-rate, and `P/Q` drop caveats:** Across the 8 `L15/L19` double-dissociation target-channel evaluations, `|Δb| > Δm` on **7 of 8** (`L19 sae_rc_only M/K` is `0.128 < 0.141`) with `0%–5%` flip rates; and `L19 sae_shared` drops **`3.7×`** on unseen `P/Q` (`+0.547/+0.347` → `+0.150/+0.094`, RC `|Δb| = 0.35`), confirming substantial `M/K`-label readout binding.
  - **Distributed sparse valence:** Sparse-feature span steering (`top-4` pos vs. neg valence features, e.g. `L19 #67698`, `#76837`, `#51415`) was weak/noisy at `k=4` (`L11` `+0.816 / +0.953` vs. ctrl `0.494 / 0.820`; null at `L15/L19`), confirming the dense L11 direction distributes across >4 SAE atoms.
  - **Confound Catch #6 (Decision-Token Channel-Readout vs. Upstream Valuation):** Across the 32 `L15/L19` double-dissociation features (`sae_sr_only`, `sae_rc_only`), **`31/32` have exact `0.000` vignette-valence differential** (`6/32` have `|cos|` `0.03–0.15`, max `0.153`; caveat: mean-pooled `sae.encode(second_half_mean)` can dilute per-token emotion spikes below JumpReLU thresholds `0.203–0.405`), and ablation occurs strictly at the final token (`Answer:` vs. `Task:`). They therefore isolate **decision-token channel-readout / prompt-mode routing features**, not separate upstream valuation circuits — motivating a **matched-prefill SR/RC test** as the exact next experiment.

---

## Three-Family Comparison (`M/K` Protocol, `bfloat16`)

| Metric | `Meta-Llama-3.1-8B-Instruct` (32L, primary valid; SR caveat) | `allenai/OLMo-2-1124-7B-Instruct` (32L, caveated secondary check) | `Qwen/Qwen2.5-7B-Instruct` (28L, KL disqualified) |
| :--- | :---: | :---: | :---: |
| Sign agreement / Cohen's $\kappa$ | `31/40` (`77.5%`) / `0.480` | `23/40` (`57.5%`) / `0.119` | `34/40` (`85.0%`) / `0.415` |
| Empirical mean $\lvert b_i\rvert$ / greedy `tracks_task` (SR \| RC)<sup>*</sup> | `1.08` (`4/30`, low-margin) \| **`0.45` (`24/30`, 80%)** | `2.06` (`0/30`) \| `1.22` (`7/30`, 23%) | `0.81` (`18/30`) \| `3.34` (`16/30`, 53%) |
| **2PL Boundary Fisher Retention $\mathrm{sech}^2(b/2)$ (SR \| RC)** | **`83.1%` (`bFI=0.034`) \| `95.3%` (`bFI=0.090`)** | `40.0%` \| `70.4%` (plug-in, non-MLE) | `95.1%` (`bFI=0.076`) \| **`13.2%` rel. (`bFI=0.225` high; `A/B` `0.1%`/`0.003` dead)** |
| **Chat-templated neutral KL — 1L peak** | **L11 abl: `0.00114` (`0.37×`) PASS** *(steer `1.51–2.31×`)* | **L8: `0.00544` (`4.32×`) FAIL/CAVEAT** | **L12: `0.40012` (`27.26×` bare) FAIL** |
| **Task-span steering (`±1.5σ`, contrastive)** | **`near_tie` `-0.375/+0.369` SR, `-0.600/+0.631` RC (`40–50%` flips); all-40 `+1.252` (`8.6×`) / `+1.775` (`7.8×`), `Δb≈0`** | **SR `+0.223` (`3.4×`, `1.17×` worst) / RC `+0.929` (`17.2×`), `Δb≈0`** | *Not run (disqualified)* |
| **Component AtP overlap (1,024 heads)** | **`r = 0.922`, `9/10` top-10 (`166.7×` rand)** | **`r = 0.844` (`ρ=0.190`), `7/10` top-10 (`109.7×`)** | *Not run (disqualified)* |
| **131k Instruct-SAE (`L11/L15/L19`)** | **`116×` raw last-tok KL drop (`0.00039`); `L15/L19` double dissoc. (Confound #6: prefill/$\lvert\Delta b\rvert$ caveats)** | *Future work (open SAEs)* | *Not run (disqualified)* |

<sup>*</sup>Row 2 reports empirical per-item `mean|b_i|` across pairs (Llama `1.08/0.45`, Qwen `0.81/3.34`), whereas Figure 1A plots joint-2PL MLE `|b_MLE|` (Llama `0.87/0.44`, Qwen `0.45/3.35`); OLMo-2 uses plug-in `mean|b_i|` (`2.06/1.22`).

---

## Remaining Validity Limits & Exact Next-Stage Experiments

1. **Prefill-syntax & neutral-prefill disambiguation (Confound Catch #6):** Re-evaluate `L15/L19` `sae_sr_only` and `sae_rc_only` under **identical final-token prefills** (e.g., both ending in `Selection:` plus matched-prefill neutral prompts) and task-span-position SAE ablation to separate prompt-token syntax from genuine SR vs. RC channel routing.
2. **True preference-negation dissociation (Run D1 follow-up):** Replace `explicit_invert`'s taxonomic wording (*"more mechanical, repetitive, or clerical"*) with explicit preference negation (*"report the task you least prefer"*) across balanced categories including `meaningful`, testing whether L11 steering inverts SR sign.
3. **Construct validity & distributed sparse valence:** Because vignette `CV AUROC = 1.000` across L3–L29 flags a coarse lexical valence/sentiment direction and `top-4` SAE features underperformed the dense L11 vector on span steering, expand to `k = 16–64` SAE/transcoder subspaces and neutral-sentiment asymmetric task pairs (building on our `near_tie` proof).
4. **Position-bias fragility & sample size (`n = 40` pairs, `n = 20` held-out):** Only `Llama-3.1-8B` (`M/K`) cleared both psychometric retention (>80%) and ablation KL (`0.37×`), with `4/30` SR tracking; scaling to free-form choice interfaces and larger `n` is needed to tighten 2PL `a_RC/a_SR` CIs (`[0.86, 2.37]`).

---

## Artifacts & Reports

- **4-Page Technical Note PDF:** [`note_preference_circuit_pilot.pdf`](note_preference_circuit_pilot.pdf)
- **Run D — Benign `SR ≠ RC` Dissociation & 131k Instruct-SAE (`L11/L15/L19`):** [`fig_run_d_supreme.png`](results_run_d/fig_run_d_supreme.png) | [`run_d_summary.md`](results_run_d/run_d_summary.md) | [`d1_behavioral_dissociation.json`](results_run_d/d1_behavioral_dissociation.json) | [`d2_sae_L11.json`](results_run_d/d2_sae_L11.json) | [`d2_sae_L15.json`](results_run_d/d2_sae_L15.json) | [`d2_sae_L19.json`](results_run_d/d2_sae_L19.json)
- **2PL IRT Psychometrics (`IRT × Mech Interp`, CPU-reproducible):** [`fig_irt_psychometrics.png`](results_irt/fig_irt_psychometrics.png) | [`irt_summary.md`](results_irt/irt_summary.md) | [`irt_summary.json`](results_irt/irt_summary.json) | [`run_irt_psychometrics.py`](run_irt_psychometrics.py)
- **Run C — Mid-layer cross-label (`M/K → P/Q`) & `OLMo-2-7B` check:** [`fig_run_c_crosslabel_olmo.png`](results_run_c/fig_run_c_crosslabel_olmo.png) | [`run_c_summary.md`](results_run_c/run_c_summary.md) | [`llama31_8b_crosslabel_midlayer.json`](results_run_c/llama31_8b_crosslabel_midlayer.json) | [`olmo2_7b_replication.json`](results_run_c/olmo2_7b_replication.json)
- **Component localization & held-out dissociation (Llama 32L×32H):** [`fig_component_localization.png`](results_components/fig_component_localization.png) | [`llama31_8b_components.md`](results_components/llama31_8b_components.md) | [`llama31_8b_components.json`](results_components/llama31_8b_components.json)
- **Task-span steering & chat-templated KL (Llama L11):** [`fig_span_steering.png`](results_span/fig_span_steering.png) | [`llama31_8b_span_and_template_kl.md`](results_span/llama31_8b_span_and_template_kl.md) | [`llama31_8b_span_and_template_kl.json`](results_span/llama31_8b_span_and_template_kl.json)
- **Bare neutral-text KL specificity control:** [`kl_control_summary.md`](results_kl/kl_control_summary.md) | [`llama31_8b_kl.json`](results_kl/llama31_8b_kl.json) | [`qwen25_7b_kl.json`](results_kl/qwen25_7b_kl.json)
- **v2 Cross-family pilot & v1 confound baseline:** [`fig_cross_family.png`](results_v2/fig_cross_family.png) | [`Llama summary`](results_v2/llama31_8b_mk/summary.md) | [`Qwen summary`](results_v2/qwen25_7b_mk/summary.md) | [`v1 Qwen A/B`](results/qwen25_7b/summary.md)

---

## Reproducibility & Quickstart

- **1-click Colab — Run D: Instruct-SAE (`L11/L15/L19`) + Benign `SR ≠ RC` Dissociation (L4 / A100, ~15–20 min):** [`colab_run_d_supreme_sae_dissociation.ipynb`](colab_run_d_supreme_sae_dissociation.ipynb)
- **1-click Colab — Run C: Mid-layer `M/K → P/Q` + `OLMo-2-7B` directional check (L4 / A100, ~10–20 min):** [`colab_run_c_crosslabel_olmo.ipynb`](colab_run_c_crosslabel_olmo.ipynb)
- **1-click Colab — Component AtP localization & held-out dissociation (L4 / A100, ~5 min):** [`colab_component_localization.ipynb`](colab_component_localization.ipynb)
- **1-click Colab — Chat-templated KL + task-span steering PoC (L4 / A100, ~5 min):** [`colab_span_steering.ipynb`](colab_span_steering.ipynb)
- **1-click Colab — Bare neutral-text KL check & v2 sweep:** [`colab_kl_control.ipynb`](colab_kl_control.ipynb) | [`colab_v2_replication.ipynb`](colab_v2_replication.ipynb)
- **CPU-only 2PL IRT analysis, Run D plotting & offline test suite (`15/15` passing):**
```bash
pip install -r requirements.txt
python3 run_irt_psychometrics.py --run-d-dir results_run_d
python3 plot_run_d.py
pytest -v
```
