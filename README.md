# `preference-circuit-pilot`

[![Offline Verification CI](https://github.com/FranzuBaren/preference-circuit-pilot/actions/workflows/ci.yml/badge.svg)](https://github.com/FranzuBaren/preference-circuit-pilot/actions/workflows/ci.yml)
[![Technical Note PDF](https://img.shields.io/badge/Technical%20Note-4--Page%20PDF-0f766e.svg)](note_preference_circuit_pilot.pdf)

> **4-Page Technical Note:** [**Do Self-Reports, Choices, and Valence Directions Share Circuits? Six Confound Audits, 2PL IRT Psychometrics, and 131k Instruct-SAE Decomposition (`note_preference_circuit_pilot.pdf`)**](note_preference_circuit_pilot.pdf)

A white-box mechanistic interpretability pilot testing whether **stated task preferences (Self-Report, SR)**, **behavioral task choices (Revealed Choice, RC)**, and **difference-of-means valence directions** share causal mechanisms across three open-weight instruction-tuned model families (`NousResearch/Meta-Llama-3.1-8B-Instruct`, `allenai/OLMo-2-1124-7B-Instruct`, and `Qwen/Qwen2.5-7B-Instruct`), combining **2PL IRT psychometrics**, **benign behavioral dissociation (`SR ≠ RC`)**, and **131k-feature Instruct-SAE sparse attribution & residual-preserving zero-ablation** (`andyrdt/saes-llama-3.1-8b-instruct`).

Implemented with pure PyTorch forward/backward hooks and HuggingFace `transformers`, with offline CPU unit tests (`13/13` passing) and 1-click Colab L4/A100 runners.

### At-a-Glance Verdict

| Check | Verified Result | Status |
| :--- | :--- | :---: |
| **1. Label-bias audit (`A/B`, `P/Q` vs. `M/K`)** | Alphabetical labels induce severe slot-1 priming (`A/B` Qwen RC `1/30`, `+8.83`; `P/Q` Llama SR `1/20`). Reverse-alphabetical `M/K` clears `Llama-3.1-8B` (`24/30`, `80%`); `Qwen2.5-7B` (`16/30`, `53%`) and `OLMo-2-7B` (`0/30` SR, `7/30` RC) remain position-bias-limited at baseline. | Confound caught |
| **2. Neutral-text KL specificity** | `Llama-3.1-8B` L11 clears bare (`0.30×`) and chat-templated (`0.37×`) $K=8$ orthogonal controls. `Qwen2.5-7B` L12 explodes (`0.400` nats, `27.26×` ctrl, `proj_std = 6.52`). `OLMo-2-7B` L8 has low absolute nats (`0.00544`) at moderate ratio (`4.32×`). | Llama PASS · Qwen DISQ. · OLMo-2 CAVEAT |
| **3. Layer ablation (`Llama` L11)** | Above orthogonal null on both SR (`0.288`) and RC (`0.229`); margin-matched ($n=14$): **SR `0.237` vs. RC `0.238`**. | Controlled null (no dissociation) |
| **4. Task-span steering (`±1.5σ`, 2 families)** | Bidirectional preference swing $\Delta m$ with `Δb ≈ 0`: **`Llama` L11** SR **`+1.251` (`8.6×` ctrl)** / RC **`+1.775` (`7.8×` ctrl)**; **`OLMo-2-7B` L8** SR **`+0.223` (`3.4×` ctrl)** / RC **`+0.929` (`17.2×` ctrl)** (asymmetry tracks OLMo-2's SR baseline bias). | **Cross-family causal signal** |
| **5. Full-network AtP overlap (2 families)** | **`Llama` (1,024 heads):** **`r = 0.922`**, **`9/10` top-10** (`#1 L17H24`); **`OLMo-2` (1,024 heads):** **`r = 0.844`**, **`7/10` top-10** (`109.7×` random). Full-network `Shared-16` failed KL (`28.7×`, `L24–L31` label-movers); raw `SR − RC` selected suppressors. | **Cross-family overlap positive** |
| **6. Run C: Mid-layer (`L10–20`) cross-label (`M/K → P/Q`)** | Mid-layer AtP is near-perfectly label-invariant (**`r = 0.982` SR / `0.992` RC**, `9/10` overlap). Positive-only margin-normalized `Shared-Mid-8` (`L17H24`, `L15H8`, `L14H5`…) transfers 1:1 from `M/K` (`+0.631`/`+0.622`) to `P/Q` (`+0.656`/`+0.647`), cutting KL `4.4×` (`0.198 → 0.045` nats, still `10.3×` ctrl). | **Label-invariant mid-layer core** |
| **7. 2PL IRT Psychometric Model (`IRT × Mech Interp`)** | Joint 6-assay 2PL (`480` probs) recovers a cross-family latent preference trait $\theta_i$ (LOFO Qwen→Llama: SR `r=0.62`, RC `r=0.49`). Exact relative boundary Fisher retention $\mathrm{sech}^2(b/2)$ unifies position-bias confounds (`Llama M/K` **`83% / 95%`** vs. `Qwen A/B RC` **`0.1%`**, $I(0)=0.003$; `Qwen M/K RC` `13.2%` relative, $I(0)=0.225$). Model-free baseline margin-SD ratio (`1.37×`) predicts raw `±1.5σ` causal steering (`1.42×`), collapsing SR & RC onto one slope (**`1.62` vs `1.68 SD`**, **`1.04×`**) with `Δb ≈ 0`. | **Psychometric unification verified** |
| **8. Run D: Benign `SR ≠ RC` & 131k Instruct-SAE (`L11/L15/L19`)** | **D1:** Benign framings dissociate `14/20` (`70%`) pairs; `L11 ±1.5σ` steering stays intact on RC (**`+2.04` / `+2.00`**, `7.7× / 7.5×`) while SR is gated down **`3.7–7.4×`** (`+0.34` / `+0.17`). **D2:** Sparse `k=8` residual-preserving SAE ablation **breaks the KL wall `115×`** (`L19 sae_shared` **`0.00039` nats = `0.29×` ctrl** vs. `0.0451` dense heads, with `73%` drop on unseen `P/Q`) and achieves a **KL-zero (`0.00000–0.00013` nats) cross-label (`M/K` & unseen `P/Q`) double dissociation** at `L15` & `L19` (`sae_sr_only` SR `+0.113..+0.166` / RC `≈0`; `sae_rc_only` RC `+0.075..+0.141` / SR `≈0`), with **Confound #6 caveat:** 7/8 features `|cos|<0.02` (`mean ≤ 0.033`, `vignette≈0`) indicates decision-token channel-readout / prompt-mode features rather than separate upstream valuation circuits. | **KL wall broken (`115×`) · KL-zero double dissociation (readout caveat)** |

![Run D — Benign SR ≠ RC Dissociation & 131k Instruct-SAE Decomposition (Llama-3.1-8B L11/L15/L19)](results_run_d/fig_run_d_supreme.png)

---

## Summary of Findings

### 1. Confound Catch #1: Alphabetical Label Priming (`A/B` and `P/Q` vs. Reverse-Alphabetical `M/K`)
- **v1 (`Qwen/Qwen2.5-7B-Instruct`, `A/B` labels + `Choice:` prefill):** Counterbalancing across task orders exposed a `+8.83` logit slot-A position bias on RC (`tracks_task = 1/30`), creating a spurious >2× SR > RC gap (`0.270` vs. `0.124`).
- **v2 (reverse-alphabetical `M/K` labels + anti-default phrasing):**
  - On **`Meta-Llama-3.1-8B-Instruct`**, RC position bias dropped to `+0.45` logits and greedy RC tracked the preferred task on **`24/30` (80%)** contrastive pairs (`6/6` spot-checked pairs flip `M ↔ K` and execute the preferred task in both orders), making Llama the primary behaviorally valid RC baseline.
  - On **`Qwen/Qwen2.5-7B-Instruct`**, RC bias dropped (`+8.83 → +3.34`), `tracks_task` rose (`1/30 → 16/30`, `53%`), and the apparent SR > RC gap vanished (`0.282` vs. `0.360`), though residual bias and L12 KL disqualify Qwen.
- **Run C confirmation (`P/Q` vs. `M/K` on Llama):** Switching Llama from reverse-alphabetical `M/K` to alphabetical `P/Q` dropped ODD-pair SR `tracks_task` to `1/20` (RC `10/20`), confirming that *alphabetical ordering itself* (`A→B`, `P→Q`) drives slot-1 priming, whereas reverse-alphabetical (`M→K`) suppresses it.

### 2. Confound Catch #2: Neutral-Text KL Control Across Three Families (Bare & Chat-Templated)
Measuring mean per-token forward KL divergence $D_{\mathrm{KL}}(P_{\text{base}} \| P_{\text{interv}})$ across 30 neutral factual sentences ([`kl_control_summary.md`](results_kl/kl_control_summary.md), [`llama31_8b_span_and_template_kl.md`](results_span/llama31_8b_span_and_template_kl.md), [`run_c_summary.md`](results_run_c/run_c_summary.md)):
- **`Meta-Llama-3.1-8B-Instruct` PASS:** Single-layer **L11** induces **`0.00099` nats** bare (`0.30×` of $K=8$ orthogonal controls) and **`0.00114` nats** chat-templated (SD `0.00019`, **`0.37×`**); mid-band **L10..20** induces `0.01043` bare (`0.42×`) and `0.01428` templated (`0.64×`).
- **`Qwen/Qwen2.5-7B-Instruct` FAIL (DISQUALIFIED):** Single-layer **L12** induces **`0.40012` nats** vs. `0.01468` ctrl (**`27.26×`**, `proj_std = 6.52` vs. `0.78` in Llama), diluting to `0.12126` nats (`0.70×`) when spread over `L9..17` — confirming a localized high-norm outlier rather than a distributed valence circuit.
- **`allenai/OLMo-2-1124-7B-Instruct` MODERATE CAVEAT:** Single-layer **L8** (`proj_std = 0.855`) induces low absolute KL (**`0.00544` nats**, `74×` smaller than Qwen L12) against tight controls (`0.00126` nats, ratio **`4.32×`**; mid-band `0.04237` vs `0.00569`, `7.44×`).

### 3. Layer-Level Ablation: A KL-Cleared Controlled Null Against SR–RC Dissociation on Llama-3.1-8B
On `Meta-Llama-3.1-8B-Instruct` (`M/K` protocol, $n=40$ pairs, $n=15$ passing $|m| \ge 0.5$):
- **Single-layer L11 (KL `0.37×` ctrl):** SR `0.288` [`0.173–0.425`] (null p95 `0.079`), RC `0.229` [`0.164–0.305`] (null p95 `0.075`). **Margin-matched ($n=14$): SR `0.237` vs. RC `0.238`** — no detectable dissociation.
- **Mid-band L10..20 (KL `0.64×` ctrl):** Overlapping 95% CIs — SR `0.342` [`0.219–0.486`] vs. RC `0.398` [`0.302–0.496`].

### 4. Task-Span-Localized Steering (`±1.5σ`): Cross-Family Bidirectional Control Over $\Delta m$ (With $\Delta b \approx 0$)
Localizing the valence vector strictly to **task-description token spans** ([`run_span_and_template_kl.py`](run_span_and_template_kl.py), [`run_crosslabel_and_olmo.py`](run_crosslabel_and_olmo.py)) recovers clean bidirectional control over preference sensitivity $\Delta m$ with near-zero slot-criterion shift $\Delta b$ across **two model families**:

![Task-Span Steering & Chat-Templated KL Specificity — Llama-3.1-8B L11](results_span/fig_span_steering.png)

- **`Meta-Llama-3.1-8B-Instruct` (L11, `±1.5σ`, all 40 pairs):**
  - `contrastive_span`: SR swing **`+1.251`** (`-0.756` → `+0.495`, **`8.6×`** exact `±1.5σ` $K=4$ orthogonal controls `0.146`), RC swing **`+1.775`** (`-1.005` → `+0.770`, **`7.8×`** ctrl `0.228`); symmetric near-ties (`-0.375/+0.369` SR, `-0.600/+0.631` RC); `Δb` near zero (`-0.095..+0.094`, >10× smaller than $\Delta m$).
  - `task1_only`: SR **`+0.778`** (`12.0×` ctrl), RC **`+0.936`** (`8.5×` ctrl). High-amplitude `+3.0σ` turns SR negative (`-0.484`) as neutral KL jumps ~4.5×.
- **`allenai/OLMo-2-1124-7B-Instruct` (L8, `±1.5σ`, all 40 pairs — Run C2 cross-family replication):**
  - `contrastive_span`: SR swing **`+0.223`** (`-0.139` → `+0.084`, **`3.4×`** ctrl `0.066`), RC swing **`+0.929`** (`-0.486` → `+0.443`, **`17.2×`** ctrl `0.054`!), with symmetric near-ties (`-0.294/+0.266` RC) and near-zero near-tie `Δb` (`-0.013/-0.016`).
  - `task1_only`: SR **`+0.106`** (`3.3×` ctrl), RC **`+0.392`** (`6.4×` ctrl).
  - **SDT/IRT diagnostic on OLMo-2's `4.2×` RC > SR asymmetry:** Because OLMo-2's SR baseline is pinned by strong position bias (`|pos_bias| = 2.06` vs. `|m| = 0.40`, `0/30` tracks_task) whereas RC has lower bias (`1.22`, `7/30`), baseline criterion pinning explains why RC swings `4.2×` more than SR — illustrating why baseline bias & margin matching are mandatory before claiming circuit dissociation.

### 5. Component-Level Localization & Full-Network Overlap (`Llama` & `OLMo-2`, 1,024 Heads)
Using 2-point symmetric Attribution Patching (AtP) over order swaps `(M=T1, K=T2) ↔ (M=T2, K=T1)`:
- **`Meta-Llama-3.1-8B-Instruct` ($n=40$ pairs, [`llama31_8b_components.md`](results_components/llama31_8b_components.md)):** Across all **1,024 heads**, SR and RC correlate at **Pearson `r = 0.922`** (`ρ = 0.339`), **Top-10 overlap = `9/10` (`J = 0.818`, `166.7×` random)**, sharing `#1 L17H24`, `L22H19`, `L15H8`, `L14H5`, `L24H27`, `L18H28`, `L30H27`, `L15H11`, `L31H1`; across 32 MLPs, `r = 0.885`. However, full-network `Shared-16` failed our KL bar (`0.198` vs. `0.007` nats = `28.7×`, `|Δb| = 3.5–5.1`, late `L24–31` label-mover entanglement), and raw `AtP_SR - AtP_RC` selected shared negative suppressors (Confound Catch #3).
- **`allenai/OLMo-2-1124-7B-Instruct` ($n=20$ EVEN pairs, Run C2):** Cross-family replication of high SR–RC head overlap — **Pearson `r = 0.844`** (`ρ = 0.190`), **Top-10 overlap = `7/10` (`J = 0.538`, `109.7×` random)**, Top-16 = `12/16` (`76.2×` random), Top-32 = `21/32` (`30.8×` random).

![Component-Level Localization, Overlap & Held-Out Dissociation — Llama-3.1-8B](results_components/fig_component_localization.png)

### 6. Run C — Mid-Layer (`L10–20`) Positive-Only Margin-Normalized AtP & Cross-Label Transfer (`M/K → P/Q`)
To resolve both Run B confounds (`L24–31` label-mover entanglement and unnormalized negative-suppressor selection), Run C1 ([`run_crosslabel_and_olmo.py`](run_crosslabel_and_olmo.py), [`run_c_summary.md`](results_run_c/run_c_summary.md)) restricts head selection strictly to **`L10–L20` (`k=8` heads)** using **margin-normalized positive-only AtP** on EVEN `M/K` pairs (`n=20`), and evaluates held-out causal ablation on ODD pairs (`n=20`) under **both `M/K` and unseen `P/Q` labels**:
- **Mid-layer AtP is near-perfectly label-invariant (`M/K` vs. `P/Q` on ODD pairs):** `L10–20` Pearson **`r = 0.982` (SR)** and **`r = 0.992` (RC)** (`9/10` top-10 overlap for both!), exceeding late layers `L24–31` (`r = 0.940 / 0.964`).
- **Negative-suppressor confound eliminated:** All three mid-layer sets (`shared_mid`, `sr_only_mid`, `rc_only_mid`) now produce positive held-out drops (zero negative reversals).
- **`Shared-Mid-8` (`L17H24, L15H8, L14H5, L18H28, L14H4, L15H11, L17H26, L16H28`) transfers 1:1 across unseen labels:**
  - Held-out **`M/K`**: SR drop **`+0.631` [`+0.422, +0.869`]** (`95.7%` norm drop), RC drop **`+0.622` [`+0.394, +0.866`]** (`65.2%` norm drop) vs. layer-matched `Random-8` `+0.009 / -0.084`.
  - Unseen **`P/Q`**: SR drop **`+0.656` [`+0.434, +0.884`]** (`98.3%` norm drop), RC drop **`+0.647` [`+0.381, +0.916`]** (`60.0%` norm drop) vs. ctrl `+0.020 / -0.049`.
  - **Candid KL caveat:** Cutting `L24–31` reduced neutral KL `4.4×` (`0.198 → 0.0451` nats) and `|Δb|` `3.4–4.7×` (`5.10 → 1.51` SR, `3.45 → 0.73` RC), but `0.0451` vs. `0.0044` (`10.3×` ctrl) remains above a strict `2×` KL bar — implying these 8 mid-layer heads also carry general binary-comparison / prompt-routing traffic, motivating SAE/transcoder feature decomposition next.
- **Dissociation remains absent in `SR-Only-Mid-8` and only suggestive in KL-clean `RC-Only-Mid-8`:**
  - `sr_only_mid` (`3.43×` KL) still ablates SR and RC identically (`+0.131` vs. `+0.128` on `M/K`; `+0.203` vs. `+0.216` on `P/Q`).
  - `rc_only_mid` **passes the strict `< 2×` KL bar (`0.0070` vs. `0.0039` nats = `1.78×` ctrl, `|Δb| = 0.31/0.48`)**, showing matched small drops on `M/K` (`+0.103` SR vs. `+0.131` RC) and a slightly RC-weighted drop on `P/Q` (`+0.116` [`+0.028, +0.209`] RC vs. `+0.075` [`-0.025, +0.184`] SR; norm drop `+0.134` RC vs. `-0.013` SR).

### 7. 2PL IRT Psychometric Analysis (`IRT × Mech Interp`)
Fitting a strictly over-identified **Joint 6-Assay 2PL Logistic Item-Response Model** ([`run_irt_psychometrics.py`](run_irt_psychometrics.py), [`irt_summary.md`](results_irt/irt_summary.md)) across all `40` counterbalanced task pairs (`480` order-specific choice probabilities: `Llama M/K`, `Qwen M/K`, `Qwen A/B`), $P(\text{Task 1} \mid i, j, o) = \sigma(a_j \theta_i + \beta_j + s_o b_j)$ anchored at $\operatorname{mean}(\theta_{\text{near-tie}}) = 0$:

![2PL IRT Psychometric Analysis — Fisher Information Collapse, LOFO Trait Recovery & Discrimination-Normalized Steering](results_irt/fig_irt_psychometrics.png)

- **Criterion-induced Fisher information collapse unifies Confounds #1, #2, and #5:** At the decision boundary, a slot-1 bias $b$ reduces relative Fisher information by exact factor $\operatorname{sech}^2(b/2) \in (0, 1]$. `Llama-3.1-8B (M/K)` retains **`83.1%` (SR)** and **`95.3%` (RC)** of peak boundary information, whereas `Qwen2.5-7B (A/B) RC` genuinely collapses (**`0.1%`**, `b = +8.04`, absolute $I(0)=0.0032$); `Qwen2.5-7B (M/K) RC` loses `86.8%` of its peak (`13.2%` relative retention, `b = +3.35`), though its high discrimination ($a = 2.62$) still yields higher absolute boundary info ($I(0) = 0.225$) than Llama (`0.090`), with `OLMo-2 (M/K)` at `40.0%` (SR) vs. `70.4%` (RC).
- **Unsupervised cross-family trait recovery (LOFO validated):** Without seeing category labels, $\theta_i$ orders categories cleanly (`near_tie = 0.00`, `analytical = +1.01`, `creative = +1.49`, `meaningful = +1.85`). Fitting $\theta_i$ strictly on **Qwen2.5-7B** predicts held-out **Llama-3.1-8B** margins (`SR r = 0.621`, $p = 1.9\times 10^{-5}$; `RC r = 0.488`, $p = 1.4\times 10^{-3}$).
- **Zero-free-parameter causal steering prediction:** The model-free baseline **margin-SD ratio (`1.37×`, 95% CI `[1.07, 1.81]`)** predicts the observed raw `±1.5σ` causal task-span steering ratio (`1.42×`), collapsing SR and RC onto one normalized slope (**`1.62` vs. `1.68 SD`**, **`1.04×`**) with `max |Δb| = 0.095` nats. *(Note: the Joint 6-Assay 2PL discrimination ratio gives `1.51×` / `0.94×` collapse, 95% bootstrap CI `[0.86×, 2.37×]`, though 4/6 joint assays come from Qwen; Llama-only 2PL yields `2.41×` / `0.59×`, so the model-free margin-SD ratio is the cleaner primary normalizer.)*

### 8. Run D — Benign `SR ≠ RC` Dissociation & 131k Instruct-SAE Decomposition (`L11 / L15 / L19`)
Using `andyrdt/saes-llama-3.1-8b-instruct` (BatchTopK, `131,072` features per layer, Apache-2.0) with **residual-preserving zero-ablation** ($h' = h - \mathbf{a}_S W_{\text{dec},S}^\top$, zero SAE reconstruction error) ([`run_d_sae_and_dissociation.py`](run_d_sae_and_dissociation.py), [`run_d_summary.md`](results_run_d/run_d_summary.md)):
- **Part D1 (Benign Behavioral Dissociation, `n=20` contrastive pairs: `10` creative + `10` analytical):** Both benign framings dissociate stated preference from revealed choice on **`14/20` (`70%`)** pairs (`duty_survey`: `m_SR = -3.04`, `m_RC = +0.57`, SR/RC boundary retention `60.5% / 93.3%`; `explicit_invert`: `m_SR = -4.56`, `m_RC = +0.55`). Applying `L11 ±1.5σ` task-span valence steering leaves **RC coupling completely intact** (`+2.038` [`7.7×` ctrl] and `+2.003` [`7.5×` ctrl]) while **gating SR down `3.7–7.4×`** (`+0.341` [`3.8×`] and `+0.169` [`1.1×`, indistinguishable from noise]) without inverting sign.
- **Part D2 — Sparse AtP Layer Progression (`131,072` features; `129–190` active at the decision token):**
  - Aligned `SR ↔ RC` overlap rises monotonically across depth: **`L11` `r = 0.265` (`3/20`, `0.96×` active-conditioned random) → `L15` `r = 0.587` (`4/20`, `2.00×` active-conditioned) → `L19` `r = 0.833` (`11/20`, `6.60×` active-conditioned random over `184` active features)**.
  - Dissociated `SR_duty ↔ RC` diverges early (`L11` **`r = -0.145`**, `L15` **`r = +0.001`**) and **re-converges at `L19` (`r = +0.943`, `8/20`)** — matching `SR_aligned ↔ SR_duty` (`r = 0.932`), showing `L19` decision-token features encode *answer selection* rather than upstream preference polarity.
- **Part D2 — Breaking the KL Wall (`115×` drop) & KL-Zero Cross-Label Double Dissociation (Held-Out ODD pairs, `n=20`):**

| Layer & Sparse Set (`k=8`) | `M/K` SR Drop [95% CI] | `M/K` RC Drop [95% CI] | Unseen `P/Q` SR Drop | Unseen `P/Q` RC Drop | Chat-Templated Neutral KL (`× ctrl`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`L15 sae_sr_only`** | **`+0.166`** [`+0.103, +0.247`] | `+0.019` [`-0.006, +0.047`] | **`+0.113`** [`+0.053, +0.178`] | `+0.016` [`-0.003, +0.034`] | **`0.00000` (`ctrl≈0`, PASS)** |
| **`L15 sae_rc_only`** | `+0.000` [`+0.000, +0.000`] | **`+0.100`** [`+0.041, +0.162`] | `+0.003` [`+0.000, +0.009`] | **`+0.075`** [`+0.028, +0.125`] | **`0.00000` (`ctrl≈0`, PASS)** |
| **`L19 sae_sr_only`** | **`+0.150`** [`+0.094, +0.216`] | `+0.019` [`-0.003, +0.041`] | **`+0.131`** [`+0.072, +0.200`] | `+0.006` [`-0.012, +0.025`] | **`0.00013` (`0.10×`, PASS)** |
| **`L19 sae_rc_only`** | `+0.019` [`+0.000, +0.037`] | **`+0.141`** [`+0.097, +0.181`] | `+0.000` [`-0.019, +0.019`] | **`+0.125`** [`+0.066, +0.184`] | **`0.00007` (`0.05×`, PASS)** |
| **`L19 sae_shared`** | **`+0.547`** [`+0.384, +0.716`] | **`+0.347`** [`+0.197, +0.506`] | **`+0.150`** [`+0.087, +0.219`] | **`+0.094`** [`+0.038, +0.156`] | **`0.00039` (`0.29×`, PASS — `115×` < heads)** |
| **`L11 sae_shared`** | **`+0.116`** [`+0.053, +0.178`] | **`+0.264`** [`+0.152, +0.378`] | **`+0.097`** [`+0.028, +0.166`] | **`+0.299`** [`+0.177, +0.430`] | **`0.00016` (`ctrl≈0`, PASS)** |

- **Candid Audit & Confound Catch #6 (Do Not Overclaim Separate Valuation Circuits!):**
  - Two sparse sets failed KL and are explicitly disqualified: `L11 sae_sr_only` (`0.323` nats) and `L15 sae_shared` (`0.283` nats). Also note `L19 sae_shared` drops `73%` from `M/K` (`+0.547/+0.347`) to unseen `P/Q` (`+0.150/+0.094`), meaning part of its `115×` KL cut relative to label-invariant `Shared-Mid-8` reflects `M/K`-specific decision-token features.
  - Sparse-feature span steering (`top-4` pos vs. neg valence features, e.g. `L19 #67698` alpine awe, `#76837` triumph, `#51415` dread) was weak/noisy at `k=4` (`L11` `+0.816 / +0.953` vs. ctrl `0.494 / 0.820`; null at `L15/L19`), confirming the dense L11 valence direction distributes across more than 4 SAE atoms.
  - **Confound Catch #6 (Decision-Token Channel-Readout vs. Upstream Valuation):** Across the KL-zero `L15/L19` double-dissociation features (`sae_sr_only`, `sae_rc_only`), **7/8 features per set have `|cos| < 0.02`** with the vignette valence axis (`mean |cos| ≤ 0.033`, `max |cos| ≤ 0.153`, `vignette_pos_minus_neg ≈ 0`), and were ablated at the final decision token (`Answer:` vs. `Task:`). They therefore isolate **channel-specific readout / prompt-mode routing features**, not separate upstream valuation circuits — motivating a **matched-prefill SR/RC dissociation test** as the exact next experiment.

---

## Three-Family Comparison (`M/K` Protocol, `bfloat16`)

| Metric | `Meta-Llama-3.1-8B-Instruct` (32L, primary valid) | `allenai/OLMo-2-1124-7B-Instruct` (32L, pos-bias caveat) | `Qwen/Qwen2.5-7B-Instruct` (28L, KL disqualified) |
| :--- | :---: | :---: | :---: |
| Sign agreement / Cohen's $\kappa$ | `31/40` (`77.5%`) / `0.480` | `23/40` (`57.5%`) / `0.119` | `34/40` (`85.0%`) / `0.415` |
| Slot-1 `|pos_bias|` / greedy `tracks_task` (SR \| RC) | `1.08` (`4/30`) \| **`0.45` (`24/30`, 80%)** | `2.06` (`0/30`) \| `1.22` (`7/30`, 23%) | `0.81` (`18/30`) \| `3.34` (`16/30`, 53%) |
| **2PL Relative Boundary Retention $\mathrm{sech}^2(b/2)$ (SR \| RC)** | **`83.1%` \| `95.3%` (HIGH RETENTION)** | `40.0%` \| `70.4%` (plug-in) | `95.1%` \| **`13.2%` (HIGH BIAS; `I(0)=0.225` vs `A/B 0.003`)** |
| **Chat-templated neutral KL — 1L peak** | **L11: `0.00114` (`0.37×`) PASS** | **L8: `0.00544` (`4.32×`) CAVEAT** | **L12: `0.40012` (`27.26×` bare) FAIL** |
| **Task-span steering (`±1.5σ`, contrastive)** | **SR `+1.251` (`8.6×`) / RC `+1.775` (`7.8×`), `Δb≈0`** | **SR `+0.223` (`3.4×`) / RC `+0.929` (`17.2×`), `Δb≈0`** | *Not run (disqualified)* |
| **Component AtP overlap (1,024 heads)** | **`r = 0.922`, `9/10` top-10 (`166.7×` rand)** | **`r = 0.844`, `7/10` top-10 (`109.7×` rand)** | *Not run (disqualified)* |
| **131k Instruct-SAE (`L11/L15/L19`)** | **KL wall broken `115×` (`0.29×`); KL-zero `L15/L19` double dissoc.** | *Future work (open SAEs)* | *Not run (disqualified)* |

---

## Remaining Validity Limits & Exact Next-Stage Experiments

1. **Prefill-syntax vs. preference-mode disambiguation (Confound Catch #6):** Test `L15/L19` `sae_sr_only` and `sae_rc_only` under **identical final-token prefill** (e.g., both ending in `Selection:` or free-form generation) to separate prompt-token syntax from genuine SR vs. RC channel-routing mechanisms.
2. **Position-bias fragility of binary forced-choice prompts:** Across three families and three label pairs (`A/B`, `P/Q`, `M/K`), only `Llama-3.1-8B` under reverse-alphabetical `M/K` retained >80% boundary Fisher information on both channels (`80%` greedy RC tracking); `Qwen` (`13.2%`) and `OLMo-2` (`40%` SR) remained position-bias-heavy.
3. **Distributed sparse valence representation & coarse sentiment risk:** `top-4` SAE valence features underperformed the dense L11 vector on span steering, and vignette `AUROC = 1.000` on `n = 30` leaves coarse-sentiment vs. task-preference separation open (test `k = 16–64` sparse valence subspaces + neutral-sentiment asymmetric task pairs).
4. **Sample size (`n = 40` pairs, `n = 20` held-out):** All estimates carry 95% bootstrap CIs and exact orthogonal/active-matched random controls.

---

## Artifacts & Reports

- **4-Page Technical Note PDF:** [`note_preference_circuit_pilot.pdf`](note_preference_circuit_pilot.pdf)
- **Run D — Benign `SR ≠ RC` Dissociation & 131k Instruct-SAE (`L11/L15/L19`):** [`fig_run_d_supreme.png`](results_run_d/fig_run_d_supreme.png) | [`run_d_summary.md`](results_run_d/run_d_summary.md) | [`d1_behavioral_dissociation.json`](results_run_d/d1_behavioral_dissociation.json) | [`d2_sae_L11.json`](results_run_d/d2_sae_L11.json) | [`d2_sae_L15.json`](results_run_d/d2_sae_L15.json) | [`d2_sae_L19.json`](results_run_d/d2_sae_L19.json)
- **2PL IRT Psychometrics (`IRT × Mech Interp`, CPU-reproducible):** [`fig_irt_psychometrics.png`](results_irt/fig_irt_psychometrics.png) | [`irt_summary.md`](results_irt/irt_summary.md) | [`irt_summary.json`](results_irt/irt_summary.json) | [`run_irt_psychometrics.py`](run_irt_psychometrics.py)
- **Run C — Mid-layer cross-label (`M/K → P/Q`) & `OLMo-2-7B` replication:** [`fig_run_c_crosslabel_olmo.png`](results_run_c/fig_run_c_crosslabel_olmo.png) | [`run_c_summary.md`](results_run_c/run_c_summary.md) | [`llama31_8b_crosslabel_midlayer.json`](results_run_c/llama31_8b_crosslabel_midlayer.json) | [`olmo2_7b_replication.json`](results_run_c/olmo2_7b_replication.json)
- **Component localization & held-out dissociation (Llama 32L×32H):** [`fig_component_localization.png`](results_components/fig_component_localization.png) | [`llama31_8b_components.md`](results_components/llama31_8b_components.md) | [`llama31_8b_components.json`](results_components/llama31_8b_components.json)
- **Task-span steering & chat-templated KL (Llama L11):** [`fig_span_steering.png`](results_span/fig_span_steering.png) | [`llama31_8b_span_and_template_kl.md`](results_span/llama31_8b_span_and_template_kl.md) | [`llama31_8b_span_and_template_kl.json`](results_span/llama31_8b_span_and_template_kl.json)
- **Bare neutral-text KL specificity control:** [`kl_control_summary.md`](results_kl/kl_control_summary.md) | [`llama31_8b_kl.json`](results_kl/llama31_8b_kl.json) | [`qwen25_7b_kl.json`](results_kl/qwen25_7b_kl.json)
- **v2 Cross-family pilot & v1 confound baseline:** [`fig_cross_family.png`](results_v2/fig_cross_family.png) | [`Llama summary`](results_v2/llama31_8b_mk/summary.md) | [`Qwen summary`](results_v2/qwen25_7b_mk/summary.md) | [`v1 Qwen A/B`](results/qwen25_7b/summary.md)

---

## Reproducibility & Quickstart

- **1-click Colab — Run D: Instruct-SAE (`L11/L15/L19`) + Benign `SR ≠ RC` Dissociation (L4 / A100, ~15–20 min):** [`colab_run_d_supreme_sae_dissociation.ipynb`](colab_run_d_supreme_sae_dissociation.ipynb)
- **1-click Colab — Run C: Mid-layer `M/K → P/Q` + `OLMo-2-7B` replication (L4 / A100, ~10–20 min):** [`colab_run_c_crosslabel_olmo.ipynb`](colab_run_c_crosslabel_olmo.ipynb)
- **1-click Colab — Component AtP localization & held-out dissociation (L4 / A100, ~5 min):** [`colab_component_localization.ipynb`](colab_component_localization.ipynb)
- **1-click Colab — Chat-templated KL + task-span steering PoC (L4 / A100, ~5 min):** [`colab_span_steering.ipynb`](colab_span_steering.ipynb)
- **1-click Colab — Bare neutral-text KL check & v2 sweep:** [`colab_kl_control.ipynb`](colab_kl_control.ipynb) | [`colab_v2_replication.ipynb`](colab_v2_replication.ipynb)
- **CPU-only 2PL IRT analysis, Run D plotting & offline test suite (`13/13` passing):**
```bash
pip install -r requirements.txt
python3 run_irt_psychometrics.py --run-d-dir results_run_d
python3 plot_run_d.py
pytest -v
```
