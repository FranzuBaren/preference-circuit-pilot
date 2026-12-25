# `preference-circuit-pilot`

A white-box mechanistic interpretability pilot testing whether **stated task preferences (Self-Report, SR)**, **behavioral task choices (Revealed Choice, RC)**, and **difference-of-means valence directions** show shared or dissociable sensitivity in the residual stream of two open-weight instruction-tuned models (`NousResearch/Meta-Llama-3.1-8B-Instruct` and `Qwen/Qwen2.5-7B-Instruct`).

Implemented with pure PyTorch forward hooks and HuggingFace `transformers`, with offline CPU unit tests and reproducible Colab runners.

![Cross-Family Pilot Overview — Qwen2.5-7B vs. Llama-3.1-8B](results_v2/fig_cross_family.png)

---

## Summary of Findings

### 1. Confound Discovery: `A/B` Slot Bias Created a Spurious SR–RC Dissociation
- **v1 (`Qwen/Qwen2.5-7B-Instruct`, `A/B` labels + `Choice:` prefill):** Counterbalancing across task orders exposed a `+8.83` logit slot-A position bias on RC. Greedy decoding selected slot A on `39/40` pairs (`tracks_task = 1/30` on contrastive pairs), meaning the RC logit largely reflected slot preference rather than task choice. Under this confounded setup, single-layer valence ablation produced an apparent >2× SR > RC asymmetry (`SR = 0.270` vs. `RC = 0.124` at L15).
- **v2 (order-neutral `M/K` labels + anti-default phrasing):**
  - On **`Qwen/Qwen2.5-7B-Instruct`**, RC position bias dropped from `+8.83` to `+3.34` logits, greedy RC `tracks_task` increased from `1/30` to `16/30`, SR–RC margin correlation rose from `r = 0.473` to `r = 0.703` (`ρ = 0.730`, `85.0%` sign agreement), and the apparent SR > RC ablation asymmetry disappeared (`L12`: SR `0.282` [95% CI `0.224–0.336`] vs. RC `0.360` [`0.314–0.406`]). However, Qwen's residual `+3.34` bias (`16/30 = 53%` greedy tracking) remains a construct-validity limit (see Caveats below).
  - On **`Meta-Llama-3.1-8B-Instruct`**, RC position bias dropped to `+0.45` logits and greedy RC tracked the preferred task on **`24/30` (80%)** contrastive pairs (`6/6` spot-checked pairs flip `M ↔ K` and execute the preferred task in both orders), making Llama the primary behaviorally valid RC baseline in this pilot.

### 2. Primary Result: A Controlled Null Against SR–RC Dissociation on Llama-3.1-8B
On `Meta-Llama-3.1-8B-Instruct` (`M/K` protocol, $n=40$ task pairs, $n=15$ passing $|m| \ge 0.5$):
- **Single-layer peak ablation (L11, 35% depth):** Both SR and RC margins shift above the $K=8$ Gram–Schmidt orthogonal null distribution — SR `0.288` [95% CI `0.173–0.425`] (null mean `0.059`, p95 `0.079`) and RC `0.229` [`0.164–0.305`] (null mean `0.046`, p95 `0.075`).
- **Margin-matched subset ($n=14$, controlling for baseline margin scale):** SR `0.237` vs. RC `0.238` — no detectable dissociation between stated preference and revealed choice under single-layer valence ablation.
- **3-band ablation:** Mid-band (`L10..20`) shifts both conditions with overlapping CIs — SR `0.342` [`0.219–0.486`] (null p95 `0.105`) and RC `0.398` [`0.302–0.496`] (null p95 `0.074`). Late-band (`L21..31`) is near null for SR (`0.068` vs. null p95 `0.082`) and small for RC (`0.083` vs. `0.045`).

**Scope of inference:** Convergence on the same peak layer and indistinguishable margin-matched ablation shifts establish **shared sensitivity to a single extracted direction**, not shared circuit identity. Because the extracted direction may overlap with coarse sentiment representations and neutral-text KL controls are still pending, these results remain provisional.

---

## Cross-Family Comparison (`M/K` Protocol, `bfloat16`)

| Metric | `Meta-Llama-3.1-8B-Instruct` (32L, primary RC baseline) | `Qwen/Qwen2.5-7B-Instruct` (28L, residual RC bias caveat) |
| :--- | :---: | :---: |
| Sign agreement / Cohen's $\kappa$ | `31/40` (`77.5%`) / `0.480` | `34/40` (`85.0%`) / `0.415` |
| Margin correlation (Pearson $r$ / Spearman $\rho$) | `0.637` / `0.679` | `0.703` / `0.730` |
| Mean $\|m_{\mathrm{SR}}\|$ / $\|m_{\mathrm{RC}}\|$ (ratio) | `0.675` / `0.931` (`1.38×`) | `1.178` / `2.981` (`2.53×`) |
| Slot-1 position bias (SR / RC, logits) | `-1.084` / `+0.449` | `-0.806` / `+3.337` |
| Greedy `tracks_task` on contrastive pairs (SR / RC) | `4/30` / **`24/30` (`80%`)** | `18/30` / `16/30` (`53%`, near chance) |
| Pairs passing $|m| \ge 0.5$ filter ($n$) | `15` | `27` |
| Disjoint valence 5-fold CV AUROC ($n=30$) | `1.000` (from L3) | `1.000` (from L7) |
| Peak 1L valence ablation — SR [95% CI] (null p95) | **L11:** `0.288` [`0.173–0.425`] (`0.079`) | **L12:** `0.282` [`0.224–0.336`] (`0.073`) |
| Peak 1L valence ablation — RC [95% CI] (null p95) | **L11:** `0.229` [`0.164–0.305`] (`0.075`) | **L12:** `0.360` [`0.314–0.406`] (`0.060`) |
| Margin-matched 1L ablation — SR vs. RC ($n$) | **`0.237` vs. `0.238`** ($n=14$) | `0.218` vs. `0.332` ($n=6$, underpowered) |
| Mid-band ablation — SR [95% CI] (null p95) | **L10..20:** `0.342` [`0.219–0.486`] (`0.105`) | **L9..17:** `0.177` [`0.097–0.279`] (`0.206`, below p95) |
| Mid-band ablation — RC [95% CI] (null p95) | **L10..20:** `0.398` [`0.302–0.496`] (`0.074`) | **L9..17:** `0.292` [`0.222–0.371`] (`0.144`) |
| Exploratory: unembedding-orthogonal $\cos_{\perp u}(\Delta h^{\mathrm{SR}}, \Delta h^{\mathrm{RC}})$ | `0.412` (L24) | `0.360` (L20; early peak `0.379` at L2) |

---

## Construct-Validity Limits, Failed Checks, and Open Confounds

1. **Qwen RC construct validity (`16/30 = 53%`):** Even under `M/K`, Qwen retains a `+3.34` logit slot-M bias on RC, so its RC letter barely tracks the task above chance on greedy decoding. RC causal claims should therefore be grounded in Llama (`24/30 = 80%`), treating Qwen's RC numbers as exploratory. Conversely, Llama's SR condition has `-1.084` slot bias relative to a smaller `0.675` mean margin (`tracks_task = 4/30`), so Llama's SR metric relies on order-counterbalanced margin cancellation rather than single-order argmax flips.
2. **Missing neutral-text KL / capability control (highest-priority next check):** The v2 sweep did not measure $D_{\mathrm{KL}}(P_{\text{base}} \| P_{\text{interv}})$ on neutral non-preference text against the $K=8$ orthogonal controls. Without this check, directional ablation effects remain partially confounded with general model degradation. The control benchmark is implemented in [`run_kl_control.py`](run_kl_control.py) and [`colab_kl_control.ipynb`](colab_kl_control.ipynb) and is ready to run on GPU.
3. **Coarse sentiment-axis risk (`AUROC = 1.000` on $n=30$):** Perfect 5-fold CV linear separability from early layers (L3–L7) on 30 narrative vignettes is a warning sign rather than reassurance: the difference-of-means vector likely captures a broad sentiment axis. Ablating it could attenuate task preferences simply by degrading sentiment processing.
4. **Uniform steering dose-response failed to produce bidirectional control:** Adding uniform $\alpha \sigma \hat{v}_\ell$ across all token positions at the peak layer shifted signed margins negatively and increased flip rates for **both** signs of $\alpha$ (`Llama L11`, $\sigma=0.781$: `-3σ` SR `-1.18` / RC `-1.47`, `+3σ` SR `-1.05` / RC `-1.49`; `Qwen L12`, $\sigma=6.523$: `-3σ` SR `-0.59` / RC `-4.19`, `+3σ` SR `-2.00` / RC `-3.96`). Symmetric negative shifts under $\pm \alpha$ are consistent with general model disruption or saturating both task spans simultaneously. This negative result motivates neutral-text KL testing and task-span-localized steering as the next experimental step.
5. **Additive cross-patching overshoots (`ΔRC→SR = 1.64` Llama, `2.61` Qwen) are margin-scale artifacts:** Because baseline $|m_{\mathrm{RC}}| > |m_{\mathrm{SR}}|$ (`1.38×` in Llama, `2.53×` in Qwen), injecting a larger RC difference vector into a smaller SR denominator yields normalized recovery > `1.0`. These values are demoted to exploratory diagnostics rather than evidence of circuit overlap; only margin-matched comparisons are directly interpretable.
6. **Small sample sizes:** The pilot uses 40 task pairs, shrinking to $n=15$ (Llama) and $n=27$ (Qwen) after margin filtering, and $n=14$ (Llama) / $n=6$ (Qwen) on margin-matched subsets. Scaling to $n \ge 200$ pairs with per-category power is required before making strong claims about dissociation or equivalence.

---

## Artifacts & Reports

- **Cross-family figure:** [`results_v2/fig_cross_family.png`](results_v2/fig_cross_family.png)
- **Llama-3.1-8B-Instruct (`M/K`, primary RC baseline):** [`summary.md`](results_v2/llama31_8b_mk/summary.md) | [`fig_preference_pilot.png`](results_v2/llama31_8b_mk/fig_preference_pilot.png) | [`pilot_results.json`](results_v2/llama31_8b_mk/pilot_results.json)
- **Qwen2.5-7B-Instruct (`M/K`):** [`summary.md`](results_v2/qwen25_7b_mk/summary.md) | [`fig_preference_pilot.png`](results_v2/qwen25_7b_mk/fig_preference_pilot.png) | [`pilot_results.json`](results_v2/qwen25_7b_mk/pilot_results.json)
- **v1 Confound Baseline (`Qwen2.5-7B-Instruct`, `A/B`):** [`summary.md`](results/qwen25_7b/summary.md) | [`fig_preference_pilot.png`](results/qwen25_7b/fig_preference_pilot.png)
- **Neutral-text KL specificity control:** [`run_kl_control.py`](run_kl_control.py) | [`colab_kl_control.ipynb`](colab_kl_control.ipynb)

<details>
<summary>Individual 2×2 model figures (Llama-3.1-8B & Qwen2.5-7B, M/K protocol)</summary>

![Llama-3.1-8B M/K](results_v2/llama31_8b_mk/fig_preference_pilot.png)
![Qwen2.5-7B M/K](results_v2/qwen25_7b_mk/fig_preference_pilot.png)

</details>

---

## Reproducibility & Quickstart

- **1-click Colab runner — v2 cross-family sweep (L4 / A100, ~10–15 min):** [`colab_v2_replication.ipynb`](colab_v2_replication.ipynb)
- **1-click Colab runner — neutral-text KL specificity check (L4 / A100, ~2–3 min):** [`colab_kl_control.ipynb`](colab_kl_control.ipynb)
- **Offline CPU test suite:**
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
