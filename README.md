# `preference-circuit-pilot`

A self-contained white-box mechanistic interpretability pilot testing whether **stated task preferences (Self-Report, SR)**, **behavioral task choices (Revealed Choice, RC)**, and **difference-of-means valence/emotion directions** share causal residual-stream mechanisms across **two independent open-weight model families** (`Qwen/Qwen2.5-7B-Instruct` and `NousResearch/Meta-Llama-3.1-8B-Instruct`).

Built with pure PyTorch forward hooks + HuggingFace `transformers` (no heavy framework lock-in; verified offline with green CI).

![Cross-Family Mechanistic Replication — Qwen2.5-7B vs. Llama-3.1-8B](results_v2/fig_cross_family.png)

---

## Executive Summary of Empirical Findings (2 Model Families + Position-Bias Confound Ablation)

### 1. Order-Neutral `M/K` Labels Eliminate an Apparent SR–RC Dissociation Confound
- **v1 (`A/B` labels on `Qwen2.5-7B-Instruct`):** Counterbalancing exposed a massive **`+8.83` logit slot-A bias** on `RC` (`Choice:`), causing greedy argmax to default to slot A on `39/40` pairs (`tracks_task = 1/30` on contrastive pairs) and creating an **apparent >2× dissociation** in single-layer valence ablation (`SR = 0.270` vs. `RC = 0.124` at Layer 15).
- **v2 (order-neutral `M/K` labels + anti-default phrasing):**
  - On **`Qwen2.5-7B-Instruct`**, RC position bias dropped from **`+8.83` → `+3.34`** logits, greedy RC task-tracking jumped from **`1/30` → `16/30`**, SR–RC margin correlation jumped from **`r = 0.473` → `r = 0.703`** (`ρ = 0.730`, `85.0%` sign agreement), and the apparent SR > RC ablation asymmetry **reversed/converged** (`SR = 0.282`, `RC = 0.360` at the **exact same layer, L12**).
  - On **`Meta-Llama-3.1-8B-Instruct`**, RC position bias collapsed to **`+0.45` logits**, greedy RC tracked the preferred task on **`24/30` (80%) contrastive pairs** (`6/6` spot-checked pairs flip `M ↔ K` and execute the preferred task in both orders!), with `77.5%` sign agreement (`r = 0.637`, `ρ = 0.679`).

### 2. Replicated Two-Stage Causal Architecture Across Both Families
| Metric (`M/K` Protocol, `bfloat16`) | `Qwen/Qwen2.5-7B-Instruct` (28L) | `Meta-Llama-3.1-8B-Instruct` (32L) |
| :--- | :---: | :---: |
| Behavioral sign agreement / Pearson $r$ | **85.0%** / **$r = 0.703$** ($\rho = 0.730$) | **77.5%** / **$r = 0.637$** ($\rho = 0.679$) |
| RC slot-1 position bias / greedy `tracks_task` | `+3.34` logits / `16/30` | **`+0.45` logits** / **`24/30` (80%)** |
| Disjoint valence 5-fold CV AUROC | **`1.000`** (by L7) | **`1.000`** (by L3) |
| **Stage 1: Peak 1L valence ablation (SR / RC)** | **L12 (`44%` depth):** `0.282` / `0.360` *(3.9× / 6.0× null)* | **L11 (`35%` depth):** `0.288` / `0.229` *(3.6× / 3.1× null)* |
| **Margin-matched subset at peak layer (SR vs RC)** | `0.218` vs `0.332` ($n=6$) | **`0.237` vs `0.238`** ($n=14$, identical!) |
| **3-Band `mid` ablation (SR / RC vs 95th null)** | `0.177` (`0.206`) / **`0.292` (`0.144`)** | **`0.342` (`0.105`)** / **`0.398` (`0.074`)** |
| **Stage 2: Additive cross-transfer onset** | **L19–20 (`70%` depth)** (`ΔSR→RC` peak `0.53`, `ΔRC→SR` `2.61`) | **L14–16 (`45–50%` depth)** (`ΔSR→RC` peak `0.79`, `ΔRC→SR` `1.64`) |
| **Unembedding-orthogonal overlap $\cos_{\perp u}(\Delta h^{\mathrm{SR}}, \Delta h^{\mathrm{RC}})$** | **`0.360`** at L20 (peak `0.379`) | **`0.412`** at L24 |

- **Stage 1 — Shared Mid-Layer Valence Bottleneck (~35–45% depth):** In both model families, ablating a lexically disjoint valence direction (30 narrative vignettes, `1.000` CV AUROC) produces a sharp, statistically decisive peak (3.1×–6.0× above the 95th percentile of $K=8$ Gram–Schmidt orthogonal random controls, exceeding all 8 controls) on **both SR and RC at the exact same layer** (`L12` in Qwen2.5-7B; `L11` in Llama-3.1-8B). On Llama-3.1-8B's margin-matched pairs ($n=14$), SR and RC sensitivity are indistinguishable (`0.237` vs `0.238`). Because final-token patching recovery is still `~0.00` at Stage 1, valence is being read over task-description tokens before decision routing.
- **Stage 2 — Shared Unembedding-Orthogonal Routing Subspace (~45–75% depth):** Final-token residual patching exhibits a sharp phase transition from `0.00` to full recovery, with template-invariant additive transfer (`ΔSR→RC` and `ΔRC→SR`) scaling directly with the baseline margin ratio $|m_{\mathrm{RC}}|/|m_{\mathrm{SR}}|$ (`2.53×` in Qwen → `ΔRC→SR = 2.61`, `ΔSR→RC = 0.53`; `1.38×` in Llama → `ΔRC→SR = 1.64`, `ΔSR→RC = 0.79`). Projecting out the label unembedding vector $u = W_U[M] - W_U[K]$ preserves a strong shared decision subspace ($\cos_{\perp u} = 0.360$–$0.412$).
- **Steering Dose-Response Symmetry (Important Negative/Diagnostic Insight):** Adding uniform $\pm 3\sigma \hat{v}_\ell$ across all tokens at Stage 1 shifts both SR and RC margins downward (`signed < 0`) and flips `20–70%` of choices in **both** signs of $\alpha$ — consistent with global uniform steering saturating valence across both tasks simultaneously and compressing their differential preference contrast (pointing to task-span-localized steering as the natural Week-1 follow-up).

---

## Individual Model Reports & Artifacts

- **Cross-family figure:** [`results_v2/fig_cross_family.png`](results_v2/fig_cross_family.png)
- **Qwen/Qwen2.5-7B-Instruct (v2 `M/K`):** [`summary.md`](results_v2/qwen25_7b_mk/summary.md) | [`fig_preference_pilot.png`](results_v2/qwen25_7b_mk/fig_preference_pilot.png) | [`pilot_results.json`](results_v2/qwen25_7b_mk/pilot_results.json)
- **NousResearch/Meta-Llama-3.1-8B-Instruct (v2 `M/K`):** [`summary.md`](results_v2/llama31_8b_mk/summary.md) | [`fig_preference_pilot.png`](results_v2/llama31_8b_mk/fig_preference_pilot.png) | [`pilot_results.json`](results_v2/llama31_8b_mk/pilot_results.json)
- **v1 Confound Baseline (`Qwen2.5-7B-Instruct`, `A/B` labels showing `+8.83` RC slot-A bias):** [`results/qwen25_7b/summary.md`](results/qwen25_7b/summary.md) | [`fig_preference_pilot.png`](results/qwen25_7b/fig_preference_pilot.png)

<details>
<summary>View individual 2×2 model figures (Qwen2.5-7B & Llama-3.1-8B, M/K protocol)</summary>

![Qwen2.5-7B M/K](results_v2/qwen25_7b_mk/fig_preference_pilot.png)
![Llama-3.1-8B M/K](results_v2/llama31_8b_mk/fig_preference_pilot.png)

</details>

---

## Reproducibility & Quickstart

- **1-click 2-family Colab notebook (L4 / A100 / H100, ~10–15 min total):** [`colab_v2_replication.ipynb`](colab_v2_replication.ipynb)
- **Offline CPU verification tests (7/7 passing):**
```bash
pip install -r requirements.txt
pytest -v
```
- **CLI:**
```bash
python3 run_pilot.py \
  --model NousResearch/Meta-Llama-3.1-8B-Instruct \
  --label-mode mk --batch-size 4 --device-map cuda:0 \
  --dtype bfloat16 --layer-stride 1 --n-controls 8 \
  --out-dir results_v2/llama31_8b_mk
```
