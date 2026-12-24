# `preference-circuit-pilot`

A fast, self-contained white-box interpretability pilot testing whether **stated task preferences (Self-Report, SR)**, **behavioral task choices (Revealed Choice, RC)**, and **difference-of-means valence/emotion directions** share causal residual-stream mechanisms in open-weight LLMs.

Built with pure PyTorch forward hooks + HuggingFace `transformers` (no heavy framework lock-in; runs in **~10–15 minutes on a single 24GB GPU** such as an L4 / A10G / RTX 4090).

---

## Experimental Design & Confound Controls

1. **Matched Single-Token Decision Interface (`datasets.py`):**
   - 40 benign task pairs across 4 axes (*creative vs. tedious*, *analytical vs. clerical*, *meaningful vs. sisyphean*, and *near-tie controls*). Zero safety-harmful tasks, avoiding refusal-circuit confounds.
   - Both **Self-Report (`Answer: `)** and **Revealed Choice (`Choice: `)** elicit the exact same decision tokens (`A` vs. `B`) at the final prompt position, placing logit differences on an identical scale.
2. **Strict A/B Order Counterbalancing (`stats_utils.py`):**
   - Every pair $(T_1, T_2)$ is run in both orderings `(A=T1, B=T2)` and `(A=T2, B=T1)` to decompose true task preference $m = \tfrac{1}{2}(\Delta_{AB} - \Delta_{BA})$ from slot-A position bias $b_{\text{pos}} = \tfrac{1}{2}(\Delta_{AB} + \Delta_{BA})$.
   - Includes greedy continuation spot-checks on Revealed-Choice prompts to verify the model genuinely executes the chosen letter.
3. **Lexically Disjoint Valence Direction Extraction (`experiments.py`):**
   - 30 positive/negative narrative vignettes completely disjoint from task-choice prompts (following Sofroniew et al., `arXiv:2604.07729`), validated per layer via **5-fold cross-validated AUROC** split by pair index.
4. **Directional Ablation vs. Orthogonal Random Null:**
   - Projects out $\hat{v}_\ell$ per layer ($h' = h - (h \cdot \hat{v}_\ell)\hat{v}_\ell$) and compares both raw $|\Delta m|$ and **margin-normalized shift** $|\Delta m| / |m_{\text{base}}|$ (explicitly testing margin-asymmetry artifacts) against **$K=8$ deterministic random unit vectors strictly orthogonal to $\hat{v}_\ell$**.
5. **Within- vs. Cross-Condition Residual Patching:**
   - Patches clean `(A=T1, B=T2)` final-token residual activations into swapped `(A=T2, B=T1)` runs across all 4 directions (`SR→SR`, `RC→RC`, `SR→RC`, `RC→SR`) and tracks cosine alignment $\cos(\Delta h_\ell^{\text{SR}}, \Delta h_\ell^{\text{RC}})$.

---

## Quickstart (RunPod / Colab L4 or A10G — ~\$1 compute)

```bash
pip install -r requirements.txt

# Fast sweep (~10 min on 1x L4/A10G/4090, every 2nd layer, K=8 orthogonal controls):
python3 run_pilot.py \
  --model Qwen/Qwen2.5-7B-Instruct \
  --layer-stride 2 \
  --max-intervention-pairs 20 \
  --n-controls 8 \
  --out-dir results/qwen25_7b

# Full layer-by-layer sweep on Gemma-2-9B-IT (requires HF token for gated Gemma weights):
python3 run_pilot.py \
  --model google/gemma-2-9b-it \
  --layer-stride 1 \
  --max-intervention-pairs 20 \
  --n-controls 8 \
  --out-dir results/gemma2_9b
```

Outputs written to `--out-dir`:
- `pilot_results.json` — full per-pair & per-layer raw metrics + 95% bootstrap CIs
- `summary.md` — quantitative report + automatic confound red-flag checks
- `fig_preference_pilot.png` — 3-panel summary figure (behavioral agreement, valence ablation vs. orthogonal null, within/cross patching recovery)

## Offline Verification (CPU)

```bash
pytest -q
```
