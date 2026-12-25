# `preference-circuit-pilot`

A self-contained white-box mechanistic interpretability pilot testing whether **stated task preferences (Self-Report, SR)**, **behavioral task choices (Revealed Choice, RC)**, and **difference-of-means valence/emotion directions** share causal residual-stream mechanisms in open-weight LLMs.

Built with pure PyTorch forward hooks + HuggingFace `transformers` (no heavy framework lock-in; verified offline with green CI).

![White-Box Preference Circuit Pilot — Qwen2.5-7B-Instruct](results/qwen25_7b/fig_preference_pilot.png)

---

## Key Empirical Findings (`Qwen/Qwen2.5-7B-Instruct`, all 28 layers, `bfloat16`)

Full raw data and diagnostics in [`results/qwen25_7b/summary.md`](results/qwen25_7b/summary.md) and [`results/qwen25_7b/pilot_results.json`](results/qwen25_7b/pilot_results.json).

1. **Behavioral Agreement & a Major Position-Bias Confound (Panel A):**
   - Across 40 benign counterbalanced task pairs (zero safety-refusal items), order-invariant logit margins agree in sign on **34/40 pairs (85.0%, Cohen's $\kappa = 0.601$, Pearson $r = 0.473$, Spearman $\rho = 0.516$)**, with `1.000` probability mass on `{A, B}` and **27/40** pairs passing $|m| \ge 0.5$ in both SR and RC.
   - **Critical confound surfaced by counterbalancing:** While SR has modest slot-A bias (`+1.21` logits; genuinely flips letter when task order swaps on `23/30` contrastive pairs), RC (`Choice:`) exhibits a massive **`+8.83` logit slot-A bias** (greedy argmax defaults to slot A on `39/40` pairs even though its order-invariant logit margin $m_{\mathrm{RC}}$ tracks the preferred task strongly and greedy spot-checks execute the declared task `8/8`). This demonstrates why naive un-counterbalanced RC evaluation or raw activation-replacement patching fails.

2. **Mid-Layer Asymmetry vs. Multi-Layer Distributed Sensitivity to Valence Ablation (Panel B):**
   - A lexically disjoint valence direction (30 positive/negative third-person vignettes, inspired by Sofroniew et al., `arXiv:2604.07729`) achieves **1.000 5-fold pair-grouped CV AUROC** by Layer 7.
   - **Single-layer directional ablation (margin-normalized vs. $K=8$ orthogonal random unit controls):** Self-Report shows a sharp mid-layer sensitivity spike at **Layers 14–15** (`0.270` margin-normalized shift at L15 vs. `0.094` null 95th percentile, **2.9× above null**, exceeding all 8 orthogonal controls) — more than **2× larger** than Revealed Choice at the same layer (`0.124`, null `0.081`).
   - **All-28-layer cumulative ablation (Hydra-effect test):** Ablating all high-AUROC layers simultaneously flips the pattern — RC shift rises to **`0.334`** (null 95th: `0.215`, **15% preference flips**, exceeds all 8 controls), whereas SR (`0.230`) falls below the 28-layer orthogonal random null (`0.349`). This hints that SR reads valence sharply around L14–15, while RC sensitivity is more distributed across layers.

3. **Sharp Layer 19–20 Causal Phase Transition & Unembedding-Orthogonal Shared Subspace (Panels C & D):**
   - Raw cross-condition replacement (`SR → RC`) is severely distorted by the `+8.83` RC position-bias offset, whereas **template-invariant additive difference transfer** ($\Delta h_\ell^{\mathrm{SR}} = h_\ell^{\mathrm{SR, AB}} - h_\ell^{\mathrm{SR, BA}}$ added into swapped `RC`) cleanly removes template shift: recovery stays at `~0.00` across Layers 0–18, then undergoes a sharp transition at **Layers 19–20** (`SR→SR = 1.04`, `ΔSR→RC = 0.83`, `RC→RC = 0.54`, `ΔRC→SR = 0.39` at L20).
   - **Not a trivial unembedding artifact (Panel D):** Projecting out the `A/B` unembedding difference $u_{AB} = W_U[A] - W_U[B]$ barely changes decision-vector cosine similarity ($\cos_{\perp u_{AB}} = 0.320$ at **Layer 15** — coinciding with the Panel B valence spike — and $0.360$ at Layer 20 vs. raw $0.361$).

---

## Experimental Design & Confound Controls

1. **Matched Single-Token Decision Interface (`datasets.py`):** 40 benign task pairs across 4 axes (`creative_vs_tedious`, `analytical_vs_clerical`, `meaningful_vs_sisyphean`, `near_tie`) with `logsumexp({"A"," A"}) - logsumexp({"B"," B"})` and no trailing-space BPE distortion.
2. **Strict A/B Order Counterbalancing (`stats_utils.py`):** Decomposes every pair into true preference $m = \tfrac{1}{2}(\Delta_{AB} - \Delta_{BA})$ and slot-A position bias $b_{\text{pos}} = \tfrac{1}{2}(\Delta_{AB} + \Delta_{BA})$.
3. **Orthogonal Null Controls:** Every valence ablation is benchmarked against $K=8$ deterministic random unit vectors strictly orthogonal to $\hat{v}_\ell$ (Gram–Schmidt).
4. **Known Limitations / Immediate Next Steps:**
   - **Mitigating the `+8.83` RC position bias:** Re-testing RC with label-free or order-neutral choice prompts (and replicating on a second model family such as `Gemma-2-9B-IT` / `Llama-3.1-8B-Instruct`) so greedy `RC` tracks task identity cleanly without relying solely on counterbalanced logit margins.
   - **Sub-layer localization:** Extending residual-stream sweeps to attention-head / MLP attribution patching around the Layer 14–15 (valence) and Layer 19–20 (decision routing) transition window.

---

## Quickstart (Colab / RunPod — 1× GPU)

- **1-click Colab runner:** open `colab_standalone.ipynb` on an A100/L4 GPU and click *Run all*.
- **CLI:**
```bash
pip install -r requirements.txt
pytest -q

python3 run_pilot.py \
  --model Qwen/Qwen2.5-7B-Instruct \
  --dtype bfloat16 \
  --layer-stride 1 \
  --max-intervention-pairs 20 \
  --n-controls 8 \
  --verify-rc-completions 8 \
  --out-dir results/qwen25_7b
```
