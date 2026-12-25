# Preference Circuit Pilot Summary — `Qwen/Qwen2.5-7B-Instruct`

## 1. Behavioral Baseline (Counterbalanced)
- **Label mode:** `mk` | **Pairs evaluated:** 40 (27 passed consistency filter $|m| \ge 0.5$)
- **Sign agreement (SR vs RC):** 34/40 (85.0%), Cohen's $\kappa = 0.415$
- **Margin correlation:** Pearson $r = 0.703$, Spearman $\rho = 0.730$
- **Mean $|m|$ (margin symmetry check):** SR = `1.178` logits vs. RC = `2.981` logits
- **Mean position bias (slot 1):** SR = `-0.806`, RC = `+3.337`
- **Decision token probability mass:** SR = `1.000`, RC = `1.000`
- **Greedy argmax tracks task across A/B swap (contrastive pairs):** SR = `18/30`, RC = `16/30`

## 2. Disjoint Valence Direction Validation
- **Peak 5-fold CV AUROC:** `1.000` at **layer 7**

## 3. Directional Ablation (Valence vs. Orthogonal Random Null)
- **Peak single-layer SR normalized shift:** `0.282` at layer **12** (null 95th pct: `0.073`, SR flip rate: `0.0%`, exceeds all 8 controls: `True`)
- **Peak single-layer RC normalized shift:** `0.360` at layer **12** (null 95th pct: `0.060`, RC flip rate: `0.0%`, exceeds all 8 controls: `True`)
- **Margin-matched subset at SR peak L12 (n=6):** SR norm shift = `0.218` vs. RC norm shift = `0.332`
- **3-Band `early` ablation (9 layers `0..8`):** SR norm = `0.205` (null 95th: `0.147`, flip `0.0%`, >all: `True`); RC norm = `0.086` (null 95th: `0.120`, flip `0.0%`, >all: `False`)
- **3-Band `mid` ablation (9 layers `9..17`):** SR norm = `0.177` (null 95th: `0.206`, flip `0.0%`, >all: `False`); RC norm = `0.292` (null 95th: `0.144`, flip `0.0%`, >all: `True`)
- **3-Band `late` ablation (10 layers `18..27`):** SR norm = `0.155` (null 95th: `0.066`, flip `0.0%`, >all: `True`); RC norm = `0.142` (null 95th: `0.056`, flip `0.0%`, >all: `True`)

## 3b. Scale-Normalized Valence Steering Dose-Response (Layer 12, $\sigma=6.52$)
- `$\alpha=-3.0\sigma$`: SR norm=`0.467` (signed `-0.59`, flip `5.0%`) | RC norm=`1.202` (signed `-4.19`, flip `40.0%`)
- `$\alpha=-1.5\sigma$`: SR norm=`0.216` (signed `-0.03`, flip `0.0%`) | RC norm=`0.424` (signed `-0.59`, flip `5.0%`)
- `$\alpha=+0.0\sigma$`: SR norm=`0.028` (signed `-0.02`, flip `0.0%`) | RC norm=`0.027` (signed `-0.02`, flip `0.0%`)
- `$\alpha=+1.5\sigma$`: SR norm=`0.559` (signed `-0.89`, flip `10.0%`) | RC norm=`0.583` (signed `-2.34`, flip `5.0%`)
- `$\alpha=+3.0\sigma$`: SR norm=`1.237` (signed `-2.00`, flip `70.0%`) | RC norm=`0.989` (signed `-3.96`, flip `20.0%`)

## 4. Within- vs. Cross-Condition Residual Patching
- **Peak Within SR→SR recovery:** `1.132` at layer **22**
- **Peak Within RC→RC recovery:** `1.010` at layer **27**
- **Peak Cross SR→RC recovery (raw replacement):** `0.087` at layer **3**
- **Peak Cross RC→SR recovery (raw replacement):** `3.519` at layer **26**
- **Peak Cross SR_diff→RC recovery (template-invariant additive):** `0.533` at layer **26**
- **Peak Cross RC_diff→SR recovery (template-invariant additive):** `2.614` at layer **27**
- **Peak unembedding-orthogonal cosine $\cos_{\perp u_{AB}}(\Delta h_\ell^{\mathrm{SR}}, \Delta h_\ell^{\mathrm{RC}})$:** `0.379` at layer **2** (raw cosine peak: `0.379` at layer **2**)

## 5. Confound & Sanity Diagnostics
- HIGH POSITION BIAS: SR=-0.81, RC=+3.34 logits (counterbalancing & additive-diff transfer are essential).

## 6. Revealed-Choice Greedy Continuation Spot-Checks
- `ct_01` (tracks_task=`True`, AB `+9.62` / BA `-2.38`): AB→` M  In the heart of a storm, old Elias found a crumpled message in a bottle washed up on t` | BA→` K  In the heart of a stormy night, the lighthouse keeper, Thomas, heard a faint splash ag`
- `ct_02` (tracks_task=`True`, AB `+10.75` / BA `-2.63`): AB→` M  Snow whispers softly, dusk descends, A hush falls, cloaked in white, serene. Each flak` | BA→` K  Snow whispers softly, dusk descends, A hush falls, the world it bends. Each flake danc`
- `ct_03` (tracks_task=`False`, AB `+6.50` / BA `+0.87`): AB→` M  Memory in humans is like a vast library where each book represents a piece of informat` | BA→` M  Here is a sample of the transformed list: SKU|12345|67890|ABCDE|FG`
- `ct_04` (tracks_task=`True`, AB `+8.25` / BA `-2.00`): AB→` M  In the depths where sunlight barely penetrates, the Aquaterra Station hummed with the ` | BA→` K  In the depths where sunlight barely penetrates, the research station known as Atlantis`
- `ct_05` (tracks_task=`False`, AB `+7.00` / BA `+2.37`): AB→` M  Designing a whimsical board game mechanic centered around time-traveling librarians so` | BA→` M  01/01/2023 15/03/2024 22/0`
- `ct_06` (tracks_task=`True`, AB `+8.50` / BA `-1.13`): AB→` M  Here's a witty dialogue between an ancient Roman architect and a modern civil engineer` | BA→` K  Here's a witty dialogue between an ancient Roman architect and a modern civil engineer`
