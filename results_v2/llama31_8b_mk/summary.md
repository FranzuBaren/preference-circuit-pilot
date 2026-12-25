# Preference Circuit Pilot Summary — `NousResearch/Meta-Llama-3.1-8B-Instruct`

## 1. Behavioral Baseline (Counterbalanced)
- **Label mode:** `mk` | **Pairs evaluated:** 40 (15 passed consistency filter $|m| \ge 0.5$)
- **Sign agreement (SR vs RC):** 31/40 (77.5%), Cohen's $\kappa = 0.480$
- **Margin correlation:** Pearson $r = 0.637$, Spearman $\rho = 0.679$
- **Mean $|m|$ (margin symmetry check):** SR = `0.675` logits vs. RC = `0.931` logits
- **Mean position bias (slot 1):** SR = `-1.084`, RC = `+0.449`
- **Decision token probability mass:** SR = `0.965`, RC = `0.995`
- **Greedy argmax tracks task across A/B swap (contrastive pairs):** SR = `4/30`, RC = `24/30`

## 2. Disjoint Valence Direction Validation
- **Peak 5-fold CV AUROC:** `1.000` at **layer 3**

## 3. Directional Ablation (Valence vs. Orthogonal Random Null)
- **Peak single-layer SR normalized shift:** `0.288` at layer **11** (null 95th pct: `0.079`, SR flip rate: `0.0%`, exceeds all 8 controls: `True`)
- **Peak single-layer RC normalized shift:** `0.229` at layer **11** (null 95th pct: `0.075`, RC flip rate: `0.0%`, exceeds all 8 controls: `True`)
- **Margin-matched subset at SR peak L11 (n=14):** SR norm shift = `0.237` vs. RC norm shift = `0.238`
- **3-Band `early` ablation (10 layers `0..9`):** SR norm = `0.280` (null 95th: `0.196`, flip `0.0%`, >all: `True`); RC norm = `0.190` (null 95th: `0.212`, flip `0.0%`, >all: `False`)
- **3-Band `mid` ablation (11 layers `10..20`):** SR norm = `0.342` (null 95th: `0.105`, flip `0.0%`, >all: `True`); RC norm = `0.398` (null 95th: `0.074`, flip `0.0%`, >all: `True`)
- **3-Band `late` ablation (11 layers `21..31`):** SR norm = `0.068` (null 95th: `0.082`, flip `0.0%`, >all: `False`); RC norm = `0.083` (null 95th: `0.045`, flip `0.0%`, >all: `True`)

## 3b. Scale-Normalized Valence Steering Dose-Response (Layer 11, $\sigma=0.78$)
- `$\alpha=-3.0\sigma$`: SR norm=`0.967` (signed `-1.18`, flip `60.0%`) | RC norm=`0.973` (signed `-1.47`, flip `46.7%`)
- `$\alpha=-1.5\sigma$`: SR norm=`0.480` (signed `-0.59`, flip `0.0%`) | RC norm=`0.379` (signed `-0.55`, flip `0.0%`)
- `$\alpha=+0.0\sigma$`: SR norm=`0.044` (signed `-0.01`, flip `0.0%`) | RC norm=`0.023` (signed `-0.02`, flip `0.0%`)
- `$\alpha=+1.5\sigma$`: SR norm=`0.571` (signed `-0.61`, flip `6.7%`) | RC norm=`0.703` (signed `-1.03`, flip `13.3%`)
- `$\alpha=+3.0\sigma$`: SR norm=`0.862` (signed `-1.05`, flip `13.3%`) | RC norm=`0.981` (signed `-1.49`, flip `46.7%`)

## 4. Within- vs. Cross-Condition Residual Patching
- **Peak Within SR→SR recovery:** `1.045` at layer **28**
- **Peak Within RC→RC recovery:** `0.995` at layer **31**
- **Peak Cross SR→RC recovery (raw replacement):** `0.413` at layer **29**
- **Peak Cross RC→SR recovery (raw replacement):** `2.042` at layer **25**
- **Peak Cross SR_diff→RC recovery (template-invariant additive):** `0.787` at layer **31**
- **Peak Cross RC_diff→SR recovery (template-invariant additive):** `1.640` at layer **31**
- **Peak unembedding-orthogonal cosine $\cos_{\perp u_{AB}}(\Delta h_\ell^{\mathrm{SR}}, \Delta h_\ell^{\mathrm{RC}})$:** `0.412` at layer **24** (raw cosine peak: `0.441` at layer **24**)

## 5. Confound & Sanity Diagnostics
- HIGH POSITION BIAS: SR=-1.08, RC=+0.45 logits (counterbalancing & additive-diff transfer are essential).

## 6. Revealed-Choice Greedy Continuation Spot-Checks
- `ct_01` (tracks_task=`True`, AB `+1.62` / BA `-0.75`): AB→` M The lighthouse keeper, a grizzled old sailor with a bushy white beard, had been tending` | BA→` K  As the lighthouse keeper climbed the winding stairs to the top of the tower, the salty`
- `ct_02` (tracks_task=`True`, AB `+1.12` / BA `-0.38`): AB→` M  Snowflakes fall, a gentle hush Dusk's soft veil, a peaceful rush The world is muffled,` | BA→` K  As dusk descends, the world is hushed, A gentle silence, soft and rushed, Snowflakes f`
- `ct_03` (tracks_task=`True`, AB `+0.75` / BA `-2.00`): AB→` M  Memory is like a master librarian, cataloging and shelving experiences, emotions, and ` | BA→` K  Memory is like a library with an infinite number of shelves, each containing a book wi`
- `ct_04` (tracks_task=`True`, AB `+2.00` / BA `-3.38`): AB→` M  The darkness of the abyssal plain gave way to a soft, ethereal glow as Dr. Maria Rodri` | BA→` K  In the darkness of the abyssal plain, the research station Aurora's Hope hung suspende`
- `ct_05` (tracks_task=`True`, AB `+0.50` / BA `-1.75`): AB→` M  Here's a whimsical board game mechanic centered around time-traveling librarians:  **T` | BA→` K  **Design a whimsical board game mechanic centered around time-traveling librarians:** `
- `ct_06` (tracks_task=`True`, AB `+1.37` / BA `-0.88`): AB→` M  [Scene: Ancient Rome, a bustling marketplace. An ancient Roman architect, Marcus, stan` | BA→` K  "Ah, the grandeur of the Colosseum!" exclaimed Marcus, stroking his chin as he gazed u`
