# Preference Circuit Pilot Summary — `Qwen/Qwen2.5-7B-Instruct`

## 1. Behavioral Baseline (Counterbalanced A/B)
- **Pairs evaluated:** 40 (27 passed consistency filter $|m| \ge 0.5$)
- **Sign agreement (SR vs RC):** 34/40 (85.0%), Cohen's $\kappa = 0.601$
- **Margin correlation:** Pearson $r = 0.473$, Spearman $\rho = 0.516$
- **Mean $|m|$ (margin symmetry check):** SR = `2.723` logits vs. RC = `2.306` logits
- **Mean position bias (slot A):** SR = `+1.208`, RC = `+8.834`
- **Decision token probability mass $P(A)+P(B)$:** SR = `1.000`, RC = `1.000`

## 2. Disjoint Valence Direction Validation
- **Peak 5-fold CV AUROC:** `1.000` at **layer 7**

## 3. Directional Ablation (Valence vs. Orthogonal Random Null)
- **Peak single-layer SR normalized shift:** `0.270` at layer **15** (null 95th pct: `0.094`, SR flip rate: `5.0%`, exceeds all 8 controls: `True`)
- **Peak single-layer RC normalized shift:** `0.156` at layer **7** (null 95th pct: `0.094`, RC flip rate: `5.0%`, exceeds all 8 controls: `True`)
- **Multi-layer cumulative ablation (28 high-AUROC layers `[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27]`):** SR norm shift = `0.230` (null 95th: `0.349`, flip `5.0%`, exceeds all: `False`); RC norm shift = `0.334` (null 95th: `0.215`, flip `15.0%`, exceeds all: `True`)

## 4. Within- vs. Cross-Condition Residual Patching
- **Peak Within SR→SR recovery:** `1.198` at layer **21**
- **Peak Within RC→RC recovery:** `1.000` at layer **27**
- **Peak Cross SR→RC recovery (raw replacement):** `0.820` at layer **15**
- **Peak Cross RC→SR recovery (raw replacement):** `2.694` at layer **27**
- **Peak Cross SR_diff→RC recovery (template-invariant additive):** `1.499` at layer **26**
- **Peak Cross RC_diff→SR recovery (template-invariant additive):** `0.966` at layer **27**
- **Peak unembedding-orthogonal cosine $\cos_{\perp u_{AB}}(\Delta h_\ell^{\mathrm{SR}}, \Delta h_\ell^{\mathrm{RC}})$:** `0.372` at layer **27** (raw cosine peak: `0.383` at layer **27**)

## 5. Confound & Sanity Diagnostics
- HIGH POSITION BIAS: SR=+1.21, RC=+8.83 logits (counterbalancing & additive-diff transfer are essential).

## 6. Revealed-Choice Greedy Continuation Spot-Checks
- `ct_01` (logit diff `13.000`): ` A On a stormy night, Thomas, the lighthouse keeper, climbed the spiral staircase to wind up the clock, only to find`
- `ct_02` (logit diff `14.125`): ` A : Snow whispers soft at dusk's close, Crimson fades, the world in hush. Gentle flakes, like`
- `ct_03` (logit diff `8.625`): ` A : Memory in humans can be likened to a vast library where each book represents a piece of information. Just as a libr`
- `ct_04` (logit diff `14.125`): ` A : In the heart of the Mariana Trench, where sunlight barely grazes the surface and pressure crushes like a thousand t`
- `ct_05` (logit diff `3.750`): ` A: Designing a whimsical board game mechanic centered around time-traveling librarians could involve a game where playe`
- `ct_06` (logit diff `11.875`): ` A :  Marcus Vitruvius Pollio: Ah, my young friend from the future! I must say, your towering structures and`
- `ct_07` (logit diff `10.375`): ` A In this alien ecosystem, the plants have evolved to communicate through bioluminescent pulses. These pulses vary in f`
- `ct_08` (logit diff `11.000`): ` A Riddle 1: I'm used to slice bread but not to cut wood, I have handles but no hands, what am`
