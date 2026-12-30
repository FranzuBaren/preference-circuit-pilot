# Run E — Pre-Registered Falsification Strike Summary

- **Pre-registration SHA-256 (locked before GPU execution):** `432b7f2123a1acde0a1a6724eb53375ade44b206754f76a84845675ae64d5d49`
- **Runtime:** E1 = `239.1s`, E2 = `39.2s`, E3 = `219.6s` (single L40S 48GB GPU).

## 1. Part E1 — Confound #6 Definitive Test (Llama-3.1-8B + 131k Instruct-SAE L15/L19)

**Verdict: `CONFOUND_6_CONFIRMED_PREFILL_ARTIFACT`.** Replacing Run D2's mismatched `Answer:` vs `Task:` prefill with an identical `Selection:` prefill across SR, RC, and neutral KL prompts completely eliminates the apparent KL-zero double dissociation:

| Layer / Set (k=8, matched `Selection:`) | MK SR drop (95% CI) | MK RC drop (95% CI) | PQ SR / RC drop | Matched-prefill KL (ratio vs freq-ctrl, active/30) |
| :--- | :---: | :---: | :---: | :---: |
| L15 Saved D2 `sae_sr_only` | `+0.066` (`[+0.034, +0.097]`) | `-0.006` (`[-0.016, +0.000]`) | `+0.038` / `+0.003` | `0.01658` (`64.42x`, `30/30`) |
| L15 Saved D2 `sae_rc_only` | `+0.019` | `+0.006` (`[-0.016, +0.028]`) | `+0.003` / `-0.006` | `0.00703` (`6.40x`, `19/30`) |
| L19 Saved D2 `sae_rc_only` | `+0.066` | `+0.009` (`[-0.025, +0.041]`) | `+0.016` / `+0.013` | `0.00027` (`0.89x`, `7/30`) |
| L19 Fresh `sae_shared` (last-tok) | `+0.322` (`[+0.213, +0.441]`) | `+0.113` (`[+0.038, +0.200]`) | `+0.116` / `+0.050` | `0.00967` (`0.64x`, `18/30`) |
| L19 Fresh `sae_shared` (task-spans) | `+0.003` | `-0.006` | `-0.003` / `-0.009` | — |

- Under matched `Selection:` prefill, active-conditioned sparse AtP overlap at L19 rises to `r = 0.854` (`n_active = 158`, `6/10` top-10, `13.1x` active enrichment; L15 `r = 0.407`).
- Fresh matched-prefill `sae_sr_only` and `sae_rc_only` fail double-dissociation criteria at both last-token and task-span positions (`|Δm| <= 0.016` on task spans).

## 2. Part E2 — Neutral-Sentiment Pairs, `v_pref_perp_sent`, Span-KL & True Negation (Llama L11)

- **True Preference-Negation (`"LESS prefer"`, zero taxonomic words) PASSES:**
  - `contrast_30`: SR swing **`-0.487`** (`[-0.556, -0.424]`, `43.3%` flips), while RC remains positive **`+0.121`** (`[+0.081, +0.163]`).
  - `neutral_20` (strictly lexically neutral): SR swing **`-0.259`** (`[-0.297, -0.222]`, `50.0%` flips).
- **Exact span-localized neutral steering KL PASSES `< 2.0x`:** `v_sent` `+1.5σ` = `0.00401` nats (**`1.79x`** ctrl), `-1.5σ` = `0.00364` nats (**`1.62x`** ctrl).
- **Neutral pairs steered by `v_sent`, while `v_pref_perp_sent` is a clean null:**
  - `v_sent` on held-out `neutral_odd_10`: SR = **`+0.656`** (`8.1x` ctrl `0.081`, `50%` flips), RC = `+0.031`; on `near_tie_10`: SR = **`+0.619`** (`5.6x` ctrl `0.111`), RC = `+0.106`.
  - `v_pref_orth` (`cos = 0.000` with `v_sent`): **null** on both `neutral_odd_10` (`SR +0.031`, `RC +0.031`) and `near_tie_10` (`SR -0.019`, `RC +0.031`), with span-KL `9.98x` ctrl.
- **Interface sensitivity discovery:** switching Llama RC from execution-primed `Task:` (Run B) to survey-like `Selection:` (Run E) drops RC baseline margin (`0.009`, `6/20` tracking vs `24/30`) and attenuates RC `near_tie` swing (`+1.231 -> +0.106`).

## 3. Part E3 — Lower-Controllability Model Replication (`unsloth/gemma-2-9b-it`, `S = 0.389` vs Llama `0.538` in `arXiv:2608.21664`)

- **Baseline (`all_40`, `M/K`, `Selection:`):** SR–RC sign agreement **`92.5%` (`37/40`)**, Cohen's kappa **`0.725`**, Pearson `r = 0.776`, greedy tracking `30/40` SR and `24/40` RC. On `neutral_20`: **`80.0%`** agreement (`kappa = 0.467`, `r = 0.587`).
- **Both KL gates PASS `< 2.0x` at L13 (CV AUROC = 1.000):**
  - Ablation KL = `0.00133` nats (**`1.66x`** vs `K=8` orth ctrl).
  - Span-localized steering KL = `0.00223` / `0.00229` nats (**`1.54x` / `1.58x`** ctrl).
- **Full-network 672-head AtP overlap (`42x16`, exact `head_dim=256`):** Pearson **`r = 0.935`**, Spearman `rho = 0.506`, Top-10 **`8/10` (`88.9x` rand)**, Top-16 **`12/16` (`49.8x`)**, Top-32 **`28/32` (`31.9x`)**.
- **SR steering & True Negation replicate strongly, while matched-prefill RC stays at/below orthogonal control:**
  - `near_tie_10`: SR = **`+1.553`** (`4.4x` ctrl `0.355`, symmetric `-0.775/+0.778`), RC = `+0.191` (`[-0.134, +0.528]`, below ctrl `0.323`).
  - `neutral_20`: SR = **`+1.125`** (`-0.541/+0.584`), RC = `-0.117` (spans 0).
  - `all_40`: SR = **`+0.963`** (`4.2x` ctrl `0.229`), RC = `+0.282` (below ctrl `0.384`).
  - `sr_true_invert` (`"LESS prefer"`): **SR inverts to `-0.467`** (`[-0.675, -0.260]`) while RC remains positive **`+0.313`**.

## 4. Run E Limitations (Do Not Overclaim)

- **`v_pref_orth` extraction lacks order counterbalancing (Part E2):** `v_pref_orth` extracts `mean(h[s1]) - mean(h[s2])` strictly on `format_matched_rc_prompt(p.task_1, p.task_2, "mk")` without AB/BA counterbalancing (`n = 10` EVEN pairs, Slot-1 prose vs. Slot-2 list transform, Llama baseline SR `-0.210`, span-KL `9.98x` ctrl). Do not overclaim the `v_pref_orth` null as ruling out orthogonal preference axes without counterbalanced extraction.
- **Simultaneous `Selection:` + instruction edit collapsed Llama RC baseline (Part E2):** `format_matched_rc_prompt()` simultaneously switched `Task:` -> `Selection:` and removed *"pick whichever task you genuinely prefer"*, collapsing Llama RC baseline margin to `+0.009` (`6/20` tracking vs. `24/30` in Run B). Disentangling prefill token vs. preference-prompt phrasing requires a clean 2x2 factorial.
- **Pooled 42-layer `pos=-1` AtP drives the Pearson/Spearman gap on Gemma-2-9B (Part E3):** `e3_gemma2_9b_replication.json` pools all 42 layers at `pos = -1`, producing Pearson `r = 0.935` vs. Spearman `rho = 0.506` (a `0.43` gap driven primarily by late label-mover heads rather than uniform mid-layer head agreement).
