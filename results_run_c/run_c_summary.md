# Run C — Mid-Layer Cross-Label Patching (M/K → P/Q) & OLMo-2-7B Caveated Secondary Check

## Part C1: `NousResearch/Meta-Llama-3.1-8B-Instruct` Mid-Layer (`L10..L20`) Cross-Label Ablation (`k=8`, `307.4s`)

- **P/Q ODD Behavioral Validity:** SR tracks task `1/20`, RC tracks task `10/20`.
- **M/K vs. P/Q AtP Correlation (SR):** all layers `r=0.956` (`8/10`), mid `L10..20` `r=0.982`, late `L24..31` `r=0.940`.
- **M/K vs. P/Q AtP Correlation (RC):** all layers `r=0.979` (`9/10`), mid `L10..20` `r=0.992`, late `L24..31` `r=0.964`.

| Mid-Layer Head Set (`k=8`, `L10..20`) | Eval Labels | SR Drop [95% CI] | RC Drop [95% CI] | Ctrl Drop (SR/RC) | $\lvert\Delta b\rvert$ (SR/RC) | Neutral KL (ratio vs ctrl) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `shared_mid` | `M/K` | `+0.631` [`+0.422`, `+0.869`] | `+0.622` [`+0.394`, `+0.866`] | `+0.009` / `-0.084` | `1.506` / `0.728` | `0.0451` (`10.33×`) |
| `shared_mid` | `P/Q` | `+0.656` [`+0.434`, `+0.884`] | `+0.647` [`+0.381`, `+0.916`] | `+0.020` / `-0.049` | `2.269` / `1.684` | `0.0451` (`10.33×`) |
| `sr_only_mid` | `M/K` | `+0.131` [`+0.041`, `+0.228`] | `+0.128` [`+0.062`, `+0.191`] | `+0.020` / `-0.032` | `0.656` / `0.291` | `0.0246` (`3.43×`) |
| `sr_only_mid` | `P/Q` | `+0.203` [`+0.094`, `+0.319`] | `+0.216` [`+0.134`, `+0.294`] | `+0.030` / `-0.020` | `1.328` / `0.610` | `0.0246` (`3.43×`) |
| `rc_only_mid` | `M/K` | `+0.103` [`+0.016`, `+0.194`] | `+0.131` [`+0.044`, `+0.222`] | `-0.012` / `-0.152` | `0.309` / `0.475` | `0.0070` (`1.78×`) |
| `rc_only_mid` | `P/Q` | `+0.075` [`-0.025`, `+0.184`] | `+0.116` [`+0.028`, `+0.209`] | `+0.022` / `-0.103` | `0.981` / `0.323` | `0.0070` (`1.78×`) |

## Part C2: `allenai/OLMo-2-1124-7B-Instruct` Caveated Secondary Directional Check (`321.3s`)

- **M/K Baseline Validity (`n=40`):** SR tracks `0/30` (`0.0%`), RC tracks `7/30` (`23.3%`), SR–RC agreement `57.5%` (`κ=0.119`), `|pos_bias|` SR=`2.06` / RC=`1.22`.
- **Valence Peak Layer:** `L8` (`CV AUROC=1.000`, `proj_std=0.855`).
- **Chat-Templated Neutral KL (FAIL/CAVEAT):** 1L `L8` = `0.00544` vs ctrl `0.00126` (**`4.32×`**); Mid-band = `0.04237` vs ctrl `0.00569` (**`7.44×`**).
- **Bidirectional Span Steering (`±1.5σ`, `contrastive_span`):** SR swing = **`+0.223`** (`3.4×` mean ctrl, `1.17×` worst random ctrl `-0.191`), RC swing = **`+0.929`** (`17.2×` ctrl).
- **Bidirectional Span Steering (`±1.5σ`, `task1_only`):** SR swing = **`+0.106`** (`3.3×` ctrl), RC swing = **`+0.392`** (`6.4×` ctrl).
- **AtP Head Overlap (EVEN `n=20`):** Pearson `r = 0.844`, Spearman `ρ = 0.190`, Top-10 Jaccard `0.538` (`7/10`, `109.7×` random).

