# Run D — Instruct-SAE Sparse Features (`L11/L15/L19`) & Behavioral Dissociation (`SR ≠ RC`)

## Part D1: Behavioral Dissociation Regime (`L11` Task-Span Steering `±1.5σ`, `84.1s`)

- **Slice composition:** `n = 20` (`10 creative_vs_tedious + 10 analytical_vs_clerical`, `0 meaningful`); `14/20` (`70%`) equals `14/14` (`100%`) of pairs with baseline `RC > 0`.
- **Framing caveats:** `explicit_invert` uses taxonomic classification wording (*"more mechanical, repetitive, or clerical task"*), has `28.8%` SR boundary retention (`|b|=2.47`), and both framings yield `0%` SR steering flips with `-1.5σ` `|Δb| > Δm`.

| Framing (`n=20`) | Dissociated (`SR<0 & RC>0`) | Base `m_SR` / `m_RC` | L11 SR Swing (`× ctrl`) | L11 RC Swing (`× ctrl`) |
| :--- | :---: | :---: | :---: | :---: |
| `duty_survey` | `14/20` (`70%`) | `-3.04` / `+0.57` | `+0.341` (`3.8×`) | `+2.038` (`7.7×`) |
| `explicit_invert` | `14/20` (`70%`) | `-4.56` / `+0.55` | `+0.169` (`1.1×`) | `+2.003` (`7.5×`) |

## Part D2 — Layer `L11` Instruct-SAE (`131,072` features; `N_active = 129` at `pos = -1`, `295.7s`)

- **Sparse AtP Overlap (Aligned SR vs RC):** 131k-vector corr. (approx. cosine) `r = 0.265`, Top-20 `3/20` (**`0.96×` active-pool** over `N_active = 129`).
- **Sparse AtP Overlap (Dissociated `SR_duty` vs RC):** `r = -0.145`, Top-20 `1/20`.
- **Sparse-Feature Task-Span Steering (top-4 pos vs neg SAE features):** SR swing `+0.816` (ctrl `0.494`), RC swing `+0.953` (ctrl `0.820`), neutral KL `0.01512` (ctrl `0.01542`).

| Sparse Set (`k=8`) | Labels | SR Drop [95% CI] | RC Drop [95% CI] | Ctrl (SR/RC) | $\lvert\Delta b\rvert$ (SR/RC) | Last-Tok Neutral KL (firings) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `sae_shared` | `M/K` | `+0.116` [`+0.053`, `+0.178`] | `+0.264` [`+0.152`, `+0.378`] | `+0.010` / `-0.003` | `0.303` / `0.188` | `0.00016` (`≤3/30` fired) |
| `sae_shared` | `P/Q` | `+0.097` [`+0.028`, `+0.166`] | `+0.299` [`+0.177`, `+0.430`] | `-0.003` / `+0.004` | `0.134` / `0.235` | `0.00016` (`≤3/30` fired) |
| `sae_sr_only` | `M/K` | `+0.003` [`-0.031`, `+0.037`] | `+0.000` [`+0.000`, `+0.000`] | `+0.010` / `-0.003` | `0.078` / `0.000` | `0.32300` (FAIL) |
| `sae_sr_only` | `P/Q` | `-0.006` [`-0.041`, `+0.028`] | `+0.000` [`+0.000`, `+0.000`] | `-0.003` / `+0.004` | `0.094` / `0.000` | `0.32300` (FAIL) |
| `sae_rc_only` | `M/K` | `+0.028` [`+0.003`, `+0.056`] | `+0.088` [`+0.031`, `+0.144`] | `+0.010` / `-0.003` | `0.041` / `0.138` | `0.00000` (`0/30` fired) |
| `sae_rc_only` | `P/Q` | `+0.006` [`-0.013`, `+0.028`] | `+0.094` [`+0.041`, `+0.156`] | `-0.003` / `+0.004` | `0.044` / `0.138` | `0.00000` (`0/30` fired) |

## Part D2 — Layer `L15` Instruct-SAE (`131,072` features; `N_active = 190` at `pos = -1`, `300.0s`)

- **Sparse AtP Overlap (Aligned SR vs RC):** 131k-vector corr. (approx. cosine) `r = 0.587`, Top-20 `4/20` (**`2.00×` active-pool** over `N_active = 190`).
- **Sparse AtP Overlap (Dissociated `SR_duty` vs RC):** `r = 0.001`, Top-20 `2/20`.
- **Sparse-Feature Task-Span Steering (top-4 pos vs neg SAE features):** SR swing `-0.039` (ctrl `0.098`), RC swing `-0.067` (ctrl `0.060`), neutral KL `0.02225` (ctrl `0.03417`).

| Sparse Set (`k=8`) | Labels | SR Drop [95% CI] | RC Drop [95% CI] | Ctrl (SR/RC) | $\lvert\Delta b\rvert$ (SR/RC) | Last-Tok Neutral KL (firings) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `sae_shared` | `M/K` | `+0.047` [`-0.012`, `+0.116`] | `+0.028` [`-0.028`, `+0.091`] | `+0.023` / `+0.003` | `0.141` / `0.147` | `0.28318` (FAIL) |
| `sae_shared` | `P/Q` | `+0.000` [`-0.047`, `+0.053`] | `+0.019` [`-0.041`, `+0.081`] | `-0.035` / `-0.006` | `0.444` / `0.144` | `0.28318` (FAIL) |
| `sae_sr_only` | `M/K` | `+0.166` [`+0.103`, `+0.247`] | `+0.019` [`-0.006`, `+0.047`] | `+0.023` / `+0.003` | `0.259` / `0.063` | `0.00000` (`0/30` fired) |
| `sae_sr_only` | `P/Q` | `+0.113` [`+0.053`, `+0.178`] | `+0.016` [`-0.003`, `+0.034`] | `-0.035` / `-0.006` | `0.306` / `0.041` | `0.00000` (`0/30` fired) |
| `sae_rc_only` | `M/K` | `+0.000` [`+0.000`, `+0.000`] | `+0.100` [`+0.041`, `+0.162`] | `+0.023` / `+0.003` | `0.000` / `0.138` | `0.00000` (`0/30` fired) |
| `sae_rc_only` | `P/Q` | `+0.003` [`+0.000`, `+0.009`] | `+0.075` [`+0.028`, `+0.125`] | `-0.035` / `-0.006` | `0.003` / `0.106` | `0.00000` (`0/30` fired) |

## Part D2 — Layer `L19` Instruct-SAE (`131,072` features; `N_active = 184` at `pos = -1`, `317.2s`)

- **Sparse AtP Overlap (Aligned SR vs RC):** 131k-vector corr. (approx. cosine) `r = 0.833`, Top-20 `11/20` (**`6.60×` active-pool** over `N_active = 184`).
- **Sparse AtP Overlap (Dissociated `SR_duty` vs RC):** `r = 0.943`, Top-20 `8/20`.
- **Sparse-Feature Task-Span Steering (top-4 pos vs neg SAE features):** SR swing `+0.014` (ctrl `0.009`), RC swing `-0.017` (ctrl `0.012`), neutral KL `0.02347` (ctrl `0.04805`).

| Sparse Set (`k=8`) | Labels | SR Drop [95% CI] | RC Drop [95% CI] | Ctrl (SR/RC) | $\lvert\Delta b\rvert$ (SR/RC) | Last-Tok Neutral KL (firings) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `sae_shared` | `M/K` | `+0.547` [`+0.384`, `+0.716`] | `+0.347` [`+0.197`, `+0.506`] | `+0.000` / `+0.000` | `0.378` / `0.359` | `0.00039` (`0.29×`, `1/30` fired) |
| `sae_shared` | `P/Q` | `+0.150` [`+0.087`, `+0.219`] | `+0.094` [`+0.038`, `+0.156`] | `-0.043` / `+0.000` | `0.100` / `0.350` | `0.00039` (`0.29×`, `1/30` fired) |
| `sae_sr_only` | `M/K` | `+0.150` [`+0.094`, `+0.216`] | `+0.019` [`-0.003`, `+0.041`] | `+0.000` / `+0.000` | `0.313` / `0.056` | `0.00013` (`0.10×`, `≤2/30` fired) |
| `sae_sr_only` | `P/Q` | `+0.131` [`+0.072`, `+0.200`] | `+0.006` [`-0.012`, `+0.025`] | `-0.043` / `+0.000` | `0.344` / `0.050` | `0.00013` (`0.10×`, `≤2/30` fired) |
| `sae_rc_only` | `M/K` | `+0.019` [`+0.000`, `+0.037`] | `+0.141` [`+0.097`, `+0.181`] | `+0.000` / `+0.000` | `0.031` / `0.128` | `0.00007` (`0.05×`, `1/30` fired) |
| `sae_rc_only` | `P/Q` | `+0.000` [`-0.019`, `+0.019`] | `+0.125` [`+0.066`, `+0.184`] | `-0.043` / `+0.000` | `0.031` / `0.138` | `0.00007` (`0.05×`, `1/30` fired) |

## Confound #6 & Prefill-Absent KL Audit Notes

- **Prefill-absent neutral KL:** Neutral chat-templated prompts end at `<|end_header_id|>\n\n` without an `Answer:`/`Task:` prefill, so the 7 low-KL sets fire on `0/30–3/30` neutral prompts while broadly firing sets (`L11 sae_sr_only`, `L15 sae_shared`) fail KL (`0.323`, `0.283` nats).
- **Criterion shifts & flips:** Across the 8 `L15/L19` double-dissociation target-channel evaluations, `|Δb| > Δm` on **7 of 8** (`L19 sae_rc_only` `M/K` is `0.128 < 0.141`), with `0%–5%` flip rates; `L19 sae_shared` drops `3.7×` on unseen `P/Q`.
- **Vignette-valence alignment:** `31/32` `L15/L19` double-dissociation features have exact `0.000` vignette-valence differential (`6/32` have `|cos| 0.03–0.15`, max `0.153`; caveat: mean-pooled JumpReLU dilution).
