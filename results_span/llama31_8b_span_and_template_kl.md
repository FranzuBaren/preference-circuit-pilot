# Chat-Templated Neutral KL & Task-Span Steering PoC — `NousResearch/Meta-Llama-3.1-8B-Instruct`

Peak layer: `L11` (`sigma=0.781`, elapsed `308.6s`, `n_all=40`, `n_filtered=14`, `n_near_tie=10`).

## 1. Chat-Templated Neutral KL Specificity (30 prompts, matched K=8 controls)
- **1L L11 ablation:** valence mean = `0.00114` nats (SD `0.00019`, median `0.00111`, IQR `0.00024`) vs. ctrl mean = `0.00310` (p95 `0.00694`, ratio `0.37×`, >all: `False`)
- **Mid-band L10..20 ablation:** valence mean = `0.01428` nats (SD `0.00216`, median `0.01394`, IQR `0.00205`) vs. ctrl mean = `0.02245` (p95 `0.03220`, ratio `0.64×`, >all: `False`)

## 2. Task-Span-Localized Valence Steering at Peak Layer (Delta m vs. Delta b)
Positive `Delta m` means preference shifted **toward Task 1**; `Delta b` measures slot-1 response-criterion shift.

### Mode: `contrastive_span`
| alpha | SR Delta m [95% CI] (all 40) | RC Delta m [95% CI] (all 40) | SR Delta b (criterion) | RC Delta b (criterion) | SR / RC flip | Near-tie SR / RC Delta m |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `-3.0σ` | `-0.408` [`-0.553`, `-0.277`] | `-0.919` [`-1.103`, `-0.752`] | `-0.058` (`|Δb|=0.336`) | `-0.075` (`|Δb|=0.256`) | `0.30` / `0.38` | `-0.144` / `-0.394` |
| `-1.5σ` | `-0.756` [`-0.887`, `-0.631`] | `-1.005` [`-1.127`, `-0.897`] | `+0.094` (`|Δb|=0.228`) | `+0.036` (`|Δb|=0.148`) | `0.50` / `0.38` | `-0.375` / `-0.600` |
| `+1.5σ` | `+0.495` [`+0.425`, `+0.566`] | `+0.770` [`+0.688`, `+0.859`] | `-0.095` (`|Δb|=0.148`) | `+0.073` (`|Δb|=0.173`) | `0.23` / `0.25` | `+0.369` / `+0.631` |
| `+3.0σ` | `-0.484` [`-0.669`, `-0.312`] | `+0.355` [`+0.217`, `+0.487`] | `-0.025` (`|Δb|=0.328`) | `-0.033` (`|Δb|=0.305`) | `0.45` / `0.25` | `+0.137` / `+0.525` |
- **Bidirectional contrast `Δm(+3σ) - Δm(-3σ)` (all 40):** SR = `-0.077` (ctrl `|mean|` `0.292`, max `0.392`); RC = `+1.273` (ctrl `|mean|` `0.445`, max `0.624`).

### Mode: `task1_only`
| alpha | SR Delta m [95% CI] (all 40) | RC Delta m [95% CI] (all 40) | SR Delta b (criterion) | RC Delta b (criterion) | SR / RC flip | Near-tie SR / RC Delta m |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `-3.0σ` | `-0.730` [`-0.869`, `-0.602`] | `-1.250` [`-1.391`, `-1.114`] | `-0.077` (`|Δb|=0.230`) | `-0.159` (`|Δb|=0.294`) | `0.50` / `0.47` | `-0.338` / `-0.700` |
| `-1.5σ` | `-0.559` [`-0.656`, `-0.467`] | `-0.734` [`-0.816`, `-0.661`] | `+0.034` (`|Δb|=0.163`) | `-0.025` (`|Δb|=0.141`) | `0.45` / `0.25` | `-0.244` / `-0.456` |
| `+1.5σ` | `+0.219` [`+0.153`, `+0.289`] | `+0.202` [`+0.150`, `+0.255`] | `+0.012` (`|Δb|=0.094`) | `+0.148` (`|Δb|=0.155`) | `0.15` / `0.10` | `+0.112` / `+0.181` |
| `+3.0σ` | `-0.355` [`-0.486`, `-0.231`] | `-0.191` [`-0.289`, `-0.095`] | `+0.202` (`|Δb|=0.283`) | `+0.328` (`|Δb|=0.331`) | `0.23` / `0.03` | `-0.019` / `-0.063` |
- **Bidirectional contrast `Δm(+3σ) - Δm(-3σ)` (all 40):** SR = `+0.375` (ctrl `|mean|` `0.118`, max `0.147`); RC = `+1.059` (ctrl `|mean|` `0.212`, max `0.269`).
