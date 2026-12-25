# Component-Level Localization, Overlap & Held-Out Dissociation — `NousResearch/Meta-Llama-3.1-8B-Instruct`

Architecture: `32L × 32H` (`1024` heads + `32` MLPs), elapsed `323.0s`.

## 1. Exact ±1.5σ Span-Matched Orthogonal Controls (K=4, all 40 pairs)
- `contrastive_span`: ctrl `|Δm(+1.5σ)-Δm(-1.5σ)|` SR mean = `0.146` (max `0.205`), RC mean = `0.228` (max `0.338`).
- `task1_only`: ctrl `|Δm(+1.5σ)-Δm(-1.5σ)|` SR mean = `0.065` (max `0.092`), RC mean = `0.110` (max `0.150`).

## 2. SR vs. RC Component Overlap (2-Point Symmetric Attribution Patching, n=40)
- **Attention Heads (1,024):** Pearson `r = 0.922`, Spearman `ρ = 0.339`.
- **MLP Blocks (32):** Pearson `r = 0.885`, Spearman `ρ = 0.648`.
- **Top-10 heads Jaccard:** `0.818` (`9/10` overlap vs. random `0.0049`, `166.7×` enrichment).
- **Top-16 heads Jaccard:** `0.600` (`12/16` overlap vs. random `0.0079`, `76.2×` enrichment).
- **Top-32 heads Jaccard:** `0.684` (`26/32` overlap vs. random `0.0159`, `43.1×` enrichment).
- **Top-50 heads Jaccard:** `0.613` (`38/50` overlap vs. random `0.0250`, `24.5×` enrichment).

## 3. Split-Half Held-Out Causal Dissociation (Selected on EVEN n=20 -> Ablated on ODD n=20)
| Head Set (k=16) | Held-Out SR Drop (logits) [95% CI] | Held-Out RC Drop (logits) [95% CI] | SR / RC Norm Drop | Layer-Matched Ctrl Drop (SR / RC) | Neutral Last-Tok KL (val vs ctrl) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `shared` | `+0.747` [`+0.433`, `+1.077`] | `+1.120` [`+0.653`, `+1.620`] | `+1.002` / `+1.219` | `+0.005` / `+0.011` | `0.1977` vs `0.0069` |
| `sr_specific` | `-0.300` [`-0.441`, `-0.169`] | `-0.869` [`-1.175`, `-0.569`] | `-0.504` / `-0.905` | `+0.040` / `+0.006` | `0.1858` vs `0.0099` |
| `rc_specific` | `-0.012` [`-0.112`, `+0.091`] | `-0.091` [`-0.269`, `+0.088`] | `-0.116` / `+0.067` | `+0.071` / `-0.009` | `0.0393` vs `0.0086` |

### Top-5 Attention Heads by AtP
- **SR top-5:** L17H24 (+0.402), L22H19 (+0.285), L15H8 (+0.264), L14H5 (+0.182), L24H27 (+0.169)
- **RC top-5:** L17H24 (+0.506), L24H27 (+0.409), L31H1 (+0.368), L22H19 (+0.322), L15H8 (+0.280)
