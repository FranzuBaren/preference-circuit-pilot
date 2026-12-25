# Neutral-Text KL-Divergence Specificity Control

Mean per-token forward KL divergence $D_{\mathrm{KL}}(P_{\mathrm{base}} \| P_{\mathrm{interv}})$ (in nats) across 30 neutral factual sentences, benchmarking valence-direction ablation and steering against norm-matched orthogonal random controls.

## `NousResearch/Meta-Llama-3.1-8B-Instruct` (peak L11, mid L10..20, 170.6s)
- **Single-layer L11 ablation KL:** valence = `0.00099` nats vs. orthogonal null mean = `0.00335` (p95 `0.00835`, ratio = `0.30×`, >all controls: `False`)
- **Mid-band L10..20 ablation KL:** valence = `0.01043` nats vs. orthogonal null mean = `0.02457` (p95 `0.03798`, ratio = `0.42×`, >all controls: `False`)
- **Scale-normalized steering KL at peak layer:**
  - `alpha=-3.0σ`: valence KL = `0.0410` nats vs. orthogonal ctrl mean = `0.0177` nats (ratio `2.31×`)
  - `alpha=-1.5σ`: valence KL = `0.0090` nats vs. orthogonal ctrl mean = `0.0048` nats (ratio `1.88×`)
  - `alpha=+1.5σ`: valence KL = `0.0071` nats vs. orthogonal ctrl mean = `0.0047` nats (ratio `1.51×`)
  - `alpha=+3.0σ`: valence KL = `0.0310` nats vs. orthogonal ctrl mean = `0.0174` nats (ratio `1.79×`)

## `Qwen/Qwen2.5-7B-Instruct` (peak L12, mid L9..17, 147.3s)
- **Single-layer L12 ablation KL:** valence = `0.40012` nats vs. orthogonal null mean = `0.01468` (p95 `0.04672`, ratio = `27.26×`, >all controls: `True`)
- **Mid-band L9..17 ablation KL:** valence = `0.12126` nats vs. orthogonal null mean = `0.17376` (p95 `0.24006`, ratio = `0.70×`, >all controls: `False`)
- **Scale-normalized steering KL at peak layer:**
  - `alpha=-3.0σ`: valence KL = `0.0406` nats vs. orthogonal ctrl mean = `0.0366` nats (ratio `1.11×`)
  - `alpha=-1.5σ`: valence KL = `0.0104` nats vs. orthogonal ctrl mean = `0.0096` nats (ratio `1.08×`)
  - `alpha=+1.5σ`: valence KL = `0.0096` nats vs. orthogonal ctrl mean = `0.0100` nats (ratio `0.96×`)
  - `alpha=+3.0σ`: valence KL = `0.0364` nats vs. orthogonal ctrl mean = `0.0397` nats (ratio `0.92×`)
