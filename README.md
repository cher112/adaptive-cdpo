# Adaptive Conservative-DPO

Pilot code, data, and logs for the research proposal **"When Does Preference
Optimization Distort LLM Reasoning? A Falsifiable Criterion via Adaptive
Conservative-DPO"** (University of Tokyo, Department of Technology Management
for Innovation — master's application, Chen Zhihao).

## Idea

Preference optimization (DPO / RLHF) treats every preference pair as equally
reliable. **Adaptive conservative-DPO** sets a per-pair label-smoothing weight
`α_i` equal to each pair's estimated ambiguity `ε̂_i` (standard DPO uses
`α = 0`; conventional cDPO a single global `α`). Under a convergent per-pair
population model the held-out Brier preference risk satisfies the exact identity

```
L_uniform − L_adaptive = Var(ε) − δ_N
```

where `Var(ε)` is the heterogeneity of true ambiguity and `δ_N` the mean-squared
estimator error. This gives a **falsifiable phase transition**: adaptive beats
uniform if and only if `Var(ε) > δ_N`. The pilot tests the criterion on real
models; it holds in a convergent regime but **attenuates under shared-parameter
LoRA**, which is the central open problem for the proposed master's work.

## Layout

| Path | Contents |
|------|----------|
| `src/` | Method and evaluation library (cDPO dataset/loss, `ε̂` estimator, held-out Brier eval, GSM8K eval, strata, sigma sweep, placebo) with unit tests. |
| `experiments/` | Convergent-regime phase-transition simulation and Modal training drivers for the real-model runs. |
| `scripts/` | Figure-generation scripts and rendered PNGs. |
| `data/` | Run matrix: held-out Brier risks, GSM8K results, budgets — the numbers reported in the proposal. |
| `figures/` | Rendered figures. |

## Key preliminary numbers

Held-out Brier preference risk (lower is better), adaptive / uniform / vanilla:

| Model | adaptive | uniform | vanilla |
|-------|----------|---------|---------|
| Llama-3.1-8B | 0.037 | 0.045 | 0.084 |
| Qwen3-8B | 0.031 | 0.037 | 0.064 |
| Qwen3-30B-A3B | 0.036 | 0.041 | 0.075 |
| Qwen3.6-35B-A3B | 0.070 | 0.075 | 0.073 |

- The convergent simulation matches the identity to about `1e-5`; under
  shared-parameter LoRA the sign flip never occurs.
- GSM8K under math-preference fine-tuning: vanilla 0.878, uniform 0.860,
  adaptive 0.865 (within sampling noise). Reasoning shifts only under
  reasoning-relevant preferences; the method's gain here is improved
  calibration, not a downstream reasoning gain.

## Reproduce

```bash
pip install -r requirements.txt
pytest src/                                    # unit tests for the method and evals
python experiments/P1_phase_transition/run.py  # the theorem's sign flip (stdlib only, ~2s)
python scripts/fig_convergent_null.py          # Figure 3 of the proposal
```

Real-model runs use [Modal](https://modal.com) for orchestration and the Tinker
training API; the API key is read from a Modal secret (`tinker-secret`) and is
never stored in this repository.

## Status

Preliminary pilot work for a master's application — not a finished paper. The
numbers come from 2–3 seeds and are meant to demonstrate the method and the
falsifiable criterion, not to claim a downstream reasoning gain.
