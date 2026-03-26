# SSPO: Soft Sequence Policy Optimization

Unofficial implementation of **"Soft Sequence Policy Optimization: Bridging GMPO and SAPO"** ([arXiv 2602.19327](https://arxiv.org/abs/2602.19327)) by Glazyrina, Kryzhanovskiy & Ischenko.

SSPO is a sequence-level off-policy reinforcement learning objective for LLM alignment that combines **geometric mean aggregation** (from GMPO) with **smooth sigmoid-based gating** (from SAPO), avoiding hard clipping while maintaining sequence-level coherence.

> **Disclaimer**: Unofficial reimplementation for research purposes.

## The Key Equation (Eq. 8)

```
J_SSPO(θ) = (1/G) Σ_i [ ∏_t f_{i,t}(ρ_{i,t}(θ)) ]^(1/|y_i|) · Â_i
```

where:
- `ρ_{i,t}(θ)` = token-level importance ratio `π_θ / π_θ_old`
- `f_{i,t}(x)` = sigmoid gating `σ(4/τ · (x - 1))` with `τ` selected by advantage sign
- Geometric mean `[∏ f]^(1/|y|)` provides sequence-level coherence
- `Â_i` = group-normalized advantage

## What's Implemented

All **5 policy optimization objectives** from the paper, each as a standalone function:

| Objective | Equation | Key Feature |
|-----------|----------|-------------|
| **GRPO** | Eq. 1 | Token-level clipping + arithmetic mean |
| **GSPO** | Eq. 3 | Sequence-level importance ratio + clipping |
| **GMPO** | Eq. 5 | Geometric mean of clipped token objectives |
| **SAPO** | Eq. 6-7 | Sigmoid gating + arithmetic mean |
| **SSPO** | Eq. 8 | Sigmoid gating + geometric mean (**this paper**) |

Plus:
- Token-level importance ratios (Eq. 2)
- Group-normalized advantages (Eq. 2)
- Sequence-level importance ratios (Eq. 4)
- Asymmetric temperature soft gating (Eq. 7: `τ_pos`, `τ_neg`)
- SSPO loss with optional KL regularization
- Training utilities (group rollout, config)
- Analysis tools (compare all 5 objectives, IS weight statistics)

## Project Structure

```
src/sspo/
  objectives.py    All 5 objectives (Eq. 1-8) + soft gate + losses
  trainer.py       Training config and group rollout utilities
  analysis.py      Objective comparison and IS weight diagnostics

tests/             27 tests covering all objectives and utilities
examples/demo.py   Compare all 5 objectives on synthetic data
```

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
```

## Usage

```python
from sspo.objectives import sspo_objective, compute_advantages
import torch

# Token-level log-probs from current and old policies
logprobs_current = torch.randn(8, 50)  # (batch, seq_len)
logprobs_old = torch.randn(8, 50)
advantages = compute_advantages(torch.randn(8))  # group-normalized
mask = torch.ones(8, 50)
seq_lengths = torch.full((8,), 50.0)

# SSPO objective (Eq. 8)
obj = sspo_objective(
    logprobs_current, logprobs_old, advantages,
    mask, seq_lengths, tau_pos=2.0, tau_neg=1.0,
)
loss = -obj  # Negate to minimize
```

## Testing

```bash
pytest tests/ -v  # 27 tests
```

## Citation

```bibtex
@article{glazyrina2026sspo,
  title={Soft Sequence Policy Optimization: Bridging GMPO and SAPO},
  author={Glazyrina, Svetlana and Kryzhanovskiy, Maksim and Ischenko, Roman},
  journal={arXiv preprint arXiv:2602.19327},
  year={2026}
}
```

## License

MIT
