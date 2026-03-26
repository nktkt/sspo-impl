"""Analysis utilities for comparing policy optimization objectives.

Provides tools to compare GRPO, GSPO, GMPO, SAPO, and SSPO objectives
on the same data, analyze variance and stability properties.
"""

from __future__ import annotations

import torch

from sspo.objectives import (
    gmpo_objective,
    grpo_objective,
    gspo_objective,
    sapo_objective,
    sspo_objective,
)


def compare_all_objectives(
    logprobs_current: torch.Tensor,
    logprobs_old: torch.Tensor,
    advantages: torch.Tensor,
    mask: torch.Tensor,
    seq_lengths: torch.Tensor,
    epsilon: float = 0.2,
    tau_pos: float = 2.0,
    tau_neg: float = 1.0,
) -> dict[str, float]:
    """Compute all five objectives on the same data for comparison.

    Returns:
        Dict mapping objective name to scalar value
    """
    return {
        "GRPO": grpo_objective(logprobs_current, logprobs_old, advantages, mask, epsilon).item(),
        "GSPO": gspo_objective(
            logprobs_current, logprobs_old, advantages, mask, seq_lengths, epsilon
        ).item(),
        "GMPO": gmpo_objective(
            logprobs_current, logprobs_old, advantages, mask, seq_lengths
        ).item(),
        "SAPO": sapo_objective(
            logprobs_current, logprobs_old, advantages, mask, tau_pos, tau_neg
        ).item(),
        "SSPO": sspo_objective(
            logprobs_current, logprobs_old, advantages, mask, seq_lengths, tau_pos, tau_neg
        ).item(),
    }


def compute_importance_weight_stats(
    logprobs_current: torch.Tensor,
    logprobs_old: torch.Tensor,
    mask: torch.Tensor,
) -> dict[str, float]:
    """Compute statistics on importance sampling weights.

    Useful for diagnosing variance and off-policy divergence.

    Returns:
        Dict with mean, std, max, min, fraction_clipped of IS ratios
    """
    ratios = torch.exp(logprobs_current - logprobs_old) * mask
    valid_ratios = ratios[mask.bool()]

    if valid_ratios.numel() == 0:
        return {"mean": 0.0, "std": 0.0, "max": 0.0, "min": 0.0}

    return {
        "mean": valid_ratios.mean().item(),
        "std": valid_ratios.std().item(),
        "max": valid_ratios.max().item(),
        "min": valid_ratios.min().item(),
        "fraction_gt_2": (valid_ratios > 2.0).float().mean().item(),
        "fraction_lt_0.5": (valid_ratios < 0.5).float().mean().item(),
    }
