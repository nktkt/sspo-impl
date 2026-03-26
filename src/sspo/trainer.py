"""SSPO training loop for group-based RL with LLMs.

Implements the full training pipeline:
1. Sample G responses per query from behavior policy
2. Compute rewards and group-normalized advantages
3. Compute SSPO objective and update policy
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.optim as optim

from sspo.objectives import compute_advantages, sspo_loss


@dataclass
class SSPOConfig:
    """Training configuration for SSPO."""

    # SSPO-specific
    tau_pos: float = 2.0
    tau_neg: float = 1.0
    kl_coeff: float = 0.01

    # Training
    learning_rate: float = 1e-6
    group_size: int = 8  # G responses per query
    max_length: int = 2048
    gradient_accumulation_steps: int = 4
    max_grad_norm: float = 1.0

    # Rollout
    num_rollout_batches: int = 4
    mini_batch_size: int = 4


class GroupRollout:
    """Manages group-based response generation and reward computation."""

    @staticmethod
    def compute_group_advantages(
        rewards: torch.Tensor, group_size: int
    ) -> torch.Tensor:
        """Compute advantages for groups of responses.

        Args:
            rewards: (B,) rewards where B = num_queries * group_size
            group_size: G responses per query

        Returns:
            (B,) normalized advantages
        """
        num_queries = rewards.shape[0] // group_size
        rewards_grouped = rewards.reshape(num_queries, group_size)

        advantages_grouped = torch.stack(
            [compute_advantages(rewards_grouped[q]) for q in range(num_queries)]
        )

        return advantages_grouped.reshape(-1)


def train_step(
    model: torch.nn.Module,
    logprobs_current: torch.Tensor,
    logprobs_old: torch.Tensor,
    advantages: torch.Tensor,
    mask: torch.Tensor,
    seq_lengths: torch.Tensor,
    optimizer: optim.Optimizer,
    config: SSPOConfig,
    ref_logprobs: torch.Tensor | None = None,
) -> dict[str, float]:
    """Execute a single SSPO training step.

    Args:
        model: Policy model (for gradient computation)
        logprobs_current: (B, T) current log-probs
        logprobs_old: (B, T) behavior log-probs
        advantages: (B,) group-normalized advantages
        mask: (B, T) token mask
        seq_lengths: (B,) sequence lengths
        optimizer: Optimizer
        config: Training config
        ref_logprobs: Optional reference log-probs for KL

    Returns:
        Dict with scalar metrics
    """
    losses = sspo_loss(
        logprobs_current=logprobs_current,
        logprobs_old=logprobs_old,
        advantages=advantages,
        mask=mask,
        seq_lengths=seq_lengths,
        tau_pos=config.tau_pos,
        tau_neg=config.tau_neg,
        kl_coeff=config.kl_coeff,
        ref_logprobs=ref_logprobs,
    )

    loss = losses["loss"]
    loss.backward()

    torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
    optimizer.step()
    optimizer.zero_grad()

    metrics = {k: v.item() for k, v in losses.items()}
    return metrics
