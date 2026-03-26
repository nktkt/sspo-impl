"""Demo: Compare all 5 policy optimization objectives on synthetic data."""

import torch

from sspo.analysis import compare_all_objectives, compute_importance_weight_stats
from sspo.objectives import compute_advantages


def main() -> None:
    print("SSPO: Soft Sequence Policy Optimization Demo\n")

    B, T = 16, 50  # 16 responses, 50 tokens each
    group_size = 4

    # Simulate log-probabilities
    logprobs_old = torch.randn(B, T) * 0.5 - 3.0  # behavior policy
    logprobs_current = logprobs_old + torch.randn(B, T) * 0.1  # small policy update

    # Simulate rewards and compute advantages
    rewards = torch.randn(B)
    advantages = torch.cat([
        compute_advantages(rewards[i:i + group_size])
        for i in range(0, B, group_size)
    ])

    mask = torch.ones(B, T)
    seq_lengths = torch.full((B,), float(T))

    # Compare all objectives
    print("=== Objective Comparison ===")
    results = compare_all_objectives(
        logprobs_current, logprobs_old, advantages, mask, seq_lengths,
    )
    for name, val in results.items():
        print(f"  {name:6s}: {val:+.6f}")

    # IS weight statistics
    print("\n=== Importance Weight Statistics ===")
    stats = compute_importance_weight_stats(logprobs_current, logprobs_old, mask)
    for name, val in stats.items():
        print(f"  {name:20s}: {val:.4f}")

    # Show effect of tau
    print("\n=== SSPO with different tau_pos ===")
    from sspo.objectives import sspo_objective
    for tau_pos in [0.5, 1.0, 2.0, 5.0, 10.0]:
        obj = sspo_objective(
            logprobs_current, logprobs_old, advantages, mask, seq_lengths,
            tau_pos=tau_pos, tau_neg=1.0,
        )
        print(f"  tau_pos={tau_pos:5.1f}: {obj.item():+.6f}")


if __name__ == "__main__":
    main()
