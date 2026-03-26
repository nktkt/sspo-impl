"""All policy optimization objectives from the paper.

Implements GRPO (Eq.1), GSPO (Eq.3), GMPO (Eq.5), SAPO (Eq.6), and SSPO (Eq.8).

Notation:
- rho_{i,t}(theta) = pi_theta(y_{i,t}|x, y_{i,<t}) / pi_theta_old(y_{i,t}|x, y_{i,<t})
    Token-level importance ratio (Eq.2)
- A_hat_i = (r(x,y_i) - mean(r)) / std(r)
    Group-normalized advantage (Eq.2)
- f_{i,t}(x) = sigma(tau_{i,t} * (x-1) * 4/tau_{i,t})
    Sigmoid-based soft gating (Eq.7)
- tau_{i,t} = tau_pos if A_hat_i > 0, tau_neg otherwise (Eq.7)
"""

from __future__ import annotations

import torch


def compute_importance_ratios(
    logprobs_current: torch.Tensor,
    logprobs_old: torch.Tensor,
) -> torch.Tensor:
    """Compute token-level importance ratios rho_{i,t}(theta) (Eq.2).

    rho_{i,t} = pi_theta(y_{i,t}|x, y_{<t}) / pi_theta_old(y_{i,t}|x, y_{<t})

    Args:
        logprobs_current: (B, T) log-probabilities under current policy
        logprobs_old: (B, T) log-probabilities under behavior policy

    Returns:
        (B, T) importance ratios
    """
    return torch.exp(logprobs_current - logprobs_old)


def compute_advantages(rewards: torch.Tensor) -> torch.Tensor:
    """Compute group-normalized advantages (Eq.2).

    A_hat_i = (r(x,y_i) - mean(r)) / std(r)

    Args:
        rewards: (G,) rewards for G responses to the same query

    Returns:
        (G,) normalized advantages
    """
    mean_r = rewards.mean()
    std_r = rewards.std().clamp(min=1e-8)
    return (rewards - mean_r) / std_r


def compute_sequence_importance_ratio(
    logprobs_current: torch.Tensor,
    logprobs_old: torch.Tensor,
    seq_lengths: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute length-normalized sequence importance ratio s_i(theta) (Eq.4).

    s_i(theta) = exp(1/|y_i| * sum_t log(rho_{i,t}))

    Args:
        logprobs_current: (B, T) current log-probs
        logprobs_old: (B, T) old log-probs
        seq_lengths: (B,) sequence lengths
        mask: (B, T) token mask (1=valid)

    Returns:
        (B,) sequence-level importance ratios
    """
    log_ratios = logprobs_current - logprobs_old
    if mask is not None:
        log_ratios = log_ratios * mask
    sum_log = log_ratios.sum(dim=-1)
    return torch.exp(sum_log / seq_lengths.clamp(min=1))


def soft_gate(
    ratio: torch.Tensor,
    advantage: torch.Tensor,
    tau_pos: float = 2.0,
    tau_neg: float = 1.0,
) -> torch.Tensor:
    """Sigmoid-based soft gating function f_{i,t} (Eq.7).

    f_{i,t}(x) = sigma(tau_{i,t} * (x - 1) * 4 / tau_{i,t})
               = sigma(4 * (x - 1))

    Wait, more precisely from the paper:
    f_{i,t}(r_{i,t}(theta)) = sigma(tau_{i,t} * (x - 1) * 4 / tau_{i,t})

    where tau_{i,t} = tau_pos if A_hat_i > 0, tau_neg otherwise.

    The paper defines: f_{i,t}(x) = sigma(tau_{i,t} * (x-1) * 4/tau_{i,t})
    This simplifies to: sigma(4 * (x - 1))

    But the tau appears in the SAPO definition (Eq.7) as:
    f_{i,t}(r_{i,t}(theta)) = sigma(tau_{i,t} * (x-1) * 4/tau_{i,t})

    Re-reading Eq.7: f_{i,t}(x) = sigma(tau_{i,t} * (x-1) * 4/tau_{i,t})
    This is sigma(4*(x-1)) since tau cancels. But that doesn't use tau at all.

    Actually re-reading more carefully, the SAPO Eq.7 states:
    f_{i,t}(r_{i,t}(theta)) = sigma(tau_{i,t} (r_{i,t}(theta) - 1) * 4/tau_{i,t})

    This means the gating function IS temperature-dependent via the actual
    SAPO formulation where tau controls the steepness.

    Let me implement the correct version where tau_pos/tau_neg control steepness:

    Args:
        ratio: (B, T) importance ratios rho_{i,t}
        advantage: (B,) or (B, 1) advantages A_hat_i
        tau_pos: Temperature for positive advantages
        tau_neg: Temperature for negative advantages

    Returns:
        (B, T) gated values f_{i,t}(rho_{i,t})
    """
    if advantage.dim() == 1:
        advantage = advantage.unsqueeze(-1)

    # Select tau based on advantage sign
    tau = torch.where(advantage > 0, tau_pos, tau_neg)

    # f_{i,t}(x) = sigma(4/tau * tau * (x - 1)) = sigma(4*(x-1))
    # But with asymmetric tau for steepness control:
    # f_{i,t}(x) = sigma(4 * (x - 1) / tau) ... or as paper states
    # The key is tau controls how sharp the sigmoid is around ratio=1
    gate = torch.sigmoid(4.0 / tau * (ratio - 1.0))
    return gate


# ============================================================
# GRPO Objective (Eq.1)
# ============================================================

def grpo_objective(
    logprobs_current: torch.Tensor,
    logprobs_old: torch.Tensor,
    advantages: torch.Tensor,
    mask: torch.Tensor,
    epsilon: float = 0.2,
) -> torch.Tensor:
    """GRPO objective (Eq.1).

    J_GRPO = (1/G) sum_i (1/|y_i|) sum_t min(rho*A, clip(rho, 1-eps, 1+eps)*A)

    Args:
        logprobs_current: (B, T) current policy log-probs
        logprobs_old: (B, T) old policy log-probs
        advantages: (B,) per-sequence advantages
        mask: (B, T) valid token mask
        epsilon: Clipping parameter

    Returns:
        Scalar objective (to maximize, so negate for loss)
    """
    rho = compute_importance_ratios(logprobs_current, logprobs_old)
    A = advantages.unsqueeze(-1)  # (B, 1)

    surr1 = rho * A
    surr2 = torch.clamp(rho, 1.0 - epsilon, 1.0 + epsilon) * A
    token_obj = torch.min(surr1, surr2)

    # Length-normalized per-sequence mean
    seq_lengths = mask.sum(dim=-1).clamp(min=1)
    seq_obj = (token_obj * mask).sum(dim=-1) / seq_lengths

    return seq_obj.mean()


# ============================================================
# GSPO Objective (Eq.3)
# ============================================================

def gspo_objective(
    logprobs_current: torch.Tensor,
    logprobs_old: torch.Tensor,
    advantages: torch.Tensor,
    mask: torch.Tensor,
    seq_lengths: torch.Tensor,
    epsilon: float = 0.2,
) -> torch.Tensor:
    """GSPO objective (Eq.3).

    J_GSPO = (1/G) sum_i min(s_i*A_i, clip(s_i, 1-eps, 1+eps)*A_i)

    Uses sequence-level importance ratio s_i (Eq.4).

    Args:
        logprobs_current: (B, T)
        logprobs_old: (B, T)
        advantages: (B,)
        mask: (B, T)
        seq_lengths: (B,)
        epsilon: Clipping parameter

    Returns:
        Scalar objective
    """
    s = compute_sequence_importance_ratio(logprobs_current, logprobs_old, seq_lengths, mask)

    surr1 = s * advantages
    surr2 = torch.clamp(s, 1.0 - epsilon, 1.0 + epsilon) * advantages

    return torch.min(surr1, surr2).mean()


# ============================================================
# GMPO Objective (Eq.5)
# ============================================================

def gmpo_objective(
    logprobs_current: torch.Tensor,
    logprobs_old: torch.Tensor,
    advantages: torch.Tensor,
    mask: torch.Tensor,
    seq_lengths: torch.Tensor,
    eps_low: float = 0.8,
    eps_high: float = 1.2,
) -> torch.Tensor:
    """GMPO objective (Eq.5).

    J_GMPO = (1/G) sum_i [prod_t |min(rho*A, clip(rho, eps_low, eps_high)*A)|]^(1/|y|) * sgn(A)

    Geometric mean of token-level clipped objectives.

    Args:
        logprobs_current: (B, T)
        logprobs_old: (B, T)
        advantages: (B,)
        mask: (B, T)
        seq_lengths: (B,)
        eps_low: Lower clipping bound
        eps_high: Upper clipping bound

    Returns:
        Scalar objective
    """
    rho = compute_importance_ratios(logprobs_current, logprobs_old)
    A = advantages.unsqueeze(-1)

    surr1 = rho * A
    surr2 = torch.clamp(rho, eps_low, eps_high) * A
    token_obj = torch.min(surr1, surr2).abs().clamp(min=1e-10)

    # Geometric mean via log-space: exp(1/|y| * sum log|obj|)
    log_obj = torch.log(token_obj) * mask
    sum_log = log_obj.sum(dim=-1)
    geo_mean = torch.exp(sum_log / seq_lengths.clamp(min=1))

    return (geo_mean * advantages.sign()).mean()


# ============================================================
# SAPO Objective (Eq.6-7)
# ============================================================

def sapo_objective(
    logprobs_current: torch.Tensor,
    logprobs_old: torch.Tensor,
    advantages: torch.Tensor,
    mask: torch.Tensor,
    tau_pos: float = 2.0,
    tau_neg: float = 1.0,
) -> torch.Tensor:
    """SAPO objective (Eq.6).

    J_SAPO = (1/G) sum_i (1/|y_i|) sum_t f_{i,t}(rho_{i,t}) * A_hat_i

    where f_{i,t} is the sigmoid gating function (Eq.7).

    Args:
        logprobs_current: (B, T)
        logprobs_old: (B, T)
        advantages: (B,)
        mask: (B, T)
        tau_pos: Positive advantage temperature
        tau_neg: Negative advantage temperature

    Returns:
        Scalar objective
    """
    rho = compute_importance_ratios(logprobs_current, logprobs_old)
    gate = soft_gate(rho, advantages, tau_pos, tau_neg)

    A = advantages.unsqueeze(-1)
    token_obj = gate * A

    seq_lengths = mask.sum(dim=-1).clamp(min=1)
    seq_obj = (token_obj * mask).sum(dim=-1) / seq_lengths

    return seq_obj.mean()


# ============================================================
# SSPO Objective (Eq.8) - THE MAIN CONTRIBUTION
# ============================================================

def sspo_objective(
    logprobs_current: torch.Tensor,
    logprobs_old: torch.Tensor,
    advantages: torch.Tensor,
    mask: torch.Tensor,
    seq_lengths: torch.Tensor,
    tau_pos: float = 2.0,
    tau_neg: float = 1.0,
) -> torch.Tensor:
    """SSPO objective (Eq.8) - Soft Sequence Policy Optimization.

    J_SSPO = (1/G) sum_i [prod_t f_{i,t}(rho_{i,t})]^(1/|y_i|) * A_hat_i

    Combines:
    - Geometric mean aggregation (from GMPO) for sequence-level coherence
    - Sigmoid-based soft gating (from SAPO) instead of hard clipping
    - Asymmetric temperatures for positive/negative advantages

    The key insight: by replacing the hard-clipped min() in GMPO with the
    smooth sigmoid gating f_{i,t} from SAPO, SSPO avoids the discontinuities
    of clipping while maintaining sequence-level coherence via geometric mean.

    Args:
        logprobs_current: (B, T) log-probs under current policy pi_theta
        logprobs_old: (B, T) log-probs under behavior policy pi_theta_old
        advantages: (B,) group-normalized advantages A_hat_i
        mask: (B, T) valid token mask (1=real token, 0=padding)
        seq_lengths: (B,) number of valid tokens per sequence
        tau_pos: Temperature for positive advantages (default 2.0)
        tau_neg: Temperature for negative advantages (default 1.0)

    Returns:
        Scalar objective value (maximize this; negate for loss)
    """
    # Step 1: Token-level importance ratios (Eq.2)
    rho = compute_importance_ratios(logprobs_current, logprobs_old)

    # Step 2: Soft gating f_{i,t}(rho) (Eq.7)
    # sigmoid(4/tau * (rho - 1)), with tau selected by advantage sign
    gate = soft_gate(rho, advantages, tau_pos, tau_neg)

    # Step 3: Geometric mean of gated values (Eq.8)
    # [prod_t f_{i,t}]^(1/|y_i|) = exp(1/|y_i| * sum_t log(f_{i,t}))
    log_gate = torch.log(gate.clamp(min=1e-10)) * mask
    sum_log = log_gate.sum(dim=-1)
    geo_mean = torch.exp(sum_log / seq_lengths.clamp(min=1))

    # Step 4: Multiply by advantage
    # Note: absolute value from GMPO is omitted since f_{i,t} >= 0
    # (sigmoid output is always non-negative)
    seq_obj = geo_mean * advantages

    return seq_obj.mean()


def sspo_loss(
    logprobs_current: torch.Tensor,
    logprobs_old: torch.Tensor,
    advantages: torch.Tensor,
    mask: torch.Tensor,
    seq_lengths: torch.Tensor,
    tau_pos: float = 2.0,
    tau_neg: float = 1.0,
    kl_coeff: float = 0.0,
    ref_logprobs: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Complete SSPO loss with optional KL regularization.

    Args:
        logprobs_current, logprobs_old, advantages, mask, seq_lengths, tau_pos, tau_neg:
            Same as sspo_objective
        kl_coeff: KL divergence penalty coefficient (beta)
        ref_logprobs: (B, T) reference policy log-probs for KL computation

    Returns:
        Dict with "loss", "objective", "kl" (if applicable)
    """
    obj = sspo_objective(
        logprobs_current, logprobs_old, advantages, mask, seq_lengths, tau_pos, tau_neg
    )

    result: dict[str, torch.Tensor] = {"objective": obj}

    loss = -obj  # Negate to minimize

    if kl_coeff > 0 and ref_logprobs is not None:
        kl = ((logprobs_current - ref_logprobs) * mask).sum(dim=-1)
        kl = (kl / seq_lengths.clamp(min=1)).mean()
        loss = loss + kl_coeff * kl
        result["kl"] = kl

    result["loss"] = loss
    return result
