"""Tests for all policy optimization objectives."""

import torch

from sspo.objectives import (
    compute_advantages,
    compute_importance_ratios,
    compute_sequence_importance_ratio,
    gmpo_objective,
    grpo_objective,
    gspo_objective,
    sapo_objective,
    soft_gate,
    sspo_loss,
    sspo_objective,
)


class TestImportanceRatios:
    def test_same_policy(self):
        lp = torch.randn(4, 20)
        ratios = compute_importance_ratios(lp, lp)
        assert torch.allclose(ratios, torch.ones_like(ratios))

    def test_shape(self):
        ratios = compute_importance_ratios(torch.randn(3, 10), torch.randn(3, 10))
        assert ratios.shape == (3, 10)

    def test_positive(self):
        ratios = compute_importance_ratios(torch.randn(2, 5), torch.randn(2, 5))
        assert (ratios > 0).all()


class TestAdvantages:
    def test_zero_mean(self):
        rewards = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
        adv = compute_advantages(rewards)
        assert abs(adv.mean().item()) < 1e-5

    def test_unit_variance(self):
        rewards = torch.randn(100) * 5 + 10
        adv = compute_advantages(rewards)
        assert abs(adv.std().item() - 1.0) < 0.15


class TestSequenceRatio:
    def test_same_policy(self):
        lp = torch.randn(4, 20)
        lengths = torch.full((4,), 20.0)
        s = compute_sequence_importance_ratio(lp, lp, lengths)
        assert torch.allclose(s, torch.ones(4), atol=1e-5)

    def test_positive(self):
        s = compute_sequence_importance_ratio(
            torch.randn(3, 10), torch.randn(3, 10), torch.full((3,), 10.0)
        )
        assert (s > 0).all()


class TestSoftGate:
    def test_at_ratio_one(self):
        """When ratio=1 (on-policy), gate should be ~0.5 (sigmoid(0))."""
        ratio = torch.ones(4, 10)
        adv = torch.ones(4)
        gate = soft_gate(ratio, adv, tau_pos=2.0, tau_neg=1.0)
        assert torch.allclose(gate, torch.full_like(gate, 0.5), atol=1e-5)

    def test_bounded(self):
        """Gate output should be in (0, 1)."""
        ratio = torch.rand(4, 10) * 3  # ratios in [0, 3]
        adv = torch.randn(4)
        gate = soft_gate(ratio, adv)
        assert (gate > 0).all() and (gate < 1).all()

    def test_monotonic(self):
        """Gate should increase with ratio."""
        adv = torch.ones(1)
        r1 = soft_gate(torch.tensor([[0.5]]), adv)
        r2 = soft_gate(torch.tensor([[1.5]]), adv)
        assert r2.item() > r1.item()


class TestGRPO:
    def test_runs(self):
        B, T = 4, 20
        obj = grpo_objective(
            torch.randn(B, T), torch.randn(B, T),
            torch.randn(B), torch.ones(B, T),
        )
        assert obj.shape == ()

    def test_same_policy_zero_advantage(self):
        lp = torch.randn(4, 10)
        obj = grpo_objective(lp, lp, torch.zeros(4), torch.ones(4, 10))
        assert abs(obj.item()) < 1e-5


class TestGSPO:
    def test_runs(self):
        B, T = 4, 20
        obj = gspo_objective(
            torch.randn(B, T), torch.randn(B, T),
            torch.randn(B), torch.ones(B, T), torch.full((B,), float(T)),
        )
        assert obj.shape == ()


class TestGMPO:
    def test_runs(self):
        B, T = 4, 20
        obj = gmpo_objective(
            torch.randn(B, T), torch.randn(B, T),
            torch.randn(B), torch.ones(B, T), torch.full((B,), float(T)),
        )
        assert obj.shape == ()


class TestSAPO:
    def test_runs(self):
        B, T = 4, 20
        obj = sapo_objective(
            torch.randn(B, T), torch.randn(B, T),
            torch.randn(B), torch.ones(B, T),
        )
        assert obj.shape == ()


class TestSSPO:
    def test_runs(self):
        B, T = 4, 20
        obj = sspo_objective(
            torch.randn(B, T), torch.randn(B, T),
            torch.randn(B), torch.ones(B, T), torch.full((B,), float(T)),
        )
        assert obj.shape == ()

    def test_gradient_flows(self):
        lp = torch.randn(4, 10, requires_grad=True)
        obj = sspo_objective(
            lp, torch.randn(4, 10), torch.randn(4),
            torch.ones(4, 10), torch.full((4,), 10.0),
        )
        obj.backward()
        assert lp.grad is not None
        assert lp.grad.abs().sum() > 0

    def test_zero_advantage(self):
        lp = torch.randn(4, 10)
        obj = sspo_objective(
            lp, lp, torch.zeros(4), torch.ones(4, 10), torch.full((4,), 10.0),
        )
        assert abs(obj.item()) < 1e-5

    def test_positive_advantage_positive_obj(self):
        """On-policy with positive advantages should give positive objective."""
        lp = torch.randn(4, 10)
        adv = torch.ones(4) * 2.0  # All positive advantages
        obj = sspo_objective(
            lp, lp, adv, torch.ones(4, 10), torch.full((4,), 10.0),
        )
        assert obj.item() > 0

    def test_with_mask(self):
        B, T = 2, 15
        mask = torch.ones(B, T)
        mask[0, 10:] = 0  # First seq only 10 tokens
        mask[1, 12:] = 0  # Second seq only 12 tokens
        lengths = mask.sum(dim=-1)

        obj = sspo_objective(
            torch.randn(B, T), torch.randn(B, T),
            torch.randn(B), mask, lengths,
        )
        assert obj.shape == ()


class TestSSPOLoss:
    def test_loss_with_kl(self):
        B, T = 4, 10
        result = sspo_loss(
            torch.randn(B, T), torch.randn(B, T), torch.randn(B),
            torch.ones(B, T), torch.full((B,), float(T)),
            kl_coeff=0.01, ref_logprobs=torch.randn(B, T),
        )
        assert "loss" in result
        assert "objective" in result
        assert "kl" in result

    def test_loss_without_kl(self):
        result = sspo_loss(
            torch.randn(4, 10), torch.randn(4, 10), torch.randn(4),
            torch.ones(4, 10), torch.full((4,), 10.0),
        )
        assert "loss" in result
        assert "kl" not in result
