"""Tests for analysis utilities."""

import torch

from sspo.analysis import compare_all_objectives, compute_importance_weight_stats


class TestCompareObjectives:
    def test_all_five(self):
        B, T = 8, 15
        results = compare_all_objectives(
            torch.randn(B, T), torch.randn(B, T), torch.randn(B),
            torch.ones(B, T), torch.full((B,), float(T)),
        )
        assert set(results.keys()) == {"GRPO", "GSPO", "GMPO", "SAPO", "SSPO"}
        for v in results.values():
            assert isinstance(v, float)


class TestISStats:
    def test_on_policy(self):
        lp = torch.randn(4, 10)
        mask = torch.ones(4, 10)
        stats = compute_importance_weight_stats(lp, lp, mask)
        assert abs(stats["mean"] - 1.0) < 1e-4
        assert stats["std"] < 1e-4

    def test_off_policy(self):
        stats = compute_importance_weight_stats(
            torch.randn(4, 10), torch.randn(4, 10), torch.ones(4, 10)
        )
        assert stats["mean"] > 0
        assert stats["std"] >= 0
