"""Tests for the training utilities."""

import torch

from sspo.trainer import GroupRollout, SSPOConfig


class TestGroupRollout:
    def test_compute_group_advantages(self):
        rewards = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
        adv = GroupRollout.compute_group_advantages(rewards, group_size=4)
        assert adv.shape == (8,)
        # Each group of 4 should be zero-mean
        assert abs(adv[:4].mean().item()) < 1e-5
        assert abs(adv[4:].mean().item()) < 1e-5


class TestSSPOConfig:
    def test_defaults(self):
        config = SSPOConfig()
        assert config.tau_pos == 2.0
        assert config.tau_neg == 1.0
        assert config.group_size == 8
