"""Smoke tests. Fast; run with `pytest tests/`."""
from __future__ import annotations

import torch

from src.algos.common.networks import ContinuousActorCritic, DiscreteActorCritic


def test_discrete_actor_critic_shapes():
    net = DiscreteActorCritic(obs_dim=4, n_actions=2, hidden=32)
    x = torch.randn(8, 4)
    action, logp, entropy, value = net.get_action_and_value(x)
    assert action.shape == (8,)
    assert logp.shape == (8,)
    assert entropy.shape == (8,)
    assert value.shape == (8,)


def test_continuous_actor_critic_shapes():
    net = ContinuousActorCritic(obs_dim=6, act_dim=3, hidden=32)
    x = torch.randn(8, 6)
    action, logp, entropy, value = net.get_action_and_value(x)
    assert action.shape == (8, 3)
    assert logp.shape == (8,)
    assert entropy.shape == (8,)
    assert value.shape == (8,)


def test_ppo_config_arithmetic():
    from src.algos.ppo import PPOConfig

    cfg = PPOConfig(num_envs=4, num_steps=128, num_minibatches=4, total_timesteps=200_000)
    assert cfg.batch_size == 512
    assert cfg.minibatch_size == 128
    assert cfg.num_iterations == 390
