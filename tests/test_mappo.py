"""Unit tests for MAPPO centralised critic + global state construction."""
from __future__ import annotations

import numpy as np
import torch

from src.algos.common.networks import CentralizedCritic, DiscreteActor
from src.algos.mappo import _build_global_state, _global_state_dim
from src.envs.mpe import MPEParallelVec, make_mpe_env


def test_centralized_critic_shape():
    critic = CentralizedCritic(state_dim=62, hidden=32)
    x = torch.randn(8, 62)
    v = critic(x)
    assert v.shape == (8,)


def test_discrete_actor_shape():
    actor = DiscreteActor(obs_dim=16, n_actions=5, hidden=32)
    x = torch.randn(8, 16)
    a, logp, ent = actor.get_action_and_logprob(x)
    assert a.shape == (8,)
    assert logp.shape == (8,)
    assert ent.shape == (8,)


def test_global_state_dim_and_build_simple_tag():
    # simple_tag: 3 adversary (obs=16) + 1 agent (obs=14) = 62
    vec = MPEParallelVec(lambda: make_mpe_env("simple_tag_v3", max_cycles=10), num_envs=4, seed=0)
    assert _global_state_dim(vec.teams) == 62

    obs = vec.reset()
    state = _build_global_state(obs)
    assert state.shape == (4, 62)
    # sorted-team-order canonicalisation: 'adversary' before 'agent' alphabetically
    # so first 48 dims are adversary (3 agents * 16), last 14 are agent (1 * 14)
    np.testing.assert_array_equal(
        state[:, :48], obs["adversary"].reshape(4, -1)
    )
    np.testing.assert_array_equal(
        state[:, 48:], obs["agent"].reshape(4, -1)
    )
    vec.close()
