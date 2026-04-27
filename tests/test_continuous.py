"""Smoke tests for continuous-action MPE + continuous IPPO."""
from __future__ import annotations

import numpy as np

from src.envs.mpe import MPEParallelVec, make_mpe_env


def test_continuous_mpe_shapes():
    vec = MPEParallelVec(
        lambda: make_mpe_env("simple_tag_v3", max_cycles=10, continuous_actions=True),
        num_envs=2, seed=0,
    )
    adv = vec.teams["adversary"]
    agt = vec.teams["agent"]
    assert not adv.is_discrete and not agt.is_discrete
    assert adv.act_dim == 5 and agt.act_dim == 5
    assert adv.act_low is not None and adv.act_high is not None

    obs = vec.reset()
    assert obs["adversary"].shape == (2, 3, 16)
    assert obs["agent"].shape == (2, 1, 14)

    actions = {
        "adversary": np.random.uniform(0, 1, size=(2, 3, 5)).astype(np.float32),
        "agent": np.random.uniform(0, 1, size=(2, 1, 5)).astype(np.float32),
    }
    next_obs, rew, dones, infos = vec.step(actions)
    assert rew["adversary"].shape == (2, 3)
    assert rew["agent"].shape == (2, 1)
    vec.close()
