"""Smoke tests for the MPE parallel wrapper."""
from __future__ import annotations

import numpy as np

from src.envs.mpe import MPEParallelVec, group_agents_by_team, make_mpe_env


def test_team_grouping():
    teams = group_agents_by_team(["adversary_0", "adversary_1", "adversary_2", "agent_0"])
    assert set(teams) == {"adversary", "agent"}
    assert teams["adversary"] == ["adversary_0", "adversary_1", "adversary_2"]
    assert teams["agent"] == ["agent_0"]


def test_simple_tag_shapes_and_reset():
    vec = MPEParallelVec(lambda: make_mpe_env("simple_tag_v3", max_cycles=25), num_envs=3, seed=0)
    assert set(vec.teams) == {"adversary", "agent"}
    assert vec.teams["adversary"].obs_dim == 16
    assert vec.teams["agent"].obs_dim == 14
    assert vec.teams["adversary"].act_dim == 5
    assert len(vec.teams["adversary"].agents) == 3
    assert len(vec.teams["agent"].agents) == 1

    obs = vec.reset()
    assert obs["adversary"].shape == (3, 3, 16)
    assert obs["agent"].shape == (3, 1, 14)
    vec.close()


def test_simple_tag_step_shapes_and_auto_reset():
    vec = MPEParallelVec(lambda: make_mpe_env("simple_tag_v3", max_cycles=5), num_envs=2, seed=0)
    obs = vec.reset()
    done_seen = False
    for step in range(20):  # > max_cycles * several episodes
        rng = np.random.default_rng(step)
        actions = {
            "adversary": rng.integers(0, 5, size=(2, 3)),
            "agent": rng.integers(0, 5, size=(2, 1)),
        }
        next_obs, rew, dones, infos = vec.step(actions)
        assert next_obs["adversary"].shape == (2, 3, 16)
        assert next_obs["agent"].shape == (2, 1, 14)
        assert rew["adversary"].shape == (2, 3)
        assert rew["agent"].shape == (2, 1)
        assert dones.shape == (2,)
        if dones.any():
            done_seen = True
            for i, d in enumerate(dones):
                if d:
                    assert "final_info" in infos[i]
                    assert "team_return" in infos[i]["final_info"]["episode"]
    assert done_seen, "expected at least one episode to complete within max_cycles * 4 steps"
    vec.close()
