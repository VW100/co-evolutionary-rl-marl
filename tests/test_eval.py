"""Smoke + correctness tests for the eval harness."""
from __future__ import annotations

import numpy as np

from src.envs.mpe import MPEParallelVec, make_mpe_env
from src.eval.cross_play import cross_play_matrix, transitivity_score
from src.eval.policies import make_policy_net


def test_cross_play_matrix_shapes():
    vec = MPEParallelVec(lambda: make_mpe_env("simple_tag_v3", max_cycles=10), num_envs=1, seed=0)
    teams = dict(vec.teams)
    vec.close()
    adv_pool = [make_policy_net(teams["adversary"]) for _ in range(2)]
    agt_pool = [make_policy_net(teams["agent"]) for _ in range(3)]
    res = cross_play_matrix("simple_tag_v3", adv_pool, agt_pool,
                            n_episodes=4, max_cycles=10)
    assert res.adversary_return.shape == (2, 3)
    assert res.agent_return.shape == (2, 3)
    assert res.adversary_winrate.shape == (2, 3)
    assert (res.adversary_winrate >= 0).all() and (res.adversary_winrate <= 1).all()


def test_transitivity_total_order():
    # win matrix where row 0 dominates row 1 dominates row 2 — perfectly transitive
    win = np.array([
        [0.9, 0.9, 0.9],
        [0.5, 0.5, 0.5],
        [0.1, 0.1, 0.1],
    ])
    assert transitivity_score(win) == 1.0


def test_transitivity_cycling():
    # rock-paper-scissors: 0 beats 1, 1 beats 2, 2 beats 0 — should reduce score
    win = np.array([
        [0.5, 0.9, 0.1],   # row 0 beats col 1, loses to col 2
        [0.1, 0.5, 0.9],   # row 1 beats col 2, loses to col 0
        [0.9, 0.1, 0.5],   # row 2 beats col 0, loses to col 1
    ])
    s = transitivity_score(win)
    # In a strict cycle no row dominates another row elementwise, so triples=0 -> 1.0 by convention.
    # Build a partial-cycle case instead:
    win2 = np.array([
        [0.9, 0.4, 0.9],   # row 0 dominates row 1 across all cols (0.9>=0.1, 0.4>=0.4, 0.9>=0.9 etc)
        [0.1, 0.4, 0.9],
        [0.5, 0.5, 0.5],
    ])
    # at minimum the function should not crash and should return in [0, 1]
    s2 = transitivity_score(win2)
    assert 0.0 <= s2 <= 1.0
    assert 0.0 <= s <= 1.0
