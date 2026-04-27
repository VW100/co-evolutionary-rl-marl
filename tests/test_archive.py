"""Tests for PolicyArchive sampling regimes."""
from __future__ import annotations

import numpy as np
import torch

from src.regimes.archive import PolicyArchive


def _fake_state_dict(seed: int) -> dict:
    g = torch.Generator().manual_seed(seed)
    return {"layer.weight": torch.randn(4, 4, generator=g)}


def test_vanilla_keeps_only_latest():
    a = PolicyArchive(regime="vanilla")
    for i in range(5):
        a.add(_fake_state_dict(i))
    assert len(a) == 1


def test_fsp_appends_until_max_size_then_evicts():
    a = PolicyArchive(regime="fsp", max_size=3)
    for i in range(5):
        a.add(_fake_state_dict(i))
    assert len(a) == 3
    # the first two should have been evicted
    rng = np.random.default_rng(0)
    samples = [id(a.sample(rng)) for _ in range(50)]
    # all sampled ids should be within the current archive
    archive_ids = {id(s) for s in a.snapshots}
    assert set(samples).issubset(archive_ids)


def test_pfsp_weights_against_hardest_opponents():
    """`win_rate` = current learner's win-rate vs snapshot. PFSP weight = (1-p)+eps,
    so the snapshot we LOSE to most (low p) gets sampled most."""
    a = PolicyArchive(regime="pfsp", max_size=2, pfsp_eps=0.01)
    a.add(_fake_state_dict(0), win_rate=0.0)   # learner always loses -> HARD -> high priority
    a.add(_fake_state_dict(1), win_rate=1.0)   # learner always wins -> EASY -> low priority
    rng = np.random.default_rng(0)
    counts = [0, 0]
    for _ in range(2000):
        sampled = a.sample(rng)
        counts[0 if sampled is a.snapshots[0] else 1] += 1
    assert counts[0] > 5 * counts[1], f"expected pfsp to favour the hard snapshot 0, got {counts}"


def test_empty_archive_returns_none():
    a = PolicyArchive(regime="fsp")
    assert a.sample() is None
