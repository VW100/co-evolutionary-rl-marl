"""
Policy archives + opponent-sampling regimes.

Three regimes implemented (used as the `regime` field on algorithm configs):

- `vanilla`  : both teams' current learners play each other every iteration.
               Archive contains only the most recent snapshot. (default)
- `fsp`      : Fictitious Self-Play. Each iteration is *alternating*: one team
               is the learner, the other is frozen at a *uniformly sampled*
               snapshot from its archive. Heinrich & Silver (2016) style.
- `pfsp`     : Prioritised FSP. Same as `fsp` but the snapshot is sampled
               with probability proportional to (1 - p)+epsilon where p is the
               win-rate of that snapshot vs the *current* learner. Boosts
               opponents we struggle against — AlphaStar-style.

Snapshots are stored as in-memory `state_dict` copies (deepcopied). For our
small networks (~10K params) this is cheap. The cap `max_size` evicts the
oldest snapshot when full; this matches AlphaStar-lite recipes.

Win-rates for PFSP are estimated lazily during training: every
`win_rate_eval_interval` iterations we run a few evaluation episodes
between the current learner and each archived snapshot.
"""
from __future__ import annotations

import copy
from collections import deque
from dataclasses import dataclass, field

import numpy as np


@dataclass
class PolicyArchive:
    regime: str = "vanilla"          # 'vanilla' | 'fsp' | 'pfsp'
    max_size: int = 20
    snapshots: list[dict] = field(default_factory=list)
    win_rates: list[float] = field(default_factory=list)  # rate at which CURRENT learner beats snapshot
    pfsp_eps: float = 0.05

    def add(self, state_dict: dict, win_rate: float = 0.5) -> None:
        snap = {k: v.detach().clone() for k, v in state_dict.items()}
        if self.regime == "vanilla":
            self.snapshots = [snap]
            self.win_rates = [win_rate]
        else:
            self.snapshots.append(snap)
            self.win_rates.append(float(win_rate))
            if len(self.snapshots) > self.max_size:
                self.snapshots.pop(0)
                self.win_rates.pop(0)

    def sample(self, rng: np.random.Generator | None = None) -> dict | None:
        if not self.snapshots:
            return None
        rng = rng or np.random.default_rng()
        if self.regime == "vanilla" or len(self.snapshots) == 1:
            return self.snapshots[-1]
        if self.regime == "fsp":
            idx = int(rng.integers(0, len(self.snapshots)))
            return self.snapshots[idx]
        if self.regime == "pfsp":
            # prioritise opponents the CURRENT learner is *not* dominating: weight = (1-p) + eps
            w = np.array([(1.0 - p) + self.pfsp_eps for p in self.win_rates], dtype=np.float64)
            w = w / w.sum()
            idx = int(rng.choice(len(self.snapshots), p=w))
            return self.snapshots[idx]
        raise ValueError(f"unknown regime '{self.regime}'")

    def update_win_rate(self, snapshot_idx: int, win_rate: float) -> None:
        self.win_rates[snapshot_idx] = float(win_rate)

    def __len__(self) -> int:
        return len(self.snapshots)
