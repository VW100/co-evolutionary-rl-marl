"""
PettingZoo MPE wrapper with team grouping for parameter-shared IPPO/MAPPO.

Design notes
------------
MPE competitive scenarios (e.g. simple_tag) have heterogeneous agents with
different observation dimensions across teams (adversaries have obs_dim=16,
good agent has obs_dim=14 in simple_tag). So we cannot share parameters across
teams, but we *can* share within each team (standard MAPPO practice for MPE).

This wrapper therefore exposes obs / reward / action tensors *grouped by team*.
Team name is inferred from agent-id prefix: `adversary_0, adversary_1` -> team
`"adversary"`. Agents auto-reset at episode end and we log per-team episode
returns via the `final_info` key in the step info.

Batching: we run `num_envs` independent parallel MPE envs in a python loop.
MPE is cheap (~0.2 ms / env.step on CPU) so this is fine.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from pettingzoo.mpe import (
    simple_adversary_v3,
    simple_push_v3,
    simple_spread_v3,
    simple_tag_v3,
)


# ---- factory ----------------------------------------------------------------

_MPE_REGISTRY = {
    "simple_tag_v3": simple_tag_v3,
    "simple_adversary_v3": simple_adversary_v3,
    "simple_push_v3": simple_push_v3,
    "simple_spread_v3": simple_spread_v3,
}


def make_mpe_env(env_id: str, max_cycles: int = 25, continuous_actions: bool = False):
    if env_id not in _MPE_REGISTRY:
        raise ValueError(f"Unknown MPE env '{env_id}'. Known: {list(_MPE_REGISTRY)}")
    module = _MPE_REGISTRY[env_id]
    kwargs = {"max_cycles": max_cycles, "continuous_actions": continuous_actions}
    if env_id == "simple_tag_v3":
        kwargs.update(num_good=1, num_adversaries=3, num_obstacles=2)
    elif env_id == "simple_adversary_v3":
        kwargs.update(N=2)
    elif env_id == "simple_spread_v3":
        kwargs.update(N=3, local_ratio=0.5)
    return module.parallel_env(**kwargs)


def make_mpe_factory(env_id: str, max_cycles: int = 25, continuous_actions: bool = False):
    """Returns a zero-arg callable that builds the env; convenient for MPEParallelVec."""
    def _factory():
        return make_mpe_env(env_id, max_cycles=max_cycles, continuous_actions=continuous_actions)
    return _factory


# ---- team inference ---------------------------------------------------------

def _team_of(agent_id: str) -> str:
    """adversary_0 -> 'adversary'; agent_0 -> 'agent'."""
    return agent_id.rsplit("_", 1)[0]


def group_agents_by_team(agents: list[str]) -> dict[str, list[str]]:
    teams: dict[str, list[str]] = {}
    for a in agents:
        teams.setdefault(_team_of(a), []).append(a)
    for t in teams:
        teams[t].sort()
    return teams


# ---- vectorized parallel env -----------------------------------------------

@dataclass
class TeamSpec:
    name: str
    agents: list[str]
    obs_dim: int
    act_dim: int       # Discrete.n for discrete; Box.shape[0] for continuous
    is_discrete: bool
    act_low: np.ndarray | None = None   # continuous only
    act_high: np.ndarray | None = None  # continuous only


class MPEParallelVec:
    """Runs N parallel MPE envs; exposes team-grouped obs / rewards / actions.

    Observation tensors are shape (num_envs, team_size, obs_dim); action tensors
    must be supplied with the same leading shape. All return types are numpy to
    match gym.vector convention; the training loop converts to torch as needed.
    """

    def __init__(
        self,
        env_factory: Callable[[], object],
        num_envs: int,
        seed: int,
    ):
        self.num_envs = num_envs
        self.envs = [env_factory() for _ in range(num_envs)]
        self.rng = np.random.default_rng(seed)
        self._seeds = [int(s) for s in self.rng.integers(0, 2**31 - 1, size=num_envs)]

        probe = self.envs[0]
        probe.reset(seed=self._seeds[0])
        self.possible_agents = list(probe.possible_agents)
        teams_dict = group_agents_by_team(self.possible_agents)

        self.teams: dict[str, TeamSpec] = {}
        for name, agents in teams_dict.items():
            obs_space = probe.observation_space(agents[0])
            act_space = probe.action_space(agents[0])
            if hasattr(act_space, "n"):
                self.teams[name] = TeamSpec(
                    name=name, agents=agents,
                    obs_dim=int(obs_space.shape[0]),
                    act_dim=int(act_space.n), is_discrete=True,
                )
            else:
                self.teams[name] = TeamSpec(
                    name=name, agents=agents,
                    obs_dim=int(obs_space.shape[0]),
                    act_dim=int(act_space.shape[0]), is_discrete=False,
                    act_low=np.asarray(act_space.low, dtype=np.float32),
                    act_high=np.asarray(act_space.high, dtype=np.float32),
                )

        # re-reset all envs fresh so we start in a clean state
        self._reset_all()

        # episode tracking
        self._ep_return = {a: np.zeros(num_envs, dtype=np.float64) for a in self.possible_agents}
        self._ep_length = np.zeros(num_envs, dtype=np.int64)

    def _reset_all(self) -> list[dict[str, np.ndarray]]:
        per_env_obs = []
        for i, env in enumerate(self.envs):
            obs, _ = env.reset(seed=self._seeds[i])
            per_env_obs.append(obs)
        self._last_obs = per_env_obs
        return per_env_obs

    def _pack(self, per_env_obs: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for team in self.teams.values():
            arr = np.zeros((self.num_envs, len(team.agents), team.obs_dim), dtype=np.float32)
            for i, obs in enumerate(per_env_obs):
                for j, a in enumerate(team.agents):
                    arr[i, j] = obs[a]
            out[team.name] = arr
        return out

    def reset(self) -> dict[str, np.ndarray]:
        per_env_obs = self._reset_all()
        for a in self.possible_agents:
            self._ep_return[a][:] = 0
        self._ep_length[:] = 0
        return self._pack(per_env_obs)

    def step(
        self,
        actions_by_team: dict[str, np.ndarray],
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray, list[dict]]:
        """Step all envs. Returns (next_obs, rewards, dones, infos).

        rewards[team] has shape (num_envs, team_size); dones has shape (num_envs,)
        and is True on the step that ended the episode (after which env auto-resets).
        """
        rewards = {t.name: np.zeros((self.num_envs, len(t.agents)), dtype=np.float32)
                   for t in self.teams.values()}
        dones = np.zeros(self.num_envs, dtype=bool)
        infos: list[dict] = [{} for _ in range(self.num_envs)]
        per_env_obs: list[dict[str, np.ndarray]] = [None] * self.num_envs  # type: ignore

        for i, env in enumerate(self.envs):
            per_agent_actions: dict = {}
            for team in self.teams.values():
                team_acts = actions_by_team[team.name]
                for j, a in enumerate(team.agents):
                    if team.is_discrete:
                        per_agent_actions[a] = int(team_acts[i, j])
                    else:
                        # continuous: clip to action bounds, cast float32
                        act = np.asarray(team_acts[i, j], dtype=np.float32)
                        per_agent_actions[a] = np.clip(act, team.act_low, team.act_high)
            obs, rew, term, trunc, info = env.step(per_agent_actions)

            # accumulate
            for team in self.teams.values():
                for j, a in enumerate(team.agents):
                    r = float(rew.get(a, 0.0))
                    rewards[team.name][i, j] = r
                    self._ep_return[a][i] += r
            self._ep_length[i] += 1

            # episode ends in MPE when all agents are terminated/truncated;
            # env.agents goes empty at the end of the parallel env's internal step.
            ep_done = (len(env.agents) == 0) or all(
                term.get(a, False) or trunc.get(a, False) for a in self.possible_agents
            )

            if ep_done:
                dones[i] = True
                team_returns = {
                    t.name: float(np.mean([self._ep_return[a][i] for a in t.agents]))
                    for t in self.teams.values()
                }
                infos[i] = {
                    "final_info": {
                        "episode": {
                            "team_return": team_returns,
                            "per_agent_return": {a: float(self._ep_return[a][i]) for a in self.possible_agents},
                            "length": int(self._ep_length[i]),
                        }
                    }
                }
                # auto-reset with a fresh seed
                self._seeds[i] = int(self.rng.integers(0, 2**31 - 1))
                obs, _ = env.reset(seed=self._seeds[i])
                for a in self.possible_agents:
                    self._ep_return[a][i] = 0
                self._ep_length[i] = 0

            per_env_obs[i] = obs

        self._last_obs = per_env_obs
        return self._pack(per_env_obs), rewards, dones, infos

    def close(self) -> None:
        for env in self.envs:
            env.close()
