"""
Potential-based reward shaping for MPE simple_tag (Ng et al. 1999).

Adds shaped reward F(s, s') = gamma * Phi(s') - Phi(s) to each agent's reward,
where Phi is a hand-designed potential. Potential-based shaping is policy-
invariant (same optimal policy as the unshaped MDP), so it tests whether
*denser* learning signal speeds convergence / changes the regime sensitivity
without changing the asymptotic equilibrium — the classical "reward
co-adaptation" lever asked for by the IS problem statement.

Shaping for simple_tag (3 predators vs 1 prey):
  Phi_predator(s) = -alpha * mean(distance from any predator to prey)
  Phi_prey(s)     = +alpha * min(distance from prey to any predator)

So predators get a small extra reward as they close in; prey gets a small
extra reward as it stays far away. The unshaped touch reward (+/- 10) is
unchanged.

This wrapper sits between MPEParallelVec and the underlying parallel_env: it
re-implements the env-step loop so it can compute potentials before AND after
the env step. Cleaner than monkey-patching the wrapper.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from src.envs.mpe import MPEParallelVec, group_agents_by_team


# ---------- potential functions ----------------------------------------------

def _agent_positions_from_obs(env_id: str, agent_id: str, obs: np.ndarray) -> np.ndarray | None:
    """Best-effort extraction of an agent's xy position from its raw MPE obs.

    For simple_tag MPE the per-agent observation has a fixed layout starting
    with [self_vel(2), self_pos(2), ...]. We only need self_pos for the
    distance potential. Returns None if extraction is unsupported for this
    env/agent.
    """
    if not env_id.startswith("simple_tag"):
        return None
    return np.asarray(obs[2:4], dtype=np.float32)


def _phi_simple_tag(per_env_obs: dict, gamma_potential: float = 1.0) -> dict[str, np.ndarray]:
    """Returns {team_name: array of shape (K_team,) potential values}."""
    teams = group_agents_by_team(list(per_env_obs.keys()))
    # collect positions
    positions = {a: _agent_positions_from_obs("simple_tag_v3", a, per_env_obs[a]) for a in per_env_obs}
    if any(p is None for p in positions.values()):
        return {t: np.zeros(len(agents), dtype=np.float32) for t, agents in teams.items()}
    pred_agents = teams.get("adversary", [])
    prey_agents = teams.get("agent", [])
    if not pred_agents or not prey_agents:
        return {t: np.zeros(len(agents), dtype=np.float32) for t, agents in teams.items()}
    prey_pos = positions[prey_agents[0]]
    out = {}
    pred_d = np.array([np.linalg.norm(positions[a] - prey_pos) for a in pred_agents], dtype=np.float32)
    out["adversary"] = -pred_d                       # closer = higher potential
    out["agent"] = np.array([pred_d.min()], dtype=np.float32)  # farther = higher potential
    return out


# ---------- vec wrapper -------------------------------------------------------

class ShapedMPEParallelVec(MPEParallelVec):
    """MPEParallelVec subclass that adds potential-based shaping per env step.

    Only implemented for simple_tag_v3. For other envs the shaping is a no-op
    (returns unmodified rewards).
    """

    def __init__(self, env_factory: Callable[[], object], num_envs: int, seed: int,
                 shaping_alpha: float = 0.1, shaping_gamma: float = 0.99):
        super().__init__(env_factory=env_factory, num_envs=num_envs, seed=seed)
        self.shaping_alpha = shaping_alpha
        self.shaping_gamma = shaping_gamma
        self._enabled = "simple_tag" in self.envs[0].metadata.get("name", "") if hasattr(self.envs[0], "metadata") else True
        # cache previous potentials per env
        self._prev_phi: list[dict[str, np.ndarray]] = [
            _phi_simple_tag({a: o for a, o in self._last_obs[i].items()})
            for i in range(num_envs)
        ]

    def reset(self):
        out = super().reset()
        self._prev_phi = [
            _phi_simple_tag({a: o for a, o in self._last_obs[i].items()})
            for i in range(self.num_envs)
        ]
        return out

    def step(self, actions_by_team):
        next_obs, rewards, dones, infos = super().step(actions_by_team)
        if not self._enabled or self.shaping_alpha == 0.0:
            return next_obs, rewards, dones, infos
        # add F = gamma * Phi(s') - Phi(s) to per-agent rewards
        for i in range(self.num_envs):
            phi_next = _phi_simple_tag({a: self._last_obs[i][a] for a in self._last_obs[i]})
            phi_prev = self._prev_phi[i]
            for team_name in rewards:
                K = rewards[team_name].shape[1]
                phi_n = phi_next.get(team_name, np.zeros(K, dtype=np.float32))
                phi_p = phi_prev.get(team_name, np.zeros(K, dtype=np.float32))
                # broadcast prey potential to its single-agent team
                if phi_n.shape[0] != K:
                    phi_n = np.broadcast_to(phi_n, (K,))
                if phi_p.shape[0] != K:
                    phi_p = np.broadcast_to(phi_p, (K,))
                shaping = self.shaping_alpha * (self.shaping_gamma * phi_n - phi_p)
                rewards[team_name][i] += shaping
            self._prev_phi[i] = phi_next
            if dones[i]:
                # env auto-reset means new initial obs already in self._last_obs[i]
                self._prev_phi[i] = _phi_simple_tag({a: self._last_obs[i][a] for a in self._last_obs[i]})
        return next_obs, rewards, dones, infos
