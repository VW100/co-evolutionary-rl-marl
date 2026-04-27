"""
Cross-play matrix for competitive MPE.

For an asymmetric two-team env (e.g. simple_tag with adversaries vs agent), given
a list of trained adversary-team policies and a list of agent-team policies, we
play each pair head-to-head for `n_episodes` and report the mean per-team
episode return matrix.

Output shape: dict with two matrices both of shape (len(adv_pool), len(agent_pool)):
- `adversary_return[i, j]`  : mean adversary return for (adv=i, agent=j)
- `agent_return[i, j]`      : mean agent return for the same matchup

Also returns:
- `adversary_winrate[i, j]` : fraction of episodes where adversary return > agent return
                              (a crude head-to-head win indicator; useful for transitivity)

Used both directly and as a building block for exploitability + cycling metrics.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from src.envs.mpe import MPEParallelVec, make_mpe_env


@dataclass
class CrossPlayResult:
    adversary_return: np.ndarray   # shape (Nadv, Nagt)
    agent_return: np.ndarray
    adversary_winrate: np.ndarray
    n_episodes: int


@torch.no_grad()
def _act_with_net(net: nn.Module, obs_np: np.ndarray, is_discrete: bool) -> np.ndarray:
    N, K, _ = obs_np.shape
    obs = torch.as_tensor(obs_np, dtype=torch.float32).reshape(N * K, -1)
    if hasattr(net, "get_action_and_value"):           # PPO / IPPO actor-critic
        action, _, _, _ = net.get_action_and_value(obs)
    elif hasattr(net, "get_action_and_logprob"):       # MAPPO standalone actor
        action, _, _ = net.get_action_and_logprob(obs)
    else:                                              # MADDPG DeterministicActor
        action = net(obs)
    if is_discrete:
        return action.view(N, K).cpu().numpy()
    return action.view(N, K, -1).cpu().numpy()


def evaluate_pair(
    env_id: str,
    adversary_net: nn.Module,
    agent_net: nn.Module,
    n_episodes: int,
    num_envs: int = 4,
    max_cycles: int = 25,
    continuous_actions: bool = False,
    seed: int = 0,
) -> tuple[float, float, float]:
    """One head-to-head: play adversary_net (in 'adversary' team) vs agent_net (in 'agent' team).

    Returns: (adversary_return, agent_return, adversary_winrate).
    """
    vec = MPEParallelVec(
        env_factory=lambda: make_mpe_env(env_id, max_cycles=max_cycles,
                                         continuous_actions=continuous_actions),
        num_envs=num_envs,
        seed=seed,
    )
    nets = {"adversary": adversary_net, "agent": agent_net}
    obs_by_team = vec.reset()
    adv_returns, agt_returns, wins = [], [], 0
    while len(adv_returns) < n_episodes:
        actions_by_team: dict[str, np.ndarray] = {}
        for name, spec in vec.teams.items():
            actions_by_team[name] = _act_with_net(nets[name], obs_by_team[name], spec.is_discrete)
        next_obs, _, _, infos = vec.step(actions_by_team)
        for info in infos:
            if info and "final_info" in info:
                tr = info["final_info"]["episode"]["team_return"]
                ar = float(tr.get("adversary", 0))
                gr = float(tr.get("agent", 0))
                adv_returns.append(ar)
                agt_returns.append(gr)
                if ar > gr:
                    wins += 1
                if len(adv_returns) >= n_episodes:
                    break
        obs_by_team = next_obs
    vec.close()
    n = len(adv_returns)
    return float(np.mean(adv_returns)), float(np.mean(agt_returns)), wins / max(1, n)


def cross_play_matrix(
    env_id: str,
    adv_pool: list[nn.Module],
    agt_pool: list[nn.Module],
    n_episodes: int = 32,
    num_envs: int = 4,
    max_cycles: int = 25,
    continuous_actions: bool = False,
    seed: int = 0,
    verbose: bool = False,
) -> CrossPlayResult:
    Nadv, Nagt = len(adv_pool), len(agt_pool)
    adv_mat = np.zeros((Nadv, Nagt), dtype=np.float32)
    agt_mat = np.zeros((Nadv, Nagt), dtype=np.float32)
    win_mat = np.zeros((Nadv, Nagt), dtype=np.float32)
    for i, adv in enumerate(adv_pool):
        for j, agt in enumerate(agt_pool):
            ar, gr, wr = evaluate_pair(
                env_id, adv, agt, n_episodes=n_episodes, num_envs=num_envs,
                max_cycles=max_cycles, continuous_actions=continuous_actions,
                seed=seed + i * 1000 + j,
            )
            adv_mat[i, j] = ar
            agt_mat[i, j] = gr
            win_mat[i, j] = wr
            if verbose:
                print(f"  adv[{i}] vs agt[{j}]: adv_R={ar:+.2f} agt_R={gr:+.2f} adv_winrate={wr:.2f}")
    return CrossPlayResult(adv_mat, agt_mat, win_mat, n_episodes)


# ---------------------------------------------------------------------------
# Cycling / transitivity diagnostics from a (square or rectangular) win matrix
# ---------------------------------------------------------------------------

def transitivity_score(win_matrix: np.ndarray, threshold: float = 0.5) -> float:
    """For an Nadv x Nagt win matrix, build a binary dominance graph between
    *adversary checkpoints* by treating the rows as their score-vectors against
    a fixed agent pool. adv_i 'dominates' adv_k if adv_i wins more often than
    adv_k against every agent. Transitivity = fraction of (i, j, k) ordered
    triples (i!=j!=k) for which: i dominates j AND j dominates k => i dominates k.

    Higher = less cycling. 1.0 means a total order (no rock-paper-scissors).
    """
    N = win_matrix.shape[0]
    if N < 3:
        return 1.0
    # i dominates k iff win_matrix[i] >= win_matrix[k] elementwise AND strictly > in at least one
    dominates = np.zeros((N, N), dtype=bool)
    for i in range(N):
        for k in range(N):
            if i == k:
                continue
            ge = win_matrix[i] >= win_matrix[k] - 1e-6
            gt = win_matrix[i] > win_matrix[k] + 1e-6
            dominates[i, k] = bool(ge.all() and gt.any())
    triples = 0
    transitive = 0
    for i in range(N):
        for j in range(N):
            if i == j or not dominates[i, j]:
                continue
            for k in range(N):
                if k == i or k == j or not dominates[j, k]:
                    continue
                triples += 1
                if dominates[i, k]:
                    transitive += 1
    return transitive / triples if triples > 0 else 1.0
