"""
MADDPG — Multi-Agent Deep Deterministic Policy Gradient (Lowe et al. 2017).

Continuous-action only. CTDE: per-team parameter-shared deterministic actor
takes local obs -> action in [0,1]^act_dim (sigmoid); per-team centralised
critic takes the *global state* + *joint action across all teams* -> Q.
Target networks updated via Polyak averaging (soft update, tau).

Replay buffer stores per-step transitions across all parallel envs:
  obs_by_team[t]      : (capacity, K_t, obs_dim_t)
  actions_by_team[t]  : (capacity, K_t, act_dim_t)
  rewards_by_team[t]  : (capacity, K_t)
  next_obs_by_team[t] : (capacity, K_t, obs_dim_t)
  dones               : (capacity,)

For action selection during rollout we add Gaussian exploration noise to the
deterministic actor output, then clip to [0, 1].

This file is intentionally self-contained (single-file algorithm, CleanRL
convention) so it's readable end-to-end.
"""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter

from src.algos.common.networks import DeterministicActor, MACritic
from src.envs.mpe import MPEParallelVec, TeamSpec, make_mpe_env


@dataclass
class MADDPGConfig:
    env_id: str = "simple_tag_v3"
    total_timesteps: int = 1_000_000
    actor_lr: float = 1e-4
    critic_lr: float = 1e-3
    gamma: float = 0.95          # MADDPG paper value for MPE
    tau: float = 0.01            # soft target update rate
    buffer_size: int = 200_000   # CPU-friendly cap
    batch_size: int = 256
    learning_starts: int = 5_000
    train_freq: int = 100        # gradient updates every train_freq env steps
    gradient_steps: int = 4      # per training round
    exploration_noise: float = 0.1
    num_envs: int = 4
    hidden: int = 64
    max_cycles: int = 25
    seed: int = 1
    log_interval_env_steps: int = 5_000
    run_name: str = field(default_factory=lambda: f"maddpg_{int(time.time())}")
    log_dir: str = "experiments"
    device: str = "cpu"


class MultiAgentReplayBuffer:
    """Stores (obs_by_team, actions_by_team, rewards_by_team, next_obs_by_team, done)."""

    def __init__(self, capacity: int, teams: dict[str, TeamSpec], state_dim: int, device: torch.device):
        self.capacity = capacity
        self.teams = teams
        self.device = device
        self.obs = {t.name: np.zeros((capacity, len(t.agents), t.obs_dim), dtype=np.float32) for t in teams.values()}
        self.actions = {t.name: np.zeros((capacity, len(t.agents), t.act_dim), dtype=np.float32) for t in teams.values()}
        self.rewards = {t.name: np.zeros((capacity, len(t.agents)), dtype=np.float32) for t in teams.values()}
        self.next_obs = {t.name: np.zeros((capacity, len(t.agents), t.obs_dim), dtype=np.float32) for t in teams.values()}
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def add_batch(self, obs_by_team: dict, actions_by_team: dict,
                  rewards_by_team: dict, next_obs_by_team: dict, dones: np.ndarray) -> None:
        N = dones.shape[0]
        for i in range(N):
            for t in self.teams.values():
                self.obs[t.name][self.ptr] = obs_by_team[t.name][i]
                self.actions[t.name][self.ptr] = actions_by_team[t.name][i]
                self.rewards[t.name][self.ptr] = rewards_by_team[t.name][i]
                self.next_obs[t.name][self.ptr] = next_obs_by_team[t.name][i]
            self.dones[self.ptr] = dones[i]
            self.ptr = (self.ptr + 1) % self.capacity
            self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> dict:
        idx = np.random.randint(0, self.size, size=batch_size)
        out = {
            "obs": {t: torch.as_tensor(self.obs[t][idx], device=self.device) for t in self.obs},
            "actions": {t: torch.as_tensor(self.actions[t][idx], device=self.device) for t in self.actions},
            "rewards": {t: torch.as_tensor(self.rewards[t][idx], device=self.device) for t in self.rewards},
            "next_obs": {t: torch.as_tensor(self.next_obs[t][idx], device=self.device) for t in self.next_obs},
            "dones": torch.as_tensor(self.dones[idx], device=self.device),
        }
        return out


def _global_state_dim(teams: dict[str, TeamSpec]) -> int:
    return sum(t.obs_dim * len(t.agents) for t in teams.values())


def _global_act_dim(teams: dict[str, TeamSpec]) -> int:
    return sum(t.act_dim * len(t.agents) for t in teams.values())


def _flatten_team_dict(d: dict[str, torch.Tensor], teams: dict[str, TeamSpec], dim_per_agent: int) -> torch.Tensor:
    """Concat sorted-team-name tensors of shape (B, K, dim) into (B, total_dim)."""
    parts = []
    for name in sorted(teams):
        t = d[name]  # (B, K, dim)
        parts.append(t.reshape(t.shape[0], -1))
    return torch.cat(parts, dim=-1)


def _build_global_state_np(obs_by_team: dict[str, np.ndarray]) -> np.ndarray:
    parts = []
    for name in sorted(obs_by_team):
        arr = obs_by_team[name]
        parts.append(arr.reshape(arr.shape[0], -1))
    return np.concatenate(parts, axis=1)


class TeamLearnerMADDPG:
    """Owns one shared actor + critic (and their targets) for a team."""

    def __init__(self, spec: TeamSpec, state_dim: int, total_act_dim: int,
                 cfg: MADDPGConfig, device: torch.device):
        self.spec = spec
        self.cfg = cfg
        self.device = device
        self.K = len(spec.agents)
        self.actor = DeterministicActor(spec.obs_dim, spec.act_dim, hidden=cfg.hidden).to(device)
        self.critic = MACritic(state_dim, total_act_dim, hidden=cfg.hidden).to(device)
        self.actor_target = copy.deepcopy(self.actor).to(device)
        self.critic_target = copy.deepcopy(self.critic).to(device)
        for p in self.actor_target.parameters(): p.requires_grad = False
        for p in self.critic_target.parameters(): p.requires_grad = False
        self.actor_optim = optim.Adam(self.actor.parameters(), lr=cfg.actor_lr)
        self.critic_optim = optim.Adam(self.critic.parameters(), lr=cfg.critic_lr)

    @torch.no_grad()
    def act(self, obs_np: np.ndarray, noise_scale: float, rng: np.random.Generator) -> np.ndarray:
        """obs_np: (N, K, obs_dim) -> actions (N, K, act_dim) in [0,1]."""
        N, K, D = obs_np.shape
        obs = torch.as_tensor(obs_np, dtype=torch.float32, device=self.device).reshape(N * K, D)
        a = self.actor(obs).cpu().numpy().reshape(N, K, -1)
        if noise_scale > 0:
            a = a + rng.normal(0, noise_scale, size=a.shape).astype(np.float32)
        return np.clip(a, 0.0, 1.0)

    def soft_update(self):
        with torch.no_grad():
            for p, tp in zip(self.actor.parameters(), self.actor_target.parameters()):
                tp.mul_(1 - self.cfg.tau).add_(self.cfg.tau * p)
            for p, tp in zip(self.critic.parameters(), self.critic_target.parameters()):
                tp.mul_(1 - self.cfg.tau).add_(self.cfg.tau * p)


def train_maddpg(cfg: MADDPGConfig) -> Path:
    run_dir = Path(cfg.log_dir) / cfg.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(run_dir / "tb")
    writer.add_text(
        "config",
        "|param|value|\n|-|-|\n" + "\n".join(f"|{k}|{v}|" for k, v in vars(cfg).items()),
    )

    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    device = torch.device(cfg.device)
    rng = np.random.default_rng(cfg.seed)

    vec = MPEParallelVec(
        env_factory=lambda: make_mpe_env(cfg.env_id, max_cycles=cfg.max_cycles, continuous_actions=True),
        num_envs=cfg.num_envs,
        seed=cfg.seed,
    )
    state_dim = _global_state_dim(vec.teams)
    total_act_dim = _global_act_dim(vec.teams)
    learners: dict[str, TeamLearnerMADDPG] = {
        name: TeamLearnerMADDPG(spec, state_dim, total_act_dim, cfg, device)
        for name, spec in vec.teams.items()
    }
    buf = MultiAgentReplayBuffer(cfg.buffer_size, vec.teams, state_dim, device)

    obs_by_team = vec.reset()
    global_step = 0
    start_time = time.time()
    last_log_step = 0
    ep_return_buffer = {t: [] for t in vec.teams}

    while global_step < cfg.total_timesteps:
        # --- act ---
        actions_by_team: dict[str, np.ndarray] = {}
        for name, lrn in learners.items():
            actions_by_team[name] = lrn.act(obs_by_team[name], cfg.exploration_noise, rng)
        next_obs_by_team, rewards_by_team, dones, infos = vec.step(actions_by_team)
        dones_f = dones.astype(np.float32)
        buf.add_batch(obs_by_team, actions_by_team, rewards_by_team, next_obs_by_team, dones_f)
        global_step += cfg.num_envs

        for info in infos:
            if info and "final_info" in info:
                ep = info["final_info"]["episode"]
                for team_name, r in ep["team_return"].items():
                    ep_return_buffer[team_name].append(r)

        obs_by_team = next_obs_by_team

        # --- learn ---
        if buf.size >= cfg.learning_starts and (global_step // cfg.num_envs) % (cfg.train_freq // cfg.num_envs or 1) == 0:
            update_metrics: dict[str, dict[str, float]] = {n: {} for n in learners}
            for _ in range(cfg.gradient_steps):
                batch = buf.sample(cfg.batch_size)
                B = cfg.batch_size

                # Global state for critic input
                state = _flatten_team_dict(batch["obs"], vec.teams, dim_per_agent=0)         # (B, state_dim)
                next_state = _flatten_team_dict(batch["next_obs"], vec.teams, dim_per_agent=0)
                joint_actions = _flatten_team_dict(batch["actions"], vec.teams, dim_per_agent=0)  # (B, total_act_dim)

                # Target joint actions: each team's target actor on next_obs
                with torch.no_grad():
                    next_actions = {}
                    for name, lrn in learners.items():
                        nobs = batch["next_obs"][name]                                # (B, K, obs_dim)
                        K = nobs.shape[1]
                        a = lrn.actor_target(nobs.reshape(B * K, -1)).reshape(B, K, -1)
                        next_actions[name] = a
                    next_joint_actions = _flatten_team_dict(next_actions, vec.teams, dim_per_agent=0)

                for name, lrn in learners.items():
                    team_reward = batch["rewards"][name].mean(dim=-1)                 # (B,)
                    with torch.no_grad():
                        target_q = lrn.critic_target(next_state, next_joint_actions)
                        y = team_reward + cfg.gamma * (1 - batch["dones"]) * target_q

                    # critic update
                    q = lrn.critic(state, joint_actions)
                    critic_loss = ((q - y) ** 2).mean()
                    lrn.critic_optim.zero_grad()
                    critic_loss.backward()
                    nn.utils.clip_grad_norm_(lrn.critic.parameters(), 1.0)
                    lrn.critic_optim.step()

                    # actor update — replace this team's actions with current actor's output
                    obs_team = batch["obs"][name]                                     # (B, K, obs_dim)
                    K = obs_team.shape[1]
                    a_team = lrn.actor(obs_team.reshape(B * K, -1)).reshape(B, K, -1)
                    # rebuild joint actions with this team's contribution from the actor
                    actions_for_actor_update = dict(batch["actions"])
                    actions_for_actor_update[name] = a_team
                    joint_for_actor = _flatten_team_dict(actions_for_actor_update, vec.teams, dim_per_agent=0)
                    actor_loss = -lrn.critic(state, joint_for_actor).mean()
                    lrn.actor_optim.zero_grad()
                    actor_loss.backward()
                    nn.utils.clip_grad_norm_(lrn.actor.parameters(), 1.0)
                    lrn.actor_optim.step()

                    update_metrics[name]["critic_loss"] = critic_loss.item()
                    update_metrics[name]["actor_loss"] = actor_loss.item()
                    update_metrics[name]["q_mean"] = q.mean().item()

                # soft update of all target nets
                for lrn in learners.values():
                    lrn.soft_update()

            # log update metrics
            if global_step - last_log_step >= cfg.log_interval_env_steps:
                last_log_step = global_step
                sps = int(global_step / (time.time() - start_time))
                writer.add_scalar("charts/SPS", sps, global_step)
                writer.add_scalar("charts/buffer_size", buf.size, global_step)
                for name, m in update_metrics.items():
                    for k, v in m.items():
                        writer.add_scalar(f"losses/{name}/{k}", v, global_step)
                    if ep_return_buffer[name]:
                        tail = ep_return_buffer[name][-50:]
                        writer.add_scalar(f"charts/{name}/episodic_return", float(np.mean(tail)), global_step)
                print(
                    f"[step {global_step}/{cfg.total_timesteps}] SPS={sps} buf={buf.size}  "
                    + "  ".join(
                        f"{n}: R={np.mean(ep_return_buffer[n][-50:]):.2f}"
                        if ep_return_buffer[n] else f"{n}: R=--"
                        for n in learners
                    )
                )

    for name, lrn in learners.items():
        torch.save(
            {
                "actor": lrn.actor.state_dict(),
                "critic": lrn.critic.state_dict(),
                "actor_target": lrn.actor_target.state_dict(),
                "critic_target": lrn.critic_target.state_dict(),
            },
            run_dir / f"policy_{name}.pt",
        )
    vec.close()
    writer.close()
    return run_dir
