"""
MATD3 — Multi-Agent Twin-Delayed DDPG with regime support (Fujimoto et al. 2018,
Ackermann et al. 2019). Off-policy, continuous-action.

Differences from MADDPG:
- Twin centralised critics; target Q is min(Q1', Q2') for clipped double-Q.
- Target policy smoothing: gaussian noise added to target actions (clipped).
- Delayed actor + soft-target updates: actor and targets only update every
  `policy_delay` critic updates.

Regime semantics (vanilla / fsp / pfsp) are identical to MADDPG_regime.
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

from src.algos.common.networks import DeterministicActor, TwinMACritic
from src.algos.maddpg import (
    MADDPGConfig,
    MultiAgentReplayBuffer,
    _flatten_team_dict,
    _global_act_dim,
    _global_state_dim,
)
from src.envs.mpe import MPEParallelVec, TeamSpec, make_mpe_env
from src.regimes.archive import PolicyArchive


@dataclass
class MATD3RegimeConfig(MADDPGConfig):
    regime: str = "vanilla"
    alternating_interval_env_steps: int = 2_000
    snapshot_interval_phases: int = 5
    archive_size: int = 20
    policy_delay: int = 2                      # actor update every K critic updates
    target_noise: float = 0.2                  # std of smoothing noise
    target_noise_clip: float = 0.5             # clip range for smoothing noise
    run_name: str = field(default_factory=lambda: f"matd3_regime_{int(time.time())}")


class TeamLearnerMATD3:
    def __init__(self, spec: TeamSpec, state_dim: int, total_act_dim: int,
                 cfg: MATD3RegimeConfig, device: torch.device):
        self.spec = spec
        self.cfg = cfg
        self.device = device
        self.K = len(spec.agents)
        self.actor = DeterministicActor(spec.obs_dim, spec.act_dim, hidden=cfg.hidden).to(device)
        self.critic = TwinMACritic(state_dim, total_act_dim, hidden=cfg.hidden).to(device)
        self.actor_target = copy.deepcopy(self.actor).to(device)
        self.critic_target = copy.deepcopy(self.critic).to(device)
        for p in self.actor_target.parameters(): p.requires_grad = False
        for p in self.critic_target.parameters(): p.requires_grad = False
        self.actor_optim = optim.Adam(self.actor.parameters(), lr=cfg.actor_lr)
        self.critic_optim = optim.Adam(self.critic.parameters(), lr=cfg.critic_lr)

    @torch.no_grad()
    def act(self, obs_np, noise_scale, rng):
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


@torch.no_grad()
def _act_frozen(actor, obs_np, noise_scale, rng):
    N, K, _ = obs_np.shape
    obs = torch.as_tensor(obs_np, dtype=torch.float32).reshape(N * K, -1)
    a = actor(obs).cpu().numpy().reshape(N, K, -1)
    if noise_scale > 0:
        a = a + rng.normal(0, noise_scale, size=a.shape).astype(np.float32)
    return np.clip(a, 0.0, 1.0)


def _td3_critic_target(learners, batch, vec_teams, cfg, learner):
    """Clipped double-Q target with target-policy smoothing."""
    B = batch["dones"].shape[0]
    next_state = _flatten_team_dict(batch["next_obs"], vec_teams, dim_per_agent=0)
    with torch.no_grad():
        next_actions = {}
        for n, lrn in learners.items():
            nobs = batch["next_obs"][n]
            K = nobs.shape[1]
            a = lrn.actor_target(nobs.reshape(B * K, -1)).reshape(B, K, -1)
            noise = torch.randn_like(a) * cfg.target_noise
            noise = noise.clamp(-cfg.target_noise_clip, cfg.target_noise_clip)
            next_actions[n] = (a + noise).clamp(0.0, 1.0)
        next_joint = _flatten_team_dict(next_actions, vec_teams, dim_per_agent=0)
        q1, q2 = learner.critic_target(next_state, next_joint)
        target_q = torch.min(q1, q2)
        team_reward = batch["rewards"][learner.spec.name].mean(dim=-1)
        y = team_reward + cfg.gamma * (1 - batch["dones"]) * target_q
    return y


def _update_one_team_td3(team_name, learner, all_learners, batch, vec_teams,
                          cfg, step_counter):
    B = batch["dones"].shape[0]
    state = _flatten_team_dict(batch["obs"], vec_teams, dim_per_agent=0)
    joint = _flatten_team_dict(batch["actions"], vec_teams, dim_per_agent=0)

    y = _td3_critic_target(all_learners, batch, vec_teams, cfg, learner)
    q1, q2 = learner.critic(state, joint)
    critic_loss = ((q1 - y) ** 2).mean() + ((q2 - y) ** 2).mean()
    learner.critic_optim.zero_grad()
    critic_loss.backward()
    nn.utils.clip_grad_norm_(learner.critic.parameters(), 1.0)
    learner.critic_optim.step()

    metrics = {"critic_loss": critic_loss.item(),
               "q1_mean": q1.mean().item(), "q2_mean": q2.mean().item()}

    # delayed actor + target update
    if step_counter % cfg.policy_delay == 0:
        obs_team = batch["obs"][team_name]
        K = obs_team.shape[1]
        a_team = learner.actor(obs_team.reshape(B * K, -1)).reshape(B, K, -1)
        actions_for_actor = dict(batch["actions"])
        actions_for_actor[team_name] = a_team
        joint_for_actor = _flatten_team_dict(actions_for_actor, vec_teams, dim_per_agent=0)
        actor_loss = -learner.critic.q1_only(state, joint_for_actor).mean()
        learner.actor_optim.zero_grad()
        actor_loss.backward()
        nn.utils.clip_grad_norm_(learner.actor.parameters(), 1.0)
        learner.actor_optim.step()
        learner.soft_update()
        metrics["actor_loss"] = actor_loss.item()
    return metrics


def train_matd3_regime(cfg: MATD3RegimeConfig) -> Path:
    run_dir = Path(cfg.log_dir) / cfg.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(run_dir / "tb")
    writer.add_text("config",
                    "|param|value|\n|-|-|\n" + "\n".join(f"|{k}|{v}|" for k, v in vars(cfg).items()))
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    device = torch.device(cfg.device)
    rng = np.random.default_rng(cfg.seed)

    vec = MPEParallelVec(
        env_factory=lambda: make_mpe_env(cfg.env_id, max_cycles=cfg.max_cycles, continuous_actions=True),
        num_envs=cfg.num_envs, seed=cfg.seed,
    )
    state_dim = _global_state_dim(vec.teams)
    total_act_dim = _global_act_dim(vec.teams)
    learners = {n: TeamLearnerMATD3(s, state_dim, total_act_dim, cfg, device)
                for n, s in vec.teams.items()}
    archives = {n: PolicyArchive(regime=cfg.regime, max_size=cfg.archive_size) for n in vec.teams}
    for n, lrn in learners.items():
        archives[n].add(lrn.actor.state_dict())

    opponent_actors = {n: copy.deepcopy(lrn.actor).to(device) for n, lrn in learners.items()}
    for net in opponent_actors.values():
        for p in net.parameters():
            p.requires_grad = False

    buf = MultiAgentReplayBuffer(cfg.buffer_size, vec.teams, state_dim, device)
    obs_by_team = vec.reset()
    team_names = sorted(vec.teams.keys())
    is_alternating = cfg.regime in ("fsp", "pfsp") and len(team_names) > 1

    current_learner = team_names[0] if is_alternating else None
    env_steps_in_phase = 0
    phases_count = {n: 0 for n in team_names}

    if is_alternating:
        for n in team_names:
            if n == current_learner:
                continue
            snap = archives[n].sample(rng)
            if snap is not None:
                opponent_actors[n].load_state_dict(snap)

    global_step = 0
    crit_step = 0
    start_time = time.time()
    last_log_step = 0
    ep_return_buffer = {t: [] for t in vec.teams}

    while global_step < cfg.total_timesteps:
        if is_alternating and env_steps_in_phase >= cfg.alternating_interval_env_steps:
            phases_count[current_learner] += 1
            if phases_count[current_learner] % cfg.snapshot_interval_phases == 0:
                archives[current_learner].add(learners[current_learner].actor.state_dict())
            idx = (team_names.index(current_learner) + 1) % len(team_names)
            current_learner = team_names[idx]
            for n in team_names:
                if n == current_learner:
                    continue
                snap = archives[n].sample(rng)
                if snap is not None:
                    opponent_actors[n].load_state_dict(snap)
            env_steps_in_phase = 0

        actions_by_team = {}
        for name, lrn in learners.items():
            if is_alternating and name != current_learner:
                actions_by_team[name] = _act_frozen(opponent_actors[name],
                                                     obs_by_team[name], 0.0, rng)
            else:
                actions_by_team[name] = lrn.act(obs_by_team[name], cfg.exploration_noise, rng)

        next_obs_by_team, rewards_by_team, dones, infos = vec.step(actions_by_team)
        buf.add_batch(obs_by_team, actions_by_team, rewards_by_team, next_obs_by_team,
                      dones.astype(np.float32))
        global_step += cfg.num_envs
        env_steps_in_phase += cfg.num_envs
        for info in infos:
            if info and "final_info" in info:
                for tn, r in info["final_info"]["episode"]["team_return"].items():
                    ep_return_buffer[tn].append(r)
        obs_by_team = next_obs_by_team

        if buf.size >= cfg.learning_starts and (global_step // cfg.num_envs) % (cfg.train_freq // cfg.num_envs or 1) == 0:
            update_metrics = {n: {} for n in learners}
            for _ in range(cfg.gradient_steps):
                crit_step += 1
                batch = buf.sample(cfg.batch_size)
                if is_alternating:
                    update_metrics[current_learner] = _update_one_team_td3(
                        current_learner, learners[current_learner], learners,
                        batch, vec.teams, cfg, crit_step,
                    )
                else:
                    for n, lrn in learners.items():
                        update_metrics[n] = _update_one_team_td3(
                            n, lrn, learners, batch, vec.teams, cfg, crit_step)

            if global_step - last_log_step >= cfg.log_interval_env_steps:
                last_log_step = global_step
                sps = int(global_step / (time.time() - start_time))
                writer.add_scalar("charts/SPS", sps, global_step)
                writer.add_scalar("charts/buffer_size", buf.size, global_step)
                if is_alternating:
                    writer.add_scalar("charts/current_learner_idx",
                                      team_names.index(current_learner), global_step)
                for n, m in update_metrics.items():
                    for k, v in m.items():
                        writer.add_scalar(f"losses/{n}/{k}", v, global_step)
                    writer.add_scalar(f"charts/{n}/archive_size", len(archives[n]), global_step)
                    if ep_return_buffer[n]:
                        writer.add_scalar(f"charts/{n}/episodic_return",
                                          float(np.mean(ep_return_buffer[n][-50:])), global_step)
                tag = f"learner={current_learner}" if is_alternating else "vanilla"
                print(f"[step {global_step}/{cfg.total_timesteps}] SPS={sps} buf={buf.size} {tag}  "
                      + "  ".join(f"{n}: R={np.mean(ep_return_buffer[n][-50:]):.2f}"
                                  if ep_return_buffer[n] else f"{n}: R=--" for n in team_names))

    for name, lrn in learners.items():
        torch.save({"actor": lrn.actor.state_dict(), "critic": lrn.critic.state_dict(),
                    "actor_target": lrn.actor_target.state_dict(),
                    "critic_target": lrn.critic_target.state_dict()},
                   run_dir / f"policy_{name}.pt")
        torch.save({"snapshots": archives[name].snapshots,
                    "win_rates": archives[name].win_rates},
                   run_dir / f"archive_{name}.pt")
    vec.close()
    writer.close()
    return run_dir
