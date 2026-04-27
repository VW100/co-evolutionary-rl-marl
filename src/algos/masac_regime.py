"""
MASAC — Multi-Agent Soft Actor-Critic with regime support (Haarnoja et al. 2018).
Off-policy, continuous-action, entropy-regularised.

Differences from MATD3:
- Stochastic squashed-Gaussian actor; entropy term in critic target.
- No target policy smoothing (entropy already provides exploration).
- Soft Q targets: y = r + gamma * (min Q'(s', a') - alpha * log_pi(a'|s')).
- Fixed entropy coefficient `alpha` (we omit auto-tuning to keep the
  algorithm small; alpha is a knob that doesn't affect the regime story).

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

from src.algos.common.networks import SquashedGaussianActor, TwinMACritic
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
class MASACRegimeConfig(MADDPGConfig):
    regime: str = "vanilla"
    alternating_interval_env_steps: int = 2_000
    snapshot_interval_phases: int = 5
    archive_size: int = 20
    alpha: float = 0.05                       # entropy coefficient (fixed)
    run_name: str = field(default_factory=lambda: f"masac_regime_{int(time.time())}")


class TeamLearnerMASAC:
    def __init__(self, spec: TeamSpec, state_dim: int, total_act_dim: int,
                 cfg: MASACRegimeConfig, device: torch.device):
        self.spec = spec
        self.cfg = cfg
        self.device = device
        self.K = len(spec.agents)
        self.actor = SquashedGaussianActor(spec.obs_dim, spec.act_dim, hidden=cfg.hidden).to(device)
        self.critic = TwinMACritic(state_dim, total_act_dim, hidden=cfg.hidden).to(device)
        self.critic_target = copy.deepcopy(self.critic).to(device)
        for p in self.critic_target.parameters():
            p.requires_grad = False
        self.actor_optim = optim.Adam(self.actor.parameters(), lr=cfg.actor_lr)
        self.critic_optim = optim.Adam(self.critic.parameters(), lr=cfg.critic_lr)

    @torch.no_grad()
    def act(self, obs_np, deterministic=False):
        N, K, D = obs_np.shape
        obs = torch.as_tensor(obs_np, dtype=torch.float32, device=self.device).reshape(N * K, D)
        if deterministic:
            a = self.actor.act_deterministic(obs)
        else:
            a, _ = self.actor(obs)
        return a.cpu().numpy().reshape(N, K, -1)

    def soft_update(self):
        with torch.no_grad():
            for p, tp in zip(self.critic.parameters(), self.critic_target.parameters()):
                tp.mul_(1 - self.cfg.tau).add_(self.cfg.tau * p)


@torch.no_grad()
def _act_frozen(actor, obs_np, deterministic=True):
    N, K, _ = obs_np.shape
    obs = torch.as_tensor(obs_np, dtype=torch.float32).reshape(N * K, -1)
    if deterministic:
        a = actor.act_deterministic(obs)
    else:
        a, _ = actor(obs)
    return a.cpu().numpy().reshape(N, K, -1)


def _update_one_team_sac(team_name, learner, all_learners, batch, vec_teams, cfg):
    B = batch["dones"].shape[0]
    state = _flatten_team_dict(batch["obs"], vec_teams, dim_per_agent=0)
    next_state = _flatten_team_dict(batch["next_obs"], vec_teams, dim_per_agent=0)
    joint = _flatten_team_dict(batch["actions"], vec_teams, dim_per_agent=0)

    with torch.no_grad():
        next_actions = {}
        next_logprobs_active = None
        for n, lrn in all_learners.items():
            nobs = batch["next_obs"][n]
            K = nobs.shape[1]
            a_flat, lp_flat = lrn.actor(nobs.reshape(B * K, -1))
            next_actions[n] = a_flat.reshape(B, K, -1)
            if n == team_name:
                # team-mean log-prob
                next_logprobs_active = lp_flat.reshape(B, K).mean(dim=-1)
        next_joint = _flatten_team_dict(next_actions, vec_teams, dim_per_agent=0)
        q1_t, q2_t = learner.critic_target(next_state, next_joint)
        target_q = torch.min(q1_t, q2_t) - cfg.alpha * next_logprobs_active
        team_reward = batch["rewards"][team_name].mean(dim=-1)
        y = team_reward + cfg.gamma * (1 - batch["dones"]) * target_q

    q1, q2 = learner.critic(state, joint)
    critic_loss = ((q1 - y) ** 2).mean() + ((q2 - y) ** 2).mean()
    learner.critic_optim.zero_grad()
    critic_loss.backward()
    nn.utils.clip_grad_norm_(learner.critic.parameters(), 1.0)
    learner.critic_optim.step()

    # actor: max E[Q - alpha * log pi]
    obs_team = batch["obs"][team_name]
    K = obs_team.shape[1]
    a_flat, lp_flat = learner.actor(obs_team.reshape(B * K, -1))
    a_team = a_flat.reshape(B, K, -1)
    lp_team = lp_flat.reshape(B, K).mean(dim=-1)
    actions_for_actor = dict(batch["actions"])
    actions_for_actor[team_name] = a_team
    joint_for_actor = _flatten_team_dict(actions_for_actor, vec_teams, dim_per_agent=0)
    q1_pi = learner.critic.q1_only(state, joint_for_actor)
    actor_loss = (cfg.alpha * lp_team - q1_pi).mean()
    learner.actor_optim.zero_grad()
    actor_loss.backward()
    nn.utils.clip_grad_norm_(learner.actor.parameters(), 1.0)
    learner.actor_optim.step()
    learner.soft_update()
    return {"critic_loss": critic_loss.item(), "actor_loss": actor_loss.item(),
            "entropy": -lp_team.mean().item(), "q1_mean": q1.mean().item()}


def train_masac_regime(cfg: MASACRegimeConfig) -> Path:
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
    learners = {n: TeamLearnerMASAC(s, state_dim, total_act_dim, cfg, device)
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
                                                     obs_by_team[name], deterministic=True)
            else:
                actions_by_team[name] = lrn.act(obs_by_team[name], deterministic=False)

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
                batch = buf.sample(cfg.batch_size)
                if is_alternating:
                    update_metrics[current_learner] = _update_one_team_sac(
                        current_learner, learners[current_learner], learners,
                        batch, vec.teams, cfg)
                else:
                    for n, lrn in learners.items():
                        update_metrics[n] = _update_one_team_sac(n, lrn, learners, batch, vec.teams, cfg)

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
                    "critic_target": lrn.critic_target.state_dict()},
                   run_dir / f"policy_{name}.pt")
        torch.save({"snapshots": archives[name].snapshots,
                    "win_rates": archives[name].win_rates},
                   run_dir / f"archive_{name}.pt")
    vec.close()
    writer.close()
    return run_dir
