"""
Regime-aware MADDPG trainer (vanilla / FSP / PFSP).

Off-policy analogue of `src.algos.ippo_regime` and `src.algos.mappo_regime`.
Because MADDPG decouples rollout from learning (replay buffer), the
alternating logic is expressed in *env-step phases* rather than gradient
iterations:

- Every `alternating_interval_env_steps` steps we swap the active (learner)
  team. During a phase, the active team's actor is used with exploration
  noise; the opponent team's actions come from a frozen snapshot from its
  archive.
- Every `snapshot_interval_phases` phases (of being the learner), the active
  team's current actor is added to its archive.
- All transitions (active + opponent) go into the shared replay buffer.
- The gradient step updates only the active team's actor + critic + targets;
  the opponent team's nets are left frozen until its turn.

Action representations are unchanged from `src.algos.maddpg`: deterministic
sigmoid actor -> [0,1]^act_dim; centralised Q(state, joint_action) with
one critic per team. Snapshots store only the actor state_dict.
"""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter

from src.algos.common.networks import DeterministicActor
from src.algos.maddpg import (
    MADDPGConfig,
    MultiAgentReplayBuffer,
    TeamLearnerMADDPG,
    _build_global_state_np,
    _flatten_team_dict,
    _global_act_dim,
    _global_state_dim,
)
from src.envs.mpe import MPEParallelVec, make_mpe_env
from src.regimes.archive import PolicyArchive


@dataclass
class MADDPGRegimeConfig(MADDPGConfig):
    regime: str = "vanilla"
    alternating_interval_env_steps: int = 2_000   # swap active team this often
    snapshot_interval_phases: int = 5             # snapshot after this many of own phases
    archive_size: int = 20
    run_name: str = field(default_factory=lambda: f"maddpg_regime_{int(time.time())}")


@torch.no_grad()
def _act_frozen_actor(actor: nn.Module, obs_np: np.ndarray,
                      noise_scale: float, rng: np.random.Generator) -> np.ndarray:
    """Frozen opponent acts deterministically (no noise by default)."""
    N, K, _ = obs_np.shape
    obs = torch.as_tensor(obs_np, dtype=torch.float32).reshape(N * K, -1)
    a = actor(obs).cpu().numpy().reshape(N, K, -1)
    if noise_scale > 0:
        a = a + rng.normal(0, noise_scale, size=a.shape).astype(np.float32)
    return np.clip(a, 0.0, 1.0)


def _update_one_team(
    team_name: str, learner: TeamLearnerMADDPG,
    all_learners: dict[str, TeamLearnerMADDPG],
    batch: dict, vec_teams: dict, cfg: MADDPGRegimeConfig,
) -> dict[str, float]:
    """Run one gradient step of the active team's critic + actor."""
    B = batch["dones"].shape[0]
    state = _flatten_team_dict(batch["obs"], vec_teams, dim_per_agent=0)
    next_state = _flatten_team_dict(batch["next_obs"], vec_teams, dim_per_agent=0)
    joint_actions = _flatten_team_dict(batch["actions"], vec_teams, dim_per_agent=0)

    # target joint actions — use each team's TARGET actor
    with torch.no_grad():
        next_actions = {}
        for n, lrn in all_learners.items():
            nobs = batch["next_obs"][n]
            K = nobs.shape[1]
            next_actions[n] = lrn.actor_target(nobs.reshape(B * K, -1)).reshape(B, K, -1)
        next_joint = _flatten_team_dict(next_actions, vec_teams, dim_per_agent=0)

    team_reward = batch["rewards"][team_name].mean(dim=-1)
    with torch.no_grad():
        target_q = learner.critic_target(next_state, next_joint)
        y = team_reward + cfg.gamma * (1 - batch["dones"]) * target_q

    q = learner.critic(state, joint_actions)
    critic_loss = ((q - y) ** 2).mean()
    learner.critic_optim.zero_grad()
    critic_loss.backward()
    nn.utils.clip_grad_norm_(learner.critic.parameters(), 1.0)
    learner.critic_optim.step()

    # actor update
    obs_team = batch["obs"][team_name]
    K = obs_team.shape[1]
    a_team = learner.actor(obs_team.reshape(B * K, -1)).reshape(B, K, -1)
    actions_for_actor = dict(batch["actions"])
    actions_for_actor[team_name] = a_team
    joint_for_actor = _flatten_team_dict(actions_for_actor, vec_teams, dim_per_agent=0)
    actor_loss = -learner.critic(state, joint_for_actor).mean()
    learner.actor_optim.zero_grad()
    actor_loss.backward()
    nn.utils.clip_grad_norm_(learner.actor.parameters(), 1.0)
    learner.actor_optim.step()

    learner.soft_update()
    return {
        "critic_loss": critic_loss.item(),
        "actor_loss": actor_loss.item(),
        "q_mean": q.mean().item(),
    }


def train_maddpg_regime(cfg: MADDPGRegimeConfig) -> Path:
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
        env_factory=lambda: make_mpe_env(cfg.env_id, max_cycles=cfg.max_cycles,
                                         continuous_actions=True),
        num_envs=cfg.num_envs, seed=cfg.seed,
    )
    state_dim = _global_state_dim(vec.teams)
    total_act_dim = _global_act_dim(vec.teams)
    learners: dict[str, TeamLearnerMADDPG] = {
        n: TeamLearnerMADDPG(s, state_dim, total_act_dim, cfg, device)
        for n, s in vec.teams.items()
    }
    archives: dict[str, PolicyArchive] = {
        n: PolicyArchive(regime=cfg.regime, max_size=cfg.archive_size) for n in vec.teams
    }
    for n, lrn in learners.items():
        archives[n].add(lrn.actor.state_dict())

    # frozen "opponent" copies, one per team
    opponent_actors: dict[str, nn.Module] = {
        n: copy.deepcopy(lrn.actor).to(device) for n, lrn in learners.items()
    }
    for net in opponent_actors.values():
        for p in net.parameters():
            p.requires_grad = False

    buf = MultiAgentReplayBuffer(cfg.buffer_size, vec.teams, state_dim, device)
    obs_by_team = vec.reset()
    team_names = sorted(vec.teams.keys())
    is_alternating = cfg.regime in ("fsp", "pfsp")

    current_learner = team_names[0] if is_alternating else None
    env_steps_in_phase = 0
    phases_count = {n: 0 for n in team_names}

    # load initial opponent snapshots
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
        # phase swap
        if is_alternating and env_steps_in_phase >= cfg.alternating_interval_env_steps:
            phases_count[current_learner] += 1
            if phases_count[current_learner] % cfg.snapshot_interval_phases == 0:
                archives[current_learner].add(learners[current_learner].actor.state_dict())
            # swap
            idx = (team_names.index(current_learner) + 1) % len(team_names)
            current_learner = team_names[idx]
            # reload opponent snapshot(s)
            for n in team_names:
                if n == current_learner:
                    continue
                snap = archives[n].sample(rng)
                if snap is not None:
                    opponent_actors[n].load_state_dict(snap)
            env_steps_in_phase = 0

        # act
        actions_by_team: dict[str, np.ndarray] = {}
        for name, lrn in learners.items():
            if is_alternating and name != current_learner:
                actions_by_team[name] = _act_frozen_actor(opponent_actors[name],
                                                           obs_by_team[name], 0.0, rng)
            else:
                actions_by_team[name] = lrn.act(obs_by_team[name], cfg.exploration_noise, rng)

        next_obs_by_team, rewards_by_team, dones, infos = vec.step(actions_by_team)
        dones_f = dones.astype(np.float32)
        buf.add_batch(obs_by_team, actions_by_team, rewards_by_team, next_obs_by_team, dones_f)
        global_step += cfg.num_envs
        env_steps_in_phase += cfg.num_envs

        for info in infos:
            if info and "final_info" in info:
                ep = info["final_info"]["episode"]
                for team_name, r in ep["team_return"].items():
                    ep_return_buffer[team_name].append(r)

        obs_by_team = next_obs_by_team

        # learn
        if buf.size >= cfg.learning_starts and (global_step // cfg.num_envs) % (cfg.train_freq // cfg.num_envs or 1) == 0:
            update_metrics: dict[str, dict[str, float]] = {n: {} for n in learners}
            for _ in range(cfg.gradient_steps):
                batch = buf.sample(cfg.batch_size)
                if is_alternating:
                    update_metrics[current_learner] = _update_one_team(
                        current_learner, learners[current_learner], learners,
                        batch, vec.teams, cfg,
                    )
                else:
                    for n, lrn in learners.items():
                        update_metrics[n] = _update_one_team(n, lrn, learners, batch, vec.teams, cfg)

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
                        tail = ep_return_buffer[n][-50:]
                        writer.add_scalar(f"charts/{n}/episodic_return", float(np.mean(tail)), global_step)
                tag_learner = f"learner={current_learner}" if is_alternating else "vanilla"
                print(
                    f"[step {global_step}/{cfg.total_timesteps}] SPS={sps} buf={buf.size} {tag_learner}  "
                    + "  ".join(
                        f"{n}: R={np.mean(ep_return_buffer[n][-50:]):.2f} arc={len(archives[n])}"
                        if ep_return_buffer[n] else f"{n}: R=-- arc={len(archives[n])}"
                        for n in team_names
                    )
                )

    for name, lrn in learners.items():
        torch.save(
            {"actor": lrn.actor.state_dict(), "critic": lrn.critic.state_dict(),
             "actor_target": lrn.actor_target.state_dict(),
             "critic_target": lrn.critic_target.state_dict()},
            run_dir / f"policy_{name}.pt",
        )
        torch.save(
            {"snapshots": archives[name].snapshots, "win_rates": archives[name].win_rates},
            run_dir / f"archive_{name}.pt",
        )
    vec.close()
    writer.close()
    return run_dir
