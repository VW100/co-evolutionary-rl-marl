"""
Regime-aware MAPPO trainer (vanilla / FSP / PFSP).

Mirror of `src.algos.ippo_regime` for the centralised-critic variant. Snapshots
store the actor only (the critic is unused when the snapshot acts as an
opponent — only actor outputs matter for the env step). The centralised critic
of the *current* learner is updated normally; the opponent team's centralised
critic is unused while it is in opponent role.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter

from src.algos.common.networks import ContinuousActor, DiscreteActor
from src.algos.mappo import (
    MAPPOConfig,
    TeamLearnerMAPPO,
    _build_global_state,
    _global_state_dim,
)
from src.envs.mpe import MPEParallelVec, make_mpe_env
from src.regimes.archive import PolicyArchive


@dataclass
class MAPPORegimeConfig(MAPPOConfig):
    regime: str = "vanilla"
    snapshot_interval: int = 10
    archive_size: int = 20
    win_rate_eval_episodes: int = 8
    win_rate_eval_interval: int = 20
    run_name: str = field(default_factory=lambda: f"mappo_regime_{int(time.time())}")


def _make_opponent_actor(spec, hidden: int, device: torch.device) -> nn.Module:
    if spec.is_discrete:
        net = DiscreteActor(spec.obs_dim, spec.act_dim, hidden=hidden).to(device)
    else:
        net = ContinuousActor(spec.obs_dim, spec.act_dim, hidden=hidden).to(device)
    for p in net.parameters():
        p.requires_grad = False
    return net


@torch.no_grad()
def _act_with_actor(net: nn.Module, obs_np: np.ndarray, is_discrete: bool, device: torch.device) -> np.ndarray:
    N, K, _ = obs_np.shape
    obs = torch.as_tensor(obs_np, dtype=torch.float32, device=device).reshape(N * K, -1)
    action, _, _ = net.get_action_and_logprob(obs)
    if is_discrete:
        return action.view(N, K).cpu().numpy()
    return action.view(N, K, -1).cpu().numpy()


def _evaluate_win_rate(
    vec: MPEParallelVec, learner_team_name: str, learner_actor: nn.Module,
    opponent_team_name: str, opponent_actor: nn.Module, n_episodes: int,
    device: torch.device,
) -> float:
    obs_by_team = vec.reset()
    learner_wins = 0
    total_eps = 0
    while total_eps < n_episodes:
        actions_by_team: dict[str, np.ndarray] = {}
        for name, spec in vec.teams.items():
            if name == learner_team_name:
                actions_by_team[name] = _act_with_actor(learner_actor, obs_by_team[name], spec.is_discrete, device)
            elif name == opponent_team_name:
                actions_by_team[name] = _act_with_actor(opponent_actor, obs_by_team[name], spec.is_discrete, device)
            else:
                if spec.is_discrete:
                    actions_by_team[name] = np.random.randint(0, spec.act_dim,
                                                              size=(vec.num_envs, len(spec.agents)))
                else:
                    actions_by_team[name] = np.random.uniform(0, 1,
                                                              size=(vec.num_envs, len(spec.agents),
                                                                    spec.act_dim)).astype(np.float32)
        next_obs, _, _, infos = vec.step(actions_by_team)
        for info in infos:
            if info and "final_info" in info:
                tr = info["final_info"]["episode"]["team_return"]
                if tr.get(learner_team_name, 0) > tr.get(opponent_team_name, 0):
                    learner_wins += 1
                total_eps += 1
                if total_eps >= n_episodes:
                    break
        obs_by_team = next_obs
    return learner_wins / max(1, total_eps)


def _rollout(
    cfg: MAPPORegimeConfig, vec: MPEParallelVec,
    learners: dict[str, TeamLearnerMAPPO], opponent_actors: dict[str, nn.Module],
    obs_by_team: dict[str, np.ndarray], state_np: np.ndarray, next_done: np.ndarray,
    ep_return_buffer: dict[str, list], learner_team: str | None, device: torch.device,
):
    for step in range(cfg.num_steps):
        actions_by_team: dict[str, np.ndarray] = {}
        step_logp: dict[str, torch.Tensor] = {}
        step_value: dict[str, torch.Tensor] = {}
        step_obs: dict[str, np.ndarray] = {}
        for name, lrn in learners.items():
            obs_np = obs_by_team[name]
            spec = lrn.spec
            if learner_team is None or name == learner_team:
                act, logp, val = lrn.act(obs_np, state_np)
                actions_by_team[name] = act
                step_logp[name] = logp
                step_value[name] = val
                step_obs[name] = obs_np
            else:
                actions_by_team[name] = _act_with_actor(opponent_actors[name], obs_np, spec.is_discrete, device)

        next_obs_by_team, rewards_by_team, dones, infos = vec.step(actions_by_team)
        dones_f = dones.astype(np.float32)

        for name, lrn in learners.items():
            if learner_team is None or name == learner_team:
                lrn.record(step, step_obs[name], state_np, actions_by_team[name],
                           step_logp[name], step_value[name],
                           rewards_by_team[name], dones_f)

        obs_by_team = next_obs_by_team
        state_np = _build_global_state(obs_by_team)
        next_done = dones_f
        for info in infos:
            if info and "final_info" in info:
                ep = info["final_info"]["episode"]
                for team_name, r in ep["team_return"].items():
                    ep_return_buffer[team_name].append(r)
    return obs_by_team, state_np, next_done


def train_mappo_regime(cfg: MAPPORegimeConfig) -> Path:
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
        env_factory=lambda: make_mpe_env(
            cfg.env_id, max_cycles=cfg.max_cycles, continuous_actions=cfg.continuous_actions
        ),
        num_envs=cfg.num_envs, seed=cfg.seed,
    )
    state_dim = _global_state_dim(vec.teams)
    learners: dict[str, TeamLearnerMAPPO] = {
        n: TeamLearnerMAPPO(s, state_dim, cfg, device) for n, s in vec.teams.items()
    }
    archives: dict[str, PolicyArchive] = {
        n: PolicyArchive(regime=cfg.regime, max_size=cfg.archive_size) for n in vec.teams
    }
    opponent_actors: dict[str, nn.Module] = {
        n: _make_opponent_actor(s, cfg.hidden, device) for n, s in vec.teams.items()
    }
    for n, lrn in learners.items():
        archives[n].add(lrn.actor.state_dict())

    obs_by_team = vec.reset()
    state_np = _build_global_state(obs_by_team)
    next_done = np.zeros(cfg.num_envs, dtype=np.float32)
    global_step = 0
    start_time = time.time()
    ep_return_buffer = {t: [] for t in vec.teams}
    team_names = sorted(vec.teams.keys())
    learner_iter_count: dict[str, int] = {n: 0 for n in team_names}

    is_alternating = cfg.regime in ("fsp", "pfsp")
    iters_target = cfg.num_iterations
    if is_alternating:
        iters_target *= len(team_names)

    for iteration in range(1, iters_target + 1):
        if cfg.anneal_lr:
            frac = 1.0 - (iteration - 1.0) / iters_target
            for lrn in learners.values():
                lrn.optim.param_groups[0]["lr"] = frac * cfg.learning_rate

        if not is_alternating:
            obs_by_team, state_np, next_done = _rollout(
                cfg, vec, learners, opponent_actors, obs_by_team, state_np, next_done,
                ep_return_buffer, learner_team=None, device=device,
            )
            global_step += cfg.num_envs * cfg.num_steps
            for n, lrn in learners.items():
                last_value = lrn.bootstrap_value(state_np)
                last_done = torch.as_tensor(next_done, dtype=torch.float32, device=device)
                adv, ret = lrn.compute_gae(last_value, last_done)
                lrn.update(adv, ret)
        else:
            learner_team = team_names[(iteration - 1) % len(team_names)]
            opponent_team = [n for n in team_names if n != learner_team][0]
            sampled = archives[opponent_team].sample(rng)
            if sampled is not None:
                opponent_actors[opponent_team].load_state_dict(sampled)
            obs_by_team, state_np, next_done = _rollout(
                cfg, vec, learners, opponent_actors, obs_by_team, state_np, next_done,
                ep_return_buffer, learner_team=learner_team, device=device,
            )
            global_step += cfg.num_envs * cfg.num_steps
            lrn = learners[learner_team]
            last_value = lrn.bootstrap_value(state_np)
            last_done = torch.as_tensor(next_done, dtype=torch.float32, device=device)
            adv, ret = lrn.compute_gae(last_value, last_done)
            lrn.update(adv, ret)
            learner_iter_count[learner_team] += 1
            if learner_iter_count[learner_team] % cfg.snapshot_interval == 0:
                archives[learner_team].add(lrn.actor.state_dict())
            if cfg.regime == "pfsp" and iteration % cfg.win_rate_eval_interval == 0:
                eval_actor = opponent_actors[opponent_team]
                cur = {k: v.clone() for k, v in eval_actor.state_dict().items()}
                for snap_idx, snap in enumerate(archives[opponent_team].snapshots):
                    eval_actor.load_state_dict(snap)
                    wr = _evaluate_win_rate(
                        vec, learner_team, learners[learner_team].actor,
                        opponent_team, eval_actor, cfg.win_rate_eval_episodes, device,
                    )
                    archives[opponent_team].update_win_rate(snap_idx, wr)
                eval_actor.load_state_dict(cur)
                obs_by_team = vec.reset()
                state_np = _build_global_state(obs_by_team)
                next_done = np.zeros(cfg.num_envs, dtype=np.float32)

        if iteration % cfg.log_interval_iters == 0 or iteration == iters_target:
            sps = int(global_step / (time.time() - start_time))
            writer.add_scalar("charts/SPS", sps, global_step)
            for name in team_names:
                writer.add_scalar(f"charts/{name}/archive_size", len(archives[name]), global_step)
                if ep_return_buffer[name]:
                    tail = ep_return_buffer[name][-50:]
                    writer.add_scalar(f"charts/{name}/episodic_return", float(np.mean(tail)), global_step)
            print(
                f"[iter {iteration}/{iters_target}] step={global_step} SPS={sps} regime={cfg.regime}  "
                + "  ".join(
                    f"{n}: R={np.mean(ep_return_buffer[n][-50:]):.2f} arc={len(archives[n])}"
                    if ep_return_buffer[n] else f"{n}: R=-- arc={len(archives[n])}"
                    for n in team_names
                )
            )

    for name, lrn in learners.items():
        torch.save(
            {"actor": lrn.actor.state_dict(), "critic": lrn.critic.state_dict()},
            run_dir / f"policy_{name}.pt",
        )
        torch.save(
            {"snapshots": archives[name].snapshots, "win_rates": archives[name].win_rates},
            run_dir / f"archive_{name}.pt",
        )
    vec.close()
    writer.close()
    return run_dir
