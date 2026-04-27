"""
Regime-aware IPPO trainer (vanilla / FSP / PFSP).

Architecture:
- Reuses `TeamLearner` from `src.algos.ippo` unchanged.
- Adds a `PolicyArchive` per team.
- Vanilla regime: identical behaviour to plain IPPO (both teams update each iter).
- FSP / PFSP: *alternating* iterations — in iter t one team is the learner and
  the other team's actions during the rollout come from a sampled snapshot of
  the opponent's archive. Only the learner team is updated.

Snapshotting: every `cfg.snapshot_interval` iterations we deep-copy the current
learner's state_dict into its archive.

Win-rates for PFSP: after each snapshot we run a short evaluation match between
the current learner and each archived snapshot, and store the win-rate (used by
`PolicyArchive.sample` for the PFSP weighting).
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

from src.algos.common.networks import ContinuousActorCritic, DiscreteActorCritic
from src.algos.ippo import IPPOConfig, TeamLearner
from src.envs.mpe import MPEParallelVec, make_mpe_env
from src.regimes.archive import PolicyArchive


@dataclass
class RegimeConfig(IPPOConfig):
    regime: str = "vanilla"          # 'vanilla' | 'fsp' | 'pfsp'
    snapshot_interval: int = 10      # snapshot every K learner-iterations
    archive_size: int = 20
    win_rate_eval_episodes: int = 8  # episodes per win-rate estimate
    win_rate_eval_interval: int = 20 # re-estimate win-rates every K iters (PFSP only)
    run_name: str = field(default_factory=lambda: f"ippo_regime_{int(time.time())}")


def _make_opponent_net(spec, cfg: RegimeConfig, device: torch.device) -> nn.Module:
    if spec.is_discrete:
        net = DiscreteActorCritic(spec.obs_dim, spec.act_dim, hidden=cfg.hidden).to(device)
    else:
        net = ContinuousActorCritic(spec.obs_dim, spec.act_dim, hidden=cfg.hidden).to(device)
    for p in net.parameters():
        p.requires_grad = False
    return net


@torch.no_grad()
def _act_with_net(net: nn.Module, obs_np: np.ndarray, is_discrete: bool, device: torch.device) -> np.ndarray:
    """Sample actions from a frozen network. obs_np: (N, K, obs_dim)."""
    N, K, _ = obs_np.shape
    obs = torch.as_tensor(obs_np, dtype=torch.float32, device=device).reshape(N * K, -1)
    action, _, _, _ = net.get_action_and_value(obs)
    if is_discrete:
        return action.view(N, K).cpu().numpy()
    return action.view(N, K, -1).cpu().numpy()


def _evaluate_win_rate(
    vec: MPEParallelVec, learner_team_name: str, learner_net: nn.Module,
    opponent_team_name: str, opponent_net: nn.Module, n_episodes: int,
    is_discrete_per_team: dict[str, bool], device: torch.device,
) -> float:
    """One-shot eval: learner_net (in learner_team) vs opponent_net (in opponent_team).

    Returns: fraction of episodes where learner_team's mean episode return >
    opponent_team's mean episode return. Other teams (if any) act with opponent_net's
    architecture as a placeholder — only relevant if the env has a third team.
    Episodes accumulated round-robin across vec.num_envs.
    """
    obs_by_team = vec.reset()
    team_returns_log = {t: [] for t in vec.teams}
    learner_wins = 0
    total_eps = 0
    while total_eps < n_episodes:
        actions_by_team: dict[str, np.ndarray] = {}
        for name, spec in vec.teams.items():
            if name == learner_team_name:
                actions_by_team[name] = _act_with_net(learner_net, obs_by_team[name], spec.is_discrete, device)
            elif name == opponent_team_name:
                actions_by_team[name] = _act_with_net(opponent_net, obs_by_team[name], spec.is_discrete, device)
            else:
                # neutral team — random
                if spec.is_discrete:
                    actions_by_team[name] = np.random.randint(0, spec.act_dim,
                                                              size=(vec.num_envs, len(spec.agents)))
                else:
                    actions_by_team[name] = np.random.uniform(0, 1,
                                                              size=(vec.num_envs, len(spec.agents),
                                                                    spec.act_dim)).astype(np.float32)
        next_obs, rew, dones, infos = vec.step(actions_by_team)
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


def _rollout_and_record(
    cfg: RegimeConfig, vec: MPEParallelVec, learners: dict[str, TeamLearner],
    opponent_nets: dict[str, nn.Module], obs_by_team: dict[str, np.ndarray],
    next_done: np.ndarray, ep_return_buffer: dict[str, list],
    learner_team: str | None, device: torch.device,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Collect cfg.num_steps of rollout. learner_team=None ⇒ all teams act as learners.

    Otherwise only `learner_team` records data into its TeamLearner; the other team(s)
    act using `opponent_nets` (a frozen snapshot already loaded).
    """
    for step in range(cfg.num_steps):
        actions_by_team: dict[str, np.ndarray] = {}
        step_logp: dict[str, torch.Tensor] = {}
        step_value: dict[str, torch.Tensor] = {}
        step_obs: dict[str, np.ndarray] = {}

        for name, lrn in learners.items():
            obs_np = obs_by_team[name]
            spec = lrn.spec
            if learner_team is None or name == learner_team:
                act, logp, val = lrn.act(obs_np)
                actions_by_team[name] = act
                step_logp[name] = logp
                step_value[name] = val
                step_obs[name] = obs_np
            else:
                actions_by_team[name] = _act_with_net(opponent_nets[name], obs_np, spec.is_discrete, device)

        next_obs_by_team, rewards_by_team, dones, infos = vec.step(actions_by_team)
        dones_f = dones.astype(np.float32)

        for name, lrn in learners.items():
            if learner_team is None or name == learner_team:
                lrn.record(step, step_obs[name], actions_by_team[name],
                           step_logp[name], step_value[name],
                           rewards_by_team[name], dones_f)

        obs_by_team = next_obs_by_team
        next_done = dones_f

        for info in infos:
            if info and "final_info" in info:
                ep = info["final_info"]["episode"]
                for team_name, r in ep["team_return"].items():
                    ep_return_buffer[team_name].append(r)

    return obs_by_team, next_done


def train_ippo_regime(cfg: RegimeConfig) -> Path:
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

    if getattr(cfg, "shaping_alpha", 0.0) > 0.0:
        from src.envs.shaping import ShapedMPEParallelVec
        vec = ShapedMPEParallelVec(
            env_factory=lambda: make_mpe_env(
                cfg.env_id, max_cycles=cfg.max_cycles, continuous_actions=cfg.continuous_actions
            ),
            num_envs=cfg.num_envs, seed=cfg.seed,
            shaping_alpha=cfg.shaping_alpha, shaping_gamma=cfg.gamma,
        )
    else:
        vec = MPEParallelVec(
            env_factory=lambda: make_mpe_env(
                cfg.env_id, max_cycles=cfg.max_cycles, continuous_actions=cfg.continuous_actions
            ),
            num_envs=cfg.num_envs,
            seed=cfg.seed,
        )
    learners: dict[str, TeamLearner] = {
        name: TeamLearner(spec, cfg, device) for name, spec in vec.teams.items()
    }
    archives: dict[str, PolicyArchive] = {
        name: PolicyArchive(regime=cfg.regime, max_size=cfg.archive_size) for name in vec.teams
    }
    # initial snapshot
    for name, lrn in learners.items():
        archives[name].add(lrn.net.state_dict())

    opponent_nets: dict[str, nn.Module] = {
        name: _make_opponent_net(spec, cfg, device) for name, spec in vec.teams.items()
    }

    obs_by_team = vec.reset()
    next_done = np.zeros(cfg.num_envs, dtype=np.float32)
    global_step = 0
    start_time = time.time()
    ep_return_buffer = {t: [] for t in vec.teams}
    team_names = sorted(vec.teams.keys())
    learner_iter_count: dict[str, int] = {n: 0 for n in team_names}

    is_alternating = cfg.regime in ("fsp", "pfsp")
    iters_target = cfg.num_iterations
    if is_alternating:
        # each team gets `iters_target` learning iters → total iters double
        iters_target = iters_target * len(team_names)

    for iteration in range(1, iters_target + 1):
        if cfg.anneal_lr:
            frac = 1.0 - (iteration - 1.0) / iters_target
            for lrn in learners.values():
                lrn.optim.param_groups[0]["lr"] = frac * cfg.learning_rate

        if not is_alternating:
            # vanilla — both teams learn every iter (identical to plain IPPO)
            obs_by_team, next_done = _rollout_and_record(
                cfg, vec, learners, opponent_nets, obs_by_team, next_done,
                ep_return_buffer, learner_team=None, device=device,
            )
            global_step += cfg.num_envs * cfg.num_steps
            for name, lrn in learners.items():
                last_value = lrn.bootstrap_value(obs_by_team[name])
                last_done = torch.as_tensor(next_done, dtype=torch.float32, device=device)
                adv, ret = lrn.compute_gae(last_value, last_done)
                lrn.update(adv, ret)
        else:
            # alternating — pick learner team for this iter
            learner_team = team_names[(iteration - 1) % len(team_names)]
            opponent_team = [n for n in team_names if n != learner_team][0]

            # load a sampled snapshot into opponent_net
            sampled = archives[opponent_team].sample(rng)
            if sampled is not None:
                opponent_nets[opponent_team].load_state_dict(sampled)

            obs_by_team, next_done = _rollout_and_record(
                cfg, vec, learners, opponent_nets, obs_by_team, next_done,
                ep_return_buffer, learner_team=learner_team, device=device,
            )
            global_step += cfg.num_envs * cfg.num_steps

            lrn = learners[learner_team]
            last_value = lrn.bootstrap_value(obs_by_team[learner_team])
            last_done = torch.as_tensor(next_done, dtype=torch.float32, device=device)
            adv, ret = lrn.compute_gae(last_value, last_done)
            lrn.update(adv, ret)
            learner_iter_count[learner_team] += 1

            # snapshot every snapshot_interval *learner-iters for this team*
            if learner_iter_count[learner_team] % cfg.snapshot_interval == 0:
                archives[learner_team].add(lrn.net.state_dict())

            # PFSP: refresh win-rates of opponent's archive vs current learner
            if cfg.regime == "pfsp" and iteration % cfg.win_rate_eval_interval == 0:
                # swap roles for clarity: estimate win-rate of CURRENT(opponent) vs each snapshot in opponent's archive
                cur_opp_state = learners[opponent_team].net.state_dict()
                eval_net = opponent_nets[opponent_team]
                # store current opp state to restore
                current_opp = {k: v.clone() for k, v in eval_net.state_dict().items()}
                for snap_idx, snap in enumerate(archives[opponent_team].snapshots):
                    eval_net.load_state_dict(snap)
                    wr = _evaluate_win_rate(
                        vec, learner_team, learners[learner_team].net,
                        opponent_team, eval_net,
                        cfg.win_rate_eval_episodes,
                        {n: vec.teams[n].is_discrete for n in vec.teams}, device,
                    )
                    archives[opponent_team].update_win_rate(snap_idx, wr)
                eval_net.load_state_dict(current_opp)
                # reset rollout state since vec was used for eval
                obs_by_team = vec.reset()
                next_done = np.zeros(cfg.num_envs, dtype=np.float32)

        if iteration % cfg.log_interval_iters == 0 or iteration == iters_target:
            sps = int(global_step / (time.time() - start_time))
            writer.add_scalar("charts/SPS", sps, global_step)
            writer.add_scalar("charts/regime_iter", iteration, global_step)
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
        torch.save(lrn.net.state_dict(), run_dir / f"policy_{name}.pt")
        # also save full archive
        torch.save(
            {"snapshots": archives[name].snapshots, "win_rates": archives[name].win_rates},
            run_dir / f"archive_{name}.pt",
        )
    vec.close()
    writer.close()
    return run_dir
