"""
Independent PPO (IPPO) for PettingZoo MPE parallel envs.

"Independent" = each *team* gets its own PPO learner; within a team, the policy
is parameter-shared across all agents (standard MAPPO/MPE practice). Each team
is trained purely on its own rewards — no centralized critic. That lives in
`mappo.py` (Phase 1b).

Shape conventions
-----------------
For team T with K agents running across N parallel envs and rollout length S:
  obs       : (S, N, K, obs_dim_T)
  actions   : (S, N, K)      # discrete
  logprobs  : (S, N, K)
  rewards   : (S, N, K)      # per-agent reward from env
  dones     : (S, N)         # episode-level (shared across team)
  values    : (S, N, K)      # per-agent value

During the PPO update we flatten to (S * N * K, ...). GAE is computed
per-(env, agent) stream treating the agent axis as independent streams that
share the same `done` mask.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter

from src.algos.common.networks import ContinuousActorCritic, DiscreteActorCritic
from src.envs.mpe import MPEParallelVec, TeamSpec, make_mpe_env


@dataclass
class IPPOConfig:
    env_id: str = "simple_tag_v3"
    total_timesteps: int = 1_000_000
    learning_rate: float = 3e-4
    num_envs: int = 8
    num_steps: int = 128
    continuous_actions: bool = False
    anneal_lr: bool = True
    gamma: float = 0.99
    gae_lambda: float = 0.95
    num_minibatches: int = 4
    update_epochs: int = 4
    norm_adv: bool = True
    clip_coef: float = 0.2
    clip_vloss: bool = True
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    hidden: int = 64
    max_cycles: int = 25
    seed: int = 1
    log_interval_iters: int = 10
    shaping_alpha: float = 0.0    # potential-based reward shaping (simple_tag only)
    run_name: str = field(default_factory=lambda: f"ippo_{int(time.time())}")
    log_dir: str = "experiments"
    device: str = "cpu"

    @property
    def batch_size(self) -> int:
        return self.num_envs * self.num_steps

    @property
    def num_iterations(self) -> int:
        return self.total_timesteps // (self.num_envs * self.num_steps)


class TeamLearner:
    """Owns one actor-critic + optimizer for a single team (param-shared)."""

    def __init__(self, spec: TeamSpec, cfg: IPPOConfig, device: torch.device):
        self.spec = spec
        self.cfg = cfg
        self.device = device
        self.is_discrete = spec.is_discrete
        if self.is_discrete:
            self.net = DiscreteActorCritic(spec.obs_dim, spec.act_dim, hidden=cfg.hidden).to(device)
        else:
            self.net = ContinuousActorCritic(spec.obs_dim, spec.act_dim, hidden=cfg.hidden).to(device)
        self.optim = optim.Adam(self.net.parameters(), lr=cfg.learning_rate, eps=1e-5)
        self.K = len(spec.agents)

        S, N = cfg.num_steps, cfg.num_envs
        self.obs = torch.zeros((S, N, self.K, spec.obs_dim), device=device)
        if self.is_discrete:
            self.actions = torch.zeros((S, N, self.K), dtype=torch.long, device=device)
        else:
            self.actions = torch.zeros((S, N, self.K, spec.act_dim), device=device)
        self.logprobs = torch.zeros((S, N, self.K), device=device)
        self.rewards = torch.zeros((S, N, self.K), device=device)
        self.dones = torch.zeros((S, N), device=device)
        self.values = torch.zeros((S, N, self.K), device=device)

    @torch.no_grad()
    def act(self, obs_np: np.ndarray) -> tuple[np.ndarray, torch.Tensor, torch.Tensor]:
        """obs_np: (N, K, obs_dim).

        Returns (actions, logprobs (N,K), values (N,K)). `actions` is (N,K) int for
        discrete envs, (N,K,act_dim) float32 for continuous.
        """
        N, K, _ = obs_np.shape
        obs = torch.as_tensor(obs_np, dtype=torch.float32, device=self.device)
        flat = obs.reshape(N * K, -1)
        action, logp, _, value = self.net.get_action_and_value(flat)
        logp = logp.view(N, K)
        value = value.view(N, K)
        if self.is_discrete:
            action_np = action.view(N, K).cpu().numpy()
        else:
            action_np = action.view(N, K, -1).cpu().numpy()
        return action_np, logp, value

    def record(self, step: int, obs_np: np.ndarray, action: np.ndarray,
               logp: torch.Tensor, value: torch.Tensor, rew: np.ndarray, done: np.ndarray):
        self.obs[step] = torch.as_tensor(obs_np, dtype=torch.float32, device=self.device)
        if self.is_discrete:
            self.actions[step] = torch.as_tensor(action, dtype=torch.long, device=self.device)
        else:
            self.actions[step] = torch.as_tensor(action, dtype=torch.float32, device=self.device)
        self.logprobs[step] = logp
        self.values[step] = value
        self.rewards[step] = torch.as_tensor(rew, dtype=torch.float32, device=self.device)
        self.dones[step] = torch.as_tensor(done, dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def bootstrap_value(self, final_obs_np: np.ndarray) -> torch.Tensor:
        """Returns V(s_{T}) of shape (N, K) for GAE bootstrap."""
        N, K, _ = final_obs_np.shape
        obs = torch.as_tensor(final_obs_np, dtype=torch.float32, device=self.device)
        v = self.net.get_value(obs.reshape(N * K, -1)).view(N, K)
        return v

    def compute_gae(self, last_value: torch.Tensor, last_done: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """last_value: (N, K); last_done: (N,). Returns advantages and returns, both (S,N,K)."""
        S = self.cfg.num_steps
        adv = torch.zeros_like(self.rewards)
        lastgaelam = torch.zeros_like(last_value)
        for t in reversed(range(S)):
            if t == S - 1:
                nextnonterminal = (1.0 - last_done).unsqueeze(-1)  # (N,1) -> broadcast to K
                nextvalues = last_value
            else:
                nextnonterminal = (1.0 - self.dones[t + 1]).unsqueeze(-1)
                nextvalues = self.values[t + 1]
            delta = self.rewards[t] + self.cfg.gamma * nextvalues * nextnonterminal - self.values[t]
            lastgaelam = delta + self.cfg.gamma * self.cfg.gae_lambda * nextnonterminal * lastgaelam
            adv[t] = lastgaelam
        returns = adv + self.values
        return adv, returns

    def update(self, advantages: torch.Tensor, returns: torch.Tensor) -> dict[str, float]:
        cfg = self.cfg
        S, N, K = advantages.shape
        B = S * N * K
        mb_size = max(1, B // cfg.num_minibatches)

        b_obs = self.obs.reshape(B, -1)
        if self.is_discrete:
            b_actions = self.actions.reshape(B)
        else:
            b_actions = self.actions.reshape(B, -1)
        b_logprobs = self.logprobs.reshape(B)
        b_advantages = advantages.reshape(B)
        b_returns = returns.reshape(B)
        b_values = self.values.reshape(B)

        inds = np.arange(B)
        clipfracs: list[float] = []
        pg_loss_val = v_loss_val = ent_val = kl_val = 0.0
        for _ in range(cfg.update_epochs):
            np.random.shuffle(inds)
            for start in range(0, B, mb_size):
                mb = inds[start : start + mb_size]
                mb_actions = b_actions[mb]
                _, newlogprob, entropy, newvalue = self.net.get_action_and_value(
                    b_obs[mb], mb_actions
                )
                logratio = newlogprob - b_logprobs[mb]
                ratio = logratio.exp()
                with torch.no_grad():
                    kl_val = ((ratio - 1.0) - logratio).mean().item()
                    clipfracs.append(((ratio - 1.0).abs() > cfg.clip_coef).float().mean().item())

                mb_adv = b_advantages[mb]
                if cfg.norm_adv:
                    mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                pg_loss = torch.max(
                    -mb_adv * ratio,
                    -mb_adv * torch.clamp(ratio, 1 - cfg.clip_coef, 1 + cfg.clip_coef),
                ).mean()

                if cfg.clip_vloss:
                    v_clipped = b_values[mb] + torch.clamp(
                        newvalue - b_values[mb], -cfg.clip_coef, cfg.clip_coef
                    )
                    v_loss = 0.5 * torch.max(
                        (newvalue - b_returns[mb]) ** 2,
                        (v_clipped - b_returns[mb]) ** 2,
                    ).mean()
                else:
                    v_loss = 0.5 * ((newvalue - b_returns[mb]) ** 2).mean()

                ent = entropy.mean()
                loss = pg_loss - cfg.ent_coef * ent + cfg.vf_coef * v_loss

                self.optim.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), cfg.max_grad_norm)
                self.optim.step()

                pg_loss_val = pg_loss.item()
                v_loss_val = v_loss.item()
                ent_val = ent.item()

        return {
            "policy_loss": pg_loss_val,
            "value_loss": v_loss_val,
            "entropy": ent_val,
            "approx_kl": kl_val,
            "clipfrac": float(np.mean(clipfracs)) if clipfracs else 0.0,
        }


def train_ippo(cfg: IPPOConfig) -> Path:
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

    obs_by_team = vec.reset()
    next_done = np.zeros(cfg.num_envs, dtype=np.float32)

    global_step = 0
    start_time = time.time()
    ep_return_buffer = {t: [] for t in vec.teams}

    for iteration in range(1, cfg.num_iterations + 1):
        if cfg.anneal_lr:
            frac = 1.0 - (iteration - 1.0) / cfg.num_iterations
            for lrn in learners.values():
                lrn.optim.param_groups[0]["lr"] = frac * cfg.learning_rate

        # --- rollout ---
        for step in range(cfg.num_steps):
            global_step += cfg.num_envs

            actions_by_team: dict[str, np.ndarray] = {}
            step_logp: dict[str, torch.Tensor] = {}
            step_value: dict[str, torch.Tensor] = {}
            step_obs: dict[str, np.ndarray] = {}

            for name, lrn in learners.items():
                obs_np = obs_by_team[name]  # (N, K, obs_dim)
                act, logp, val = lrn.act(obs_np)
                actions_by_team[name] = act
                step_logp[name] = logp
                step_value[name] = val
                step_obs[name] = obs_np

            next_obs_by_team, rewards_by_team, dones, infos = vec.step(actions_by_team)
            dones_f = dones.astype(np.float32)

            for name, lrn in learners.items():
                lrn.record(step, step_obs[name], actions_by_team[name],
                           step_logp[name], step_value[name],
                           rewards_by_team[name], dones_f)

            obs_by_team = next_obs_by_team
            next_done = dones_f

            # log episode ends
            for info in infos:
                if info and "final_info" in info:
                    ep = info["final_info"]["episode"]
                    for team_name, r in ep["team_return"].items():
                        ep_return_buffer[team_name].append(r)

        # --- advantage + update per team ---
        metrics: dict[str, dict[str, float]] = {}
        for name, lrn in learners.items():
            last_value = lrn.bootstrap_value(obs_by_team[name])
            last_done = torch.as_tensor(next_done, dtype=torch.float32, device=device)
            adv, ret = lrn.compute_gae(last_value, last_done)
            metrics[name] = lrn.update(adv, ret)

        # --- logging ---
        if iteration % cfg.log_interval_iters == 0 or iteration == cfg.num_iterations:
            sps = int(global_step / (time.time() - start_time))
            writer.add_scalar("charts/SPS", sps, global_step)
            for name, m in metrics.items():
                for k, v in m.items():
                    writer.add_scalar(f"losses/{name}/{k}", v, global_step)
                # mean episode return (team-averaged across its agents)
                if ep_return_buffer[name]:
                    tail = ep_return_buffer[name][-50:]
                    writer.add_scalar(f"charts/{name}/episodic_return", float(np.mean(tail)), global_step)

            print(
                f"[iter {iteration}/{cfg.num_iterations}] step={global_step} SPS={sps}  "
                + "  ".join(
                    f"{n}: R={np.mean(ep_return_buffer[n][-50:]):.2f}"
                    if ep_return_buffer[n] else f"{n}: R=--"
                    for n in learners
                )
            )

    # save policies
    for name, lrn in learners.items():
        torch.save(lrn.net.state_dict(), run_dir / f"policy_{name}.pt")
    vec.close()
    writer.close()
    return run_dir
