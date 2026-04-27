"""
MAPPO — multi-agent PPO with a centralised critic per team.

Difference from IPPO (CTDE paradigm):
  - Actor: per-agent observation -> action distribution (param-shared per team).
  - Critic: takes the *global state* (concat of all agents' obs across all teams)
    -> single scalar V(s_global). One critic per team, fed the same global state.

The global state is the simple concatenation of every agent's local observation
(in canonical agent order). For simple_tag this is 3*16 + 1*14 = 62 dims. This
is the standard MAPPO recipe (Yu et al. 2021) for MPE; in our case it strictly
contains the per-agent obs, so the critic has at least as much info as IPPO's.

We compute one team-level value V(s_global) per (env, step), broadcast it to
all K agents in the team for advantage computation. Returns and advantages are
therefore identical across the K agents in a team for a given (env, step) —
this is what gives MAPPO its variance-reduction benefit relative to IPPO.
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

from src.algos.common.networks import CentralizedCritic, ContinuousActor, DiscreteActor
from src.envs.mpe import MPEParallelVec, TeamSpec, make_mpe_env


@dataclass
class MAPPOConfig:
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
    run_name: str = field(default_factory=lambda: f"mappo_{int(time.time())}")
    log_dir: str = "experiments"
    device: str = "cpu"

    @property
    def num_iterations(self) -> int:
        return self.total_timesteps // (self.num_envs * self.num_steps)


def _global_state_dim(teams: dict[str, TeamSpec]) -> int:
    return sum(t.obs_dim * len(t.agents) for t in teams.values())


def _build_global_state(obs_by_team: dict[str, np.ndarray]) -> np.ndarray:
    """Concat all agents' obs in canonical (sorted-team-name, agent-order) order.

    obs_by_team[team] has shape (N, K, obs_dim). Output: (N, total_state_dim).
    """
    parts = []
    for team_name in sorted(obs_by_team):
        arr = obs_by_team[team_name]  # (N, K, D)
        N = arr.shape[0]
        parts.append(arr.reshape(N, -1))
    return np.concatenate(parts, axis=1)


class TeamLearnerMAPPO:
    """Param-shared actor + centralised critic for one team."""

    def __init__(self, spec: TeamSpec, state_dim: int, cfg: MAPPOConfig, device: torch.device):
        self.spec = spec
        self.cfg = cfg
        self.device = device
        self.state_dim = state_dim
        self.is_discrete = spec.is_discrete
        if self.is_discrete:
            self.actor = DiscreteActor(spec.obs_dim, spec.act_dim, hidden=cfg.hidden).to(device)
        else:
            self.actor = ContinuousActor(spec.obs_dim, spec.act_dim, hidden=cfg.hidden).to(device)
        self.critic = CentralizedCritic(state_dim, hidden=cfg.hidden).to(device)
        self.optim = optim.Adam(
            list(self.actor.parameters()) + list(self.critic.parameters()),
            lr=cfg.learning_rate, eps=1e-5,
        )
        self.K = len(spec.agents)
        S, N = cfg.num_steps, cfg.num_envs
        self.obs = torch.zeros((S, N, self.K, spec.obs_dim), device=device)
        self.state = torch.zeros((S, N, state_dim), device=device)
        if self.is_discrete:
            self.actions = torch.zeros((S, N, self.K), dtype=torch.long, device=device)
        else:
            self.actions = torch.zeros((S, N, self.K, spec.act_dim), device=device)
        self.logprobs = torch.zeros((S, N, self.K), device=device)
        self.rewards = torch.zeros((S, N, self.K), device=device)
        self.dones = torch.zeros((S, N), device=device)
        self.values = torch.zeros((S, N), device=device)  # one team value per (step, env)

    @torch.no_grad()
    def act(self, obs_np: np.ndarray, state_np: np.ndarray) -> tuple[np.ndarray, torch.Tensor, torch.Tensor]:
        N, K, _ = obs_np.shape
        obs = torch.as_tensor(obs_np, dtype=torch.float32, device=self.device)
        state = torch.as_tensor(state_np, dtype=torch.float32, device=self.device)
        action, logp, _ = self.actor.get_action_and_logprob(obs.reshape(N * K, -1))
        value = self.critic(state)
        logp = logp.view(N, K)
        if self.is_discrete:
            action_np = action.view(N, K).cpu().numpy()
        else:
            action_np = action.view(N, K, -1).cpu().numpy()
        return action_np, logp, value

    def record(self, step: int, obs_np: np.ndarray, state_np: np.ndarray,
               action: np.ndarray, logp: torch.Tensor, value: torch.Tensor,
               rew: np.ndarray, done: np.ndarray):
        self.obs[step] = torch.as_tensor(obs_np, dtype=torch.float32, device=self.device)
        self.state[step] = torch.as_tensor(state_np, dtype=torch.float32, device=self.device)
        if self.is_discrete:
            self.actions[step] = torch.as_tensor(action, dtype=torch.long, device=self.device)
        else:
            self.actions[step] = torch.as_tensor(action, dtype=torch.float32, device=self.device)
        self.logprobs[step] = logp
        self.values[step] = value
        self.rewards[step] = torch.as_tensor(rew, dtype=torch.float32, device=self.device)
        self.dones[step] = torch.as_tensor(done, dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def bootstrap_value(self, final_state_np: np.ndarray) -> torch.Tensor:
        state = torch.as_tensor(final_state_np, dtype=torch.float32, device=self.device)
        return self.critic(state)  # (N,)

    def compute_gae(self, last_value: torch.Tensor, last_done: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Team-level GAE on the average team reward; broadcast advantages to K agents.

        Standard MAPPO uses team-shared value -> use mean reward across agents in team
        for the TD target. Returns: adv (S,N,K), returns (S,N).
        """
        S = self.cfg.num_steps
        team_reward = self.rewards.mean(dim=-1)  # (S, N)
        adv = torch.zeros_like(team_reward)
        lastgaelam = torch.zeros_like(last_value)
        for t in reversed(range(S)):
            if t == S - 1:
                nextnonterminal = 1.0 - last_done
                nextvalues = last_value
            else:
                nextnonterminal = 1.0 - self.dones[t + 1]
                nextvalues = self.values[t + 1]
            delta = team_reward[t] + self.cfg.gamma * nextvalues * nextnonterminal - self.values[t]
            lastgaelam = delta + self.cfg.gamma * self.cfg.gae_lambda * nextnonterminal * lastgaelam
            adv[t] = lastgaelam
        returns = adv + self.values
        # broadcast adv to per-agent shape
        adv_per_agent = adv.unsqueeze(-1).expand(-1, -1, self.K).contiguous()
        return adv_per_agent, returns

    def update(self, advantages: torch.Tensor, returns: torch.Tensor) -> dict[str, float]:
        cfg = self.cfg
        S, N, K = advantages.shape
        # actor batch over agents; critic batch over (step, env)
        B_actor = S * N * K
        mb_actor = max(1, B_actor // cfg.num_minibatches)

        b_obs = self.obs.reshape(B_actor, -1)
        if self.is_discrete:
            b_actions = self.actions.reshape(B_actor)
        else:
            b_actions = self.actions.reshape(B_actor, -1)
        b_logprobs = self.logprobs.reshape(B_actor)
        b_advantages = advantages.reshape(B_actor)

        # critic data
        b_state = self.state.reshape(S * N, -1)
        b_returns = returns.reshape(S * N)
        b_values_old = self.values.reshape(S * N)

        inds_actor = np.arange(B_actor)
        inds_critic = np.arange(S * N)
        clipfracs: list[float] = []
        pg_loss_val = v_loss_val = ent_val = kl_val = 0.0

        for _ in range(cfg.update_epochs):
            np.random.shuffle(inds_actor)
            np.random.shuffle(inds_critic)
            mb_critic = max(1, (S * N) // cfg.num_minibatches)
            critic_starts = list(range(0, S * N, mb_critic))

            for i, start in enumerate(range(0, B_actor, mb_actor)):
                # --- actor step ---
                mb = inds_actor[start : start + mb_actor]
                _, newlogprob, entropy = self.actor.get_action_and_logprob(b_obs[mb], b_actions[mb])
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
                ent = entropy.mean()

                # --- critic step (paired minibatch) ---
                cs = critic_starts[i % len(critic_starts)]
                mb_c = inds_critic[cs : cs + mb_critic]
                newvalue = self.critic(b_state[mb_c])
                if cfg.clip_vloss:
                    v_clipped = b_values_old[mb_c] + torch.clamp(
                        newvalue - b_values_old[mb_c], -cfg.clip_coef, cfg.clip_coef
                    )
                    v_loss = 0.5 * torch.max(
                        (newvalue - b_returns[mb_c]) ** 2,
                        (v_clipped - b_returns[mb_c]) ** 2,
                    ).mean()
                else:
                    v_loss = 0.5 * ((newvalue - b_returns[mb_c]) ** 2).mean()

                loss = pg_loss - cfg.ent_coef * ent + cfg.vf_coef * v_loss
                self.optim.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(
                    list(self.actor.parameters()) + list(self.critic.parameters()),
                    cfg.max_grad_norm,
                )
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


def train_mappo(cfg: MAPPOConfig) -> Path:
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

    vec = MPEParallelVec(
        env_factory=lambda: make_mpe_env(
            cfg.env_id, max_cycles=cfg.max_cycles, continuous_actions=cfg.continuous_actions
        ),
        num_envs=cfg.num_envs,
        seed=cfg.seed,
    )
    state_dim = _global_state_dim(vec.teams)
    learners: dict[str, TeamLearnerMAPPO] = {
        name: TeamLearnerMAPPO(spec, state_dim, cfg, device) for name, spec in vec.teams.items()
    }

    obs_by_team = vec.reset()
    state_np = _build_global_state(obs_by_team)
    next_done = np.zeros(cfg.num_envs, dtype=np.float32)

    global_step = 0
    start_time = time.time()
    ep_return_buffer = {t: [] for t in vec.teams}

    for iteration in range(1, cfg.num_iterations + 1):
        if cfg.anneal_lr:
            frac = 1.0 - (iteration - 1.0) / cfg.num_iterations
            for lrn in learners.values():
                lrn.optim.param_groups[0]["lr"] = frac * cfg.learning_rate

        for step in range(cfg.num_steps):
            global_step += cfg.num_envs
            actions_by_team: dict[str, np.ndarray] = {}
            step_logp: dict[str, torch.Tensor] = {}
            step_value: dict[str, torch.Tensor] = {}
            step_obs: dict[str, np.ndarray] = {}

            for name, lrn in learners.items():
                obs_np = obs_by_team[name]
                act, logp, val = lrn.act(obs_np, state_np)
                actions_by_team[name] = act
                step_logp[name] = logp
                step_value[name] = val
                step_obs[name] = obs_np

            next_obs_by_team, rewards_by_team, dones, infos = vec.step(actions_by_team)
            dones_f = dones.astype(np.float32)

            for name, lrn in learners.items():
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

        metrics: dict[str, dict[str, float]] = {}
        for name, lrn in learners.items():
            last_value = lrn.bootstrap_value(state_np)
            last_done = torch.as_tensor(next_done, dtype=torch.float32, device=device)
            adv, ret = lrn.compute_gae(last_value, last_done)
            metrics[name] = lrn.update(adv, ret)

        if iteration % cfg.log_interval_iters == 0 or iteration == cfg.num_iterations:
            sps = int(global_step / (time.time() - start_time))
            writer.add_scalar("charts/SPS", sps, global_step)
            for name, m in metrics.items():
                for k, v in m.items():
                    writer.add_scalar(f"losses/{name}/{k}", v, global_step)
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

    for name, lrn in learners.items():
        torch.save({"actor": lrn.actor.state_dict(), "critic": lrn.critic.state_dict()},
                   run_dir / f"policy_{name}.pt")
    vec.close()
    writer.close()
    return run_dir
