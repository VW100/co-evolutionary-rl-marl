"""Entry point. `python3 -m src.train --algo {ppo,ippo} --env ...`."""
from __future__ import annotations

import argparse
import time

from src.algos.ippo import IPPOConfig, train_ippo
from src.algos.mappo import MAPPOConfig, train_mappo
from src.algos.ppo import PPOConfig, train_ppo


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--algo", type=str, default="ppo",
                   choices=["ppo", "ippo", "mappo", "maddpg", "matd3", "masac"])
    p.add_argument("--regime", type=str, default="vanilla",
                   choices=["vanilla", "fsp", "pfsp"],
                   help="opponent-sampling regime (only applies to ippo for now)")
    p.add_argument("--env", type=str, default="CartPole-v1")
    p.add_argument("--total-timesteps", type=int, default=200_000)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--num-envs", type=int, default=None,
                   help="defaults: ppo=4, ippo=8")
    p.add_argument("--num-steps", type=int, default=128)
    p.add_argument("--run-name", type=str, default=None)
    p.add_argument("--log-dir", type=str, default="experiments")
    p.add_argument("--continuous", action="store_true",
                   help="use continuous-action MPE (ignored for single-agent PPO on gym envs)")
    p.add_argument("--shaping-alpha", type=float, default=0.0,
                   help="potential-based reward shaping coefficient on simple_tag "
                        "(0 = no shaping; 0.1 = mild shaping)")
    args = p.parse_args()

    if args.algo == "ppo":
        cfg = PPOConfig(
            env_id=args.env,
            total_timesteps=args.total_timesteps,
            seed=args.seed,
            num_envs=args.num_envs or 4,
            num_steps=args.num_steps,
            run_name=args.run_name or f"ppo_{args.env}_seed{args.seed}_{int(time.time())}",
            log_dir=args.log_dir,
        )
        run_dir = train_ppo(cfg)
    elif args.algo == "ippo":
        tag = "_cont" if args.continuous else ""
        if args.regime == "vanilla":
            cfg = IPPOConfig(
                env_id=args.env,
                total_timesteps=args.total_timesteps,
                seed=args.seed,
                num_envs=args.num_envs or 8,
                num_steps=args.num_steps,
                continuous_actions=args.continuous,
                shaping_alpha=args.shaping_alpha,
                run_name=args.run_name or f"ippo{tag}_{args.env}_seed{args.seed}_{int(time.time())}",
                log_dir=args.log_dir,
            )
            run_dir = train_ippo(cfg)
        else:
            from src.algos.ippo_regime import RegimeConfig, train_ippo_regime
            rcfg = RegimeConfig(
                env_id=args.env,
                total_timesteps=args.total_timesteps,
                seed=args.seed,
                num_envs=args.num_envs or 8,
                num_steps=args.num_steps,
                continuous_actions=args.continuous,
                shaping_alpha=args.shaping_alpha,
                regime=args.regime,
                run_name=args.run_name or f"ippo{tag}_{args.regime}_{args.env}_seed{args.seed}_{int(time.time())}",
                log_dir=args.log_dir,
            )
            run_dir = train_ippo_regime(rcfg)
    elif args.algo == "mappo":
        tag = "_cont" if args.continuous else ""
        if args.regime == "vanilla":
            cfg = MAPPOConfig(
                env_id=args.env,
                total_timesteps=args.total_timesteps,
                seed=args.seed,
                num_envs=args.num_envs or 8,
                num_steps=args.num_steps,
                continuous_actions=args.continuous,
                run_name=args.run_name or f"mappo{tag}_{args.env}_seed{args.seed}_{int(time.time())}",
                log_dir=args.log_dir,
            )
            run_dir = train_mappo(cfg)
        else:
            from src.algos.mappo_regime import MAPPORegimeConfig, train_mappo_regime
            mrcfg = MAPPORegimeConfig(
                env_id=args.env,
                total_timesteps=args.total_timesteps,
                seed=args.seed,
                num_envs=args.num_envs or 8,
                num_steps=args.num_steps,
                continuous_actions=args.continuous,
                regime=args.regime,
                run_name=args.run_name or f"mappo{tag}_{args.regime}_{args.env}_seed{args.seed}_{int(time.time())}",
                log_dir=args.log_dir,
            )
            run_dir = train_mappo_regime(mrcfg)
    elif args.algo == "maddpg":
        if args.regime == "vanilla":
            from src.algos.maddpg import MADDPGConfig, train_maddpg
            cfg = MADDPGConfig(
                env_id=args.env,
                total_timesteps=args.total_timesteps,
                seed=args.seed,
                num_envs=args.num_envs or 4,
                run_name=args.run_name or f"maddpg_{args.env}_seed{args.seed}_{int(time.time())}",
                log_dir=args.log_dir,
            )
            run_dir = train_maddpg(cfg)
        else:
            from src.algos.maddpg_regime import MADDPGRegimeConfig, train_maddpg_regime
            mrcfg = MADDPGRegimeConfig(
                env_id=args.env,
                total_timesteps=args.total_timesteps,
                seed=args.seed,
                num_envs=args.num_envs or 4,
                regime=args.regime,
                run_name=args.run_name or f"maddpg_{args.regime}_{args.env}_seed{args.seed}_{int(time.time())}",
                log_dir=args.log_dir,
            )
            run_dir = train_maddpg_regime(mrcfg)
    elif args.algo == "matd3":
        from src.algos.matd3_regime import MATD3RegimeConfig, train_matd3_regime
        cfg = MATD3RegimeConfig(
            env_id=args.env,
            total_timesteps=args.total_timesteps,
            seed=args.seed,
            num_envs=args.num_envs or 4,
            regime=args.regime,
            run_name=args.run_name or f"matd3_{args.regime}_{args.env}_seed{args.seed}_{int(time.time())}",
            log_dir=args.log_dir,
        )
        run_dir = train_matd3_regime(cfg)
    elif args.algo == "masac":
        from src.algos.masac_regime import MASACRegimeConfig, train_masac_regime
        cfg = MASACRegimeConfig(
            env_id=args.env,
            total_timesteps=args.total_timesteps,
            seed=args.seed,
            num_envs=args.num_envs or 4,
            regime=args.regime,
            run_name=args.run_name or f"masac_{args.regime}_{args.env}_seed{args.seed}_{int(time.time())}",
            log_dir=args.log_dir,
        )
        run_dir = train_masac_regime(cfg)
    else:
        raise ValueError(args.algo)

    print(f"\n[done] artifacts at {run_dir}")


if __name__ == "__main__":
    main()
