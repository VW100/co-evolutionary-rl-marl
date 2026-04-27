"""
Sweep orchestrator: runs (algo, regime, env, seed) configurations sequentially
on CPU, writing one experiments/ run per config. Uses subprocess so a crash in
one config doesn't take down the rest of the sweep.

Defaults to a *minimal* sweep (1 env, 2 algos, 3 regimes, 2 seeds = 12 runs)
suitable for first-pass IS results. Pass --full for the complete grid.

Usage examples:
    python3 -m src.sweep --total-timesteps 500000 --seeds 1,2 --quick
    python3 -m src.sweep --total-timesteps 1000000 --seeds 1,2,3 --full
"""
from __future__ import annotations

import argparse
import itertools
import subprocess
import sys
import time
from pathlib import Path


SWEEPS = {
    "quick": {
        "envs": ["simple_tag_v3"],
        "configs": [
            ("ippo", "vanilla", False),
            ("ippo", "fsp", False),
            ("ippo", "pfsp", False),
            ("mappo", "vanilla", False),
        ],
    },
    "honours": {
        # The 2 on-policy algos × 3 regimes grid on discrete simple_tag.
        # (F5: MAPPO amplifies dominant team -> does FSP rebalance it?)
        "envs": ["simple_tag_v3"],
        "configs": [
            ("ippo", "vanilla", False),
            ("ippo", "fsp", False),
            ("ippo", "pfsp", False),
            ("mappo", "vanilla", False),
            ("mappo", "fsp", False),
            ("mappo", "pfsp", False),
        ],
    },
    "maddpg": {
        # Off-policy arm: tests H1 (on-policy vs off-policy interaction with regime).
        # All continuous because MADDPG requires continuous actions.
        "envs": ["simple_tag_v3"],
        "configs": [
            ("maddpg", "vanilla", True),
            ("maddpg", "fsp", True),
            ("maddpg", "pfsp", True),
        ],
    },
    "honours_all": {
        # Full algo × regime grid: IPPO + MAPPO (discrete) × {vanilla, fsp, pfsp}
        # plus MADDPG (continuous) × {vanilla, fsp, pfsp}. 9 conditions × 3 seeds = 27 runs.
        "envs": ["simple_tag_v3"],
        "configs": [
            ("ippo", "vanilla", False), ("ippo", "fsp", False), ("ippo", "pfsp", False),
            ("mappo", "vanilla", False), ("mappo", "fsp", False), ("mappo", "pfsp", False),
            ("maddpg", "vanilla", True), ("maddpg", "fsp", True), ("maddpg", "pfsp", True),
        ],
    },
    "push": {
        # Symmetric-game control: simple_push is a 1v1 game where (in principle)
        # rock-paper-scissors cycling can occur. We use it to test whether the
        # transitivity = 1.0 result on simple_tag is environment-specific.
        # On-policy only (IPPO + MAPPO × 3 regimes × 3 seeds = 18 runs).
        "envs": ["simple_push_v3"],
        "configs": [
            ("ippo", "vanilla", False), ("ippo", "fsp", False), ("ippo", "pfsp", False),
            ("mappo", "vanilla", False), ("mappo", "fsp", False), ("mappo", "pfsp", False),
        ],
    },
    "full": {
        "envs": ["simple_tag_v3", "simple_adversary_v3"],
        "configs": [
            ("ippo", "vanilla", False),
            ("ippo", "fsp", False),
            ("ippo", "pfsp", False),
            ("mappo", "vanilla", False),
            ("mappo", "fsp", False),
            ("mappo", "pfsp", False),
            ("ippo", "vanilla", True),     # continuous variants
            ("mappo", "vanilla", True),
            ("maddpg", "vanilla", True),
        ],
    },
    "td3sac": {
        # Honours hons-objective coverage: TD3 + SAC × {vanilla, fsp} × 3 seeds.
        "envs": ["simple_tag_v3"],
        "configs": [
            ("matd3", "vanilla", True), ("matd3", "fsp", True),
            ("masac", "vanilla", True), ("masac", "fsp", True),
        ],
    },
    "cooperative": {
        # IS objective 1 (mutually-benefiting agents): cooperative simple_spread.
        # Single team — only vanilla makes sense (no opponent to alternate).
        "envs": ["simple_spread_v3"],
        "configs": [
            ("ippo", "vanilla", False),
            ("mappo", "vanilla", False),
        ],
    },
}


def run_one(algo: str, regime: str, env: str, seed: int, total_timesteps: int,
            continuous: bool, log_dir: str, dry_run: bool,
            skip_existing: bool = True) -> tuple[bool, str]:
    tag = "_cont" if continuous else ""
    run_name = f"sweep__{algo}{tag}_{regime}_{env}_seed{seed}"

    # check if already complete (any policy_*.pt present)
    out_dir = Path(log_dir) / run_name
    has_artifact = out_dir.exists() and any(out_dir.glob("policy_*.pt"))
    if skip_existing and has_artifact:
        print(f"\n>>> {run_name}\n    SKIP (already has artifacts at {out_dir})")
        return True, run_name

    cmd = [
        sys.executable, "-m", "src.train",
        "--algo", algo,
        "--env", env,
        "--regime", regime,
        "--total-timesteps", str(total_timesteps),
        "--seed", str(seed),
        "--run-name", run_name,
        "--log-dir", log_dir,
    ]
    if continuous:
        cmd.append("--continuous")

    print(f"\n>>> {run_name}")
    print(f"    {' '.join(cmd)}")
    if dry_run:
        return True, run_name

    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    dt = time.time() - t0
    log_path = Path(log_dir) / run_name / "stdout.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(proc.stdout + "\n--STDERR--\n" + proc.stderr)
    ok = proc.returncode == 0
    status = "OK" if ok else f"FAIL(rc={proc.returncode})"
    print(f"    {status} in {dt/60:.1f} min  log -> {log_path}")
    return ok, run_name


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode",
                   choices=["quick", "honours", "maddpg", "push", "honours_all", "full",
                            "td3sac", "cooperative"],
                   default="quick")
    p.add_argument("--total-timesteps", type=int, default=500_000)
    p.add_argument("--seeds", type=str, default="1,2,3",
                   help="comma-separated seeds")
    p.add_argument("--log-dir", type=str, default="experiments")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--no-skip-existing", action="store_true",
                   help="re-run runs that already have policy_*.pt artifacts (default: skip them)")
    args = p.parse_args()

    seeds = [int(s) for s in args.seeds.split(",")]
    plan = SWEEPS[args.mode]
    grid = list(itertools.product(plan["envs"], plan["configs"], seeds))
    print(f"sweep mode={args.mode}: {len(grid)} runs total")
    print(f"  envs:    {plan['envs']}")
    print(f"  configs: {plan['configs']}")
    print(f"  seeds:   {seeds}")
    print(f"  budget:  {args.total_timesteps:,} env steps each")

    failed = []
    t_start = time.time()
    for env, (algo, regime, continuous), seed in grid:
        ok, name = run_one(algo, regime, env, seed, args.total_timesteps,
                           continuous, args.log_dir, args.dry_run,
                           skip_existing=not args.no_skip_existing)
        if not ok:
            failed.append(name)

    print(f"\n=== sweep done in {(time.time() - t_start)/60:.1f} min ===")
    print(f"  successful: {len(grid) - len(failed)}/{len(grid)}")
    if failed:
        print(f"  FAILED: {failed}")


if __name__ == "__main__":
    main()
