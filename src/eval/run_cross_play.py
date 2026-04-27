"""
Tiny CLI to demonstrate the eval harness against trained checkpoints.

Usage:
    python3 -m src.eval.run_cross_play \
        --env simple_tag_v3 \
        --runs experiments/ippo_simple_tag_v3_seed1_1776981511 experiments/ippo_fsp_smoke2 \
        --episodes 32

Loads the final policies from each run, builds a cross-play matrix between
each pair (using the adversary policy from one run × the agent policy from
another), and prints the result. For runs that have an archive_*.pt, also
loads the archives so we can measure within-run cycling.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from src.envs.mpe import MPEParallelVec, make_mpe_env
from src.eval.cross_play import cross_play_matrix, transitivity_score
from src.eval.policies import load_archive, load_policy


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--env", type=str, default="simple_tag_v3")
    p.add_argument("--runs", type=str, nargs="+", required=True,
                   help="experiment dirs to compare")
    p.add_argument("--episodes", type=int, default=32)
    p.add_argument("--continuous", action="store_true")
    p.add_argument("--max-cycles", type=int, default=25)
    p.add_argument("--use-archive", action="store_true",
                   help="if set, also use archive_*.pt snapshots and measure transitivity")
    args = p.parse_args()

    # discover team specs
    vec = MPEParallelVec(
        env_factory=lambda: make_mpe_env(args.env, max_cycles=args.max_cycles,
                                         continuous_actions=args.continuous),
        num_envs=2, seed=0,
    )
    teams = dict(vec.teams)
    vec.close()

    runs = [Path(r) for r in args.runs]
    print(f"\n=== cross-play eval on {args.env} ===\n")

    # final-policy matrix: every (adv from run_i, agt from run_j) pair
    adv_pool = []
    agt_pool = []
    labels = []
    for r in runs:
        adv_path = r / "policy_adversary.pt"
        agt_path = r / "policy_agent.pt"
        if not adv_path.exists() or not agt_path.exists():
            print(f"  skipping {r}: missing policy files")
            continue
        adv_pool.append(load_policy(adv_path, teams["adversary"]))
        agt_pool.append(load_policy(agt_path, teams["agent"]))
        labels.append(r.name)

    print(f"loaded {len(labels)} runs: {labels}\n")
    res = cross_play_matrix(
        args.env, adv_pool, agt_pool,
        n_episodes=args.episodes,
        continuous_actions=args.continuous,
        max_cycles=args.max_cycles,
        verbose=True,
    )
    print("\n--- adversary return matrix (rows=adv source, cols=agent source) ---")
    print(_fmt(res.adversary_return, labels))
    print("\n--- adversary win-rate matrix ---")
    print(_fmt(res.adversary_winrate, labels))

    if args.use_archive:
        # within-run transitivity: load adversary archive of first run
        for r, lbl in zip(runs, labels):
            arc_path = r / "archive_adversary.pt"
            if not arc_path.exists():
                continue
            adv_snaps = load_archive(arc_path, teams["adversary"])
            agt_snaps = load_archive(r / "archive_agent.pt", teams["agent"])
            if len(adv_snaps) < 3:
                continue
            print(f"\n[transitivity] {lbl}: {len(adv_snaps)} adv x {len(agt_snaps)} agt snapshots")
            sub = cross_play_matrix(
                args.env, adv_snaps, agt_snaps,
                n_episodes=max(8, args.episodes // 2),
                continuous_actions=args.continuous,
                max_cycles=args.max_cycles,
            )
            t = transitivity_score(sub.adversary_winrate)
            print(f"  adversary-side transitivity: {t:.3f}  (1.0 = no cycling, lower = more rock-paper-scissors)")


def _fmt(mat: np.ndarray, labels: list[str]) -> str:
    short = [l[:14] for l in labels]
    header = " " * 16 + "  ".join(f"{l:>14}" for l in short)
    rows = []
    for i, row in enumerate(mat):
        rows.append(f"{short[i]:<14}  " + "  ".join(f"{v:+14.3f}" for v in row))
    return header + "\n" + "\n".join(rows)


if __name__ == "__main__":
    main()
