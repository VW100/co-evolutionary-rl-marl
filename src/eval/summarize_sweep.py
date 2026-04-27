"""
CLI: summarise final-window scores across a sweep.

Reads TB scalars from every `experiments/<pattern>/` directory, extracts
the last 10% of `charts/<team>/episodic_return` events, and prints a
sorted table of (condition, adversary, agent, asymmetry, sigma).

Usage:
    python3 -m src.eval.summarize_sweep --pattern 'sweep__*'
    python3 -m src.eval.summarize_sweep --pattern 'sweep__*simple_push*'
"""
from __future__ import annotations

import argparse
import glob
import os
import re
from collections import defaultdict

import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


_RUN_RE = re.compile(
    r"sweep__(?P<algo>[a-z]+)(?P<cont>_cont)?_(?P<regime>vanilla|fsp|pfsp)_(?P<env>.+)_seed(?P<seed>\d+)"
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--log-dir", type=str, default="experiments")
    p.add_argument("--pattern", type=str, default="sweep__*")
    p.add_argument("--tail-frac", type=float, default=0.10)
    p.add_argument("--sort-by", type=str, default="asymmetry",
                   choices=["asymmetry", "agent", "adversary", "name"])
    args = p.parse_args()

    results: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    env_seen = set()

    for run in sorted(glob.glob(os.path.join(args.log_dir, args.pattern))):
        name = os.path.basename(run)
        m = _RUN_RE.match(name)
        if not m:
            continue
        env_seen.add(m.group("env"))
        label = f"{m.group('algo')}-{m.group('regime')}"
        ea = EventAccumulator(os.path.join(run, "tb"))
        try:
            ea.Reload()
        except Exception:
            continue
        for team in ("adversary", "agent"):
            tag = f"charts/{team}/episodic_return"
            if tag not in ea.Tags()["scalars"]:
                continue
            ev = ea.Scalars(tag)
            if not ev:
                continue
            tail = max(1, int(len(ev) * args.tail_frac))
            results[label][team].append(float(np.mean([e.value for e in ev[-tail:]])))

    if not results:
        print(f"no runs matched pattern {args.pattern}")
        return

    rows = []
    for cond, by_team in results.items():
        adv = np.array(by_team.get("adversary", [np.nan]))
        agt = np.array(by_team.get("agent", [np.nan]))
        rows.append({
            "cond": cond,
            "adv_mean": float(adv.mean()),
            "adv_std": float(adv.std()),
            "agt_mean": float(agt.mean()),
            "agt_std": float(agt.std()),
            "asym": float(adv.mean() - agt.mean()),
            "n": len(adv),
        })

    keymap = {
        "asymmetry": lambda r: r["asym"],
        "agent": lambda r: r["agt_mean"],
        "adversary": lambda r: -r["adv_mean"],
        "name": lambda r: r["cond"],
    }
    rows.sort(key=keymap[args.sort_by])

    env_str = ", ".join(sorted(env_seen)) if env_seen else "?"
    print(f"\nSweep summary  env={env_str}  pattern={args.pattern}  tail={args.tail_frac:.0%}")
    print(f"  sorted by {args.sort_by} (ascending)\n")
    print(f"{'condition':<20}{'adv (mean ± std, n)':<25}{'agent (mean ± std, n)':<25}{'asym':>8}")
    print("-" * 78)
    for r in rows:
        adv_s = f"{r['adv_mean']:+7.2f} ± {r['adv_std']:4.2f}  (n={r['n']})"
        agt_s = f"{r['agt_mean']:+7.2f} ± {r['agt_std']:4.2f}  (n={r['n']})"
        print(f"{r['cond']:<20}{adv_s:<25}{agt_s:<25}{r['asym']:8.2f}")


if __name__ == "__main__":
    main()
