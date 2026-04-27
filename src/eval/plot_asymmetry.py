"""
Render the F5 headline figure: asymmetry (adv − agent mean return) across
conditions, with per-seed points and 95% bootstrap CI error bars.

Output: reports/IS_report/figs/asymmetry_vs_condition.png
"""
from __future__ import annotations

import argparse
import glob
import os
from collections import defaultdict

import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def _read_final(run_dir: str, tag: str, tail_frac: float = 0.1) -> float | None:
    ea = EventAccumulator(os.path.join(run_dir, "tb"))
    try:
        ea.Reload()
    except Exception:
        return None
    if tag not in ea.Tags().get("scalars", []):
        return None
    ev = ea.Scalars(tag)
    if not ev:
        return None
    tail = max(1, int(len(ev) * tail_frac))
    return float(np.mean([e.value for e in ev[-tail:]]))


def _bootstrap_ci(vals: np.ndarray, n_boot: int = 2000, ci: float = 0.95):
    rng = np.random.default_rng(0)
    n = len(vals)
    boot = np.array([vals[rng.integers(0, n, size=n)].mean() for _ in range(n_boot)])
    lo = np.quantile(boot, (1 - ci) / 2)
    hi = np.quantile(boot, 1 - (1 - ci) / 2)
    return float(vals.mean()), float(lo), float(hi)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--log-dir", type=str, default="experiments")
    p.add_argument("--pattern", type=str, default="sweep__*")
    p.add_argument("--out", type=str,
                   default="reports/IS_report/figs/asymmetry_vs_condition.png")
    args = p.parse_args()

    adv_by_cond: dict[str, list[float]] = defaultdict(list)
    agt_by_cond: dict[str, list[float]] = defaultdict(list)

    for run in sorted(glob.glob(os.path.join(args.log_dir, args.pattern))):
        name = os.path.basename(run)
        parts = name.replace("sweep__", "").split("_")
        algo, regime = parts[0], parts[1]
        label = f"{algo}-{regime}"
        adv = _read_final(run, "charts/adversary/episodic_return")
        agt = _read_final(run, "charts/agent/episodic_return")
        if adv is not None and agt is not None:
            adv_by_cond[label].append(adv)
            agt_by_cond[label].append(agt)

    # order by adv-agent asymmetry ascending (most-balanced on top)
    conds = sorted(adv_by_cond, key=lambda c: np.mean(adv_by_cond[c]) - np.mean(agt_by_cond[c]))

    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.5, 0.6 * len(conds) + 2))
    y = np.arange(len(conds))[::-1]  # top = most balanced
    for i, c in enumerate(conds):
        adv = np.array(adv_by_cond[c])
        agt = np.array(agt_by_cond[c])
        asym = adv - agt  # per-seed asymmetry
        mean, lo, hi = _bootstrap_ci(asym)
        # bar + CI
        bar = ax.barh(y[i], mean, xerr=[[mean - lo], [hi - mean]],
                      color="#d9534f" if "vanilla" in c else ("#5cb85c" if "fsp" in c else "#f0ad4e"),
                      alpha=0.75, edgecolor="black", linewidth=0.8, capsize=4)
        # per-seed markers
        ax.scatter(asym, [y[i]] * len(asym), color="black", s=30, zorder=5, alpha=0.7)
        ax.text(mean + 1.0, y[i], f"{mean:.1f}", va="center", fontsize=9)

    ax.set_yticks(y)
    ax.set_yticklabels(conds, fontsize=10)
    ax.set_xlabel("asymmetry  =  mean adversary return  −  mean agent return\n(lower = more balanced)",
                  fontsize=10)
    ax.set_title("Predator–prey asymmetry on simple_tag_v3\n(n = 3 seeds per condition, 95% bootstrap CI)",
                 fontsize=11)
    ax.axvline(0, color="black", linewidth=0.5)
    ax.grid(axis="x", linestyle=":", alpha=0.4)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
