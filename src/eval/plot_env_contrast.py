"""
Two-panel asymmetry comparison: simple_tag (asymmetric 3v1) vs simple_push
(symmetric 1v1), for the 6 on-policy conditions. Tests whether the F5
algorithm x regime interaction effect is environment-specific.

Output: reports/IS_report/figs/env_contrast_asymmetry.png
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
    r"sweep__(?P<algo>[a-z]+)(?:_cont)?_(?P<regime>vanilla|fsp|pfsp)_(?P<env>.+)_seed(?P<seed>\d+)"
)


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


def _collect(log_dir: str, env_id: str) -> dict[str, np.ndarray]:
    """{label -> array of per-seed asymmetries} for the given env."""
    adv_by: dict[str, list[float]] = defaultdict(list)
    agt_by: dict[str, list[float]] = defaultdict(list)
    for run in sorted(glob.glob(os.path.join(log_dir, "sweep__*"))):
        m = _RUN_RE.match(os.path.basename(run))
        if not m or m.group("env") != env_id:
            continue
        if m.group("algo") not in ("ippo", "mappo"):
            continue
        label = f"{m.group('algo')}-{m.group('regime')}"
        adv = _read_final(run, "charts/adversary/episodic_return")
        agt = _read_final(run, "charts/agent/episodic_return")
        if adv is not None and agt is not None:
            adv_by[label].append(adv)
            agt_by[label].append(agt)
    return {k: np.array(adv_by[k]) - np.array(agt_by[k]) for k in adv_by}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--log-dir", type=str, default="experiments")
    p.add_argument("--out", type=str,
                   default="reports/IS_report/figs/env_contrast_asymmetry.png")
    args = p.parse_args()

    tag = _collect(args.log_dir, "simple_tag_v3")
    push = _collect(args.log_dir, "simple_push_v3")

    conds = ["ippo-vanilla", "ippo-fsp", "ippo-pfsp",
             "mappo-vanilla", "mappo-fsp", "mappo-pfsp"]

    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    titles = [
        ("simple_tag_v3 (3v1 asymmetric)", tag),
        ("simple_push_v3 (1v1 symmetric)", push),
    ]
    for ax, (title, data) in zip(axes, titles):
        y = np.arange(len(conds))[::-1]
        for i, c in enumerate(conds):
            if c not in data or len(data[c]) == 0:
                continue
            asym = data[c]
            mean, lo, hi = _bootstrap_ci(asym)
            color = ("#d9534f" if "vanilla" in c
                     else "#5cb85c" if "-fsp" in c else "#f0ad4e")
            ax.barh(y[i], mean, xerr=[[mean - lo], [hi - mean]],
                    color=color, alpha=0.75, edgecolor="black",
                    linewidth=0.8, capsize=4)
            ax.scatter(asym, [y[i]] * len(asym),
                       color="black", s=24, zorder=5, alpha=0.7)
            ax.text(mean + (hi - mean) + max(data[c].max() * 0.02, 0.05),
                    y[i], f"{mean:.1f}", va="center", fontsize=9)
        ax.set_yticks(y)
        ax.set_yticklabels(conds)
        ax.set_xlabel("asymmetry  (adv − agent mean return)")
        ax.set_title(title, fontsize=11)
        ax.axvline(0, color="black", linewidth=0.6)
        ax.grid(axis="x", linestyle=":", alpha=0.5)

    fig.suptitle(
        "Algorithm × regime interaction: asymmetric vs symmetric env  "
        "(n=3 seeds, 500K steps, 95% bootstrap CI)",
        fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=160, bbox_inches="tight")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
