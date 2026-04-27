"""
Aggregate TensorBoard logs across seeds and produce publication-quality figures.

Two output styles:
1. Raw learning-curve plots: x=env_step, y=metric. One line per (algo, regime),
   shaded bootstrap 95% CI across seeds. Saved as PNG.
2. rliable summary: aggregate scores (IQM with stratified bootstrap CIs;
   Agarwal et al. NeurIPS 2021). Saved as PNG.

Designed to be called after a sweep:
    python3 -m src.eval.plotting --log-dir experiments --pattern 'sweep__*' \
        --metric charts/agent/episodic_return --out reports/figs/
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def _read_scalar(run_dir: Path, tag: str) -> tuple[np.ndarray, np.ndarray]:
    """Returns (steps, values). Empty arrays if tag missing."""
    tb_dir = run_dir / "tb"
    if not tb_dir.exists():
        return np.array([]), np.array([])
    ea = EventAccumulator(str(tb_dir))
    try:
        ea.Reload()
    except Exception:
        return np.array([]), np.array([])
    if tag not in ea.Tags().get("scalars", []):
        return np.array([]), np.array([])
    events = ea.Scalars(tag)
    steps = np.array([e.step for e in events])
    vals = np.array([e.value for e in events])
    return steps, vals


def _parse_run_name(name: str) -> dict:
    """Best-effort parse: sweep__<algo>(_cont)?_<regime>_<env>_seed<n>."""
    m = re.match(r"sweep__(?P<algo>[a-z]+)(?P<cont>_cont)?_(?P<regime>vanilla|fsp|pfsp)_(?P<env>.+)_seed(?P<seed>\d+)", name)
    if not m:
        return {"algo": "?", "regime": "?", "env": "?", "seed": -1, "continuous": False, "label": name}
    d = m.groupdict()
    return {
        "algo": d["algo"], "regime": d["regime"], "env": d["env"],
        "seed": int(d["seed"]), "continuous": bool(d["cont"]),
        "label": f"{d['algo']}{d['cont'] or ''}-{d['regime']}",
    }


def collect_curves(log_dir: Path, pattern: str, metric: str) -> dict:
    """Returns: {label -> {env -> list of (steps, vals) tuples}}."""
    out: dict[str, dict[str, list[tuple[np.ndarray, np.ndarray]]]] = defaultdict(lambda: defaultdict(list))
    for d in sorted(log_dir.glob(pattern)):
        if not d.is_dir():
            continue
        meta = _parse_run_name(d.name)
        steps, vals = _read_scalar(d, metric)
        if len(steps) == 0:
            continue
        out[meta["label"]][meta["env"]].append((steps, vals))
    return out


def _aggregate_with_ci(curves: list[tuple[np.ndarray, np.ndarray]],
                       n_points: int = 50, n_boot: int = 200, ci: float = 0.95):
    """Linear-interpolate each seed onto a common grid; return (grid, mean, lo, hi)."""
    if not curves:
        return None, None, None, None
    max_step = min(c[0].max() for c in curves)
    grid = np.linspace(0, max_step, n_points)
    interp = np.stack([np.interp(grid, c[0], c[1]) for c in curves])  # (n_seeds, n_points)
    rng = np.random.default_rng(0)
    n_seeds = interp.shape[0]
    boot = np.stack([
        interp[rng.integers(0, n_seeds, size=n_seeds)].mean(axis=0)
        for _ in range(n_boot)
    ])  # (n_boot, n_points)
    lo = np.quantile(boot, (1 - ci) / 2, axis=0)
    hi = np.quantile(boot, 1 - (1 - ci) / 2, axis=0)
    mean = interp.mean(axis=0)
    return grid, mean, lo, hi


def plot_curves(curves_by_label: dict, env: str, metric: str, out_path: Path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for label in sorted(curves_by_label):
        if env not in curves_by_label[label]:
            continue
        data = curves_by_label[label][env]
        grid, mean, lo, hi = _aggregate_with_ci(data)
        if grid is None:
            continue
        line, = ax.plot(grid, mean, label=f"{label} (n={len(data)})", linewidth=2)
        ax.fill_between(grid, lo, hi, alpha=0.18, color=line.get_color())
    ax.set_xlabel("env step")
    ax.set_ylabel(metric.split("/")[-1])
    ax.set_title(f"{env} — {metric}")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    print(f"  wrote {out_path}")


def plot_iqm_summary(curves_by_label: dict, env: str, metric: str, out_path: Path) -> None:
    """rliable IQM + stratified bootstrap CI bar chart for the *final* score per condition."""
    try:
        from rliable import library as rly
        from rliable import metrics, plot_utils
    except Exception as e:
        print(f"  rliable not available ({e}); skipping IQM plot")
        return

    finals: dict[str, np.ndarray] = {}
    for label, by_env in curves_by_label.items():
        if env not in by_env:
            continue
        # Final score = mean of last 10% of each curve, per seed
        scores = []
        for steps, vals in by_env[env]:
            if len(vals) == 0:
                continue
            tail = max(1, len(vals) // 10)
            scores.append(float(np.mean(vals[-tail:])))
        if scores:
            finals[label] = np.array(scores)[:, None]  # rliable wants (n_runs, n_tasks)

    if not finals:
        print("  no data for IQM plot")
        return

    # rliable's plot_interval_estimates expects per-algo arrays of length n_metrics,
    # but aggregate_iqm returns a scalar. Wrap into a 1-element vector.
    def _agg(x: np.ndarray) -> np.ndarray:
        return np.array([metrics.aggregate_iqm(x)])

    iqm_scores, iqm_cis = rly.get_interval_estimates(finals, _agg, reps=2000)
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, max(3.0, 0.55 * len(finals) + 1.5)))
    plot_utils.plot_interval_estimates(
        iqm_scores, iqm_cis,
        metric_names=["IQM"], algorithms=list(finals),
        xlabel="IQM final score", ax=ax,
    )
    ax.set_title(f"{env} — final {metric.split('/')[-1]} (IQM, 95% bootstrap CI)")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    print(f"  wrote {out_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--log-dir", type=str, default="experiments")
    p.add_argument("--pattern", type=str, default="sweep__*")
    p.add_argument("--metrics", type=str, nargs="+",
                   default=["charts/adversary/episodic_return", "charts/agent/episodic_return"])
    p.add_argument("--out", type=str, default="reports/figs")
    args = p.parse_args()

    log_dir = Path(args.log_dir)
    out_dir = Path(args.out)
    summary = []
    for metric in args.metrics:
        curves = collect_curves(log_dir, args.pattern, metric)
        if not curves:
            print(f"[{metric}] no runs matched pattern {args.pattern}")
            continue
        envs = {env for by_env in curves.values() for env in by_env}
        for env in sorted(envs):
            stem = metric.replace("/", "_")
            plot_curves(curves, env, metric, out_dir / f"curve_{env}_{stem}.png")
            plot_iqm_summary(curves, env, metric, out_dir / f"iqm_{env}_{stem}.png")
            summary.append({"env": env, "metric": metric, "labels": sorted(curves)})

    (out_dir / "_index.json").write_text(json.dumps(summary, indent=2))
    print(f"\nsummary -> {out_dir / '_index.json'}")


if __name__ == "__main__":
    main()
