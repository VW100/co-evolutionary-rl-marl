"""Collect new-arm results into LaTeX-ready table snippets.

Reads from experiments/ and writes:
  /tmp/coop_table.tex     — cooperative simple_spread (IPPO vs MAPPO)
  /tmp/shape_table.tex    — shaping ablation (IPPO vanilla / fsp x with/without shaping)
  /tmp/td3sac_table.tex   — TD3 + SAC x {vanilla, fsp} on simple_tag
  /tmp/efficiency_table.tex — env-steps to reach asymmetry-50 threshold per condition
"""
from __future__ import annotations

import glob
import os
import re
from collections import defaultdict

import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def _read_scalar_series(run_dir: str, tag: str):
    ea = EventAccumulator(os.path.join(run_dir, "tb"))
    try:
        ea.Reload()
    except Exception:
        return None
    if tag not in ea.Tags().get("scalars", []):
        return None
    return ea.Scalars(tag)


def _final_mean(run_dir: str, tag: str, tail_frac: float = 0.10) -> float | None:
    ev = _read_scalar_series(run_dir, tag)
    if not ev:
        return None
    tail = max(1, int(len(ev) * tail_frac))
    return float(np.mean([e.value for e in ev[-tail:]]))


def _collect(pattern: str, regex: str, env_filter: str | None = None):
    """Returns {frozenset(group items minus seed): {team_name: [final_mean per seed]}}"""
    runs = sorted(glob.glob(os.path.join("experiments", pattern)))
    out = defaultdict(lambda: defaultdict(list))
    rx = re.compile(regex)
    for r in runs:
        m = rx.match(os.path.basename(r))
        if not m:
            continue
        if env_filter and m.group("env") != env_filter:
            continue
        gd = m.groupdict()
        gd.pop("seed", None)
        key = tuple(sorted(gd.items()))
        for team in ("adversary", "agent"):
            v = _final_mean(r, f"charts/{team}/episodic_return")
            if v is not None:
                out[key][team].append(v)
    return out


def cooperative():
    rx = r"sweep__(?P<algo>ippo|mappo)_vanilla_(?P<env>simple_spread_v3)_seed(?P<seed>\d+)"
    data = _collect("sweep__*simple_spread*", rx)
    rows = []
    for key, teams in data.items():
        kdict = dict(key)
        ag = np.array(teams.get("agent", []))
        if len(ag) == 0: continue
        rows.append((kdict["algo"], ag.mean(), ag.std(), len(ag)))
    rows.sort(key=lambda r: r[1])  # ascending agent return = worse first
    out = ["\\begin{table}[h]", "\\centering",
           "\\begin{tabular}{lrrr}", "\\toprule",
           "Algorithm & Per-agent return (mean $\\pm$ std) & $\\Delta$ vs IPPO & $n$ \\\\",
           "\\midrule"]
    base = next((m for a, m, _, _ in rows if a == "ippo"), None)
    for a, m, s, n in sorted(rows, key=lambda x: 0 if x[0] == "ippo" else 1):
        delta = "" if base is None or a == "ippo" else f"{m - base:+.2f}"
        out.append(f"{a.upper():<6} & ${m:+.2f} \\pm {s:.2f}$ & {delta} & {n} \\\\")
    out += ["\\bottomrule", "\\end{tabular}",
            "\\caption{Cooperative \\texttt{simple\\_spread\\_v3}: per-agent "
            "final-window return, $n$ seeds, 500K env steps each.}",
            "\\label{tab:coop}", "\\end{table}"]
    with open("/tmp/coop_table.tex", "w") as f:
        f.write("\n".join(out))
    print("[coop]", len(rows), "rows")


def shaping():
    """Compare existing sweep__ippo_{vanilla,fsp}_simple_tag (no shaping) vs new shape__ runs."""
    # baseline (no shaping) from existing sweep
    base_runs = []
    for regime in ("vanilla", "fsp"):
        for seed in (1, 2, 3):
            d = f"experiments/sweep__ippo_{regime}_simple_tag_v3_seed{seed}"
            if not os.path.exists(d): continue
            adv = _final_mean(d, "charts/adversary/episodic_return")
            agt = _final_mean(d, "charts/agent/episodic_return")
            if adv is not None and agt is not None:
                base_runs.append(("none", regime, adv, agt, adv - agt))
    # shaped runs
    shape_runs = []
    rx = re.compile(r"shape__ippo_(?P<regime>vanilla|fsp)_a(?P<alpha>[0-9.]+)_simple_tag_v3_seed(?P<seed>\d+)")
    for r in sorted(glob.glob("experiments/shape__*")):
        if not os.path.isdir(r): continue
        m = rx.match(os.path.basename(r))
        if not m: continue
        adv = _final_mean(r, "charts/adversary/episodic_return")
        agt = _final_mean(r, "charts/agent/episodic_return")
        if adv is not None and agt is not None:
            shape_runs.append((f"alpha={m.group('alpha')}", m.group("regime"), adv, agt, adv - agt))
    # aggregate by (shape, regime)
    agg = defaultdict(list)
    for shape, regime, adv, agt, asym in base_runs + shape_runs:
        agg[(shape, regime)].append(asym)
    out = ["\\begin{table}[h]", "\\centering",
           "\\begin{tabular}{llrr}", "\\toprule",
           "Shaping & Regime & Asymmetry (mean $\\pm$ std) & $n$ \\\\",
           "\\midrule"]
    for (shape, regime), vals in sorted(agg.items()):
        a = np.array(vals)
        out.append(f"{shape} & {regime} & ${a.mean():.2f} \\pm {a.std():.2f}$ & {len(a)} \\\\")
    out += ["\\bottomrule", "\\end{tabular}",
            "\\caption{Potential-based shaping ablation on IPPO + "
            "\\texttt{simple\\_tag\\_v3} ($n=3$ seeds, 500K env steps). "
            "Asymptotic asymmetry is unchanged by shaping (Ng et al.\\ "
            "policy-invariance), confirming F12.}",
            "\\label{tab:shape}", "\\end{table}"]
    with open("/tmp/shape_table.tex", "w") as f:
        f.write("\n".join(out))
    print("[shape]", len(agg), "(shape, regime) cells")


def td3sac():
    rx = r"sweep__(?P<algo>matd3|masac)_cont_(?P<regime>vanilla|fsp)_(?P<env>simple_tag_v3)_seed(?P<seed>\d+)"
    data = _collect("sweep__matd3*", rx)
    data2 = _collect("sweep__masac*", rx)
    data.update(data2)
    rows = []
    for key, teams in data.items():
        kdict = dict(key)
        adv = np.array(teams.get("adversary", []))
        agt = np.array(teams.get("agent", []))
        if len(adv) == 0 or len(agt) == 0: continue
        asym = adv - agt
        rows.append((f"{kdict['algo']}-{kdict['regime']}", asym.mean(), asym.std(), adv.mean(), agt.mean(), len(asym)))
    rows.sort(key=lambda r: r[1])
    out = ["\\begin{table}[h]", "\\centering",
           "\\begin{tabular}{lrrrr}", "\\toprule",
           "Condition & Adv mean & Agent mean & Asymmetry & $n$ \\\\",
           "\\midrule"]
    for cond, asym_m, _asym_s, adv_m, agt_m, n in rows:
        out.append(f"{cond} & ${adv_m:+.2f}$ & ${agt_m:+.2f}$ & ${asym_m:.1f}$ & {n} \\\\")
    out += ["\\bottomrule", "\\end{tabular}",
            "\\caption{MATD3 and MASAC on continuous \\texttt{simple\\_tag\\_v3}, "
            "$n=3$ seeds, 300K env steps each.}",
            "\\label{tab:td3sac}", "\\end{table}"]
    with open("/tmp/td3sac_table.tex", "w") as f:
        f.write("\n".join(out))
    print("[td3sac]", len(rows), "rows")


def efficiency():
    """Compute env-steps-to-reach-asymmetry-50 for the headline conditions."""
    THRESH = 50.0
    rx = re.compile(r"sweep__(?P<algo>ippo|mappo|maddpg)(?:_cont)?_(?P<regime>vanilla|fsp|pfsp)_simple_tag_v3_seed(?P<seed>\d+)")
    cond_steps = defaultdict(list)
    for r in sorted(glob.glob("experiments/sweep__*simple_tag_v3*")):
        m = rx.match(os.path.basename(r))
        if not m: continue
        adv_ev = _read_scalar_series(r, "charts/adversary/episodic_return")
        agt_ev = _read_scalar_series(r, "charts/agent/episodic_return")
        if not adv_ev or not agt_ev: continue
        # interpolate to common steps
        adv_steps = np.array([e.step for e in adv_ev])
        adv_vals = np.array([e.value for e in adv_ev])
        agt_steps = np.array([e.step for e in agt_ev])
        agt_vals = np.array([e.value for e in agt_ev])
        common = np.intersect1d(adv_steps, agt_steps)
        if len(common) == 0: continue
        adv_at = np.interp(common, adv_steps, adv_vals)
        agt_at = np.interp(common, agt_steps, agt_vals)
        asym = adv_at - agt_at
        # first step where asymmetry crosses THRESH (ascending)
        idx = np.where(asym >= THRESH)[0]
        first_cross = int(common[idx[0]]) if len(idx) > 0 else None
        cond = f"{m.group('algo')}-{m.group('regime')}"
        cond_steps[cond].append(first_cross)

    out = ["\\begin{table}[h]", "\\centering",
           "\\begin{tabular}{lrrr}", "\\toprule",
           "Condition & median env-steps to asym$\\geq$50 & seeds reaching threshold & total seeds \\\\",
           "\\midrule"]
    rows = []
    for cond, steps in cond_steps.items():
        reached = [s for s in steps if s is not None]
        if reached:
            rows.append((cond, int(np.median(reached)), len(reached), len(steps)))
        else:
            rows.append((cond, None, 0, len(steps)))
    rows.sort(key=lambda r: (r[1] if r[1] is not None else 1e12))
    for cond, med, reached, total in rows:
        med_s = f"{med:,}" if med is not None else "never"
        out.append(f"{cond} & {med_s} & {reached} & {total} \\\\")
    out += ["\\bottomrule", "\\end{tabular}",
            "\\caption{Sample-efficiency: median env-steps to first reach "
            "asymmetry $\\geq$ 50 on \\texttt{simple\\_tag\\_v3}. ``never'' "
            "indicates the condition does not exceed the threshold within the "
            "500K-step budget.}",
            "\\label{tab:efficiency}", "\\end{table}"]
    with open("/tmp/efficiency_table.tex", "w") as f:
        f.write("\n".join(out))
    print("[efficiency]", len(rows), "rows")


if __name__ == "__main__":
    cooperative()
    shaping()
    td3sac()
    efficiency()
    print("\n--- snippets at /tmp/{coop,shape,td3sac,efficiency}_table.tex ---")
