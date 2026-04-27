"""
Render a cross-play tournament log (from src.eval.run_cross_play) as a heatmap.

Parses the "adv[i] vs agt[j]: adv_R=... agt_R=... adv_winrate=..." lines out of
the log file; does not require re-running the tournament.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np


_LINE_RE = re.compile(
    r"adv\[(\d+)\]\s+vs\s+agt\[(\d+)\]:\s+adv_R=([-+]?\d+\.\d+)\s+agt_R=([-+]?\d+\.\d+)\s+adv_winrate=([\d.]+)"
)
_HEADER_RE = re.compile(r"loaded (\d+) runs:\s+\[(.*)\]")


def parse_log(path: Path) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    text = path.read_text()
    m = _HEADER_RE.search(text)
    if not m:
        raise ValueError(f"couldn't find 'loaded N runs' header in {path}")
    labels = [lbl.strip().strip("'") for lbl in m.group(2).split(",")]
    N = len(labels)
    adv = np.zeros((N, N), dtype=np.float32)
    agt = np.zeros((N, N), dtype=np.float32)
    win = np.zeros((N, N), dtype=np.float32)
    for line in text.splitlines():
        m = _LINE_RE.search(line)
        if not m:
            continue
        i, j = int(m.group(1)), int(m.group(2))
        adv[i, j] = float(m.group(3))
        agt[i, j] = float(m.group(4))
        win[i, j] = float(m.group(5))
    return labels, adv, agt, win


def render_heatmap(mat: np.ndarray, labels: list[str], title: str, out_path: Path,
                   cmap: str = "RdBu_r", center: float | None = None,
                   fmt: str = "{:+.1f}") -> None:
    import matplotlib.pyplot as plt
    short = [l.replace("sweep__", "").replace("_simple_tag_v3_seed1", "") for l in labels]
    N = len(labels)
    fig, ax = plt.subplots(figsize=(1.0 * N + 2.5, 1.0 * N + 2.0))
    if center is not None:
        lim = max(abs(mat.min() - center), abs(mat.max() - center))
        im = ax.imshow(mat, cmap=cmap, vmin=center - lim, vmax=center + lim)
    else:
        im = ax.imshow(mat, cmap=cmap)
    ax.set_xticks(np.arange(N))
    ax.set_yticks(np.arange(N))
    ax.set_xticklabels(short, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(short, fontsize=9)
    ax.set_xlabel("agent source")
    ax.set_ylabel("adversary source")
    for i in range(N):
        for j in range(N):
            ax.text(j, i, fmt.format(mat[i, j]), ha="center", va="center",
                    fontsize=9,
                    color="white" if abs(mat[i, j] - (center or 0)) > (mat.max() - mat.min()) / 3 else "black")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"wrote {out_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--log", type=str, required=True)
    p.add_argument("--out-dir", type=str, default="reports/IS_report/figs")
    args = p.parse_args()

    labels, adv, agt, win = parse_log(Path(args.log))
    out_dir = Path(args.out_dir)
    tag = Path(args.log).stem.lstrip("_")

    render_heatmap(adv, labels, "Adversary mean return in cross-play",
                   out_dir / f"{tag}_adv_return.png", cmap="RdBu_r", center=0.0)
    render_heatmap(agt, labels, "Agent mean return in cross-play",
                   out_dir / f"{tag}_agt_return.png", cmap="RdBu", center=0.0)
    render_heatmap(win, labels, "Adversary win-rate in cross-play",
                   out_dir / f"{tag}_adv_winrate.png", cmap="RdBu_r", center=0.5,
                   fmt="{:.2f}")


if __name__ == "__main__":
    main()
