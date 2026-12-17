"""Draws the README figure: predator-prey gap for each algorithm and opponent regime.

The numbers are the final-window means over 3 seeds from reports/IS_report/results_summary.md.
python scripts/plot_summary.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import get_font_names

GAP = {  # algorithm: (latest opponent only, FSP, PFSP)
    "IPPO": (53.7, 47.0, 46.5),
    "MAPPO": (61.6, 42.4, 46.4),
    "MADDPG": (123.9, 55.1, 83.8),
}
INK, MUTED, GRID, BLUE, ORANGE = "#191919", "#666666", "#e6e6e6", "#257de0", "#f47230"
FONTS = get_font_names()
plt.rcParams.update({"font.family": [f for f in ("Segoe UI", "Arial", "DejaVu Sans") if f in FONTS], "font.size": 11,
                     "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": INK, "ytick.color": MUTED,
                     "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID,
                     "axes.axisbelow": True, "ytick.major.size": 0, "xtick.major.size": 0, "savefig.dpi": 200,
                     "figure.facecolor": "white", "legend.frameon": False})

fig, ax = plt.subplots(figsize=(8, 4))
regimes = (("Latest opponent only", "#9a9a9a"), ("Past opponents (FSP)", BLUE),
           ("Past opponents, harder ones more often (PFSP)", ORANGE))
for k, (label, color) in enumerate(regimes):
    x = [i + (k - 1) * 0.27 for i in range(len(GAP))]
    values = [v[k] for v in GAP.values()]
    ax.bar(x, values, width=0.25, color=color, label=label)
    for a, v in zip(x, values):
        ax.text(a, v + 2, f"{v:.1f}", ha="center", fontsize=9)
ax.set_xticks(range(len(GAP)), list(GAP))
ax.set(ylabel="Predator return minus prey return", ylim=(0, 135))
ax.set_title("Training against past opponents evens out the match", loc="left", fontsize=12, fontweight="bold", pad=24)
ax.text(0, 1.03, "Lower is a more even match. Mean of 3 seeds at 500,000 steps", transform=ax.transAxes, color=MUTED,
        fontsize=10)
fig.legend(*ax.get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, -0.07), ncols=3, fontsize=10)
out = Path(__file__).resolve().parents[1] / "reports" / "asymmetry_summary.png"
fig.savefig(out, bbox_inches="tight")
print(out)
