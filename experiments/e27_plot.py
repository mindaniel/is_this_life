r"""Plot e27 runs (bag in water beads): peptides that got into the wall, standing across it, water swapped
through the wall, probes still inside.

    C:\Apps\Python314\python.exe experiments/e27_plot.py
"""
import glob
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import os
import sys
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from alife.chem.world import World   # noqa: E402
from e15_split3d import biggest   # noqa: E402
from e27_bag_water import local_side   # noqa: E402


def swapped(f):
    """Water beads that changed side by the end, counted from the wall's local middle (saved end state)."""
    w, ex = World.load(f.replace(".csv", "_state.pkl"))
    mask, c, _ = biggest(w)
    now_in = local_side(w, ex["water"], mask, c) < 0
    return int((ex["start_in"] != now_in).sum())

SETUPS = [("_n90_water_", "90 peptides, start in water", "#2ca02c"),
          ("_n45_water_", "45 peptides, start in water", "#1f77b4"),
          ("_n90_wall_", "90 peptides, start in wall (shortcut)", "#d62728"),
          ("_n0_water_", "plain bag", "#7f7f7f")]
fig, ax = plt.subplots(1, 4, figsize=(17, 4.2))
for x, (key, label, col) in enumerate(SETUPS):
    for k, f in enumerate(sorted(glob.glob(f"runs/e27/bagw_*{key}*_s?.csv"))):
        try:
            d = pd.read_csv(f)
        except pd.errors.EmptyDataError:
            continue
        lab = label if k == 0 else None
        t = d.step / 1000
        if "_n0_" not in key:
            n = int(key.split("_n")[1].split("_")[0])
            ax[0].plot(t, 100 * (d.span + d.flat) / n, color=col, lw=1.3, label=lab)
            ax[1].plot(t, 100 * d.span / n, color=col, lw=1.3, label=lab)
        if d.step.iloc[-1] > 0 and os.path.exists(f.replace(".csv", "_state.pkl")):
            ax[2].scatter(x + 0.12 * (k - 1), swapped(f), color=col, s=40, label=lab, zorder=3)
        ax[3].plot(t, d.probes_in, color=col, lw=1.3, label=lab)
titles = ["peptides in the wall (% of all)", "peptides standing across the wall (%)",
          "water beads that changed side by the end\n(counted from the wall's local middle)", "probes still inside (of 30)"]
for a, ti in zip(ax, titles):
    a.set_title(ti, fontsize=10)
    a.set_xlabel("thousand steps")
    a.grid(alpha=0.3)
ax[2].set_xticks(range(4), ["90 water", "45 water", "90 wall", "plain"], fontsize=8)
ax[2].set_xlabel("setup")
ax[0].set_ylim(-2, 102); ax[1].set_ylim(-2, 102); ax[3].set_ylim(0, 31)
ax[3].legend(fontsize=8, loc="lower left")
fig.suptitle("e27: bag in real water, peptides must find the wall themselves (3 seeds each)", fontsize=11)
fig.tight_layout()
fig.savefig("runs/e27/e27_bag_water.png", dpi=110)
print("saved runs/e27/e27_bag_water.png")
