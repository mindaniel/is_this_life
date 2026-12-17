r"""Plot e27c runs (bag in water beads, fatty-acid heads at pH 5): charged peptides, folding chains, tar light pump.

    C:\Apps\Python314\python.exe experiments/e27c_plot.py
"""
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from alife.chem.analysis import water_pockets3   # noqa: E402
from alife.chem.world import World   # noqa: E402


def swapped(f):
    """Water beads that changed side by the end, by flood fill (water sealed inside the wall, water_pockets3).
    The wall's-local-middle count (e27_plot.swapped) miscounts water next to peptide clumps lying on bumps of the
    wall here (78-287 'crossings' with the inside water count unchanged), so it is not used."""
    w, ex = World.load(f.replace(".csv", "_state.pkl"))
    _, _, now_in = water_pockets3(w, beads=ex["water"], near_water=True)
    return int((ex["start_in"] != now_in).sum())

SETUPS = [("_n0_water_L7_ph5_p", "plain charged bag", "#7f7f7f"),
          ("_L7_k3_ph5_p", "stiff ladders, +3 each", "#1f77b4"),
          ("_chain18e8_ph5_p", "folding chains, +3 each", "#2ca02c"),
          ("_chain18e8_lys0_ph5_p", "folding chains, no charge", "#9467bd"),
          ("_tar30_light_", "chains + tar, light", "#d62728"),
          ("_tar30_dark_", "chains + tar, dark", "#ff7f0e")]


def runs(key):
    out = []
    for f in sorted(glob.glob(f"runs/e27c/bagw_*{key}*_s?.csv")):
        try:
            d = pd.read_csv(f)
        except pd.errors.EmptyDataError:
            continue
        if len(d) > 1:
            out.append((f, d))
    return out


fig, ax = plt.subplots(2, 3, figsize=(17, 8.5))
ax = ax.ravel()
for x, (key, label, col) in enumerate(SETUPS):
    for k, (f, d) in enumerate(runs(key)):
        lab = label if k == 0 else None
        t = d.step / 1000
        if "_n0_" not in key:
            ax[0].plot(t, 100 * (d.span + d.flat) / 90, color=col, lw=1.2, label=lab)
            ax[1].plot(t, 100 * d.span / 90, color=col, lw=1.2, label=lab)
        if "helix_wall" in d and d.helix.notna().any() and "chain" in f:
            half = d[d.step >= d.step.iloc[-1] / 2]
            hw, hf = pd.to_numeric(half.helix_wall, errors="coerce").mean(), pd.to_numeric(half.helix_free, errors="coerce").mean()
            ax[2].scatter(x + 0.1 * (k - 1) - 0.15, hf, color=col, marker="o", s=40, label=lab, zorder=3)
            ax[2].scatter(x + 0.1 * (k - 1) + 0.15, hw, color=col, marker="^", s=55, zorder=3)
        dq = (d.q_in - d.q_out).rolling(10, min_periods=1).mean()
        ax[3].plot(t, dq, color=col, lw=1.2, label=lab)
        ax[4].plot(t, d.probes_in, color=col, lw=1.2, label=lab)
        if d.step.iloc[-1] > 0 and os.path.exists(f.replace(".csv", "_state.pkl")):
            ax[5].scatter(x + 0.12 * (k - 1), swapped(f), color=col, s=40, label=lab, zorder=3)
titles = ["peptides on or in the wall (% of 90)", "peptides standing across the wall (%)",
          "folded share, 2nd half: o = in water, ^ = at the wall", "inner minus outer charged share\n(negative = inside more acid)",
          "probes still inside (of 30)", "water beads that changed side by the end\n(saved state, flood fill of the sealed inside)"]
for a, ti in zip(ax, titles):
    a.set_title(ti, fontsize=10)
    a.grid(alpha=0.3)
for a in (ax[0], ax[1], ax[3], ax[4]):
    a.set_xlabel("thousand steps")
for a in (ax[2], ax[5]):
    a.set_xticks(range(len(SETUPS)), ["plain", "ladder+", "chain+", "chain0", "tar light", "tar dark"], fontsize=8)
ax[0].set_ylim(-2, 102); ax[1].set_ylim(-2, 102); ax[2].set_ylim(-0.02, 1.02); ax[4].set_ylim(0, 31)
ax[3].axhline(0, color="k", lw=0.8)
ax[0].legend(fontsize=8, loc="upper left")
fig.suptitle("e27c: charged wall (pH 5), charged / folding peptides, tar light pump (3 seeds each)", fontsize=11)
fig.tight_layout()
fig.savefig("runs/e27c/e27c.png", dpi=110)
print("saved runs/e27c/e27c.png")
