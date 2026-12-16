r"""Cut through the middle of e27 bags (slab 3 beads thick): plain bag, 90 peptides from water, 90 in wall (shortcut).
Water beads light blue (started inside: darker), probes red, peptide green (water-loving) / dark brown (oily).

    C:\Apps\Python314\python.exe experiments/e27_look.py [seed]
"""
import glob
import os
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from alife.chem.elements import ELEMENTS, INDEX   # noqa: E402
from alife.chem.world import World   # noqa: E402
from e15_split3d import biggest, offset   # noqa: E402

seed = sys.argv[1] if len(sys.argv) > 1 else "0"
RUNS = [("_n0_water_", "plain bag"), ("_n90_water_", "90 peptides started in water"),
        ("_n90_wall_", "90 peptides started in wall (shortcut)")]
color = np.array([e[4] for e in ELEMENTS], dtype=object)
color[INDEX["pep"]] = "#2CA02C"
color[INDEX["pho"]] = "#5B2C06"
fig, axs = plt.subplots(1, 3, figsize=(16, 5.6))
for ax, (key, title) in zip(axs, RUNS):
    w, ex = World.load(glob.glob(f"runs/e27/bagw_*{key}*_s{seed}_state.pkl")[0])
    _, c, _ = biggest(w)
    x = offset(w, w._wrapped(), c)
    band = np.abs(x[:, 2]) < 1.5
    wat = w.type == INDEX["wat"]
    start_in = np.zeros(w.n, bool)
    start_in[ex["water"][ex["start_in"]]] = True
    probe = np.zeros(w.n, bool)
    probe[ex["probes"]] = True
    for m, col, s, a in ((band & wat & ~start_in, "#9ecae1", 14, 0.5), (band & wat & start_in, "#3182bd", 14, 0.8)):
        ax.scatter(x[m, 0], x[m, 1], s=s, c=col, alpha=a, edgecolors="none")
    m = band & ~wat & ~probe
    ax.scatter(x[m, 0], x[m, 1], s=24, c=color[w.type[m]], edgecolors="none")
    m = band & probe
    ax.scatter(x[m, 0], x[m, 1], s=60, c="red", edgecolors="k", linewidths=0.5)
    ax.set_xlim(-15, 15); ax.set_ylim(-15, 15); ax.set_aspect("equal")
    ax.set_title(f"{title}, 200k steps", fontsize=10)
fig.suptitle(f"e27 cut through the bag (seed {seed}): outside water light blue, water that started inside dark blue, "
             "probes red, peptide green/brown", fontsize=10)
fig.tight_layout()
out = f"runs/e27/e27_cut_s{seed}.png"
fig.savefig(out, dpi=110)
print("saved", out)
