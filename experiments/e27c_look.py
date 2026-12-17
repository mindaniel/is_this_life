r"""Cut through the middle of e27c bags (slab 3 beads thick) at 200k: plain charged bag, stiff +3 ladders, folding +3
chains, chains + tar in light. Water light blue (started inside: darker), probes red, peptide green (water-loving) /
dark brown (oily) / blue (lys +), tar black.

    C:\Apps\Python314\python.exe experiments/e27c_look.py [seed]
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
RUNS = [("_n0_water_L7_ph5_p", "plain charged bag"), ("_L7_k3_ph5_p", "stiff ladders, +3 each"),
        ("_chain18e8_ph5_p", "folding chains, +3 each"), ("_tar30_light_", "chains + tar, light (inside acid)")]
color = np.array([e[4] for e in ELEMENTS], dtype=object)
color[INDEX["pep"]] = "#2CA02C"
color[INDEX["pho"]] = "#5B2C06"
color[INDEX["lys"]] = "#1f4fd1"
color[INDEX["tar"]] = "#000000"
fig, axs = plt.subplots(1, 4, figsize=(20, 5.6))
for ax, (key, title) in zip(axs, RUNS):
    w, ex = World.load(glob.glob(f"runs/e27c/bagw_*{key}*_s{seed}_state.pkl")[0])
    _, c, _ = biggest(w)
    x = offset(w, w._wrapped(), c)
    band = np.abs(x[:, 2]) < 1.5
    wat = w.type == INDEX["wat"]
    start_in = np.zeros(w.n, bool)
    start_in[ex["water"][ex["start_in"]]] = True
    probe = np.zeros(w.n, bool)
    probe[ex["probes"]] = True
    for m, col, a in ((band & wat & ~start_in, "#9ecae1", 0.5), (band & wat & start_in, "#3182bd", 0.8)):
        ax.scatter(x[m, 0], x[m, 1], s=14, c=col, alpha=a, edgecolors="none")
    m = band & ~wat & ~probe
    ax.scatter(x[m, 0], x[m, 1], s=24, c=color[w.type[m]], edgecolors="none")
    m = band & probe
    ax.scatter(x[m, 0], x[m, 1], s=60, c="red", edgecolors="k", linewidths=0.5)
    ax.set_xlim(-16, 16); ax.set_ylim(-16, 16); ax.set_aspect("equal")
    ax.set_title(f"{title}, 200k steps", fontsize=10)
fig.suptitle(f"e27c cut through the bag (seed {seed}): outside water light blue, water that started inside dark blue, "
             "probes red, peptide green/brown/blue(+), tar black", fontsize=10)
fig.tight_layout()
out = f"runs/e27c/e27c_cut_s{seed}.png"
fig.savefig(out, dpi=110)
print("saved", out)
