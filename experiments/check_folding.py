r"""Checks for alife/chem/folding.py (Helix): spring force = -dE/dx, then how folded peptides get in water alone
(--mode water: tune e_h here so a lone peptide is mostly coil, like magainin) and next to a flat wall
(--mode wall: e26 wall, chains start in the water above it; the result is NOT tuned).

    C:\Apps\Python314\python.exe experiments/check_folding.py --mode water --e-h 4 --steps 20000
"""
import argparse, os, sys
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from alife.chem.elements import INDEX   # noqa: E402
from alife.chem.folding import Helix, ideal, sequence   # noqa: E402
from alife.chem.molecules import chain3, coil_points   # noqa: E402
from alife.chem.world import TAILS, World   # noqa: E402
from e26_water import POLAR, fill_water, mid_z, wall   # noqa: E402
from e27_bag_water import fill_water as fill_bulk   # noqa: E402

PEPTIDE = ("pep", "pho", "lys")


def force_check():
    w = World(box=12.0, kT=1.0, seed=0, dim=3)
    ids = chain3(w, ideal(9) + 6 + np.random.default_rng(0).normal(0, 0.15, (9, 3)), sequence(9))
    h = Helix(w, [ids], INDEX["wat"])
    h.on[:] = True
    for t, s in zip(h.turns, h.turn_springs):
        h.count[s] += 1
    F, E = h.force(w.pos)
    num = np.zeros_like(F)
    for i in ids:
        for d in range(3):
            for sgn in (1, -1):
                w.pos[i, d] += sgn * 1e-6
                num[i, d] -= sgn * h.force(w.pos)[1] / 2e-6
                w.pos[i, d] -= sgn * 1e-6
    print("force check: max |F + dE/dx| =", float(np.abs(F - num).max()), " max |F| =", float(np.abs(F).max()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["water", "wall"], default="water")
    ap.add_argument("--e-h", type=float, default=4.0)
    ap.add_argument("--n-res", type=int, default=18)
    ap.add_argument("--chains", type=int, default=4)
    ap.add_argument("--ew", type=float, default=0.5)
    ap.add_argument("--kT", type=float, default=1.1)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--every", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--start", choices=["coil", "helix"], default="coil")
    args = ap.parse_args()
    force_check()
    rng = np.random.default_rng(args.seed + 1000)
    if args.mode == "water":
        w = World(box=16.0, kT=args.kT, seed=args.seed, dim=3)
    else:
        w = World(box=(20.0, 20.0, 26.0), kT=args.kT, seed=args.seed, dim=3)
        wall(w, 8.0, 18, 20, 0.5, np.zeros((0, 2)))
    for p in POLAR:
        w.rules.set_pair_eps("wat", p, args.ew)
    w.rules.set_pair_eps("wat", "wat", args.ew)
    chains = []
    box = w.box()
    while len(chains) < args.chains:
        c = rng.uniform(0, 1, 3) * box
        if args.mode == "wall":
            c[2] = 17.5   # water above the wall (wall middle at 8, heads at ~10.5)
        others = cKDTree(w._wrapped(), boxsize=box) if w.n else None
        ok = lambda q: (others is None or others.query(q % box)[0] > 1.5) and (
            args.mode == "water" or 13.5 < q[2] < 22.5)
        if args.start == "coil":
            pts = coil_points(rng, c, args.n_res, ok)
        else:   # ready-folded helix, random direction
            q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
            pts = c + (ideal(args.n_res) - ideal(args.n_res).mean(0)) @ q.T
            if not all(ok(x) for x in pts):
                pts = None
        if pts is None:
            continue
        chains.append(chain3(w, pts, sequence(args.n_res)))
    w.repel_inside = tuple(INDEX[t] for t in PEPTIDE)
    if args.mode == "wall":
        fill_water(w, 0.75, 8.0)
    else:
        fill_bulk(w, 0.75, np.zeros(3), -100.0)   # e27 filler with no shell to skip
    w.step(300, max_force=50)
    w.t = 0
    h = Helix(w, chains, INDEX["wat"], e_h=args.e_h)
    if args.start == "helix":
        h.on[:] = True
        for ids in h.turn_springs:
            h.count[ids] += 1
    zm = mid_z(w) if args.mode == "wall" else 0
    print("beads", w.n, "n_ref", h.dryness() is not None and round(h.n_ref, 2), flush=True)
    rows = []
    while w.t < args.steps:
        for _ in range(args.every // h.every):
            w.step(h.every)
            h.react()
        f = h.per_chain(args.n_res)
        dry = h.dryness().reshape(len(chains), -1).mean(1)
        line = f"step {w.t} helix " + " ".join(f"{x:.2f}" for x in f) + " dry " + " ".join(f"{x:.2f}" for x in dry)
        if args.mode == "wall":
            p = w._wrapped()
            hz = [float(np.mean((p[c, 2] - zm + box[2] / 2) % box[2] - box[2] / 2)) for c in chains]
            line += " height " + " ".join(f"{x:.1f}" for x in hz)
        rows.append(f)
        print(line, flush=True)
    rows = np.array(rows)
    print("mean helix (2nd half):", round(float(rows[len(rows) // 2:].mean()), 3))


if __name__ == "__main__":
    main()
