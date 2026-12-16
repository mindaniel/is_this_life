r"""e27: a bag in real water, peptides start loose in the water. Do they get in by themselves and make it leak?

e26 used a flat patch with the peptides already standing in it. Here, more natural: a closed fatty-acid bag
(e24/e25 build) floats in water beads (e26 `wat`, stickiness --ew); the peptides start scattered in the water
outside and must find the wall themselves. Nothing says "go in" or "make a hole": oily beads are pushed out of
water only because water sticks to itself and not to them (the real hydrophobic effect, now from beads).

Inside the bag: probes (small carb) and sugar, sugar also outside (no osmotic push). Logged every --every steps:
  wall, R           lipids in the bag wall, its radius
  probes_in, sugar_in
  wat_out           water beads that started inside and are now outside (and wat_in: started outside, now inside)
  span / flat / free   peptides standing across the wall / lying in it / in the water
  pep_cluster, clusters3

--start wall puts them in the wall instead (shortcut, as e25/e26). --peptides 0 = plain bag.

    C:\Apps\Python314\python.exe experiments/e27_bag_water.py --peptides 90 --seed 0
"""
import argparse, csv, os, sys, time
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from alife.chem.elements import INDEX   # noqa: E402
from alife.chem.molecules import peptide3, peptide_points   # noqa: E402
from alife.chem.world import TAILS, World   # noqa: E402
from e15_split3d import biggest, offset, scatter_fast   # noqa: E402
from e25_peptide import bag, peptide_stats, perp, random_dirs   # noqa: E402
from e26_water import POLAR   # noqa: E402

WAT = INDEX["wat"]
FIELDS = ["step", "wall", "R", "probes_in", "sugar_in", "wat_out", "wat_in", "span", "flat", "free",
          "pep_cluster", "clusters3"]


def fill_water(w, rho, mid, R, half=2.9, gap=0.85):
    """Water beads on a jittered cubic lattice at density rho, outside the wall shell and away from all beads."""
    a = rho ** (-1 / 3)
    n = max(1, int(round(w.L / a)))
    g = (np.stack(np.meshgrid(*[np.arange(n) + 0.5] * 3, indexing="ij"), -1).reshape(-1, 3) * w.L / n
         + w.rng.uniform(-0.05, 0.05, (n ** 3, 3)))
    r = np.linalg.norm(offset(w, g, mid), axis=1)
    g = g[np.abs(r - R) > half]
    g = g[cKDTree(w._wrapped(), boxsize=w.L).query(g % w.L)[0] > gap]
    for p in g:
        w.add_molecule([p], ["wat"])
    return np.arange(w.n - len(g), w.n)


def local_side(w, idx, mask, c, k=16):
    """Distance of beads idx from the bag wall's LOCAL middle (mean radius of the k nearest tail beads of the wall),
    negative = inside. Comparing with one median radius counts water riding over a bump of the wall as a crossing
    (the raw wat_in/wat_out columns of the first e27 runs did that; e27_plot recounts the saved ends this way)."""
    p = w._wrapped()
    xt = offset(w, p[mask & np.isin(w.type, TAILS)], c)
    rt = np.linalg.norm(xt, axis=1)
    x = offset(w, p[idx], c)
    _, nb = cKDTree(xt).query(x, k=k)
    return np.linalg.norm(x, axis=1) - rt[nb].mean(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--radius", type=float, default=8.0)
    ap.add_argument("--box", type=float, default=30.0)
    ap.add_argument("--mix", type=float, default=0.5)
    ap.add_argument("--osm", type=float, default=0.03, help="sugar per unit volume, inside and outside")
    ap.add_argument("--probes", type=int, default=30)
    ap.add_argument("--peptides", type=int, default=90)
    ap.add_argument("--start", choices=["water", "wall"], default="water")
    ap.add_argument("--length", type=int, default=7)
    ap.add_argument("--site-gap", type=float, default=2.2, help="min distance between wall-start peptides")
    ap.add_argument("--ew", type=float, default=0.5)
    ap.add_argument("--rho", type=float, default=0.75)
    ap.add_argument("--kT", type=float, default=1.1)
    ap.add_argument("--steps", type=int, default=200000)
    ap.add_argument("--every", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/e27")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    w = World(box=args.box, kT=args.kT, seed=args.seed, dim=3)
    for p in POLAR:
        w.rules.set_pair_eps("wat", p, args.ew)
    w.rules.set_pair_eps("wat", "wat", args.ew)
    rng = np.random.default_rng(args.seed + 1000)
    mid = np.full(3, args.box / 2)
    R, L = args.radius, args.length
    wall_start = args.start == "wall" and args.peptides > 0
    sites = random_dirs(rng, args.peptides, args.site_gap / R) if wall_start else np.zeros((0, 3))
    bag(w, mid, R, args.mix, sites)
    lipids = w.n_mol
    peps = []
    for u in sites:
        peptide3(w, mid + R * u, u, perp(rng, u), L)
        peps.append((w.n - 2 * L, w.n - L - 1))
    outer = R + 2.5
    r_in = R - 3.5
    dist = lambda p: np.linalg.norm(offset(w, p, mid), axis=1)
    tries = 0
    while len(peps) < args.peptides and args.start == "water":
        tries += 1
        if tries > 200000:
            raise SystemExit(f"room for only {len(peps)} peptides in the water")
        c = rng.uniform(0, args.box, 3)
        u = rng.normal(size=3)
        u /= np.linalg.norm(u)
        s = perp(rng, u)
        pts = peptide_points(c, u, s, L, w.rules.bond_r0) % args.box
        if dist(pts).min() < outer + 2.0 or cKDTree(w._wrapped(), boxsize=w.L).query(pts)[0].min() < 1.3:
            continue
        peptide3(w, c, u, s, L)
        peps.append((w.n - 2 * L, w.n - L - 1))
    n0 = w.n
    scatter_fast(w, int(round(args.osm * 4 / 3 * np.pi * r_in ** 3)), lambda p: dist(p) < r_in)
    sugar_in = np.arange(n0, w.n)
    scatter_fast(w, int(round(args.osm * (args.box ** 3 - 4 / 3 * np.pi * (outer + 1.0) ** 3))),
                 lambda p: dist(p) > outer + 1.0)
    n1 = w.n
    scatter_fast(w, args.probes, lambda p: dist(p) < r_in, name="carb")
    probes = np.arange(n1, w.n)
    water = fill_water(w, args.rho, mid, R)
    w.step(300, max_force=50)
    w.t = 0
    start_in = dist(w._wrapped()[water]) < R
    name = (f"bagw_R{R:g}_b{args.box:g}_mix{args.mix:g}_ew{args.ew:g}_n{args.peptides}_{args.start}"
            f"_L{L}_p{args.probes}_s{args.seed}")
    print(name, "lipids", lipids, "water", len(water), "inside", int(start_in.sum()), "sugar in", len(sugar_in),
          "beads", w.n, flush=True)
    t0 = time.time()

    def row():
        mask, c, _ = biggest(w)
        tails = mask & np.isin(w.type, TAILS)
        Rw = float(np.median(np.linalg.norm(offset(w, w._wrapped()[tails], c), axis=1)))
        inside = lambda b: local_side(w, b, mask, c) < 0
        now_in = inside(water)
        r = {"step": w.t, "wall": int(len(np.unique(w.mol[mask]))), "R": round(Rw, 2),
             "probes_in": int(inside(probes).sum()), "sugar_in": int(inside(sugar_in).sum()),
             "wat_out": int((start_in & ~now_in).sum()), "wat_in": int((~start_in & now_in).sum())}
        if peps:
            r.update(peptide_stats(w, peps, c, Rw))
        return r

    with open(f"{args.out}/{name}.csv", "w", newline="") as fh:
        log = csv.DictWriter(fh, FIELDS)
        log.writeheader()
        log.writerow(row())
        while w.t < args.steps:
            w.step(args.every)
            r = row()
            log.writerow(r)
            fh.flush()
            print(" ".join(f"{k} {v}" for k, v in r.items()), f"({time.time() - t0:.0f}s)", flush=True)
            if w.t % 50000 == 0:
                w.save(f"{args.out}/{name}_state.pkl", sugar_in=sugar_in, probes=probes, peps=peps, water=water,
                       start_in=start_in)
    w.save(f"{args.out}/{name}_state.pkl", sugar_in=sugar_in, probes=probes, peps=peps, water=water,
           start_in=start_in)


if __name__ == "__main__":
    main()
