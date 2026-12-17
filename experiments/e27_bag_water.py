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

Charge, folding, light (all off by default; then runs are as the first e27 runs):
  --ph 5        fatty-acid heads switch COOH <-> COO- by constant-pH Monte Carlo (reactions.Protonation); heads
                facing the inside keep their own H+ (sealed, hand-over between neighbours), re-found every --every
  --lys k       ladder peptides: k of the 7 water-loving beads are lysine (+1)
  --kind chain  floppy one-bead-per-residue peptides (--n-res, helical-wheel sequence, every --lys-every-th polar
                residue lys) that fold by themselves (folding.Helix, --e-h); they start as random coils
  --tar n       n tar chains (5 beads, oiliness --tar-oily) start in the water (e21's HCN tar)
  --light       tar absorbs light (day/night, --period): photo-acid H+ onto nearby COO- + heat (e21 rule, warm spot)
Extra logs: q_in / q_out (charged share of inner / outer fatty-acid heads; their difference is this model's
"voltage"), helix (share of turns folded: all / chains on the wall / free), pho_core (peptide oily beads in the
wall's oily middle), tar_wall, pumps, light.

    C:\Apps\Python314\python.exe experiments/e27_bag_water.py --peptides 90 --seed 0
"""
import argparse, csv, os, sys, time
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from alife.chem.elements import INDEX   # noqa: E402
from alife.chem.folding import Helix, sequence   # noqa: E402
from alife.chem.molecules import chain3, coil_points, peptide3, peptide_points   # noqa: E402
from alife.chem.reactions import LightPump, Protonation   # noqa: E402
from alife.chem.world import TAILS, World   # noqa: E402
from e15_split3d import biggest, offset, scatter_fast   # noqa: E402
from e25_peptide import bag, peptide_stats, perp, random_dirs   # noqa: E402
from e26_water import POLAR   # noqa: E402

WAT = INDEX["wat"]
FIELDS = ["step", "wall", "R", "probes_in", "sugar_in", "wat_out", "wat_in", "span", "flat", "free",
          "pep_cluster", "clusters3"]
MORE = ["q_in", "q_out", "helix", "helix_wall", "helix_free", "pho_core", "tar_wall", "pumps", "light"]
FA = (INDEX["fa_head"], INDEX["fa_acid"])
PEPTIDE = (INDEX["pep"], INDEX["pho"], INDEX["lys"])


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


def chain_stats(w, chains, c, R):
    """Floppy peptide chains: spanning / flat (middle within 3 of the wall's middle radius; upright if the long
    axis points along the radius) / free, and touching groups (polar beads of two chains within 1.3)."""
    span = flat = free = 0
    where = []
    for ch in chains:
        x = offset(w, w._wrapped()[ch[:1]], c)[0] + w.delta(np.full(len(ch), ch[0]), ch)
        m = x.mean(0)
        r = np.linalg.norm(m)
        ax = np.linalg.svd(x - m)[2][0]
        on = abs(r - R) < 3.0
        where.append(on)
        if not on:
            free += 1
        elif abs(ax @ m / r) > 0.7:
            span += 1
        else:
            flat += 1
    owner = np.full(w.n, -1)
    for k, ch in enumerate(chains):
        owner[ch] = k
    polar = np.flatnonzero((owner >= 0) & np.isin(w.type, (INDEX["pep"], INDEX["lys"])))
    pr = cKDTree(w._wrapped()[polar], boxsize=w.L).query_pairs(1.3, output_type="ndarray")
    i, j = owner[polar[pr[:, 0]]], owner[polar[pr[:, 1]]]
    keep = i != j
    g = connected_components(coo_matrix((np.ones(keep.sum()), (i[keep], j[keep])), shape=(len(chains),) * 2),
                             directed=False)[1]
    size = np.bincount(g)
    return ({"span": span, "flat": flat, "free": free, "pep_cluster": int(size.max()),
             "clusters3": int((size >= 3).sum())}, np.array(where))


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
    ap.add_argument("--ph", type=float, default=None, help="fatty-acid heads take/give H+ at this pH (default: neutral)")
    ap.add_argument("--pka", type=float, default=4.8)
    ap.add_argument("--kind", choices=["ladder", "chain"], default="ladder")
    ap.add_argument("--lys", type=int, default=0, help="ladder: lysines (+1) on the water-loving stripe")
    ap.add_argument("--n-res", type=int, default=18, help="chain: residues")
    ap.add_argument("--lys-every", type=int, default=3, help="chain: every k-th water-loving residue is lys")
    ap.add_argument("--e-h", type=float, default=8.0, help="chain: helix H-bond energy (kT) where fully dry")
    ap.add_argument("--n-ref", type=float, default=None, help="chain: water beads around a bulk water bead "
                    "(default: measured in this world)")
    ap.add_argument("--tar", type=int, default=0, help="tar chains (5 beads) starting in the water")
    ap.add_argument("--tar-oily", type=float, default=0.8)
    ap.add_argument("--light", action="store_true", help="tar absorbs light: photo-acid + heat (e21); needs --ph")
    ap.add_argument("--period", type=int, default=20000, help="day + night, steps")
    args = ap.parse_args()
    if args.light and (args.ph is None or not args.tar):
        ap.error("--light needs --ph and --tar")
    if args.kind == "chain" and args.start == "wall":
        ap.error("--kind chain starts in water only")
    os.makedirs(args.out, exist_ok=True)
    w = World(box=args.box, kT=args.kT, seed=args.seed, dim=3)
    for p in POLAR:
        w.rules.set_pair_eps("wat", p, args.ew)
    w.rules.set_pair_eps("wat", "wat", args.ew)
    rng = np.random.default_rng(args.seed + 1000)
    mid = np.full(3, args.box / 2)
    R, L = args.radius, args.length
    wall_start = args.start == "wall" and args.peptides > 0
    lys = tuple(int(x) for x in np.linspace(1, L - 2, args.lys).round()) if args.lys else ()
    sites = random_dirs(rng, args.peptides, args.site_gap / R) if wall_start else np.zeros((0, 3))
    bag(w, mid, R, args.mix, sites)
    lipids = w.n_mol
    peps = []
    for u in sites:
        peptide3(w, mid + R * u, u, perp(rng, u), L, lys=lys)
        peps.append((w.n - 2 * L, w.n - L - 1))
    outer = R + 2.5
    r_in = R - 3.5
    dist = lambda p: np.linalg.norm(offset(w, p, mid), axis=1)

    def free_spot():
        tree = cKDTree(w._wrapped(), boxsize=w.L)
        return lambda q: dist(q[None] % args.box)[0] > outer + 2.0 and tree.query(q % args.box)[0] > 1.3

    chains, tars, tries = [], [], 0
    while args.kind == "chain" and len(chains) < args.peptides:   # unfolded peptides: random coils in the water
        tries += 1
        if tries > 20000:
            raise SystemExit(f"room for only {len(chains)} chains in the water")
        ok = free_spot()
        c = rng.uniform(0, args.box, 3)
        pts = coil_points(rng, c, args.n_res, ok) if ok(c) else None
        if pts is not None:
            chains.append(chain3(w, pts, sequence(args.n_res, lys_every=args.lys_every)))
    while len(tars) < args.tar:
        ok = free_spot()
        c = rng.uniform(0, args.box, 3)
        pts = coil_points(rng, c, 5, ok) if ok(c) else None
        if pts is not None:
            tars.append(chain3(w, pts, ["tar"] * 5))
    tar_beads = np.concatenate(tars) if tars else np.zeros(0, int)
    while len(peps) < args.peptides and args.start == "water" and args.kind == "ladder":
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
        peptide3(w, c, u, s, L, lys=lys)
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
    if chains or tars:   # floppy chains must not fold through themselves
        w.repel_inside = tuple(sorted(set(w.repel_inside) | (set(PEPTIDE) if chains else set())
                                      | ({INDEX["tar"]} if tars else set())))
    if tars:
        w.rules.set_oily("tar", args.tar_oily)
    prot = None
    if args.ph is not None:   # fatty-acid heads (the head of each stail lipid) can now take / give H+
        fa = np.flatnonzero((w.type == INDEX["head"]) & np.isin(w.mol, np.unique(w.mol[w.type == INDEX["stail"]])))
        w.type[fa] = INDEX["fa_acid"]
        w._pairs = None
        prot = Protonation(args.ph, args.pka, hand_over=True)
        for _ in range(6):   # settle with the outside water first (all open); inside heads are sealed from row()
            w.step(50, max_force=50)
            prot.react(w)
    w.step(300, max_force=50)
    w.t = 0
    # dryness is relative to bulk water of this same world (water >= 2 from anything else, measured at first check)
    helix = Helix(w, chains, WAT, e_h=args.e_h, n_ref=args.n_ref) if chains else None
    glow = None
    if args.light:
        glow = LightPump(p_abs=0.2, gain=5.0, period=args.period, pka=args.pka, any_head=True, heat=10.0, warm=True,
                         pigment=lambda _w: tar_beads)
    start_in = dist(w._wrapped()[water]) < R
    tag = ""
    if args.kind == "chain":
        tag += f"_chain{args.n_res}e{args.e_h:g}" + (f"_lys{args.lys_every}" if args.lys_every != 3 else "")
    if lys:
        tag += f"_k{args.lys}"
    if prot:
        tag += f"_ph{args.ph:g}"
    if tars:
        tag += f"_tar{args.tar}" + ("_light" if glow else "_dark")
    name = (f"bagw_R{R:g}_b{args.box:g}_mix{args.mix:g}_ew{args.ew:g}_n{args.peptides}_{args.start}"
            f"_L{L}{tag}_p{args.probes}_s{args.seed}")
    fields = FIELDS + (MORE if (prot or chains or tars) else [])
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
        if prot:
            heads = np.flatnonzero(np.isin(w.type, FA) & mask)
            side = local_side(w, heads, mask, c) < 0
            prot.closed = heads[side]   # inner heads keep their own H+ (hand-over only)
            r["q_in"] = round(prot.charged(w, heads[side]), 3)
            r["q_out"] = round(prot.charged(w, heads[~side]), 3)
        if chains:
            st, on = chain_stats(w, chains, c, Rw)
            r.update(st)
            f = helix.per_chain(args.n_res)
            r["helix"] = round(float(f.mean()), 3)
            r["helix_wall"] = round(float(f[on].mean()), 3) if on.any() else ""
            r["helix_free"] = round(float(f[~on].mean()), 3) if (~on).any() else ""
        pho = np.flatnonzero(w.type == INDEX["pho"])
        if len(pho) and len(fields) > len(FIELDS):
            r["pho_core"] = int((np.abs(local_side(w, pho, mask, c)) < 1.0).sum())
        if tars:
            r["tar_wall"] = int((np.abs(local_side(w, tar_beads, mask, c)) < 2.5).sum())
        if glow:
            r["pumps"], r["light"] = glow.pumps, int(glow.light(w.t))
        return r

    def save():
        w.save(f"{args.out}/{name}_state.pkl", sugar_in=sugar_in, probes=probes, peps=peps, water=water,
               start_in=start_in, chains=chains, tars=tar_beads, helix_on=helix.on if helix else None,
               closed=prot.closed if prot else None)

    every = 50 if (prot or helix or glow) else args.every
    with open(f"{args.out}/{name}.csv", "w", newline="") as fh:
        log = csv.DictWriter(fh, fields)
        log.writeheader()
        log.writerow(row())
        while w.t < args.steps:
            for _ in range(args.every // every):
                w.step(every)
                if prot:
                    prot.react(w)
                if helix:
                    helix.react()
                if glow:
                    glow.react(w, args.ph, prot.closed, prot)
            r = row()
            log.writerow(r)
            fh.flush()
            print(" ".join(f"{k} {v}" for k, v in r.items()), f"({time.time() - t0:.0f}s)", flush=True)
            if w.t % 50000 == 0:
                save()
    save()


if __name__ == "__main__":
    main()
