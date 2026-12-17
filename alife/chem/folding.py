"""Peptides that fold into a helix by themselves, more readily where water is scarce.

A real alpha helix is held by hydrogen bonds from the backbone of residue i to residue i+4. In water those
bonds gain little: water offers the backbone the same hydrogen bonds, and fixing the chain into a helix costs
entropy. So short peptides like magainin are floppy coils in water and fold only when they reach a wall,
where water is scarce (White & Wimley: folding and entering the wall go together).

Bead model: a peptide is a plain chain of residue beads (bond 1.0), one bead per residue (side chain type =
`pep` water-loving, `lys` +1, or `pho` oily). One "turn" = the H-bond i -> i+4. When a turn is on, springs pull
the five beads i..i+4 to the shape of an ideal helix (C-alpha helix scaled to bond 1.0: 100 degrees per residue,
radius 0.605, rise 0.395 -> i,i+2 1.43, i,i+3 1.33, i,i+4 1.63). Every `every` steps each turn is switched on
or off by Monte Carlo, kept with chance min(1, exp(-dE / kT)):

    dE(on) = stretch energy of the springs it adds  -  e_h * dry
    dry    = 1 - (water beads near beads i and i+4) / (water beads near a water bead in bulk), clipped to 0..1

So the H-bond counts fully only where water can't offer its own. Nothing says "fold at the wall": the wall
just has less water. The entropy cost is not put in: a coil rarely sits near helix shape, so turns seldom form
from a coil (springs too stretched) unless neighbours are already on.

Shortcuts (flagged): one bead per residue; the helix shape is given (springs), only on/off is free; the hand
(left/right) is whatever the first turn picks (real helices are right-handed); e_h is tuned so that a lone
peptide in water is mostly coil (like magainin), the wall result is not tuned.
"""
import numpy as np
from scipy.spatial import cKDTree

THETA = np.deg2rad(100.0)
RADIUS = 2.3 / 3.8
RISE = 1.5 / 3.8


def ideal(n):
    """Positions of n residues on the ideal bead helix (bond ~1.0)."""
    k = np.arange(n)
    return np.stack([RADIUS * np.cos(k * THETA), RADIUS * np.sin(k * THETA), RISE * k], 1)


D = {s: float(np.linalg.norm(ideal(5)[s] - ideal(5)[0])) for s in (2, 3, 4)}
SPRINGS = [(0, 2), (1, 3), (2, 4), (0, 3), (1, 4), (0, 4)]   # within one turn i..i+4 (offsets)


def sequence(n, face=70.0, lys_every=3, start=0.0):
    """Side chains along an amphipathic helix: oily if its angle on the helical wheel is within `face` degrees of
    the oily side, else water-loving; every `lys_every`-th water-loving one is lys (+1). Real magainin-like."""
    out, polar = [], 0
    for i in range(n):
        a = np.rad2deg(i * THETA + start) % 360
        if min(a, 360 - a) <= face:
            out.append("pho")
        else:
            polar += 1
            out.append("lys" if lys_every and polar % lys_every == 0 else "pep")
    return out


class Helix:
    """Monte Carlo on/off of helix turns (H-bond i -> i+4) of peptide chains; springs as world.external."""

    def __init__(self, world, chains, water_type, every=50, e_h=4.0, k=30.0, r_w=1.5, n_ref=None):
        self.world, self.every, self.e_h, self.k, self.r_w = world, every, e_h, k, r_w
        self.water_type = water_type
        turns = []
        for c in chains:
            c = np.asarray(c)
            turns += [c[i:i + 5] for i in range(len(c) - 4)]
        self.turns = np.array(turns, dtype=int).reshape(-1, 5)
        self.on = np.zeros(len(self.turns), bool)
        pairs = {}
        self.turn_springs = []
        for t in self.turns:
            ids = []
            for a, b in SPRINGS:
                key = (t[a], t[b])
                if key not in pairs:
                    pairs[key] = len(pairs)
                ids.append(pairs[key])
            self.turn_springs.append(ids)
        self.turn_springs = np.array(self.turn_springs, dtype=int).reshape(-1, len(SPRINGS))
        self.sp = np.array(list(pairs.keys()), dtype=int).reshape(-1, 2)
        self.sp_r0 = np.zeros(len(self.sp))
        for t, ids in zip(self.turns, self.turn_springs):
            for (a, b), s in zip(SPRINGS, ids):
                self.sp_r0[s] = D[b - a]
        self.count = np.zeros(len(self.sp), int)   # on-turns using each spring (spring acts if > 0)
        self.n_ref = n_ref   # water beads within r_w of a bulk water bead; None = measure it in this world
        self.flips = 0
        world.external = self.force

    def _lengths(self, pos, idx):
        d = pos[self.sp[idx, 0]] - pos[self.sp[idx, 1]]
        d -= self.world.box() * np.round(d / self.world.box())
        return d, np.sqrt(np.einsum("ij,ij->i", d, d))

    def force(self, pos):
        F = np.zeros_like(pos)
        act = np.flatnonzero(self.count > 0)
        if not len(act):
            return F, 0.0
        d, r = self._lengths(pos, act)
        s = self.sp_r0[act]
        f = (-self.k * (r - s) / np.maximum(r, 1e-9))[:, None] * d
        np.add.at(F, self.sp[act, 0], f)
        np.add.at(F, self.sp[act, 1], -f)
        return F, float(np.sum(0.5 * self.k * (r - s) ** 2))

    def dryness(self):
        """dry per turn: 1 - water near beads i and i+4 / water near a bulk water bead."""
        w = self.world
        p = w._wrapped()
        wat = np.flatnonzero(w.type == self.water_type)
        tree = cKDTree(p[wat], boxsize=w.L)
        if self.n_ref is None:   # bulk reference: water around water beads far from everything else
            other = cKDTree(p[w.type != self.water_type], boxsize=w.L)
            far = wat[other.query(p[wat])[0] > 2.0]
            if len(far) < 50:
                raise RuntimeError("not enough bulk water to measure the reference")
            sample = far[w.rng.choice(len(far), min(500, len(far)), replace=False)]
            self.n_ref = float(np.mean(tree.query_ball_point(p[sample], self.r_w, return_length=True)) - 1)
        ends = np.unique(self.turns[:, [0, 4]])
        n = np.zeros(w.n)
        n[ends] = tree.query_ball_point(p[ends], self.r_w, return_length=True)
        hyd = (n[self.turns[:, 0]] + n[self.turns[:, 4]]) / (2 * self.n_ref)
        return np.clip(1 - hyd, 0, 1)

    def react(self, world=None):
        w = self.world
        kT = float(np.mean(w.kT))
        dry = self.dryness()
        _, r = self._lengths(w.pos, np.arange(len(self.sp)))
        e_sp = 0.5 * self.k * (r - self.sp_r0) ** 2
        u = w.rng.uniform(size=len(self.turns))
        for t in w.rng.permutation(len(self.turns)):
            ids = self.turn_springs[t]
            if self.on[t]:
                change = -e_sp[ids][self.count[ids] == 1].sum()
                dE = change + self.e_h * dry[t]
            else:
                change = e_sp[ids][self.count[ids] == 0].sum()
                dE = change - self.e_h * dry[t]
            if dE <= 0 or u[t] < np.exp(-dE / kT):
                self.on[t] = not self.on[t]
                self.count[ids] += 1 if self.on[t] else -1
                self.flips += 1

    def per_chain(self, n_res):
        """Share of turns on, per chain (chains in the order given, each n_res long)."""
        return self.on.reshape(-1, n_res - 4).mean(1)
