# ai_brain: artificial life from the bottom up

Goal: grow life-like behavior from simple physics and chemistry rules, then
cells, then nervous systems. Nothing "wants" anything; behavior must emerge
from energy rules + copying with errors + selection.

## Ladder (roadmap)

| Stage | Unit | Question | Status |
|---|---|---|---|
| 1. Chemistry | particles with pair rules | Do membranes self-assemble? | in progress |
| 2. Protocell | membrane bubble + autocatalysis | Can a bubble grow and split? | planned |
| 3. Cell world | cells with genome, energy, light | Does phototaxis evolve? Engulfing? | planned |
| 4. Endosymbiosis | cell inside cell | Does "keep instead of digest" win? | planned |
| 5. Multicell + neurons | cells with ion channels, spikes | Do signaling cells specialize? | planned |
| 6. Brain | spiking networks, STDP, dopamine | Does a creature learn in its lifetime? | planned |

Next protocell steps (agreed 2026-11-10), in this order:

1. **Fuel for the catalyst.** e16's catalyst joins fatty acids for free (a
   shortcut). Make it use up an energy-rich food molecule, and let that reaction
   give off heat or a gas (CO2 / H2) that feeds back on what happens next
   (heat speeds nearby reactions; gas changes acidity or bubbles out). Honest
   scale note: at bead scale (~100 nm) heat spreads out almost at once; it adds
   up at pond scale.
2. **Light power.** A pigment in the wall that, when lit, pushes charge (H+)
   across the membrane (like bacteriorhodopsin): a charge difference the cell
   can use.
3. **Gated channels** (pores that open on a signal): stretch-gated first (opens
   when the cell swells too much: sets how big it can grow), then light-gated
   (channelrhodopsin), heat-gated (TRP), chemical- and voltage-gated (the road
   to neurons, stage 5).

## Stage 1: membrane self-assembly

Model: 2D coarse-grained lipids (Cooke-Kremer-Deserno style), implicit water.

- Lipid = 1 head bead (likes water) + 2 tail beads (oily), bonded by springs.
- Water is not simulated as particles. Its effect lives in the rules: oily
  tails attract each other (the hydrophobic effect), heads do not.
- Thermal noise (Langevin thermostat) jiggles everything.

Nobody codes "make a membrane". Tails hide from water by clumping, heads stay
outside, and micelles, bilayers, and vesicles (rings in 2D) appear.

The chemistry lives in `alife/chem/world.py` as the `Rules` table: data, not code.

## Run

```bash
pip install -r requirements.txt
python experiments/e01_membrane.py              # live window
python experiments/e01_membrane.py --headless   # saves PNG snapshots to runs/
```

Useful flags: `--lipids 300`, `--kT 0.6` (heat), `--stick 1.0` (tail attraction),
`--bend 50` (stiffness), `--tails 3`, `--seed 1`.

### Findings so far

- kT 1.0: too hot. Lipids stay loose, only tiny clumps.
- kT 0.4: too cold. Glassy blobs with heads trapped inside.
- kT 0.6 + stiff 3-tail lipids: micelles and bilayer fragments (tails parallel
  inside, heads on both edges). Default setting.
- Floppy lipids (`--bend 10`) pack badly: shape matters, not just stickiness.

## Environment: cycles and shocks

A planet is never steady. `alife/env.py` wraps any World in an `Environment`:

- seasons: Earth orbits the sun. Temperature (`kT`) swings slowly (`amp`, `period`).
- day/night: Earth spins. `light` goes 0..1 and back (`day_period`). Sunlight
  warms matter (`day_heat`). Lipids feel light only as heat; a pigment
  particle (later) will absorb it and use the energy.
- currents: uneven sun heating makes water turn in swirls (`current`); the
  pattern drifts like weather, stronger by day. Beads are dragged toward the
  local water speed. Diffusion alone spreads matter only as sqrt(time).
- shocks: rare random asteroid. Heat spike that fades + outward blast near
  the impact point, which mixes matter that was stuck.

Idea under test: steady worlds get stuck. Heating breaks bad structures,
cooling lets them reform better (annealing). Shocks shake loose jams.

Experiment 2 compares three worlds with the same lipids. Each run ends with
a calm stretch at base temperature, so all are judged equally:

```bash
python experiments/e02_environment.py --env shocks              # live window
python experiments/e02_environment.py --env steady --headless   # also: cycle
python experiments/e02_environment.py --env shocks --day-heat 0.1   # + day/night sun
python experiments/e02_environment.py --env shocks --day-heat 0.1 --current 0.4   # + currents
python experiments/e02_environment.py --plot                    # compare all logs
```

Vesicle = sealed water pocket inside one membrane cluster
(`water_pockets` in `alife/chem/analysis.py`).

### Findings (3 seeds each, partial runs for steady/cycle/shocks/sun)

- Steady water packs tightest (lowest energy).
- Only full weather (seasons + sun + currents + asteroids) ever made vesicles:
  4 times, each broke again within ~1000 steps. Disturbance makes and breaks.
- Currents keep clusters smaller (10-12 vs 7).
- Limit: one 60 nm droplet. A real asteroid is local; Earth has billions of
  ponds where survivors reseed. Next idea: many ponds linked by rare transport.

## Elements and charge

`alife/chem/elements.py` is the sim's periodic table: each bead type has a
charge, a size (with its water shell for ions), and how oily it is. Adding an
element is adding a row. Types: head, tail, fa_head (fatty acid, -1), Na, K,
Cl, Mg, Ca, pigment, mineral (frozen surface).

Charges use screened Coulomb: `coulomb * qi * qj * exp(-r/debye) / r`.
`debye` ~2 is a pond, ~0.5 is seawater (salt hides charges).

```bash
python experiments/e03_ions.py --world ca     # also: neutral, na, mg
python experiments/e03_ions.py --plot
```

### Findings (100k steps, 3 seeds, averages)

| world | clusters | largest | Ca/Mg bridges | energy |
|---|---|---|---|---|
| neutral heads | 9.5 | 45 | - | -6.27 |
| fatty acid + Na | 11.9 | 37 | 0 | -5.98 |
| + Ca2+ | 10.5 | 34 | 5.4 | -6.13 |
| + Mg2+ | 12.7 | 38 | 1.9 | -5.95 |

- Charged heads repel: fatty acids make smaller, rounder clusters than neutral lipids.
- Ca2+ grabs heads and bridges lipids (glue). Mg2+ mostly doesn't: its thick
  water shell keeps it away. Matches real chemistry, from size + charge alone.
- No vesicles in any element world yet.

## Big connected world

Real Earth is one connected place, but not the same everywhere, and not
evenly connected. Open ocean dilutes everything; fully closed pools trap
discoveries. Life likely needed something in between.

`experiments/e04_world.py`: one 192 x 192 box (3 x 3 zones, 1800 lipids).

- `Terrain` (in `alife/env.py`): each zone has its own warmth and sunlight,
  blended smoothly. Hot vent left-middle, cold top-right, shaded spots.
- Each bead feels its local temperature (`World.kT_field`).
- Rock walls (`add_rock_wall`, frozen `rock` beads): an almost closed pool,
  an open pool, a ridge with a strait.
- Asteroids are local (`shock_local=True`): heat and blast near the impact,
  the rest of the world survives.
- Log column `zones`: lipids per zone, to see matter move and refill.

```bash
python experiments/e04_world.py              # live (slow, ~15 ms/step)
python experiments/e04_world.py --headless   # runs/e04_world/seed0
python experiments/e04_world.py --fatty      # fatty acids + Na+
```

Check vesicles by eye: `python experiments/e04_check.py runs/e04_world`
tracks each pocket over time and draws `vesicle_gallery.png` (zoomed crops,
with a lining score: do lipid heads face into the pocket, and how densely).

### Findings (100k steps, 8 seeds each, 1000-step logs)

| world | pockets detected | lived >= 5000 steps | membrane-lined |
|---|---|---|---|
| neutral lipids | 44 | 1 | 4 |
| fatty acid + Na+ | 33 | 2 | 1 |

- Detections are real water cores lined by lipid heads, but tiny
  (area 20-40, ~3 beads across) and short-lived (median <= 1000 steps).
- Most sit inside a bigger clump of bilayer patches, not a free single ring.
  Clean single-ring vesicles are rare (a few per 8 seeds).
- Fatty-acid pockets often trap Na+ ions inside: first "something inside".
- So: vesicles form in the big world, but they don't grow or last.
  Bigger, longer-lived ones probably need a push (wet-dry cycles, more lipid).

## Wet-dry pond

Ponds on early Earth dried out and refilled. Drying crowds everything
together; rain brings it back apart.

`experiments/e05_wetdry.py`: one pond of 300 lipids. `Pond` (in
`alife/env.py`) pushes beads back inside a shore whose radius shrinks
(46 -> 22) and grows back every `--period` steps. `--rain` adds swirls while
it refills.

```bash
python experiments/e05_wetdry.py --pond wetdry --headless   # runs/e05_wetdry/wetdry_seed0
python experiments/e05_wetdry.py --plot                     # compare runs
python experiments/e05_wetdry.py --chem --leak --meteor-sugar 10 --meteor-every 40000     --seed 7 --video runs/video/rain_meteor_seed7.mp4         # watch a run (one frame per 200 steps)
```

Many ponds and shore crust: `--ponds 4 --r-wet 50` puts 4 ponds on a 2x2
grid of land, each drying on its own timing (start near full, speeds differ
by up to 10%). Full neighbours overlap and share water, so molecules can
move between ponds. `--crust`: molecules stranded on dry land stick there
(frozen, no reactions, no leaking) and dissolve back when the water returns.

```bash
python experiments/e05_wetdry.py --ponds 4 --r-wet 50 --crust --chem --leak --meteor-sugar 10     --meteor-every 40000 --video runs/video/ponds.mp4
```

`--video` saves an mp4 (needs ffmpeg; `.gif` works without it). Colours:
orange = lipid tails, red = heads, pale / mid / dark purple = formaldehyde /
small sugar / big sugar, grey = Ca2+, green = Cl-, red circles = vesicles,
faded = dried into the shore crust. Default 10 frames/s: one dry-refill
cycle = 10 s.

### Findings (200k steps, 8 seeds, vesicle = lining >= 0.7 and cover >= 0.7)

| pond | vesicles | present | longest (steps) |
|---|---|---|---|
| always wet | 43 | 2% | 6000 |
| wet-dry | 1022 | 34% | 10200 |
| wet-dry + gentle rain | 1034 | 34% | 11200 |
| wet-dry + strong rain | 749 | 19% | 7800 |

- Drying merges the lipids into one sheet; refilling leaves it folded with
  sealed water inside. Wet-dry makes ~25x more vesicles than an always-wet pond.
- Small rings (radius 3-5) break; rings of radius 8+ survive. Nothing holds
  the inside open, so most still collapse.

Osmotic pressure: dissolved stuff that can't cross the membrane pushes
water in and the vesicle open. `--sugar N` adds N sugar beads.

| wet-dry pond | vesicles | present | lived >= 2000 | longest |
|---|---|---|---|---|
| 150 sugar | 2815 | 90% | 461 | 65000 |
| 300 sugar | 2072 | 84% | 368 | 43400 |

- Drying traps sugar inside folds; refilling dilutes the outside. The
  inside > outside imbalance comes by itself.
- Long-lived vesicles are bigger and hold more sugar. Too small + too much
  sugar = it bursts (osmotic lysis).
- The structure is one lump with many sugar-filled compartments, not free
  single vesicles.

## Sugar from formaldehyde (formose)

Instead of adding sugar by hand, make it. Formaldehyde (CH2O) forms in the
air (lightning, UV) and rains into ponds. With Ca2+ as catalyst it joins
into sugars: the formose reaction.

`alife/chem/reactions.py`: each carbon is one `carb` bead; bonds form and
break while the world runs (`World.add_bond` / `break_bond`).

- join: two chain ends that touch bond. Needs Ca2+ nearby, faster when hot.
  C1 + C1 is very slow (the hard first step); C1 + chain is fast.
- split: a chain of 4+ can break into two pieces of 2+ (C4 -> 2 C2).

The cycle is not coded. Grow + split together should multiply sugar.

```bash
python experiments/e06_formose.py --headless --name base   # runs/e06_formose/base_seed0
python experiments/e06_formose.py --plot                   # compare.png
```

### Findings (100k steps, 8 seeds, 400 formaldehyde, 20 Ca2+)

| condition | C1 left | C2-C4 | C5+ (ribose-sized) |
|---|---|---|---|
| base (kT 0.6) | 14% | 69% | 18% |
| cold (kT 0.5) | 96% | 1% | 3% |
| hot (kT 0.7) | 0% | 93% | 7% |
| no Ca2+ | 97% | 3% | 0% |
| 5 C2 added at start | 0% | 80% | 20% |

- Slow start, then sugar explodes (autocatalysis), like real formose.
  Half the formaldehyde used by step 26k-88k (one run never started).
- A few C2 at the start skip the wait: all runs take off by 14k-21k.
- No catalyst or cold: almost nothing. Heat is faster but breaks big sugars.

## Pond chemistry and leaky membranes

Everything in one pond: `e05_wetdry.py --chem`. Each refill brings
formaldehyde (`--rain-carb`), Ca2+ sits in the water (`--ca`), and
meteorites sometimes drop ready-made C5 sugars (`--meteor-sugar`,
`--meteor-every`).

`--leak` (`alife/chem/membrane.py`): real membranes leak, by size and
charge. formaldehyde fast >> C2 > C3-C4 >> ions; C5+ never. Done as Monte
Carlo hops that only count if they cross lipid tails and land in clear water.
Checked on one ring vesicle: half the formaldehyde leaks out in 20k steps;
C5 sugars stay, ions almost all stay; sealed rings keep everything.

```bash
python experiments/e05_wetdry.py --headless --chem --leak --meteor-sugar 10 --meteor-every 40000 \
    --name rain_meteor --out runs/e08_leak
```

### Findings (200k steps, 8 seeds, wet-dry)

Sealed membranes (nothing crosses):

| pond | present | longest | carbon at end C1 / C2-4 / C5+ |
|---|---|---|---|
| only Ca2+ / Cl- ions | 82% | 35800 | - |
| rain | 70% | 36400 | 280 / 96 / 9 |
| rain + meteorites | 72% | 42200 | 122 / 321 / 46 |
| meteorites only | 75% | 52200 | 0 / 100 / 11 |

Here ions alone kept vesicles open best: when nothing leaks, anything
trapped (salt, formaldehyde) pushes like sugar. Not realistic.

Leaky membranes:

| pond | present | longest | carbon at end | inside long-lived vesicles |
|---|---|---|---|---|
| only ions | 80% | 29400 | - | ~5 ions |
| rain | 72% | 24200 | 346 / 28 / 10 | no big sugar |
| meteorites only | 87% | 66600 | 0 / 186 / 31 | 3 big-sugar C |
| rain + meteorites | 86% | 77600 | 51 / 370 / 65 | 6 big-sugar C, 10 small; bigger |

- Rain alone barely reacts in a pond (4x more dilute than the e06 box).
  Meteorite sugar seeds the cycle and the pond turns its rain into sugar.
- With leaks, formaldehyde no longer props vesicles; sugar-filled ones last
  longest (record 77600 steps) and are bigger.
- With leaks the pond made more big sugar (C5+ 65 vs 46). Guess, not yet
  tested: food leaks into compartments holding sugar + Ca2+, gets built into
  sugar, and the sugar can't leave.
- Ions leak very slowly, so trapped salt still holds vesicles open too.
- Leak rates are hand-set; only their order is meant to be real.

## Vesicle as a reactor

`experiments/e07_reactor.py`: one ring vesicle with 3 C2 sugar seeds and
4 Ca2+ inside, 150 formaldehyde (food) outside, leaky membrane. Food leaks
in, gets joined onto the seeds, and the bigger sugar can't leak out.

```bash
python experiments/e07_reactor.py --seed 0            # reactor
python experiments/e07_reactor.py --sealed --seed 0   # control: nothing crosses
python experiments/e07_reactor.py --ca none           # control: no catalyst
python experiments/e07_reactor.py --ca outside        # control: catalyst outside the bag
```

### Findings (100k steps, 8 seeds; sugar carbons inside, start 6)

| condition | sugar C inside at end |
|---|---|
| reactor (leaky, Ca2+ inside) | 27.6 (every seed grew: 18-39) |
| sealed | 6.5 |
| no catalyst | 9.0 |
| catalyst outside | 10.5 |

- Nothing "wants" food. Hops in and out are equally likely; joining food
  onto trapped sugar removes it from the free food inside, so more random
  hops go in than out (like cells trapping glucose as glucose-6-phosphate).
- Needs both the leaky wall and the catalyst inside.
- Mostly C2-C4 inside (C2 leaks slowly, so some escapes: ~6 C outside).
- Here the outside has no catalyst. In the pond, Ca2+ is everywhere, so
  the vesicle advantage there is smaller.

## Do full vesicles steal lipid? (e08) Can a ring grow? (e10)

Lab result (Chen, Roberts & Szostak 2004): fatty-acid vesicles swollen by
trapped solute take lipid from empty neighbours. `experiments/e08_compete.py`:
two rings (R 12), sugar in A and/or B, optional lipid drip.

```bash
python experiments/e08_compete.py --sugar-a 30 --sugar-b 0 --drip 500 --mix 0.5 --hop-oily 1.8 --seed 0
```

### Findings (200k steps)

- 3-tail walls (8 seeds x 3 setups): no stealing. Sugar rings swell (area
  ~700 vs ~550) but gain no more lipid; gains 0-11, same as noise.
- Half 2-tail "fatty-acid" walls (`--mix 0.5 --hop-oily 1.8`, 5 seeds x 5 setups):
  still no stealing. Without drip every ring keeps exactly 191 lipids: at
  oiliness 1.8 short-tail lipids never leave a wall in 2D, so nothing is
  traded. With drip (one every 500 steps) both rings gain the same
  (at 100k: sugar ring 203.6, empty ring 203.2; ~+20-40 by 200k). Sugar rings
  are bigger (area at 50k ~590-750 vs ~480-650) but don't last longer;
  rings open at random times (24k to never).
- Why no stealing here: in the lab a stretched membrane has lower tension
  energy per added lipid; our 2D rings are floppy and barely stretched, and
  lipids hardly ever leave a wall to be shared.

`experiments/e10_grow.py`: one mixed ring fed by drip, with shear.
The fed ring grows (191 -> ~210-240 lipids at oiliness 1.4-2.0, 256-294 with
`--near 6` drip next to it) but never splits; rings open after ~50-200k
steps (o1.6-1.8 last longest). In 2D a long "tube" is two parallel lines
with nothing pulling them into a neck, so splitting needs 3D (e15).

## Nitrogen: HCN and ammonia (first step towards pigments)

`alife/chem/nitrogen.py`, `experiments/e14_nitrogen.py`: HCN, ammonia and
formaldehyde alone in a small box (like e06). Rules: Strecker (formaldehyde
+ HCN + NH3 -> glycine), glycolonitrile side product (no NH3), HCN chains
(faster with NH3 nearby as a base, slow first dimer), hydrolysis (lone HCN
-> formic acid + NH3). Long HCN chains = dark HCN polymer, a crude pigment.

```bash
python experiments/e14_nitrogen.py --name base --seed 0
python experiments/e14_nitrogen.py --name dilute --box 80 --seed 0
python experiments/e14_nitrogen.py --plot
```

### Findings (100k steps, 3 seeds; start 300 HCN, 100 NH3, 100 formaldehyde)

| condition | dark polymer (HCN in chains 5+) | glycine | glycolonitrile | HCN lost to water |
|---|---|---|---|---|
| base | 114 | 53 | 47 | 48 |
| no NH3 | 32 | 11 | 89 | 69 |
| HCN only | 90 | 0 | 0 | 81 |
| HCN + NH3 | 202 | 0 | 0 | 57 |
| dilute (4x water) | 0 | 19 | 66 | 70 |
| hot (kT 0.7) | 103 | 52 | 48 | 87 |

- Dilute HCN makes no polymer at all: it is lost to water first (one molecule
  is enough to hydrolyse, two must meet to join). Real chemists say HCN had
  to be concentrated (drying ponds, freezing): same result.
- Ammonia picks glycine over glycolonitrile, and speeds the polymer.
- HCN alone starts slowly (lag ~30-40k), then polymerises: hydrolysis
  releases ammonia, which catalyses the polymer. Nobody coded that loop.
- Formaldehyde competes for HCN (polymer 114 with it vs 202 without).
- Hot: faster, but more HCN lost to water.
- Rates are hand-set; only their order is meant to be real.

### Nitrogen in the wet-dry pond (e05 `--nitrogen --leak`, 400k steps, 3 seeds)

Rain brings 40 HCN + 10 NH3 per refill (~800 HCN in total), plus
formaldehyde (`--rain-carb`). The always-wet pond gets the same rain spread
evenly over time.

```bash
python experiments/e05_wetdry.py --headless --pond wetdry --nitrogen --leak --rain-carb 5 --steps 400000 --seed 0
```

| at the end (per seed) | 40 formaldehyde, wet | 40, wet-dry | 5 formaldehyde, wet | 5, wet-dry |
|---|---|---|---|---|
| HCN in dark polymer (chains 5+) | 5-7 | 12-47 | ~204 | 406-466 |
| longest HCN chain | 5-7 | 6-19 | 22-24 | 79-83 |
| glycine | 161-178 | 152-177 | 34-46 | 51-53 |
| glycolonitrile | 423-456 | 344-359 | 49-57 | 24-29 |
| HCN lost to water | 112-125 | 49-71 | ~285 | ~105 |

- Formaldehyde and pigment compete for the same HCN: lots of formaldehyde
  gives amino acid (glycine) and a dead end (glycolonitrile), little gives polymer.
- Drying concentrates HCN, so it joins before water breaks it: wet-dry gives
  ~2x the polymer, 3-4x longer chains and half the loss to water.
- Low formaldehyde + wet-dry: about half of all rained HCN ends as polymer.
- 5-formaldehyde wet-dry seed 2 blew up at step 189k (two beads on one spot);
  up to then it matched the other seeds (dark 175 vs 184/165), so its
  numbers are from 189k. Cause: a membrane hop (`Leak`) put an NH3 bead
  7 units onto dry land; the shore spring dragged it back fast into a packed
  clump and two lipid tails were pushed together. Fix: `Leak.wet` (hops must
  land in water; e05 sets it to the pond). Same random numbers, so runs are
  unchanged until the first hop that would have landed on land; older
  `--leak` pond runs may differ slightly after that point. Rerun with the
  fix (`--name nlow_fix_wetdry`) finished 200k: dark polymer 200, longest 54,
  in line with the other seeds.

## 3D wet-dry with a flood (e13)

`experiments/e13_drywet3d.py`: lipid gas in 3D (15 mM, ~1420 lipids, box 60).
The box shrinks (pond dries, lipids stack into sheets), then grows back.
A flood = rewet to a bigger box than the start (more water).

```bash
python experiments/e13_drywet3d.py --mM 15 --cycles 1 --rewet-box 100 --last-wet 200000 --seed 0
```

### Findings (3 seeds per flood size, 200k steps after rewetting)

| rewet box | runs with a vesicle | formed (steps after rewet) | sealed until end |
|---|---|---|---|
| 60 (no flood) | 0 / 3 | - | - |
| 100 | 2 / 3 | 136k, 150k | yes (97-100% of logs) |
| 140 | 3 / 3 | 139k, 166k, 178k | yes (95-100% of logs) |

- First 3D vesicles that formed on their own. Drying makes one big lipid
  stack (~1410 of 1420 lipids); after a flood it peels off and closes into a
  single bilayer sphere (outer radius ~11, water core ~490), checked by eye
  in three slices (heads on both faces, water inside).
- Without a flood the sheet spans the whole box (periodic) and can't curl up.
- Control (`--no-dry`, same lipids straight into box 100/140, 290k steps,
  3 seeds each): 0 / 6 vesicles. Lipids stay as ~80-160 small clusters,
  largest only 69-94 lipids, from 100k to the end. So the drying matters,
  not just the dilution: only the dried stack is big enough to close.

## 3D grow and split (e15)

Lab result (Zhu & Szostak 2009): fatty-acid vesicles fed more fatty acid grow
wall faster than volume (solutes inside hold the water), stretch into threads,
and gentle shear breaks the threads into daughter vesicles.
`experiments/e15_split3d.py`: one vesicle (R 10, 2225 lipids, half short-tail),
sugar inside and out (0.03 per unit volume, 35 inside), one short-tail lipid
added near it every 200 steps (1000 in 200k), optional shear bands.

```bash
python experiments/e15_split3d.py --short-oily 0.85 --feed 200 --shear 0.1 --seed 0 --video runs/video/e15.mp4
```

### Findings (200k steps, 3 seeds each, short-tail oiliness 1.0 and 0.85 alike)

| setup | wall lipids (start -> end) | water inside (start -> end) | shape (1 = ball) | split? |
|---|---|---|---|---|
| no food | 2225 -> 2200-2225 | ~1650 -> 1420-1500 | 1.1-1.2 | no |
| food | 2225 -> 3000-3075 | ~1650 -> 2570-2900 | 1.2-1.4 | no |
| food + shear 0.1 | 2225 -> 2620-2790 | ~1650 -> 0 at 30k, 590-770 at end (open tube) | 3.2-3.4 (max 4.7) | no |

- Food works: ~830 of 1000 added lipids join the wall (rest loose or small clumps).
- Without shear the vesicle just gets bigger and stays round, keeping its 35 sugar.
  Volume grows as fast as a ball's would (area x1.37 -> volume x1.6), so the
  sugar does not hold the water back. In the lab it does; here 35 sugar beads
  push far too weakly (implicit water: no real osmotic pressure).
- With shear the vesicle is pulled into a long tube within ~20k steps, tears
  (sugar escapes; no sealed water at 30k) and the tube joins itself across the
  periodic box (box 50 = tube length). The "2 vesicles" logs (~19-27 per run)
  are checked by eye: narrow spots along one tube, not separate daughters;
  the wall stays one cluster.
- Next tries: much stronger osmolyte (or explicit water) so feeding makes
  excess wall; a box long in the shear direction so a tube can't wrap.

### Second try: more sugar, food anywhere, bigger box (`runs/e15b/`)

Nothing pulls or cuts the vesicle: shapes come from bead forces and thermal
noise only. Sugar can't cross the wall and (implicit) water can, so the push on
the wall is van't Hoff osmotic pressure (c kT). Food appears anywhere in the
box (`--near 0 --clear 1.0`) and reaches the vesicle by diffusion. Short-tail
oiliness 0.85, 200k steps, 3 seeds each.

```bash
python experiments/e15_split3d.py --box 50 --osm 0.3 --feed 200 --near 0 --clear 1.0 --short-oily 0.85 --seed 0
python experiments/e15_split3d.py --box 80 --osm 0.15 --feed 200 --near 0 --clear 1.0 --shear 0.1 --short-oily 0.85 --seed 0
```

| setup | wall lipids at end | water inside (1k -> end) | shape (1 = ball) | sealed | split |
|---|---|---|---|---|---|
| box 50, sugar 0.15, no food | 2215-2217 | ~1490 -> 960-1120 | 1.35-1.56 | always | no |
| box 50, sugar 0.15, food | 2700-2730 | ~1490 -> 950-1140 | 1.76-1.96 | always | no |
| box 50, sugar 0.3, no food | 2222 | ~1230 -> 850-870 | 1.59-1.63 | always | no |
| box 50, sugar 0.3, food | 2575-2605 | ~1220 -> 680-770 | 1.81-1.88 | always | no |
| box 80, sugar 0.15, shear, no food | ~2210 | ~1500 -> 0 (torn at 61-75k) | 7-7.9 | no | no |
| box 80, sugar 0.15, shear, food | 2415-2435 | ~1500 -> 0-50 (torn at 55-89k; one seed keeps tiny pockets) | 6.4-7.8 | no | no |

- The first step of the lab result shows up without being forced: fed
  vesicles gain wall (+400-500 lipids) while their water stays the same or
  shrinks (the trapped sugar holds it), so they have spare wall and go
  long (shape ~1.9 vs ~1.5 unfed). They stay sealed with their sugar.
- Unfed vesicles also stretch a little: the start put sugar only in the middle
  of the inside, so the inside began less sugary than the pond and lost water.
- No thread and no split in 200k steps. One fed run (sugar 0.3, seed 0) showed
  a second small pocket at 182k/186k: by eye it is a fold of the same wall,
  not a daughter.
- About 1/3 of the food never reaches the vesicle: it clumps into its own
  small lipid blobs (7-10 clusters of 30+), as real fatty acid forms micelles.
- Shear (bigger box, so no wrap-around) pulls the vesicle into a tube ~60 long
  that tears and goes flat (a ribbon, no water inside); the "2 pockets" logs
  are small water spots at its ends, one piece of wall. Shear 0.1 is too strong
  for gentle pinching.
- Shortcuts still in: ready-made start vesicle, lipids added one by one
  (real fatty acid arrives as micelles), implicit water, 2-tail Cooke lipids
  for fatty acids.

### Third try: more food, gentler current (`runs/e15c/`)

Same rules as the second try, but 5 (or 10) lipids per 200 steps instead of 1:
~5000 lipids arrive over the run, about twice the vesicle's own wall (closer to
the lab's flooding). Box 80 runs use a gentle current (0.02, 0.05) instead of
0.1. 3 seeds each, 200k steps.

```bash
python experiments/e15_split3d.py --box 50 --osm 0.3 --feed 200 --batch 5 --near 0 --clear 1.0 --short-oily 0.85 --seed 0
python experiments/e15_split3d.py --box 80 --osm 0.15 --feed 200 --batch 5 --near 0 --clear 1.0 --shear 0.05 --short-oily 0.85 --seed 0
```

| setup | biggest lipid cluster at end | sealed pockets at end (volumes) | shape | what it is (by eye + head/tail layering) |
|---|---|---|---|---|
| box 50, sugar 0.15, x5 | 3630-4140 | 2-3 (467+99, 301+169+63, 260+155+101) | 1.3-1.8 | one lumpy body, rooms split by thick lipid masses |
| box 50, sugar 0.3, x5 | 3390-3810 | 2-3 (398+82, 306+166, 258+74+41) | 1.3-2.0 | same |
| box 50, sugar 0.3, x10 | 4780-8240 | 2-4, small (34-129) | 1.3-2.3 | big tangled blob, small sugar rooms |
| box 80, sugar 0.15, current 0.02 | 2790-2840 | 1 (490-563) | 3.8-4.1 | long sealed vesicle; one seed split 160-190k then merged back |
| box 80, sugar 0.15, current 0.05 | 2870-2990 | 2 (224+185, 194+161, 181+95) | 4.3-4.7 | **two sacs side by side, from one** |

- **Gentle current 0.05: the vesicle divides, in all 3 seeds.** It stretches
  (shape 3.4 -> 4), its middle narrows, the two halves flicker between one and
  two pockets (~72-88k) and then stay two for the last ~110k steps. Water is
  shared, not lost (e.g. 373 -> 181 + 165). Every sac holds sugar from the
  start vesicle and none from the pond. Right at the split all 173 start sugar
  beads are still with the two sacs; by 200k ~8% have got out.
- They are not yet free: the two sacs still touch. Between them the layering
  reads head-tails-head, (water), head-tails-head in one seed (two vesicles
  stuck together) and two bilayers pressed with no water in the others. The
  lipid count says one cluster because touching tails count as joined. The
  last step (drifting apart) didn't happen in 200k.
- Without a current, food piles up as lipid masses that wall the inside into
  rooms (thick tail layers 10-15 across, not clean bilayers): one body with
  2-4 sugar rooms, not a division. 10 per 200 steps makes a tangled blob of
  ~5000-8000 lipids.
- Current 0.02 stretches it (shape ~4) without tearing (unlike 0.1) but splits
  only briefly in 1/3 seeds.
- Flagged shortcuts: same as above (ready-made vesicle, monomer food,
  implicit water, Cooke lipids, sin-profile current, start inside hypotonic).

#### Longer, filmed: current 0.05, seed 1, 400k steps (`runs/e15c/long/`)

Same seed, so the first 200k replay the run above bead for bead (checked).
`experiments/e15_check.py` checks each snapshot (wall cluster, start sugar per
pocket, head/tail layering between pockets, a cut picture).

| steps | what happens |
|---|---|
| 0-85k | stretches (shape 1 -> 3.8), water 1530 -> ~440 |
| ~88k | pinches into two sealed sacs side by side, each with start sugar |
| 88-225k | two sacs; they drift apart to half the box, then come back round the periodic box (24 -> 13 apart; see e15d below) |
| ~225-235k | the walls between them thin to one bilayer and the sacs **fuse** back into one (one pocket ~370-670) |
| 235-295k | one vesicle again, keeps growing on food (wall 3100 -> 3300) |
| ~300k-400k | stretches again (shape ~6) and splits again: a long tube with 2-3 sealed rooms (249 + 102 at the end) |

- Division by a gentle current is real but **not final**: the daughters stay
  pressed together and later fuse. Splitting and fusing both happen, with no
  rule forcing either.
- Contents leak slowly: of 173 start sugar beads, 13 are far out at 200k and
  26 at 400k (~15%); the rest stay in the sacs.
- What would keep daughters apart, in the real world: stronger flow that
  carries them away, charged fatty-acid heads that repel (our lipids are
  neutral), or simply a bigger, emptier pond. Tried below: the "fusion" was the box.

#### Charged fatty-acid heads, and why the daughters "fused" (`runs/e15d/`)

Same recipe (current 0.05, 400k steps), half of the short-tail heads charged
COO- (`--charged 0.5`: fatty acids at pond pH near their pKa; counter-ions
implicit through Debye screening, a shortcut). 3 charged seeds vs 3 neutral
(seeds 0, 2 here + seed 1 = `runs/e15c/long`).

| | first split | merge back | second split | pockets at 400k |
|---|---|---|---|---|
| charged s0 | 104k | 237k | 327k | 2 (218 + 113) |
| charged s1 | 93k | 220k (also briefly 139-163k) | 258k | 2 (164 + 81) |
| charged s2 | 118k | 239k | 338k | 1 (merged again 375k) |
| neutral s0 | 82k | 206k | 283k | 1 (merged again 348k) |
| neutral s1 | 85k | 233k | 305k | 2 (249 + 102) |
| neutral s2 | 88k | 209k | 292k | 2 (288 + 85; merged 349k, split 388k) |

- **The merge is a box artefact, not real fusion.** The vesicle splits across
  the plane where the current is zero; the two daughters sit in opposite bands
  (z ~44 flows -x, z ~36 flows +x) and keep moving apart (~0.15-0.2 per 1000 steps
  each, about the water speed at their depth). At half the box (distance ~40)
  they are as far apart as the periodic box allows; from then on they approach
  *from the other side* and bump into each other (`runs/e15d/drift.png`). In an
  open pond the bands don't wrap round: the daughters would stay apart.
- Charge does what it should, weakly: at 200k charged daughters have a water
  layer between their walls (layering `TTTH sss THTT`), neutral ones are
  pressed wall to wall (`check200k.png`). The charged pairs merge later
  (220-239k vs 206-233k), partly because they split later, but they merge
  too once the box pushes them together.
- Charged vesicles split a bit later (93-118k vs 82-88k): likely the repelling heads
  spread the wall, so it takes more food to make a thread (not checked).
- All daughters stay in one lipid cluster (a thin tether or touching tails
  somewhere), even when ~40 apart.
- Leak: by 400k, after a merge and a second split, 39-98 of 173 start sugar
  beads are far out (beyond 20 of any pocket). Opening and resealing loses
  contents; one clean split loses little (~5-18 at 200k).
- Next, if wanted: a box long in x only (needs a non-cubic box), or stop the
  current once split. Not needed for the stage 2 story: division by a gentle
  current works, and the daughters are carried apart.

#### Long box: do the daughters separate? (`runs/e15e/`, box 160 x 48 x 48, 300k)

Same recipe as e15d (current 0.05, food 5 per 200 steps), box twice as long in x
(`--box-x 160`), 3 seeds charged (`--charged 0.5`) + 3 neutral.

- Split at ~75-100k as before. The two sacs then ride opposite current bands and
  move apart steadily (24 -> 60-80 by 300k), no merging back.
- **They never fully let go.** A thin oily tether joins them in 6/6 runs. It thins
  from ~70 tail beads per unit length to ~14 (a thread a few lipids thick) by
  130-210k, then holds at ~14 while it stretches to 50-80 long (`neck.png`;
  cut `cut_s2_300k.png`). One lipid cluster to the end.
- Sacs reach ~80 apart (half the box) in 3 runs by ~240-300k, so the wrap would
  bring them back again later. Measured "neck 0" past that point is the short way
  round (empty water), not a break (wall profile along x checked).
- 2/6 end with one sealed sac (the other lost its water); 4/6 keep two. Start sugar
  in pockets at 300k: 18-94 of 173.
- Lab parallel: Zhu & Szostak's daughter vesicles also stay strung together on
  thin threads; gentle shaking snaps them. Here a steady current only stretches
  the thread. Scripts: `runs/e15e/neck.py`, `neck_plot.py`.

## A catalyst inside (e16)

Two vesicles side by side in a long box (80 x 48 x 48), half fatty-acid walls,
sugar inside and out. A holds 20 catalyst beads ("cat"), B 20 extra sugar beads.
The catalyst joins two fatty acids whose heads touch into one two-chain lipid
(`reactions.LipidJoin`, no fuel yet: flagged). Lab result to compare: Budin &
Szostak 2011, Adamala & Szostak 2013 (the vesicle making two-chain lipid grows,
its neighbour shrinks).

### First try (200k steps, 3 seeds x food/no food, `runs/e16/`): artefact

- No catalyst (controls): both vesicles stay sealed, walls equal (~2215 chains; fed
  ~2750-2830), ~75-80% of start contents still in a pocket at the end (the rest sit
  in wall voxels or leaked).
- With catalyst: 800-1000 joins, and **A collapses in every run**. Its pocket shrinks
  from the first joins (volume 1550 -> 780 by 20k, gone by 60-80k), then all sugar
  and all catalyst escape (0% inside at 200k; catalysts spread through the box and
  start joins in B's wall). Fed A ended with *fewer* chains than fed B (2638-2793 vs
  2793-2821).
- Cause, measured: a joined head pair sat 0.89 apart (bond rest length 1.0
  squeezed), ordinary neighbouring heads 1.15. Each join shrinks the inner leaflet,
  outer lipids flip in and get joined too (747 joined molecules, more than the
  ~590 inner-leaflet lipids), the crowded inner leaflet buckles inward and the
  vesicle opens. A real two-chain lipid takes about the room of its two fatty acids,
  so this is a model artefact. Also, long-tail lipids (already membrane lipids
  in this model) were being joined into 4-chain lipids.
- Fix: `World.add_bond(i, j, r0)` (per-bond rest length; old runs replay exactly,
  forces match finite differences), `LipidJoin(length=1.2)` (pair sits ~1.1-1.15
  apart, tested), `chains=(STAIL,)` (only fatty acids join). e16 now logs `A_in`,
  `B_in` (share of start contents still sealed; ~0.8 = fully sealed, since some sit
  in wall voxels). Rerun with `--fa-only --length 1.2`, 3 seeds x food/no food.

### Fixed rerun (200k, `--p-join 0.02 --fa-only --length 1.2`, 3 seeds x food/no food)

- A stays round and sealed in 6/6 (A_in 0.72-0.80 at 200k, same as B). 320-350 two-chain
  lipids without food, ~420 fed. They gather into patches that span the whole wall
  (film), about half in the outer leaflet (they flip; real two-chain lipids hardly do).
- No food: walls stay equal (A - B within +-10 chains, like the controls).
- Fed: **A ends behind B in 3/3** (2696-2722 vs 2747-2791 chains, -41 to -69); controls
  -3 / +10 / +119. Catalyst gives no advantage, a small disadvantage (`runs/e16/fix_result.png`).
- Why: nothing pulls lipid between vesicles; in the lab it comes from fatty acids hopping
  on and off and two-chain lipids holding them tighter (lower off-rate). e16 now logs
  `A_fa/B_fa` (single fatty acids in each wall) and `A_left/B_left` (left since last row,
  checked every 50 steps). Short tests (30k, p_join 0.2, seed 0), leaving per fatty acid
  per 1000 steps, catalyst wall / plain wall:

  | stail oiliness | A | B | A/B | loose lipids |
  |---|---|---|---|---|
  | 0.85 (default) | 1.6% | 1.4% | 1.15 | ~11 |
  | 0.75 | 6.3% | 4.2% | 1.50 | ~38 |
  | 0.70 | 11.7% | 8.2% | 1.42 | ~76 |
  | 0.65 | 21% | 14% | 1.46 | ~138 (B starts to leak) |

  Split by leaflet (0.7): A inner 16%, B inner 7.6%; outer 9.5% vs 8.5%. The extra
  leaving is from the few fatty acids left in A's inner leaflet between the patches, into
  A's own lumen (not lost). The outer leaflet, which sets gain/loss, is about equal.
  Packing check at 200k (order = |cos| of chain vs radius): joined chains as ordered as
  fatty acids (0.72/0.82 inner/outer vs 0.74/0.83), pair angle median 34 deg. So in this
  model two-chain lipids neither loosen nor tighten their neighbours: the lab effect
  (phospholipid orders the membrane, fatty acids bind tighter) is missing from the beads.

### Random fatty-acid tail lengths (`--fa-lengths`, short tests)

Real prebiotic synthesis makes a random mix of chain lengths, short ones commoner. e16/e15
`--fa-lengths "1:0.25,2:0.5,3:0.25"` gives each new fatty acid 1-3 tail beads at random (start
walls and food); without it every fatty acid has 2 and old seeds replay exactly (checked).
30k steps, p_join 0.2, no food, seed 0; leaving per fatty acid per 1000 steps (after 10k):

| mix (1:2:3 beads) | mean in | wall mean at 30k A / B | leaving A / B | loose | sealed |
|---|---|---|---|---|---|
| all 2 (before) | 2.0 | 2 / 2 | 1.6% / 1.4% | ~11 | yes |
| 25:50:25 | 2.0 | 2.24 / 2.16 | 18% / 19% | ~360 | yes |
| 50:30:20 | 1.7 | 2.10 / 1.99 | 41% / 44% | ~600 | A yes; B opens 20-25k, reseals |

- Walls sort by themselves: short fatty acids leave, long ones stay, so the wall's mean length
  climbs above the input mix. Hopping is now 10-30x more common, close to the lab picture.
- Per fatty acid, A and B now leave at the same rate; A keeps slightly longer ones (why not
  checked: maybe the catalyst joins short ones more often). Chains at 30k: A +13 / +28 vs B
  (one seed each, no food: inside the noise).

### Full rerun with random lengths (25:50:25, 200k, 3 seeds x food/no food + controls)

Same as the fixed rerun plus `--fa-lengths "1:0.25,2:0.5,3:0.25"` (`e16mix_*` logs,
`runs/e16/mix_result.png`, film `e16mix_cats20_feed_s0.mp4`). All 12 sealed to the end.

| | A - B chains at 200k (3 seeds) | mean |
|---|---|---|
| catalyst, no food | +35, -2, +24 | +19 |
| control, no food | +6, -50, +16 | -9 |
| catalyst, fed | -33, +25, +2 | -2 |
| control, fed | -2, +7, -98 | -31 |

- **Still no win.** Catalyst curves sit inside the control spread (+-50, one control at -98).
  The penalty from the fixed rerun (fed A 41-69 behind) is gone, but nothing replaces it.
- A turns ~55% of its fatty acids into two-chain lipids (256-313 joins; single fatty acids
  in A ~390-710 vs B ~880-1300), yet per fatty acid A and B lose them at the same rate
  (13-16% per 1000 steps after 100k, both walls). Wall mean length 2.2 in both.
- So the lab mechanism's missing piece is still missing: in this bead model two-chain lipids
  don't make the wall hold its fatty acids tighter. Real phospholipids order the wall
  (Budin & Szostak 2011); our beads have no such ordering effect.

### Acid and not acid: heads that switch with pH (e17, `--ph`)

Real fatty-acid heads switch between COOH (neutral, H+ on) and COO- (charged), depending on
pH. Near half charge, a COOH next to a COO- shares the H+ (a hydrogen bond) and walls hold
together best: that is why fatty-acid vesicles only exist in a narrow pH band.
New bead `fa_acid` (COOH) beside `fa_head` (COO-). `reactions.Protonation` (constant-pH
Monte Carlo): every 50 steps each fatty-acid head tries to gain or lose its H+; the flip is
accepted by its energy cost: pH vs pKa (4.8, a lone fatty acid), charges around it, and the
COOH-COO- pairing (`--hbond`, attraction on the cos^2 table; tail-tail = 1). Checks
(`experiments/check_protonation.py`): kernel energy change = engine energy change (1e-11);
lone fatty acids follow the textbook curve (9/50/91% charged at pKa -1/0/+1). Old runs
without `--ph` replay bit for bit.

Shortcuts (flagged): H+ and counter-ions implicit, pH is one number everywhere. COOH oiliness
0, so no oil drops at low pH. Our walls are half charged at pH ~5, real ones at ~7-9: real
heads sit at a low-dielectric oil edge where charges push much harder; implicit water can't
do that. So read results by charged share, not lab pH.

Test (`runs/e17/`, e16 setup without catalyst, 25:50:25 lengths, 30k steps, 3 seeds (mean;
seeds agree within ~10%), averages after 10k, both bags):

| pH | pairing | charged share | loose fatty acids | leaving per 1000 steps | trip out (steps) |
|---|---|---|---|---|---|
| 4 | off | 0.12 | 305 | 20% | 810 |
| 4 | on | 0.30 | 218 | 24% | 450 |
| 5 | off | 0.47 | 323 | 19% | 890 |
| 5 | on | 0.48 | 217 | 25% | 440 |
| 6.5 | off | 0.94 | 364 | 16% | 1240 |
| 6.5 | on | 0.77 | 301 | 20% | 790 |

- All 12 bags sealed to the end, contents 0.66-0.74 left.
- **Pairing keeps more fatty acids in the wall** (loose 225-316 vs 326-382), and pulls
  the charge towards half (pH 4: 12% -> 30%, pH 6.5: 94% -> 77%).
- **But they don't leave less often**: they leave ~25% more often and come back twice as
  fast (trip out = loose / departures). The pairing grabs fatty acids near the wall back
  in; it doesn't hold the ones already in it tighter.
- No sweet spot at half charge in leaving. Fully charged walls (pH 6.5, no pairing) have the
  most fatty acids out, but each trip lasts longest (charged loners are pushed off the
  charged wall). Same picture in all 3 seeds (first shown with one seed, 2026-11-15).
- Plot `runs/e17/e17_result.png` (`runs/e17/e17_plot.py`).

## pH shocks, fuel that releases acid, fatty alcohol (e18)

The user's question: real ponds get sudden pH swings (volcanic gas or acid rain: down; an
alkaline spring: up), like heat waves and cold snaps. Additions:

- **Sealed insides keep their H+** (`--sealed-h`). A bag's inside holds almost no free H+
  (pH 5 in a 1000 nm^3 bag = 0.006 ions), so the H+ in there sit on the heads. Heads facing
  sealed water (`Protonation.facing`: a point just past the head, away from its tail, is in a
  pocket) no longer swap H+ with the outside; they only pass it to a neighbouring head (COOH ->
  COO-, `fast.hand_over`, count kept). H+ crosses the wall the real way for fatty acids: a
  neutral fatty acid flips to the other side or leaves.
- **pH shocks** (`--shocks "5000:-3"`, `--relax 5000`): the outside pH jumps, then drifts
  back as the pond mixes (`reactions.PHShocks`).
- **Fuel** (`--fuel N`): N fuel beads in each bag; A's catalyst burns them (`reactions.Burn`:
  fuel -> waste, its H+ onto the nearest COO- head). Real example: an acid anhydride or
  thioester split by a catalyst.
- **Fatty alcohol** (`--alcohol 0.3`): a never-charged fatty molecule (decanol-like, `fa_oh`)
  whose OH head H-bonds to COO-. Lab mixes of fatty acid + fatty alcohol make sturdier
  vesicles that tolerate more salt and pH.
- **Oily COOH** (`--acid-oily x`): COOH heads a little oily (real COOH is far less
  water-loving than COO-).

Checks (`check_protonation.py`): hand-over energy = engine change (3e-12); all-sealed hand-overs
keep the H+ count (299 -> 299, 3830 hops); every burn = one waste = one new COOH; the facing
finder picks the inner leaflet; old runs replay bit for bit.

Shortcuts (flagged): one outside pH everywhere; burnt fuel's H+ jumps straight to a head;
the fuel's energy is not given out as heat yet; inner heads re-found every 1000 steps.

Test (`runs/e18/`, e16 setup at pH 5, pairing on, 30k steps, one seed except fuel x3):

- **Shocks never break a bag** (pH 2 or 8 for a few thousand steps): contents 0.71-0.75 left in
  every run, same as calm. The wall's outer heads follow the outside at once (charged share
  0.48 -> 0.16 at pH 2, -> 0.82 at pH 8); **heads facing the inside lag ~2000-3000 steps**, then
  follow (0.47 -> 0.22, 0.49 -> 0.76): the bag briefly has a pH difference across its wall, then
  H+ leaks through by flipping fatty acids. Loose fatty acids a little up after the alkaline
  shock (279 vs 242 at 30k).
- **Fuel: a small, short acid pulse.** All 100 fuel burn within ~10k steps. A's inner heads
  are 0.04-0.06 less charged than B's while burning (seeds 0 and 1; seed 2 about none), then
  equal again; the no-catalyst controls wander +-0.04. 100 H+ kept inside would lower it by
  ~0.25, so the H+ leaks out about as fast as it's made. No effect on wall size.
- **Fatty alcohol (30%)**: stays in the walls (~280 per wall), charged share a little higher
  (0.54 vs 0.48: the OH H-bond steadies COO-), leaving per fatty acid a little lower (21% vs
  24%), loose the same. Survives both shocks like the plain wall. Mild, not a fortress.
- **Oily COOH (0.5)**: the walls go fully neutral (0.1% charged: the oil pulls COOH in, which
  shifts the pKa up far), leaving stops (~1%), and the bag squeezes its water out (pocket volume
  900 -> 260) into a thick oily shell with a small core (`runs/e18/e18_slice.png`), the first
  step of the lab's vesicle -> oil drop at low pH. The strength 0.5 is a guess and likely too
  strong (real wall pKa ~7-9, here far above), so treat it as a direction, not a number.
- Plot `runs/e18/e18_result.png` (`runs/e18/e18_plot.py`).

## Light pump, heat, held pH, rain (e19)

24 runs (`runs/e19/`, e16 setup at pH 5, pairing on, sealed insides, no catalyst unless said, 3 seeds each):

| run | what | result |
|---|---|---|
| calm | nothing (100k) | both bags sealed, contents 0.68-0.81 left |
| heat | 100 fuel per bag, A's 20 catalysts burn it, 20 kT heat per burn (30k) | all fuel burnt; no difference A vs B (contents, charge, wall) |
| pump5 / pump10 | 30 of A's fatty acids get a pigment head; light (on 10k, off 10k) moves H+ into A, keeping 5 or 10 kT per photon (60k) | **A's inside goes acid while lit**: inner charged share 0.2-0.3 below B in 6/6, back to equal within ~2k steps of dark, again next day. A's wall ends 30-80 fatty acids below B (controls -10..+25). Both sealed |
| holdacid / holdalk | outside pH 2 or 8 held 30k steps (from 10k), then fades (60k) | walls go fully neutral (0.04) or charged (0.96) inside and out; no bag breaks; contents dip a little (min 0.53-0.68), more loose fatty acids (275-381 vs 228) |
| random | random shocks (1 per 10k, size 1-3 up or down) (100k) | nothing breaks, same as calm |
| rain | water +50% at 10k, 40k, 70k, evaporates back over 20k (100k) | nothing breaks, same as calm |

The pump is the first lasting pH difference across a wall (fuel in e18 leaked out as fast as it
was made): it is light-driven, so it beats the leak while lit. It costs the bag lipid (the acid
inside neutralises inner heads, which then leave or flip). Shortcut (flagged): the pigment was
put in by hand, and the pump direction (H+ in) is given. Plot `runs/e19/e19_pump.png`
(`experiments/e20_plot.py`), summary `experiments/e19_sum.py`.

## Pigment made by the pond, next to bags (e20)

The pump pigment above was placed by hand. Here the pigment is made by the pond: HCN polymer
(brown-black tar, a common prebiotic product, absorbs light broadly). Driver
`experiments/e20_glow.py`, 3 seeds:

1. Bag world (e16, 20k steps), a concentrated HCN puddle (`hcn_pond.py`, 4000 HCN + 1300 NH3 in
   24 x 48 x 48, 20k steps: ~600 beads in dark chains, longest ~20) and a plain puddle, each saved.
2. Joined with `merge_worlds.py` (two waters meeting): bags + HCN puddle ("dry": HCN concentrated
   by drying), bags + plain puddle ("wet": the same HCN spread through all the water, as constant
   rain would keep it).
3. 60k more steps: dark (no light), heat (dark chains of 5+ absorb light, 10 kT of heat each),
   acid (heat + light puts an H+ on a nearby COO-, speculative), wet (dilute HCN, light + heat).

| version | dark beads at end | longest | touching a wall (mean) | photons absorbed | bags |
|---|---|---|---|---|---|
| dark | 1293-1399 | 41-55 | 7 | - | sealed, A = B |
| heat | 1246-1409 | 32-36 | 6-10 | 116-129k | sealed, A = B |
| acid | 1214-1339 | 36-41 | 7-9 | 116-123k (4.6-5.5k H+ put on) | sealed, A = B |
| wet | 15-31 | 5-8 | 0-0.2 | 0.2-0.8k | sealed, A = B |

- The concentrated puddle keeps making polymer after joining (dark beads double in 60k).
  Dilute HCN makes ~50x less: rain alone doesn't make pigment; it needs concentrating (drying,
  freezing), as chemists think.
- The polymer drifts to the bags and touches the walls (a few to ~30 beads at a time), but light
  on it changes nothing in the bags: the heat spreads out within a few steps, and the extra H+
  goes on outer heads, which swap with the pond at once. Both bags see it alike, so neither wins.
- Light slows the polymer a little (heat: chains shorter, 32-36 vs 41-55).
- Shortcuts (flagged): HCN starts concentrated (no drying step); the photo-acid rule is a guess.
  Plot `runs/e20/e20_glow.png` (`experiments/e20_plot.py`), summary `experiments/e20_sum.py`.

## Oily HCN tar sinks into walls (e21)

e20's pond-made polymer floated past the bags. Real long HCN polymer doesn't dissolve (a dark
insoluble tar), so here HCN chains of 5+ turn into a `tar` bead (`Nitrogen(tar_len=5)`), oiliness
0.5 or 0.8 (a guess; real HCN polymer is insoluble but full of N groups, so probably less oily than
a lipid tail). Nothing places it: it grows in the puddle and goes wherever physics takes it.
Start: e20's joined worlds (bags + concentrated HCN puddle), 60k steps, 3 seeds
(`experiments/e21_tar.py`); light = heat + photo-acid on any nearby COO- head, no direction given.

| version | tar touching wall tails (last 30k) | tar in wall A / B at end | inside charge, tar-rich bag minus other, day / night |
|---|---|---|---|
| tar 0.5, light | 84-104 | 41/17, 63/24, 5/56 | -0.05..-0.08 / -0.01..-0.04 |
| tar 0.8, light | 113-138 | 58/9, 70/7, 12/60 | -0.05..-0.09 / -0.01..-0.04 |
| tar 0.8, dark | 156-172 | 42/10, 15/5, 16/39 | about 0 (-0.01..+0.01) |

- **The tar sinks into the bag walls by itself** (e20, not oily: ~7 beads touching any lipid).
  It keeps piling in (to ~150-250 by the end), unevenly: one bag gets 2-10x more than the other.
- **In light, the bag with more tar goes acid inside, by day only**, 6/6 runs; the effect grows as
  the tar piles in (dips to -0.10..-0.17 late on). At night it leaks back. The dark control: no
  difference. Why: light puts H+ on heads on both sides of the wall, but H+ on outer heads swaps
  with the big pond at once, while H+ on inner heads stays in the small sealed inside. So a pigment
  sitting in a wall acts as a crude pump with no direction coded. About a third of the hand-placed
  pump of e19 (0.2-0.3).
- Light (heat) shakes some tar back out (lit runs end with less in walls than the dark control).
- All bags stay sealed; contents and wall size as in e20.
- Shortcuts (flagged): HCN starts concentrated (no drying step); tar oiliness and the photo-acid rule
  are guesses. Plot `runs/e21/e21_tar.png` (`experiments/e21_plot.py`), numbers `experiments/e21_sum.py`,
  per-bag tar `experiments/e21_bags.py`.

## Habitable zone: the same pond closer to or further from the sun (e22)

The user's idea: Earth sits at just the right distance; a bit closer or further and life dies.
`alife/chem/sun.py`: a smooth day (light rises and falls, same total as the old on/off day), the
temperature follows with a small swing peaking in the afternoon. Distance d (Earth = 1): light 1/d^2,
mean temperature kT 1.1 x d^-0.5 (a planet's equilibrium temperature law, Earth's greenhouse kept).
Reaction rates keep their Earth calibration, so hotter = faster. Per d, 3 seeds: HCN puddle made at
that temperature (20k), joined to e20's bags, 60k steps with the sun, tar 0.8, light heat + photo-acid
as e21 (`experiments/e22_sun.py`).

| d | kT (~C) | light | runs finished | tar made (dark) | tar in walls | loose fatty acids | pump: tar-rich bag minus other, day / night |
|---|---|---|---|---|---|---|---|
| 0.7 (~Venus) | 1.31 (~+60) | 2x | 0/3 (crash) | - | - | - | - |
| 0.85 | 1.19 (~+45) | 1.4x | 2/3 | 1284-1483 | 119-135 | 277-308 | -0.04..-0.07 / ~0 |
| 1 (Earth) | 1.10 (~25) | 1x | 3/3 | 1081-1141 | 102-111 | 247-267 | -0.05..-0.08 / -0.00..-0.02 |
| 1.2 | 1.00 (~0) | 0.7x | 3/3 | 659-890 | 62-85 | 203-224 | -0.00..-0.02 / ~0 |
| 1.5 (~Mars) | 0.90 (~-30) | 0.44x | 3/3 | 312-425 | 27-47 | 162-190 | -0.01..-0.03 / -0.02..0 |

- **Bags stay sealed everywhere** (all finished runs; the crashed ones too, up to the crash).
  Heat shakes more fatty acids loose (162-190 cold vs 277-308 hot), walls still hold.
- **Tar follows temperature:** hot ponds make ~4x the tar of cold ones, and more of it sinks into walls.
- **The tar pump works at 0.85 and 1, barely at 1.2 and 1.5:** less tar in walls and dimmer light.
  So in this model the "zone" for the pump is Earth and a bit closer.
- **Too close: the run crashes (0.7 all 3 seeds, 0.85 one seed at its brightest).** Not the bags dying:
  each photon puts 10 kT into the 8 nearest beads; at 2-3x light the tar clumps get many photons,
  heat up faster than the water cools them, and the time step can't follow (beads jump onto each other).
  Checked: the same Venus world with photon heat 0 runs through the bright peak, bags sealed. Real
  photon heat leaves a molecule in picoseconds; our per-photon heat is already exaggerated.
- Shortcuts (flagged): no atmosphere change with distance (real Venus/Mars fates were set by their air),
  no freezing or boiling (Mars pond stays liquid), one temperature for the whole box, bags made at
  Earth's temperature and moved, day ~10^14x shorter, light has no direction. Bead kT to degrees is rough.
  Plot `runs/e22/e22_zone.png` (`experiments/e22_plot.py`), numbers `experiments/e22_sum.py`
  (`runs/e22/e22_summary.csv`).

**Rerun with photon heat as a warm spot (e22w, `e22_sun.py --warm`, e16 `--glow-warm`).** Same 10 kT per
photon, but instead of one kick it raises the water temperature around the 8 nearest beads for the next
50 steps (`World.warm`; same energy in through the thermostat). Chemistry still sees the pond's
temperature only (local warmth does not speed reactions).

| d | runs finished | tar made | tar in walls | loose | pump, day / night |
|---|---|---|---|---|---|
| 0.7 | 0/3 (crash at 43k, 45k, 63k, all near noon) | - | - | - | - |
| 0.85 | 2/3 (1 crash at 66k) | 1265-1268 | 99-115 | 274-312 | -0.04..+0.02 / ~0 |
| 1 | 3/3 | 1062-1087 | 81-125 | 238-261 | -0.08..+0.01 / ~0 |
| 1.2 | 3/3 | 672-911 | 54-86 | 202-235 | -0.03..-0.05 / ~0 |
| 1.5 | 3/3 | 362-438 | 32-35 | 157-181 | -0.01..-0.05 / ~0 |

- **Same crashes.** The gentler delivery doesn't change the total heat: at 2-3x light the tar clumps
  still run ~5x hotter than the water (probe: dark beads' kinetic energy 5 kT-units vs 1.3), and the
  overheated beads overlap. The problem is the amount of photon heat (10 kT per photon, a guess), not how
  it's put in.
- **Tar and loose fatty acids repeat** the first run closely (grey dashed line in the plot): robust.
- **The pump vs distance is not robust:** this time 1.2 and 1.5 pump about as well as Earth, and one seed
  at 0.85 and at 1 shows no pump. With 3 seeds the spread (~0.05) is as big as any distance effect. What
  holds: tar-rich bags tend to go acid by day at every finished distance; night ~0.
  Plot `runs/e22/e22w_zone.png` (`e22_plot.py --warm`, numbers `e22_sum.py --warm` -> `e22w_summary.csv`).
- **Earth, 9 seeds (2026-11-20, seeds 3-8 added, own bags each):** all sealed, none crashed. Tar-rich bag
  minus the other, inner charged share, late day: -0.075 -0.064 +0.012 -0.076 -0.002 -0.001 -0.033 -0.052
  -0.031 (mean -0.036 +- 0.033); night -0.003 +- 0.006. 6/9 seeds pump (day < -0.02). The 3 that don't have
  tar spread about evenly over both walls (wall tar 20/16, 0/6, 46/41): the pump's size follows the tar
  gap between the walls (r = -0.85). So the pump is real, and it is a difference between bags: whichever
  bag happens to catch more tar goes acid by day. `e22_earth.py` -> `runs/e22/e22w_earth.png`.

## Copying chains without enzymes (e23)

RNA-like copying by base pairing (`alife/chem/copying.py`, `experiments/e23_copy.py`). Monomer = backbone bead +
base bead (X or Y). X pairs with Y (X-X, Y-Y weakly), touching backbone ends with stacked bases join, bonds can
break. No copy rule. Flagged shortcuts: one partner per base, joining energy assumed (no fuel), no strand direction.
6 templates x 10 bases, 300 monomers, box 20, 5 seeds x 100k:

| Setup | guided joins / all joins | correct |
|---|---|---|
| steady (pairing 8 kT, stacking 0.5) | 69-70 / ~540 (~13%) | 69/70 |
| warm/cool cycles (kT 1.1 <-> 1.6) | ~9% | all |
| drying (box to 60%, join 0.01) | 126 / 1096 (11.5%) vs wet 70 / 527 (13.3%) | 121/126 |
| drying, join 0.002 | 20 / 322 (6%) vs wet 15 / 122 (12%) | |

Pairing makes accurate copies, but random joins in the water outnumber them ~7:1, so new strands match
templates no better than shuffled. Drying speeds all joining alike.

## Does a stretched wall open? (e24, gated channels step 1)

`experiments/e24_stretch.py`: 3D bag (R 10, half fatty acid) with sugar inside at 1x / 3x / 7x / 13x the
outside, 40 probe molecules inside, no leak rule. 3 seeds x 60k each. The wall stretches (area per lipid
1.37 / 1.39 / 1.41 / 1.47) but never opens: 0 holes, no sugar out, 1 of 480 probes out (it dissolved through the oily middle, no hole). Force check: measured push 0.187 vs 0.176 expected (van 't Hoff); real ratio at the top level is ~6x, not 13x (sugar spreads). Water is implicit,
so the bag can't take water in: the push may be weaker than in a real cell. Plot `runs/e24/e24_stretch.png`
(`experiments/e24_plot.py`).

Harder push (inside 0.8 / 1.6, 3 seeds each): the wall tears. Area per lipid peaks ~1.8 / ~2.35, holes
15-33% of directions, the sealed pocket is lost, ~90% of the sugar and 38-39 of 40 probes leave by 60k.
Then the bag shrinks back (area ~1.4) and the wall heals (pocket back in 3/6, nearly in the rest); no
lipids lost. Stretch works as a safety valve (threshold between 0.4 and 0.8), not a selective channel.
Big runs fill the inside in steps (place what fits, let it spread, repeat). Picture of a real pore: `runs/e24/e24_pore.png`
(`experiments/e24_pore.py`): wall from outside + slice, before / torn / healed.

## Do peptides make pores? (e25, gated channels step 2)

`experiments/e25_peptide.py`: the e24 bag with no osmotic push (sugar same inside and out) plus 40 short
stiff peptides (`molecules.peptide3`: a two-stripe ladder 7 rungs long, about the wall's thickness; one
stripe water-loving `pep`, the other oily `pho` with polar caps, like alamethicin / magainin). Peptide:lipid
~1:50. Shortcuts (flagged): helix ready-folded, sequence chosen by hand, and in `--start wall` they start
spanning the wall (about 5 lipids moved aside for each). 3 setups x 3 seeds x 60k.

| setup | spanning at 60k (of 40) | biggest group | probes inside (of 40) | sugar out |
|---|---|---|---|---|
| start in the wall | 31 / 33 / 25 | 3 / 3 / 3 | 40 / 39 / 39 | 0 |
| start in the water | 0 / 0 / 1 | 6 / 4 / 5 | 40 / 40 / 40 | 0 |
| control (no peptides) | - | - | 40 / 40 / 40 | 0 |

No pores. Peptides in the wall stay one by one (groups of 2-3 come and go), a few slide out to lie on the
surface. Peptides in the water stick to the surface (5-12 lying on it) and clump with each other in the water
(up to 6), but none get into the oily middle. Nothing leaks. Likely reason: with water left out, a polar bead
in the oily middle only loses some tail attraction, a small cost, so peptides gain little by turning their
polar sides together; and an empty "channel" holds no water to reward them. Plot `runs/e25/e25_peptide.png`
(`experiments/e25_plot.py`).

## Real water and peptide leaks (e26)

`experiments/e26_water.py`: water as beads (`wat`, ~4 water molecules each; sticks to itself and to polar beads
with depth `--ew`, not to tails). Flat periodic wall (20x20, half fatty acid), water above and below; counts water
beads that cross from one side to the other (sides measured from the wall's local middle). `--bundle k` starts the
peptides as ready-made rings (shortcut). `--start state.pkl` carries on. Plot `experiments/e26_plot.py`, side slice
`experiments/e26_look.py`. ew 0.5 chosen by hand (1 makes water sluggish and swells the wall).

| setup (3 seeds) | water through by 100k | more in 30k recount | peptides upright at end |
|---|---|---|---|
| no peptides | 0 / 0 / 0 | 0 / 0 / 0 | - |
| 16 peptides (1:40 lipids) | 0 / 0 / 0 | 0 / 0 / 0 | 13-15 of 16 |
| 32 peptides (1:17) | 40 / 56 / 309 | 186 / 152 / 166 | 10-16 of 32 |
| 2 rings of 6 (shortcut) | 205 / 174 / 233 | 28 / 0 / 52 | 4-6 of 12 |

A threshold leak, not a barrel pore: rings fall apart in ~10k steps; at 1:17 the wall starts leaking after
40-80k steps, around peptides that tip over (water in the oily middle sits next to peptides more than chance).
Like magainin's carpet/toroidal leak above a peptide:lipid threshold. Not yet: voltage, a bag, peptides getting in
from the water.

## Peptides from the water onto a bag (e27)

`experiments/e27_bag_water.py`: closed fatty-acid bag (R 8, half fatty acid, 1470 lipids) in water beads (ew 0.5, box
30), 30 probes + sugar inside, sugar outside. Peptides start scattered in the water (`--start water`) or standing in
the wall (`--start wall`, shortcut; room made for them, so only ~1000 lipids). Sides counted from the wall's local
middle (`local_side`). Plot `experiments/e27_plot.py`, cut `experiments/e27_look.py`. 3 seeds x 200k each.

| setup | peptides on bag (mean, 100-200k) | standing across (max) | water swapped at 200k | probes inside at 200k |
|---|---|---|---|---|
| plain bag | - | - | 0 / 0 / 0 | 30 / 30 / 30 |
| 45 from water (1:33) | 3-4 of 45 | 2-3 | 0 / 0 / 0 | 30 / 30 / 30 |
| 90 from water (1:16) | 6-8 of 90 | 3-4 | 0 / 0 / 0 | 30 / 30 / 30 |
| 90 in wall (shortcut, ~1:11) | 41-50 of 90 | 90 at start, 10-15 at end | ~610-810 | 2 / 6 / 4 |

Peptides from the water clump with each other (groups up to ~10) and only lie on the bag now and then: nothing gets
in, nothing leaks. The shortcut bag tears from ~35-40k (hole ~10 beads wide, peptides on its edges), but it was
built ~470 lipids short, so when peptides leave it can't cover itself: mostly a setup artefact. Real antimicrobial
peptides are + charged and fold at the surface; ours are neutral and pre-folded.


## Charge, folding and a light pump for the peptides (e27c)

Same bag as e27, but fatty-acid heads titrate at pH 5 (`--ph 5`, ~half charged), peptides carry + (`lys`), and
`--kind chain` makes floppy 18-bead chains that fold by Monte Carlo (`alife/chem/folding.py`, H-bond i -> i+4 worth
`--e-h` only where water is scarce). `--tar 30 --light` adds the e21 tar light pump. 6 setups x 3 seeds x 200k
(`runs/e27c/`). Plot `experiments/e27c_plot.py`, cut `experiments/e27c_look.py`. Means over 100-200k.

| setup | peptides on bag (of 90) | standing across (max) | folded (water / wall) | inner - outer charged share | water swapped (flood fill) | probes in |
|---|---|---|---|---|---|---|
| plain charged bag | - | - | - | -0.02..-0.06 | 0 / 2 / 0 | 30 x3 |
| stiff ladders +3 | 9 / 9 / 9 | 3-6 | - | -0.03..-0.06 | 7 / 3 / 2 | 30 x3 |
| chains +3 | 7 / 11 / 11 | 2-4 | 0.88 / 0.89 | -0.04..-0.05 | 0 / 0 / 2 | 30 x3 |
| chains, no charge | 14 / 10 / 10 | 2-4 | 0.88 / 0.89 | -0.02..-0.04 | 6 / 4 / 27 | 30 x3 |
| chains + tar, light | 8 / 10 / 10 | 2-3 | 0.88 / 0.89 | **-0.33..-0.40** (day lows 0.0-0.05 inside) | 0 / 2 / 0 | 30 x3 |
| chains + tar, dark | 9 / 9 / 10 | 2-3 | 0.88 / 0.89 | -0.03..-0.04 | 4 / 6 / 6 | 30 x3 |

(Ep 19 neutral ladders: 6-8 of 90.) Charge helps only a little, folding chains clump in water (groups up to 40), and
the light pump empties the inner heads of charge but brings no peptides in. All bags sealed. Caveat: e_h 8 was tuned
on 20k-step runs and is too strong: given 200k steps chains fold in water too, so "fold at the wall" was not tested.
The raw `wat_in` column is fooled by peptide clumps on wall bumps (78-287); use the flood-fill recount.
