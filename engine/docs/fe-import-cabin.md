# The converted cars' cabins in the 56 km/h wall: why they fold, and what to fix

Measuring only (2026-11-29, branch `fe/cabin` from `claude/fe-import-next` e5d62da79). The five
FE summaries converted on this branch by `fe_convert SUMMARY --out DIR --park 1` (and again with
`FE_CRASH_RATE=1`), S11 (56 km/h, full-width rigid wall, CPU reference, edge contact, run 0) at
each model's own mass unless stated. No converter, solver, contact or kernel code was changed;
every knob below acts on the built car in memory inside the lab example `fe_cabin`. Nothing from
the FE models is committed except part-class names and rounded, qualitative grade comparisons.

The owner's observation: the passenger cell bends like a can, not only the crumple zone. He is
right that the FE models are accurate. What is lost is lost in the conversion, plus the
accepted 2 kHz softness. This page separates the two.

## Conclusion first

Driver's side gauges, peak during the crash / residual at rest (mm; angles in mrad), from
`fe_cabin_table.py`:

| car | door opening at belt (A-B) | toe pan rearward | toe pan upward | dash rearward | cabin plastic kJ (of all) | cabin beams bent |
|---|---|---|---|---|---|---|
| Camry | 74 / 29 | 127 / 39 | 224 / 63 | 98 / -8 | 19.6 (111) | 0.53 |
| Yaris | 168 / 96 | 104 / 52 | 167 / 127 | 327 / 252 | 15.9 (94) | 0.44 |
| Taurus | 56 / 2 | 130 / 76 | 275 / 89 | 133 / 74 | 21.8 (139) | 0.57 |
| Rogue | 285 / 151 | 90 / 32 | 84 / 35 | 168 / 89 | 33.2 (139) | 0.46 |
| Silverado (cab on frame) | 111 / 69 | 256 / 108 | 295 / 253 | 187 / 105 | 47.2 (181) | 0.36 |
| generated sedan | 111 / 39 | 5 / 0 | 44 / 1 | 87 / 28 | 3.3 (105) | 0.09 |
| reference | IIHS "good" for residual intrusion: door opening ≤ 50 mm, instrument panel ≤ 50 mm, footwell and toepan ≤ 150 mm, in the harder 64 km/h 40 % offset test (IIHS, *Moderate Overlap Frontal Crashworthiness Evaluation: Guidelines for Rating Structural Performance*, version III, July 2017, figure 1). A full-width rigid test at 56 km/h loads the cell less: the owner's "a few mm to about 1 cm" | | | | | |

How the converted cabins' deformation splits:

| share | Camry | Yaris | Taurus | Rogue | Silverado | evidence |
|---|---|---|---|---|---|---|
| **(a) Accepted 2 kHz softness of the cell itself** | ≈ 6-8 mm of peak, ~0 residual | ≈ 7 mm | ≈ 6-9 mm | ≈ 14-18 mm | ≈ 7 mm | §4: static estimate of the lattice cell under the crash's peak force (axial 5.5-14 mm, side-view bending 1-5 mm); stiffening the cabin to the budget's cap moves every gauge by 5-10 % |
| **(b1) Cabin strength set to the mean crush force, not the collapse force** (fault, `strength.rs`/`strength_wire.rs`, rule Y1/Y4) | 70-90 % of the residual; 30-50 % of the peak | 50-60 % | 60-85 % | 65-100 % | 50-75 % | cabin yields × 3 (§6): Camry residual belt 29 → 4, toe 39 → 8 mm, cabin plastic 19.6 → 9.7 kJ; the sedan with its cabin yields × 0.33 (the converted cars' per-beam level) folds like them: plastic 3.3 → 20.5 kJ, bent 0.09 → 0.46 |
| **(b2) Tension yields at the compressive mean crush force** (fault, same files) | ~20 % of the residual (within b1) | ~10-30 % | none (worse elsewhere) | none | ~10-30 % | cabin tension × 3 alone (§6) |
| **(b3) Crash rate off** (Y2, a stated default) | ~30-40 % of the residual (overlaps b1) | 30-50 % | 0-40 % | 30-75 % | 10-35 % | `FE_CRASH_RATE=1` rows |
| **(b4) Side frames as chord lines, not boxed cells: the cell relies on its doors** (fault, `nodes.rs`/`members.rs` placement) | most of the elastic peak above (a) | yes | yes | yes | yes | doors removed: Camry belt residual 29 → 222 mm, every converted model collapses 0.2-0.7 m; the sedan without doors 39 → 88 mm, its toe and sill unchanged. Sills 5-11 nodes a side against the sedan's 18 (a boxed cell). Sill kink at the B-pillar 98-133 mrad at peak, 4-12 residual |
| (c) Paint binding | not measured per vertex: bounded | | | | | the body's and doors' affine binds amplify their nodes' relative motion up to 2.7-3.0 × (`bind_report.json` `amp_max`), vertices 0.27-0.34 m from their nearest three nodes; the drawn crumple can exaggerate the nodes' up to that factor (§1.3) |
| (d) Unexplained | — | dash/firewall node 252 mm residual stays 132 mm with the cabin × 3 | — | — | toe pan upward 253 mm and sill kink 191 mrad residual: the cab on its frame mounts, not split | |

Not causes any more (each measured, no effect on any model): the engine's stops (`--stops off`:
every gauge within 1-5 mm; on `claude/fe-import-next` they no longer push the firewall, unlike
the Camry analysis of `fe-import-camry-nhtsa.md` §4); door latches and hinges breaking (doors
latched rigid: within 0-10 mm); the front absorbing too little (front plastic 68-113 kJ, 40-50 %
of KE0, as the sedan's 98 kJ, 55 %); stiffness left unused (cabin nodes at 79-87 % of the
budget, §4).

**Fixes, in order of value** (for the converter's owners; nothing here implemented):

1. **The cabin's members at their collapse force, not their mean crush force** (`strength.rs`
   section force, `strength_wire.rs` chord yields; rulebook Y1 and Y4). Y1's
   P_m = 13.06 σ₀ t² (C/t)^⅓ is the plateau of a member that is folding. A member that must not
   fold (cabin: sills, hinge pillars, B-pillars, roof rails, tunnel, floor rails and cross
   members, the dash cross member) resists until its first collapse: in compression
   σ_y Σ min(b, b_e) t over its walls (Winter, b_e = 1.9 t √(E/σ_y), Y13's own formula); in
   bending (Y4, sill, B-pillar, roof rail, hinge pillar) σ_y Z for the chords' couple. For the
   cabin's typical sections (100 mm, 1.45 mm, 400 MPa; 80 mm, 1.65 mm, 480 MPa) that is 3.2-3.3 ×
   P_m. Keep P_m for the crush members ahead of the firewall (they do fold). Expected, from the
   × 2-3 rows: Camry door opening residual 4-7 mm, toe 8-14 mm, cabin plastic 10-13 kJ, bent
   0.2-0.3 (the sedan: 0.09).
2. **Tension at σ_y·A** for every yieldable chord (`tt` apart from `tc`). P_m is a compressive
   measure; a section in tension yields at its full area. Cabin tension × 3 alone: Camry
   residuals -20 to -35 %.
3. **Side frames as cells**: sills, hinge pillars and B-pillars with nodes across their depth
   (inner and outer, top and bottom: a boxed chord set per station, as the generated sedan's
   `sh_c1_*o/i`), gussets at the sill-pillar and roof-pillar joints, so the door opening is a
   frame that holds without its door. Check: the doors-removed row within 2 × the doors-on row
   (the sedan 39 → 88 mm), not 7-30 ×.
4. **The crash rate (Y2) on** once 1-3 are in, judged on the same rows and on crush against the
   tests (rate alone: residuals -30 to -40 %, Camry crush -2 cm, restitution +0.04).
5. **Replace rule Y5's changed band** (below).
6. **Paint**: measure the cabin's paint against its nodes per vertex (`fe_bind_check --crash`
   region by region) before changing the binding.

**Rule Y5.** The changed band ("the model's own real ratio × 0.75-1.25", real 0.28-1.21) should
be reverted, and the "at least 2" band replaced by a check that says what it means:

- every cabin station's **collapse** capacity (Σ over its chords of the collapse force of fix
  1, doors counted through their hinges and latch at the hardware's strength) at least **the
  front's peak force times the share of the mass behind that station** (from the converted
  car's own S11 peak, or the front stations' Σ yield × 1.4 for the crash rate), with a margin
  of 1.25;
- and S11's residual cabin gauges within the IIHS "good" band (door opening, instrument panel
  ≤ 50 mm; toe pan ≤ 150 mm), aiming at 10 mm for the full-width wall.

The "at least 2" band is the closer of the two: on mean crush forces the real ratio comes out
0.28-1.21 only because the cabin is measured by a folding member's plateau; at collapse force
(× ~3) this branch's real ratios 0.38-0.98 become 1.1-2.9, and a cell must carry 0.6-0.75 of the front's peak without collapsing.
The measured contradiction: by the estimator, the real Camry's cabin's least station is 565 kN
(this branch's report), while its own tests peaked at 829-916 kN with about 0.7 of the mass
behind the cabin's front (about 600-640 kN through it); the real cabin did not fold (the tests'
crush profile, 445-535 mm, lies wholly ahead of the A-pillar). The estimate is too low for a
cabin.

## Tools (lab-side, measuring only)

From `engine/`:

```text
cargo build --offline --release -p engine-softbody-lab --example fe_convert --example fe_cabin
target/release/examples/fe_convert SUMMARY --out out/cab/MODEL/base/car --park 1        # and FE_CRASH_RATE=1 to .../rate/car
tools/fe-import/fe_cabin_run.sh out/cab MODEL base TAG [--cabin-yield F] [--cabin-stiff] [--doors latched|removed] [--stops off] [--tension F] [--cabin-tension F] [--ballast KG]
tools/fe-import/fe_cabin_sweep.sh out/cab; tools/fe-import/fe_cabin_sweep2.sh out/cab     # every row below (seconds each)
python3 -I tools/fe-import/fe_cabin.py out/cab/MODEL/runs/TAG                              # one run in full
python3 -I tools/fe-import/fe_cabin_table.py out/cab                                     # the table
```

`fe_cabin` runs S11 step by step and writes every node's position each 1 ms and every beam's
rest length, force and plastic work each 2 ms. `fe_cabin.py` picks the gauges from the car's own
nodes at rest: the A- and B-pillars as the body nodes nearest the front door's front and rear
edges at the belt line (55 % of the door's height) and at its bottom; the C-pillar base the rear
door's rear bottom corner (a cab's rear corner when there is no rear door); the roof rail
between the doors' tops; the toe pan, firewall and dash on the driver's side ahead of the
A-pillar base; the datum is the cabin's rear (both B- and C-pillar bases), as a lab refers
post-test points to the undeformed rear of the cell. "Residual" is the mean over the run's last
50 ms (400-450 ms after impact). The gauges are the coarse car's nodes; on the converted cars
the lower A-pillar node is the lower hinge's (0.2-0.4 m above the sill). `crash_ref S11 --run 0`
on the same Camry: crush 0.613 m, restitution 0.153 (COM), cabin `bent_frac` 0.33, 0 J created.

## 1. What the cabin does

### 1.1 The gauges, all five models

Driver's side, peak / residual (mm; angles mrad). Full rows in `out/cab/table.md` (local).

| car | lower A-B | sill A-C | roof rail | firewall rearward | A-pillar base upward | B-pillar to sill angle | sill kink at B |
|---|---|---|---|---|---|---|---|
| Camry | -23 / -11 | 54 / 16 | 40 / 4 | 103 / 28 | 169 / 49 | 160 / 59 | 180 / 76 |
| Yaris | 64 / 30 | 152 / 40 | 52 / 34 | 327 / 252 | -48 / 1 | 24 / -10 | -29 / -2 |
| Taurus | 40 / 11 | 71 / 23 | 194 / 41 | 210 / 102 | 236 / 69 | -63 / -49 | 97 / -6 |
| Rogue | 90 / 20 | 208 / 90 | 4 / 0 | — | -79 / -6 | 109 / 74 | -66 / -2 |
| Silverado | 213 / 63 | 238 / 95 | 6 / 2 | 189 / 104 | 321 / 271 | 294 / 254 | 200 / 191 |
| sedan | 4 / 0 | -5 / -2 | -5 / -3 | 61 / 18 | 50 / 5 | 71 / 22 | 48 / 5 |

### 1.2 Elastic or plastic

Elastic (peak − residual) is the larger part everywhere: the Camry's door opening 45 of 74 mm,
toe pan rise 161 of 224 mm, sill kink 104 of 180 mrad. The owner sees mostly flex that comes
back ("rubbery"), on top of a residual set that is 3-30 × a real car's.

The flex is not the cell's continuum softness. Under the forces its beams carried at the toe
pan's peak, the lattice cell (all body and door beams crossing each station, Σ k L cos²
against the measured section moments) shortens 5.5-14 mm and its side-view bending lifts the A
end 1-5 mm (`static_estimate`, `bending_estimate` in each `summary.json`), against 50-320 mm
measured. What moves is local: the door opening shears (the B-pillar's angle to the sill swings
110-290 mrad), the sill kinks at the B-pillar (97-200 mrad), and the floor rises at the toe pan.
These are mechanisms of a frame whose members have no depth (b4), loaded past the low yields of
(b1).

### 1.3 The paint

The body's and doors' meshes are bound by affine fits (`bind.rs`; no bound is proved for affine
weights) with amplification 2.7-3.0 and vertices 0.27-0.34 m from their nodes. Where nodes kink
by 0.1 rad, the drawn panel between them can show up to about three times their relative
motion. Not measured per vertex here (hypothesis, bounded); the collision nodes' own folding of
§1.1 is real.

## 2. Where the cabin's plastic work is

By member (beams classed by position against the gauges), kJ at the end:

| car | largest members |
|---|---|
| Camry 19.6 | floor 6.8, sill 3.7, roof 2.2, roof rail 2.0, A-pillar 1.7, dash 0.9, tunnel 0.8 |
| Yaris 15.9 | dash/cowl 4.3, other 3.5, roof 2.5, sill 1.7, toe pan/firewall 1.7 |
| Taurus 21.8 | sill 5.6, toe pan/firewall 3.8, roof 3.2, floor 3.0, tunnel 2.8 |
| Rogue 33.2 | floor 17.3, toe pan/firewall 3.7, A-pillar 3.2, dash 2.4 |
| Silverado 47.2 | sill 20.4, rear cell 7.3, A-pillar 4.6, toe pan 3.7, floor 3.6 |
| sedan 3.3 | tunnel 1.0, sill 0.7, roof rail 0.6 |

By time (Camry, kJ per 10 ms from contact): 0, 0.2, 0.8, 2.6, 4.2, 5.0, 1.8, then 0.5-1.1 to
120 ms; the others peak at 30-80 ms, the force's plateau, not at a late firewall phase.

First cabin beams to yield: at 6-14 ms, at 0.3-3.4 kN a beam (dash and cowl, roof and floor
diagonals, A-pillar braces), when the wall force is 100-300 kN. The cabin's chords yield at
p50 4-19 kN a beam (Camry floor 6.0, sill 11.9, A-pillar 6.3, B-pillar 7.8, roof 4.3); the
generated sedan's at 10-32 kN (census zone values: cabin 22 kN, primaries 57.5 kN,
`gen2/shell.rs` `Zone::values`). Tension takes 30-60 % of the cabin's plastic work on the
Camry (floor 2.7 of 6.8, sill 2.3 of 3.7, A-pillar 1.1 of 1.8 kJ).

Load path across the firewall plane at 40 ms (beams crossing 0.1 m ahead of the A-pillar base,
force along the car): Camry 310 kN (body chords 181, front subframe's mounts 77, steering rack
20); Yaris 214 (body 175, braces 29, door hinges 25); Taurus 243 (body 69, braces 30, door hinges
51, hub mounts 21); Rogue 315 (front subframe support 179, body 151, engine mounts −63); Silverado
282 (body 51, body mounts 50, engine mounts 45). So: the rails and the subframe into the floor
and toe pan, and on three models the door hinges. **The engine's stops are not in any model's
load path** (on the Camry they once gave half the cabin's plastic work: gone on this branch).

## 3. Is the cabin's strength right?

**(a) What the estimator counts.** At each station, each real member at its weakest section
across the chords' span, as Abramowicz-Jones's mean crush force (closed cells) or Winter strips
(open walls); a cut through the door openings counts no door; floor, tunnel and roof are strips
and cells, not a braced box. The converted cabins' least station is 418-548 kN (Σ yield · cos;
real 446-693 kN), the front's peak 565-1,285 kN.

**(b) Is mean crush force the measure?** No, for a cabin. It is the plateau of a member that is
already folding, about a third of the force at which it starts to fold (3.2-3.3 × for the
typical sill and B-pillar sections above), and it is compressive (a member in tension yields at
σ_y A). A cabin is designed not to start folding; it resists as a braced cell: sills and hinge
pillars in bending, the roof rails and the tunnel far from them, the closed doors between them
through hinges, latch and door beam. The force through a cabin station is the front's force
times the share of the mass behind it (0.6-0.75 at the A-pillar). Our cars' peaks of 495-1,253
kN put 300-900 kN through the A-pillar station against a least station of 418-548 kN: the cell
must yield, and does.

**(c) The FE models' own steel.** By part names (sill/rocker, pillars, tunnel, floor, rails;
mass-weighted, rounded): on the newer models (2012 Camry, 2020 Rogue) the B-pillar and sill are
higher-strength steel than the front rails (B-pillar about 1.3-1.5 × the rails' mean yield, up
to about 2 × on its hardest part; sill about 1.0-1.2 ×), at gauges of 1.3-1.7 mm against the
rails' 1.8; on the Yaris, Taurus and Silverado the cabin's grades are similar to or below the
rails' (B-pillar 0.5-0.9 ×). Grades alone do not make the cabin 2 × stronger; section size,
reinforcements, the number of members in parallel and the onset-versus-plateau distinction do.

**Verdict.** The earlier band (cabin at least 2 × the front's peak) is closer to the truth than
the changed one. The right check is the collapse capacity against the force that reaches the
station (the Y5 replacement above), plus the residual gauges.

## 4. Is the cabin as stiff as 2 kHz allows?

| car | cabin nodes | node mass p50 (kg) | Σk/m p50 (×10⁶ s⁻²) | at ≥ 95 % of the cap | cabin beams with both nodes at the cap | k·L p50 cabin / front lower (MN) |
|---|---|---|---|---|---|---|
| Camry | 74 | 3.4 | 7.4 | 19 | 14 / 467 | 0.87 / 0.18 |
| Yaris | 57 | 2.7 | 6.7 | 7 | 2 / 356 | 0.62 / 0.21 |
| Taurus | 54 | 3.9 | 7.0 | 15 | 20 / 339 | 0.85 / 0.09 |
| Rogue | 65 | 3.3 | 6.8 | 20 | 26 / 426 | 0.63 / 0.20 |
| Silverado | 144 | 3.2 | 6.9 | 21 | 20 / 928 | 0.65 / 0.17 |
| sedan | 80 | 2.3 | 9.3 | 61 | 433 / 558 | 0.90 / 0.15 |

The converted cabins use 79-87 % of the budget (cap 8.5 × 10⁶ s⁻², S1); their nodes are heavier
than the sedan's and their beams already 3-9 × stiffer (k·L) than the front's. Raising every
cabin beam to the cap at both its nodes (`--cabin-stiff`, 219-852 beams, damping ratio kept)
moves the gauges 5-10 %. Stiffness is not the lever; strength and topology are.

The generated sedan keeps its cabin with: cabin yields 2-5 × the converted cars' a beam (census
zone values, a hand-made BeamNG car's), a boxed sill (18 nodes a side against 5-11), and a front
load path into the sills and tunnel (`gen2/load_path.rs`); its floor and toe pan take no plastic
work. Its own weakness is the A-pillar at the belt (dash end node: 85 mm peak, 27 residual).
With its cabin yields × 0.33 (the converted level) it folds like the converted cars (cabin
plastic 20.5 kJ, bent 0.46, door opening 160 / 108 mm).

## 5. Does the front absorb enough?

Plastic work ahead of the firewall (front lower and upper zones) 68-113 kJ, 40-50 % of KE0;
the sedan 98 kJ, 55 %. The front is not starving; the cabin takes 16-26 % of all plastic work
(sedan 3 %) because it yields at the force the front passes on. The crash rate (Y2, × 1.40 p50)
on all five, cabin gauges peak / residual:

| car | door opening belt | toe pan rearward | toe pan upward | dash rearward | cabin kJ | bent |
|---|---|---|---|---|---|---|
| Camry | 67 / 18 | 107 / 20 | 219 / 54 | 85 / -12 | 17.3 | 0.42 |
| Yaris | 107 / 52 | 72 / 35 | 149 / 116 | 250 / 164 | 13.2 | 0.33 |
| Taurus | 72 / -1 | 110 / 44 | 292 / 83 | 129 / 46 | 22.4 | 0.50 |
| Rogue | 240 / 107 | 56 / 8 | 77 / 22 | 122 / 52 | 30.6 | 0.35 |
| Silverado | 89 / 48 | 244 / 94 | 259 / 226 | 126 / 63 | 43.1 | 0.32 |

Camry at the tests' mass (+228 kg ballast on the cabin floor): door opening 77 / 37, toe pan
147 / 60 mm; with the rate as well 71 / 22 and 128 / 39 mm.

## 6. Sensitivity (one change at a time on the built car)

Camry, peak / residual (mm), cabin plastic (kJ), bent fraction:

| row | door opening belt | toe pan rearward | toe pan upward | B-pillar angle (mrad) | cabin kJ | bent |
|---|---|---|---|---|---|---|
| base | 74 / 29 | 127 / 39 | 224 / 63 | 160 / 59 | 19.6 | 0.53 |
| cabin yields × 2 | 43 / 7 | 80 / 14 | 163 / 38 | 105 / 18 | 12.8 | 0.31 |
| cabin yields × 3 | 38 / 4 | 61 / 8 | 135 / 36 | 87 / 14 | 9.7 | 0.21 |
| cabin tension × 3 | 54 / 23 | 96 / 33 | 173 / 46 | 128 / 39 | 16.1 | 0.48 |
| all tension × 3 | 53 / 21 | 107 / 43 | 180 / 48 | 134 / 38 | 16.1 | 0.49 |
| cabin stiffness at the cap | 67 / 26 | 119 / 36 | 212 / 58 | 149 / 53 | 18.9 | 0.54 |
| doors latched rigid | 74 / 27 | 126 / 37 | 223 / 60 | 159 / 57 | 19.7 | 0.53 |
| doors removed | 237 / 222 | 156 / 101 | 218 / 133 | 250 / 150 | 22.6 | 0.56 |
| engine stops off | 76 / 32 | 130 / 40 | 233 / 69 | 164 / 63 | 20.4 | 0.53 |
| crash rate on | 67 / 18 | 107 / 20 | 219 / 54 | 146 / 30 | 17.3 | 0.42 |
| crash rate + cabin yields × 2 | 46 / 7 | 68 / 9 | 150 / 29 | 95 / 15 | 10.7 | 0.23 |

The other four models move the same way (full table: `fe_cabin_table.py`): cabin yields × 3
cut the residuals by 50-100 % and the peaks by 30-50 %; doors removed collapse the cell (door
opening residual 309-690 mm on the Yaris, Taurus and Rogue); stiffness, latches and stops move
them by under 10 %. Crush moves little with any cabin row (COM crush within 1 cm), restitution
rises 0.02-0.06 with stronger cabins (less energy lost in the cell).

## 7. Limits of these measurements

- One run each (run 0); the rows' differences are far above the 4-run spread the Camry page
  reports for crush (2 cm).
- Gauges are coarse nodes: the lower A-pillar gauge is the lower hinge's node; the Silverado's
  cab rides its frame on mounts and its sill gauges include that motion (§d).
- The member classes are geometric (position against the gauges), not the FE parts'.
- The paint's share is bounded, not measured.

## 8. After fix 1 (2026-11-29, `fe/cabinfix`; rulebook §12.ab)

Built: the cabin's members (between the firewall and the rear bulkhead, found from the body's
own panels) at their collapse force, crush members at P_m; rule Y5 as proposed above. Not built:
fix 2 (tension): the JBeam beam the converter writes has one `beamDeform`; a separate tension
yield there exists only with the CPU-only crush law (rulebook §12.ab). The same runs as §1
(S11, CPU reference, run 0, `fe_cabin`), driver's side, peak / residual (mm):

| car | door opening at belt | toe pan rearward | toe pan upward | dash rearward | cabin plastic kJ (of all) | cabin beams bent |
|---|---|---|---|---|---|---|
| Camry | 74 / 29 → 53 / 8 | 127 / 39 → 89 / 11 | 224 / 63 → 189 / 39 | 98 / -8 → 85 / 24 | 19.6 (111) → 11.9 (106) | 0.53 → 0.32 |
| Yaris | 168 / 96 → 133 / 64 | 104 / 52 → 125 / 47 | 167 / 127 → 171 / 116 | 327 / 252 → 319 / 230 | 15.9 (94) → 16.4 (94) | 0.44 → 0.31 |
| Taurus | 56 / 2 → 53 / 0 | 130 / 76 → 111 / 51 | 275 / 89 → 226 / 71 | 133 / 74 → 106 / 48 | 21.8 (139) → 22.0 (139) | 0.57 → 0.52 |
| Rogue | 285 / 151 → 175 / 52 | 90 / 32 → 106 / 22 | 84 / 35 → 79 / 37 | 168 / 89 → 81 / 20 | 33.2 (139) → 23.1 (136) | 0.46 → 0.29 |
| Silverado | 111 / 69 → 104 / 56 | 256 / 108 → 212 / 66 | 295 / 253 → 266 / 223 | 187 / 105 → 142 / 54 | 47.2 (181) → 42.9 (179) | 0.36 → 0.33 |

Cabin chords' yields after / before (p50; `out/cabfix_yields.py`, local): Camry 1.57 x (7.5 →
13.6 kN), Taurus 1.11 x (6.3 → 8.2 kN). Less than §6's "x 3" rows, which raised every cabin
beam: a closed cell's collapse is 2-3 x its P_m (the box car's sill 2.4 x), but much of a
cabin's steel is open walls (floor, tunnel, flanges), already at Winter's strip before and now
at an outstanding flange's coefficient where a strip has a free edge. The Taurus (2001) carries
most of its cabin as open sections, so it barely moves.

What still folds, and why:

- **Single-node side frames** (fault b4, placement): the door opening's peak is still 50-175 mm,
  mostly elastic, the sill kink at the B-pillar 120-220 mrad at peak. Sills and pillars are one
  line of nodes, so few cells are shared by a truss and few take the bending couple; the cell
  relies on its doors. Fix 3 (boxed side frames) is the next lever.
- **The Yaris dash** (residual 252 → 230 mm) and **toe pan** (peak rises 104 → 125 mm): the
  cabin's strength barely reaches them (dash residual -9 %), so they are not the cabin
  members' strength. Not traced; a hypothesis to test: the Yaris's firewall is found 0.23 m
  behind its front axle, nearer than the other four (0.27-0.38 m), so members at the dash
  may sit on the crush side of the boundary.
- **The Silverado toe pan rise** (residual 253 → 223 mm) and its Y5 failure (rulebook §12.ab):
  the cab's members behind its firewall have no chords (Y1's placement fault, 114 members with no
  node pair); its coarse station there carries 487 kN where the real sections hold 1,088 kN.
