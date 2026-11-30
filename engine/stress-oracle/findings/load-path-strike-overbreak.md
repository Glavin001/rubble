# Why the load path's in-step strike over-breaks, and three opt-in verdicts measured

Date 2026-11-28. Machine: Apple M3 Max (wgpu on Metal for the GPU rows; CPU for the twin
and the reference). Branch `claude/doc-overbreak`, base `ad65e75a1` (the scorecard's third
edition). Code: `2f00dd29a` (twin, diagnostic), `e9dad4aad` (GPU option, test, rows).
Nothing here changes a default or a profile. The scorecard
(`engine/docs/measurements/destruction-scorecard.md`) is the frame of reference; its two
open disagreements in the reference hold for everything below: **b5 at 40 m/s** (OpenCourant
pushes over, the explicit reference punches a hole; the scored reference says toppled) and
**wall_shot_spall** (the 100 m/s ball passes, below stress-ref's own analytic ballistic
limit of about 151 m/s). Conclusions drawn on `b5_ball_v40` and `wall_shot_spall` lean on
those.

## Summary

- **The over-break is decided in one place.** On 12 of the 16 impact scenes the f64 twin of
  the in-step strike (one static solve of the Hertz peak, every bond with index >= 1
  breaks) breaks the GPU's whole final count: 356 / 356 (spall), 464 / 464 (perforate),
  483 / 483 (free wall), 1744 / 1741, 1873 / 1873, 1908 / 1907, 1930 / 1929, 1939 / 1938
  (b5 at 10 to 40 m/s), 1332 / 1332 (tall wall at 25 m/s). Later frames (the cascade of
  pieces striking again, the frame's load path) add nothing there; on the house they add
  about half (twin 290, 362, 317 against the GPU's 669, 601, 525).
- **Two causes, of different weight on the two kinds of strike.**
  1. *Ball shots (4.1 kg, 100 and 250 m/s):* the peak force is not too high (the reference's
     contact peaks at 15.5 MN on the perforation, the twin assumes 7.88 MN), but a pulse of
     0.2 ms is solved as if the wall stood in equilibrium with it. The wall's own bending
     period is 8.3 ms (Rayleigh's quotient of the solved shape, 758 rad/s; the converged
     shape gives 740 rad/s). At the base row the static solve puts index **84** where the
     reference's bonds peak at **3.6**; there the twin topples the wall, the reference holes
     it. In addition the reference's bonds survive indices well past 1: 367 of its 508
     bonds pass index 1 during the run, 102 break, and 97 of those 102 broke where their
     peak reached their own ductility (`r = G_f A lambda^2 / psi`: 8 in tension, 24 in
     bending, 14.8 in shear for these 0.1 m concrete bonds). A strength rule breaks a bond
     a pulse only strains. Causality (the stress wave not reaching) is **not** the cause on
     these walls: `c tau` = 3536 m/s x 0.205 ms = 0.72 m covers the 1.0 x 1.1 m wall, and
     the reference's bonds 0.3 to 0.5 m from the hit respond 0.14 ms after contact.
  2. *Heavy rams (1000 kg at 10 m/s into b5):* the peak force is too high. The twin
     assumes the rigid-structure bound (the anchored wall is the engine's static body, so
     `m_eff` = 1000 kg, Hertz on a half-space): 5.90 MN over 2.66 ms, impulse 10,000 N s.
     The reference's contact force peaks at **1.19 MN** (5.0x lower) and lasts 24 ms, with
     1,134 N s in the first 5.3 ms (8.8x lower) and 1,632 N s over the whole contact. Beyond
     0.5 m from the hit the twin breaks 1,369 bonds, the reference 143. A one-mass spring
     at the point struck (the converged static shape: stiffness 8.7e7 N/m, modal mass
     2,394 kg) struck inelastically by the ram rings at `m v sqrt(k / (m + m_e))` = 1.60
     MN, within 1.35x of the reference: the structure's own compliance and inertia, which
     the rigid bound leaves out, set the ram's force.
- Of the brief's hypotheses: (a) holds for heavy rams, not for the fast balls; (b) as a
  wave-front limit is refuted on these walls; (d) holds (the whole-structure factor of
  `--impact-response dynamic` cuts the far field right but also cuts the near field, so a
  single factor cannot be right); (c) holds only on the house (half its bonds come from
  later frames); and (e): the strength rule under a pulse, where the reference breaks by
  fracture energy.

## Candidates (opt-in, `--impact-response split|pulse|energy`, all off by default)

Each is derived from physics already in the code, with no parameter fitted:
- **split** (`gi_mode` 3): within the struck member's depth along the strike of the point
  struck (Saint-Venant's distance; `gi_depth` walks the bonded chunks along the strike:
  0.2 m on every wall here) the peak's static increment, beyond it the increment times the
  dynamic load factor (`impact_response`, Rayleigh's frequency). Strength rule.
- **pulse** (`gi_mode` 4): split, with the far field judged by fracture energy (a bond
  breaks when its elastic energy at the peak reaches `G_f A lambda`: the reference's own
  brittle law at its ductility; `strike_verdict::energy_breaks`, tested against joint.rs's
  evaluation to the step in tension, bending and shear).
- **energy** (`gi_mode` 5): the static increment everywhere, every bond by fracture energy.

Full scorecard, all 26 scenes, 3 repeats each, every row deterministic; reference records
`engine/docs/measurements/destruction-scorecard/reference/` (unchanged):

| Option | Standing | Impact (classes) | Ball shots | Rams | City | b5_v10 bonds (ref 423) | house_ball_ram bonds (ref 215) | Ball-shot damage classes right | Scene made worse than load_path |
|---|---|---|---|---|---|---|---|---|---|
| load_path (default) | 93 (10/10) | 73 (12/16) | 30 (0/3) | 87 (8/8) | 74 (4/5) | 1741 | 669 | 0 / 3 | — |
| load_path_instep_dynamic | 93 (10/10) | 74 (12/16) | 41 (0/3) | 88 (8/8) | 71 (4/5) | 1500 | 393 | 0 / 3 | glance (stops, holed: 33 vs 86); house_heavy 77 vs 87 |
| split | 93 (10/10) | 73 (11/16) | 58 (1/3) | 88 (8/8) | 57 (2/5) | 1500 | 393 | 1 / 3 (spall) | tall_wall_v75, glance: stops, holed |
| **pulse** | 93 (10/10) | 69 (11/16) | **71 (2/3)** | **90 (8/8)** | 33 (1/5) | 1555 | **124** | **2 / 3** (spall, perforate) | wall_row_shot (32 vs 44), house_ball_v60 (held), both tall walls, glance: stops, holed |
| energy | 93 (10/10) | 72 (11/16) | 39 (0/3) | 89 (8/8) | 64 (3/5) | 1487 | 362 | 0 / 3 | tall_wall_v25 (35), glance (25) |

Per scene (outcome, exit m/s, bonds, [score], steady frame median), `per_scene.txt`:

| Scene | Reference | load_path | pulse |
|---|---|---|---|
| wall_shot_spall | through, holed, 9.4, 74 | toppled, 44.2, 356 [23] | through, holed, 0.8, 45 [92] |
| wall_shot_perforate | through, holed, 49.7, 89 | toppled, 104.4, 464 [25] | through, holed, 1.3, 55 [89] |
| wall_row_shot | through, holed+toppled, 8.2, 291 | stops, toppled+held, 1.8, 473 [44] | stops, holed+held, 0.0, 68 [32] |
| wall_ball_ram | through, toppled, 32.3, 391 | 35.5, 483 [95] | 36.5, 330 [95] |
| wall_row2_ball | through, toppled+toppled, 20.5, 824 | 30.4, 966 [92] | 31.1, 665 [91] |
| b5_ball_v10 .. v40 | toppled; 423, 602, 625, 717, 833 | toppled; 1741, 1873, 1907, 1929, 1938 | toppled; 1555, 1052, 1467, 1441, 1359 (84, 92, 88, 90, 93) |
| house_ball_ram | stops, holed, 6.4, 215 | 6.7, 669 [86] | 3.9, 124 [88] |
| house_ball_v60 | stops, holed, 4.7, 213 | holed, 601 [87] | **held**, 29 [26] |
| house_heavy_ram_v5 | stops, holed, 4.1, 225 | 3.5, 525 [87] | 2.6, 513 [83] |
| tall_wall_ball_v25 | through, toppled, 4.2, 482 | **stops, holed**, 1332 [37] | **stops, holed**, 48 [24] |
| tall_wall_ball_v75 | through, toppled, 23.2, 695 | toppled, 41.7, 3328 [75] | **stops, holed**, 48 [18] |
| wall_glance45_v60 | through, toppled, 27.0, 626 | toppled, 23.2, 1808 [86] | **stops, holed**, 40 [15] |

Steady frame time (median frame over each row's frames) is 3 to 7 ms on every row and
scene, the same order for every option: a verdict only changes the strike step. **These
frame times are not clean**: Blender (about 100 % of a core), mediaanalysisd and other
sessions' compiles ran throughout (load average 6), and the lock does not keep them off.
They are not used for any conclusion.

What the numbers say:
- **pulse** gets the thin-wall ball shots' damage right (2 of 3, for the first time on any
  row: the twin predicts 43 and 55 bonds in the step, the GPU breaks 45 and 55) and the
  rams' bonds closer (b5 at 15 to 40 m/s 1052 to 1467 against 1873 to 1938; the house ram
  124 against 669; reference 215). It fails the city hits of the 30 kg ball (tall walls,
  glance, the house at 60 m/s): too little breaks in the step, rubble's contact then stops
  the ball on the anchored wall (the engine's static body), and nothing topples. It also
  leaves the balls that get through nearly stopped (0.8 and 1.3 m/s against 9.4 and 49.7):
  the ball's momentum goes into the few debris pieces through the engine's inelastic
  contact. Net impact 69 against 73.
- On b5 pulse's in-step count matches the reference (twin 421, 567, 695, 939, 1081 against
  423, 602, 625, 717, 833), but **for a partly wrong reason**: the far field is still loaded
  by the 5x rigid-bound force, and the energy rule keeps those bonds; the reference keeps
  them because its force is lower. Later frames then add 400 to 1100 bonds (the ram's
  sustained push through the frame's load path), which the twin does not see.
- **split** and **energy** each fix one cause and miss the other: neither gets the
  perforation right (split topples it with 192, energy with 373).
- No candidate changes a standing scene (all 30 standing lines have load_path's digests:
  the verdicts act only on strikes).

## Recommendation

Adopt none of the three (all stay off). The evidence supports two separate corrections,
and a model right for both the ball and the ram needs both:
1. **The structure's response, not its rigid bound, for the strike's far field and its
   force.** The one-mass spring at the point struck (`m v sqrt(k / (m + m_e))`, `k` and
   `m_e` from the converged static shape the load path already solves) gives the far-field
   force for both regimes: 0.096 of the Hertz peak for the 250 m/s ball (equal to the
   dynamic load factor, 0.099) and 1.60 MN for the b5 ram (reference 1.19 MN). It needs the
   increment's shape converged: with the in-step 256 sweeps Rayleigh's frequency is 738
   rad/s on b5 and 650 rad/s on the tall wall, against 191 and 26 rad/s converged. That is
   the next measurement to make (twin first; not built here).
2. **Fracture energy for a pulse's far field** (pulse's rule), kept, but only once the
   force is right, so that it is not hiding a 5x force error.
Neither touches the passage and exit-speed faults pulse exposes: once fewer bonds break,
the engine's inelastic contact against an anchored (static) structure stops the ball. That
is the coupling's momentum exchange, a separate problem from the bond verdict.

## Evidence and commands

All from `engine/stress-oracle`, 2026-11-28, at `2f00dd29a`/`e9dad4aad` unless noted.

**The twin and the reference, bond by bond.** `examples/strike_demand.rs` (stress-ref, CPU):
the f64 twin of `fr_cs_record` + `cs_load` + `fr_cs_solve` + `cs_break` on the scene the
scorecard's reference runs (`bench_sets::prepare(.., "realtime")`), and `stress_ref::world::World`
on the same scene with its striker's velocity sampled every 20 us and frames of 20 us over
the frame of contact (its bonds' utilization each sample), each bond's peak utilization
and break time.

```bash
cargo build --offline --release -p stress-ref --example strike_demand
target/release/examples/strike_demand wall_shot_perforate --frames 15 --out OUT   # 5 s
target/release/examples/strike_demand wall_shot_spall --frames 15 --out OUT       # 5 s
target/release/examples/strike_demand b5_ball_v10 --frames 30 --out OUT           # 38 s
target/release/examples/strike_demand SCENE --no-reference --out OUT              # the twin alone, each impact scene
```

The 20 us frames change the reference's run a little: 102 bonds and 55.7 m/s on the
perforation (the scored run: 89, 49.7), 75 and 27.3 m/s on the spall (74, 9.4), 443 and 8.4
m/s on b5 (423, 9.5). The bond counts by distance below are from those runs.

Perforation, by distance from the point struck (median index; bonds broken). Twin = the
static increment on the standing state, 256 sweeps; reference = peak utilization over
the run (`strike_demand/wall_shot_perforate.bonds.csv`, `cmp2.py`):

| Distance m | Bonds | Twin index | Reference peak | Twin breaks | Reference breaks |
|---|---|---|---|---|---|
| 0 - 0.1 | 4 | 32.3 | 66.9 | 4 | 4 |
| 0.1 - 0.2 | 41 | 13.8 | 5.0 | 41 | 19 |
| 0.2 - 0.3 | 72 | 7.1 | 3.0 | 72 | 23 |
| 0.3 - 0.5 | 248 | 5.2 | 2.0 | 242 | 48 |
| 0.5 - 0.75 | 143 | 2.2 | 0.86 | 105 | 8 |
| base row (z 0.1) | 20 | 84.1 | 3.6 | 20 | 2 |

So 2.5x over at 0.3 to 0.5 m and 23x at the base: the far-field over-demand is the static
solve's, the near field's is under (the struck chunk's own bonds). b5_ball_v10:

| Distance m | Bonds | Twin index | Twin breaks | Reference breaks |
|---|---|---|---|---|
| 0.1 - 0.2 | 44 | 8.1 | 44 | 44 |
| 0.2 - 0.3 | 72 | 5.8 | 72 | 70 |
| 0.3 - 0.5 | 260 | 3.5 | 255 | 182 |
| 0.5 - 0.75 | 472 | 2.4 | 438 | 53 |
| 0.75 - 1.0 | 704 | 2.1 | 588 | 38 |
| 1.0 - 1.5 | 462 | 1.8 | 343 | 52 |
| base (z 0) | 40 | 16.1 | 40 | 40 |

The reference's contact pulse (striker force from its sampled velocity): perforation 15.5
MN at contact, 14.2 MN 20 us later, gone by 80 us, 677 N s within the twin's `tau`; spall
6.2 MN, gone by 60 us, 250 N s; b5 1.19 MN, about 1 MN for 80 us then a long low push to
0.064 s, 1,632 N s in all. The 4.1 kg ball's contact is with the 2.4 kg chunk it knocks out
(the twin's Hertz duration of 205 us is about 4x the reference's contact).

**Twin = GPU.** The twin's in-step count against the GPU row's final count is in the
summary; `strike_demand/twin_all_scenes.txt` has each scene's strike (m_eff, J, tau, peak,
Rayleigh frequency) and verdict counts. The GPU's verdicts against the twin on the GPU's
own strike (`tests/strike_verdict_gpu.rs`): split 175 = 175, pulse 55 = 55, energy 175 =
175 at 250 m/s, pulse 45 = 45 at 100 m/s, every twin-broken bond broken on the GPU.

**A dynamic strike solve, measured and dropped.** `--transients` integrates the linear
lattice from rest under the twin's half-sine (Newmark's average acceleration), optionally
removing bonds as they reach strength or fracture energy. The linear transient breaks 480
of 508 perforation bonds (a lattice that does not fail carries every pulse everywhere);
with bonds removed as they go, the count does not converge in the step: 159, 115, 54, 17,
17, 9 at 4 to 128 steps a pulse (b5: 1453, 821, 413, 88, 6, 8). With a prescribed force the
struck chunk breaks free first and the rest of the pulse goes nowhere; the striker's contact
with what lies behind it would have to be in the solve. Not pursued.

**Scorecard** (from the repo root; rows run one call at a time under the GPU lock):

```bash
(cd engine/stress-oracle && cargo build --offline --release -p stress-rubble --example stress_bench)
engine/stress-oracle/scripts/destruction_scorecard.sh engine/docs/measurements/destruction-scorecard/reference out/scorecard ROW
```

for every row (20:41 to 20:57). Lines, `score.md` and `score.json` beside this file
(`load-path-strike-overbreak/`; the three new rows' lines in `runs/`).

**Inert when off.** Every existing row rerun at `e9dad4aad` against the third edition's
committed lines (`inertness.tsv`, `inert.py`): 13 rows x 78 lines (26 scenes x 3 repeats),
1,013 of 1,014 digests identical. The one that differs is `impact_local_ccd` on
`wall_ball_ram`, repeat 0 of the impacts call (36 bonds instead of 44; repeats 1 and 2
identical to the third edition's, and 6 more repeats of it all identical:
`stress_bench --solver fracture-gpu --set impacts --seconds 0.5 --only wall_ball_ram --config impact_local --toi-ccd on --repeats 6`).
That row never runs `fr_gi_solve` (`gi_mode` 0): an intermittent nondeterminism of the
TOI CCD measurement row, not this change; reported, not chased.
CUDA (engine-cuda builds the same fracture.slang): `tools/destruction-matrix/run.sh`
(every row repeats bit for bit) and `run.sh --base ad65e75a1` (PASS: every row bit for bit
with the base's build, none slower past the threshold), one T4 on Modal each.

**Suites** (Mac GPU, under the lock): fracture 7/7 (+1 ignored), fracture_setup 2/2,
binding_limits 4/4, kernel_limits 0 run (its 6 tests are ignored hard-limit targets, as
before), threshold_split 1/1, fracture_models 11/11, threshold_crush 2/2, fracture_log 1/1,
blast_gpu_world 9/9, ingest_gpu 1/1, strike_verdict_gpu 1/1. stress-ref `--lib`
strike_verdict, load_path, impact_response, capability: 12/12. stress-layout: all pass.
Chrome: `node --experimental-websocket scripts/chrome_wgsl_check.mjs fracture` ok.
`compile_shaders.sh` regenerated fracture.metal and fracture.wgsl only.

## Not checked

- The reference runs only on three scenes (perforation, spall, b5 at 10 m/s); the house,
  the tall walls and the glancing hit (10 s or more a frame in the reference) were not
  recorded bond by bond. The house's twin finds the first chunk by its bounding box (hull
  chunks), an approximation.
- The one-mass-spring force (recommendation 1) is computed by the diagnostic for six
  scenes only and is not an option; on a free wall (`wall_ball_ram`) it exceeds the peak
  (1.39x) and its meaning there (inertia relief, a pinned chunk) was not worked out.
- Clean frame times (see above) and anything at the 10,000-body scale.
- `tests/contact_fracture.rs` still does not compile (pre-existing, `FractureOptions` has
  more fields than it sets); untouched.
