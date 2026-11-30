# The converted 2012 Camry against NHTSA's Camrys in S11: why stiffer and springier

Measuring only (2026-11-29, branch `fe/camry-analysis` from `fe/rules3` cdc755aa5). The car is
the CCSA 2012 Camry FE summary converted by `fe_convert SUMMARY --out DIR --park 1` (394
nodes, 3,400 beams, 1,436 kg). Nothing from the FE model is committed here except the part
names and the rounded front stack-up distances needed to explain the result. No converter,
solver, contact or kernel code was changed. Every knob below acts on the built car in memory
inside a lab example. Each one is a measurement, not a proposal to adopt a lossy or changed
setting.

## Conclusion first

The gap, measured like for like at the rear-seat cross-member location: run 0 of the CPU
reference against NHTSA tests 8545 and 7520.

| | crush (m) | time of maximum crush (ms) | restitution |
|---|---|---|---|
| converted Camry, 4 runs | 0.477-0.499 (length gauge 0.509-0.539) | 52.7-53.7 at the reference location (56 at the COM) | 0.265-0.271 |
| NHTSA 8545 / 7520 | 0.663 / 0.685 | 70.9 / 75.9 | 0.095 / 0.057 |
| gap | -0.18 m (-27 %) | -17 to -22 ms | +0.17 to +0.21 |

How the gap splits. The shares are measured one change at a time against run 0, and then all
together.

| share | crush | t_m (COM) | restitution | evidence |
|---|---|---|---|---|
| **(0) Not the converter: S11 runs the FE model's curb-like 1,436 kg, the tests ran 1,662-1,664 kg** (two dummies, instruments) | +0.067 m (`--ballast 228`) | +8.5 ms | +0.003 | the same force against 16 % more energy |
| **(a) The accepted 2 kHz softness** (the method) | small: within the residual below | small | **+0.05 to +0.09** of the remaining 0.15 | first principles (§2.3): the body lattice alone stores 6-7 kJ more than steel would at the same forces; a third of it comes back, which gives e ≈ 0.13-0.17 against 0.06-0.10 |
| **(b1) The front bumper is a 0.56 m deep cage at placeholder strengths** (conversion fault) | +0.038 m (bumper yields × 0.2) | +4.5 ms | **-0.081** | the bumper holds 16 kJ, 40 % of the elastic energy at maximum crush; its 131 panel beams at 30 kN never yield |
| **(b2) The engine's 40 stops are push-only springs with no gap and no yield** (conversion fault) | +0.047 m (with b1; +0.029 alone) | -2 ms | -0.020 with b1 (alone +0.03: see §5) | at 20-30 ms they carry 165-205 kN from the radiator-support nodes to the engine and from the engine to the firewall: that is 35 % of the too-early force |
| **(b3) The engine lump is a ±σ box 0.20 m long; the real powertrain is 0.56 m** (conversion fault) | delays the engine's peak by 0.1-0.15 m of crush | the remaining 6-11 ms (hypothesis, not measured) | small | §3 |
| (0)+(b1)+(b2) together | 0.651 m (tests 0.663-0.685) | 65 ms (71-76) | 0.146 (0.06-0.10) | `all3` row, §6 |
| **(c) Unexplained** | -0.01 to -0.03 m (the two tests differ by 0.022) | -6 to -11 ms (b3 is the candidate) | none beyond (a) | |

The three most valuable fixes, in order (described precisely in §7):

1. **Bumper strength from its real sections, and the cover as its own plastic part.** This is
   the largest single store of the spring-back.
2. **Engine stops with the real clearance as a gap, yielding at the body's strength, and the
   engine lump at the powertrain's real extent.** Together these give the stack-up and the
   engine peak at 0.4-0.5 m of crush.
3. **Compare against the test mass.** This is a scenario or documentation rule, not the
   converter: run S11 for a converted car with the tests' 228 kg of occupants and instruments
   as cabin ballast, or report the curb-mass gap separately. Otherwise 0.07 m of "missing
   crush" is charged to the car.

Restitution of about 0.15 is then the accepted method limit. Below that, folding members are
needed, which is the solver or cost decision of `beam-yield-law.md` §9.4.

## Tools (all lab-side, measuring only)

From `engine/`:

```text
cargo build --offline --release -p engine-softbody-lab --example fe_convert --example crash_ref --example fe_crash_audit
target/release/examples/fe_convert SUMMARY --out out/fe-camry/base --park 1
RUBBLE_LOCAL_MODS=$PWD/out/fe-camry target/release/examples/fe_crash_audit S11 \
  --set car=local:base/fe_camry_2012_ccsa/fe_camry_2012_ccsa.pc --coarse out/fe-camry/base/coarse.json \
  --json out/fe-camry/audit.json [--yield-scale F] [--damp-scale F] [--ballast KG] \
  [--stop-gap-front M --stop-gap-rear M] [--stop-k F] [--part-yield PART[:ROLE]=F]
python3 -I tools/fe-import/fe_audit_report.py out/fe-camry/audit.json --detail
python3 -I tools/fe-import/fe_nhtsa_compare.py out/fe-camry/audit.json CRASH_REF.json|- docs/crash-reference/nhtsa/8545.json docs/crash-reference/nhtsa/7520.json
tools/fe-import/fe_camry_sweep.sh $PWD/out/fe-camry base out/fe-camry/sweep   # the sensitivity rows
```

`fe_crash_audit` steps S11 at 2 kHz. For every step it records:

- the wall force, as -d(Σ m v)/dt along the heading;
- the COM's and the reference location's velocity and displacement;
- every beam's elastic energy (`metrics::beams::elastic`);
- every beam's plastic work (`metrics::beams::Plastic`, advanced each step);
- the solver's `EnergyLedger`.

Damping is the ledger's beam dissipation minus the plastic work. At 20, 30 and 40 ms, at
maximum crush and at the end, it records:

- energies by zone (`crash.json` zones) and by the coarse car's beam role and part;
- the yielded beams' F²/2k against steel's ½ F ε_y L, with ε_y = 0.2 % (0.14-0.26 % for
  300-550 MPa);
- the force carried across stations every 0.1 m, spring and damping apart, by role and part;
- the crush along the car.

The energy ledger closes exactly: at maximum crush, 172.0 kJ of lost kinetic energy plus
1.2 kJ of gravity work equals elastic + beam dissipation + self-contact + ground, to 1 J. The
rigid wall does no work (the ledger does not count static boxes).

## 1. Force and the cabin pulse

Wall force by 0.1 m of crush at the reference location (work / crush, loading only, kN):

| crush (m) | 0-0.1 | 0.1-0.2 | 0.2-0.3 | 0.3-0.4 | 0.4-0.5 | 0.5-0.6 | 0.6-0.7 |
|---|---|---|---|---|---|---|---|
| converted Camry | 126 | 245 | **513** | 604 | **460** | — | — |
| NHTSA 8545 | 66 | 224 | 255 | 567 | 706 | 345 | 524 |
| NHTSA 7520 | 33 | 199 | 230 | 490 | 674 | 303 | 477 |

The same by 10 ms windows: ours 144, 450, 604, 503, 351, 255, 196 kN; the tests 58-112, 241-245,
515-601, 562-573, 326-375, 549-566, 344-347 kN.

- **Peak:** 613 kN at 26.5 ms (4 ms smoothed; 609 kN at 24 ms in `crash_ref`), against 829-916 kN
  at 29-30 ms.
- **Mean to maximum crush:** 387 kN against 341-376 kN.
- **Shape:**
  - The first 0.1 m is 2-4 times too strong (the bumper).
  - 0.2-0.3 m is 2 times too strong, at 10-20 ms: 450 kN against 241-245 kN.
  - The engine's peak at 0.4-0.5 m is missing: the car is stopped before it arrives.
  - The firewall phase at 0.5-0.7 m never happens.
- **Cabin (rear-seat cross-member, CFC 60):**
  - Ours: 44 g at 18 ms; 10 ms means 5, 28, 38, 37, 40, 22, 18 g.
  - Tests: 39.8-44.9 g at 44 ms; 10 ms means 9-11, 10, 22, 15-19, 36-38, 28-33, 26-27 g.
  - Ours is a plateau that comes 20 ms early, not a late peak.

## 2. Energy

KE0 175.6 kJ (1,436 kg at 15.64 m/s). Run 0:

| | maximum crush (56 ms) | end (400 ms) |
|---|---|---|
| kinetic | 3.5 kJ | 10.5 kJ (COM rebound 4.19 m/s, e = 0.27) |
| elastic in beams | **39.8 kJ (22.7 %)** | 14.2 kJ (trapped) |
| plastic work | 95.5 kJ | 105.9 kJ |
| beam damping | 27.4 kJ | 30.1 kJ |
| self-contact | 9.3 kJ | 10.5 kJ (6.0 % of KE0) |
| contact position steps | 0.3 kJ | 0.4 kJ |
| ground | 1.2 kJ | 6.0 kJ |

### 2.1 Where the elastic energy is at maximum crush

By zone: front lower 18.9 kJ, other (lumps and mounts) 11.9, front upper 2.5, doors 2.4,
cabin 2.2, wheels 1.6, rear 0.3.

By role and part:

| role and part | elastic (kJ) | plastic (kJ) | beams | why it did not yield |
|---|---|---|---|---|
| **front bumper, all roles** | **16.1** | 17.8 | 287 | panels at the 30 kN placeholder never reach it (4.0 kJ); mounts at 10 kN yield (5.9 kJ, yielded and reloaded); braces at 7.5-15 kN (4.7 kJ); bumper stops (1.5 kJ) |
| **engine stops** (40 supports) | **5.6** | 0 | 40 | no yield is set; push-only springs at 1 MN/m |
| engine mounts | 4.8 | 2.9 | 12 | rubber-mount spring 5e5 N/m, 90 kN |
| body structure (chords) | 6.7 | 51.2 | 742 | 109 of 370 front-lower beams yielded; the rest are below yield and buckle elastically (§9 of `beam-yield-law.md`) |
| hinges, latches, hub links, other lumps | 4.6 | 6.7 | | |

### 2.2 Yielded beams: the softness alone

For each yielded beam, F_y²/2k (its hardened threshold) is what the lattice must store at yield.
Steel's ½ F_y ε_y L is the same force on a real section.

| zone | yielded / yieldable | set p50 | stored now (kJ) | F²/2k (kJ) | steel (kJ) |
|---|---|---|---|---|---|
| front lower | 109 / 370 | 4.9 % | 6.9 | 11.4 | 0.59 |
| front upper | 230 / 355 | 4.9 % | 1.4 | 2.0 | 0.26 |
| cabin | 202 / 418 | 1.3 % | 1.2 | 1.7 | 0.53 |
| other (lumps, mounts) | 23 / 335 | 6.1 % | 2.8 | 3.1 | 0.10 |
| doors, rear | 141 / 1,280 | 0.4 % | 0.2 | 0.3 | 0.11 |
| **all** | | | **12.4** | **18.4** | **1.6** |

The lattice stores 11.5 times steel's elastic energy at yield. Its yield strain is about 2 %,
against 0.2 %: this is the accepted method. Of the 39.8 kJ:

- 12.4 kJ sits in beams that yielded (6 kJ less than their F²/2k: they partly unloaded along
  the soft slope).
- 27.4 kJ sits in beams that never reached yield: stops with no yield, bumper panels at a
  placeholder above any load they see, mounts, and lattice members buckling elastically.

### 2.3 What the method alone would give (first principles)

Only the body lattice's store is the method's own: 6.7 kJ in the chords plus about 2.5 kJ in
braces, panels and closures. With steel stiffness the same forces would store about 1/11 of
that.

About a third of the energy stored at maximum crush comes back as rebound. Measured: 12.6 of
39.8 kJ base; 4.3 of 24.4 kJ in `all3`, where more is re-yielded and damped. So the softness
adds about 2-4.5 kJ of rebound energy to a real car's 0.7-1.9 kJ (e 0.06-0.10 at 1,662 kg). That
gives e = √((1.3 + 2..4.5) / 203) ≈ 0.13-0.17.

The `all3` row measures 0.146. The rest of the 0.27 is the bumper and the engine stops.

Damping is not the lever. Damping × 0 gives e = 0.270 and × 2 gives 0.265. Crush moves by
less than 2 cm either way.

### 2.4 Contact

Self-contact removes 10.5 kJ, 6.0 % of KE0, over the run. In `all3` it removes 21.9 kJ, 10.8 %
of 203 kJ. That is above the 5 % ceiling of `deciding-tradeoffs` rule 8. The pairs were not
split here. This is reported as a contact finding, not a conversion one. Contact creates no
energy: 0 J in the ledger and in `crash_ref`.

## 3. Stroke: the front stack-up

Distances behind the bumper cover's front, from the FE summary's parts (rounded), and the
converted car's nodes:

| | real (FE parts) | converted |
|---|---|---|
| bumper beam | 0.07-0.20 | the bumper part spans 0.02-0.58: cover sides to the wheel arches, rigidifiers at 0.50, all beamed together |
| radiator support / radiator / fan | 0.20-0.41 | body nodes at 0.18 (bumper mounts), 0.25, 0.40 |
| engine block | **0.49-0.91** | engine lump box **0.65-0.85** (8 nodes at the centroid ± σ, 251 kg with the transmission) |
| transmission | 0.55-1.05 | (in the lump) |
| firewall | 1.17-1.55 | body nodes at 1.20-1.32 |

- **Real car.** The block meets the barrier through the crushed radiator stack at about
  0.40-0.45 m of crush. That is the 674-706 kN bin. The transmission's rear meets the firewall
  after another 0.11 m, and the block's rear after 0.25 m. The last 0.1-0.15 m is
  firewall/dash deformation and powertrain pitch.
- **Converted car.** The lump is 0.20 m long against 0.56 m: its front is 0.16 m behind the
  block's and its rear 0.20 m ahead of the transmission's. On its own, that leaves more free
  length, not less.
- **The stops take it all away.** The 40 engine stops (0.26-0.61 m long, no gap) tie the lump
  from the first millimetre:
  - to the radiator-support and bumper-mount nodes ahead of it (b6c, b9l/r, b22c, b24, b25);
  - to the firewall nodes behind it (b28, b51).

  The engine is therefore loaded from t = 0 and never stacks.
- **Lumps and rigidifiers.** They do not shorten the stroke. The bumper's rigidifier cage
  stiffens the first 0.56 m.

## 4. Strength

Σ yield·cos of the body chords by station (`reduce_report.json` `strength.stations`), against
the real members at their weakest section (Y1) and the whole real cut:

| from front (m) | 0.30 | 0.58 | 0.87 | 1.15 | 1.43 | 1.72-2.28 | 2.57 | 2.85-3.13 |
|---|---|---|---|---|---|---|---|---|
| coarse (kN) | 153 | 345 | 434 | 652 | 990 | 1,034-1,354 | 489 | 1,028-1,054 |
| real, Y1 (kN) | 157 | 346 | 432 | 620 | 979 | 998-1,355 | 493 | 1,035-1,052 |
| whole real cut (kN) | 403 | 687 | 853 | 799 | 1,365 | 1,224-1,758 | 1,175 | 1,400-1,506 |

The converter meets Y1 (0.89-1.05). These are quasi-static values. The deck's Cowper-Symonds
rate factor, 1.39, is not applied (Y2 is off by default). 1.39 × 153 kN = 214 kN, close to
the tests' 230-255 kN at 0.2-0.3 m.

At 20 ms the body chords carry 146-167 kN at the stations 0.25-0.55 m: their section strength.
The rest of the 530 kN there is:

- engine stops: 165 kN;
- bumper mounts, braces and panels: 100-190 kN;
- subframe lump: 30 kN.

So **the early overload is not the body's yields.** It comes from the parts the converter adds
around them.

How many beams yield: front lower 109/370, front upper 230/355, cabin 202/418, doors 74/600,
rear 67/680, lumps and mounts 23/335.

**Cabin bending.** `bent_frac` 0.29 counts any set over 0.1 %.

- The yielded cabin beams' set p50 is 1.3 % at maximum crush and 0.8 % at the end (about 4 mm
  on a 0.4 m beam). The gauges move little: cabin width -1.2 cm residual, door openings
  -1.5 cm.
- The cabin's plastic work is 16.4 kJ (9.3 % of KE0), concentrated 1.6-2.0 m from the front:
  9.6 kJ at the A-pillar base, toe board and front floor.
- Gapping the engine stops halves that band (to 5.8 kJ). The engine pushing the firewall from
  t = 0 drives it.
- The real NCAP cabin is nearly intact. Some toe-board intrusion is real, but this much is not.
- The generated sedan's cabin `bent_frac` is 0.056 in the same scenario.

## 5. Timing

t_m / (2 d / v0) is the pulse's shape factor: ours 0.88, the tests 0.84-0.87. The shape is
normal, so **the 17-22 ms is the crush shortfall**, not an early rebound. The car is stopped by
the too-high force at 10-30 ms of crush 0.1-0.4 m. That force comes from the engine stops
(stations 0.25-0.55 m) and the bumper cage (0-0.45 m). It then runs out of energy before the
engine stage.

With the stops gapped alone, the engine meets the wall later and directly: 1.04 MN (4 ms) at
42 ms, with no radiator stack in between. The lump bounces (e 0.27 → 0.30). This is why the
stops are only half the fix: the lump's extent and front face (b3) belong with them.

## 6. Sensitivity (run 0, `fe_camry_sweep.sh` and three combined rows)

| variant (measurement only) | t_m COM (ms) | crush, reference location (m) | e | peak force (kN, 2 kHz) | elastic at t_m (kJ) |
|---|---|---|---|---|---|
| base | 56.0 | 0.497 | 0.268 | 616 | 39.8 |
| all yields × 0.8 | 63.0 | 0.537 | 0.237 | 573 | 33.9 |
| all yields × 1.2 | 51.0 | 0.470 | 0.292 | 652 | 44.3 |
| damping × 0 | 57.5 | 0.506 | 0.270 | 618 | 39.8 |
| damping × 2 | 55.0 | 0.488 | 0.265 | 620 | 39.5 |
| ballast 228 kg (test mass) | 64.5 | 0.564 | 0.271 | 627 | 45.0 |
| engine stops gap 0.20 front / 0.12 rear | 56.0 | 0.526 | 0.301 | 1,715 | 34.5 |
| engine stops off | 56.5 | 0.526 | 0.301 | 1,472 | 35.0 |
| bumper panels × 0.1 | 57.0 | 0.501 | 0.245 | 612 | 37.0 |
| bumper, all its beams × 0.2 | 60.5 | 0.535 | 0.187 | 580 | 29.3 |
| bumper × 0.2 + stops gapped | 58.5 | 0.582 | 0.167 | 1,714 | 21.5 |
| **bumper × 0.2 + stops gapped + 228 kg** (`all3`) | **65.0** | **0.651** | **0.146** | 1,686 | 24.4 |

`all3` force by crush: 77, 213, 364, 335, 377, **737**, 388 kN. The engine peak is there, but at
0.5-0.6 m instead of 0.4-0.5 m (b3).

`--nodes 450` and `--nodes 650` give the same 394-node car, with every number identical. The
per-part budget (N2-N5 bands) now decides the count, so the knob no longer acts.

The generated sedan in S11, run 0, for reference: 1,448 kg; crush 0.481 m; t_m 57.7 ms;
e 0.225; peak 530 kN at 32 ms; cabin `bent_frac` 0.056.

## 7. The fixes, precisely (for the converter's owner; not implemented here)

1. **Bumper** (`connect::yield_for` placeholder bumpers 30 kN; `hardware.rs` bumper bolts
   10/20 kN; rigidifiers B15).
   - Split the cover (plastic, `769_bumperfrontcover`) from the bumper beam (`24_bumperfront`,
     foam) into two groups. The foam is mass on the beam.
   - The beam's chords take Y4: the plastic moment σ_y Z of its own section cut, as a bending
     member.
   - The cover's beams take Y13: Σ σ_y t b_e of its strips, with its own gauge and flow stress
     (a few kN, not 30).
   - The rigidifiers belong to the beam only, not to the cover's 0.56 m wrap.
   - Mounts stay at the bolts' strength, but at the crash can's or rail's front. Expected:
     restitution -0.06 to -0.08 and crush +0.04 m (the × 0.2 row brackets it).
2. **Engine stops and the lump** (`hardware.rs` stops, `nodes.rs` lumps).
   - Each stop gets a gap: the FE clearance along its line, from the powertrain's surface to the
     first other steel, minus that steel's crushed thickness (radiator stack about 0.04 m). In
     JBeam terms, a SUPPORT with `beamPrecompression` = 1 - gap / L.
   - Each stop yields no harder than the strongest beam at its body node (Y11, today's switch
     `yielding_stops`), so the stops absorb and do not return.
   - Place the lump's corners at the powertrain's real extent (±a per axis from the mass
     extent, for example the 2-98 % quantiles) with mass m σ²/a² each, plus a ninth centre node
     with the rest. The second moments stay exact (M4), and the front face is where the block
     is.
   - Expected: crush +0.03 to +0.05 m, the engine peak at 0.4-0.5 m, cabin plastic about half.
3. **Test mass in comparisons** (scenario, not converter): S11 for a converted car, with the
   NHTSA test mass less the FE mass (228 kg here) as cabin ballast on the floor and seat nodes.
   Or a "mass-matched" column in `crash-reference.md`. +0.07 m of crush, +8 ms.

Not proposed: yields × 0.8 or damping changes. They move crush and restitution by
measurement, but they would be lossy tuning against the real sections. Rate (Y2, × 1.39) would
raise force: it is left for after fixes 1-2, judged on the same table.

## 8. On `fe/integrate2` (2026-11-29): the placement's bays, fixed

The merge of members-first placement and §7's fixes 1-2 crushed 0.77-0.80 m at the model's
mass. The cause was the placement, not the front fixes: members took bays up to 0.90 m, so the
front rail was one 0.85 m bay with no chord along it and the floor rails 0.78 m bays
(`fe-import-rules.md` 12.z: evidence, the strength and stop measurements that did not move it,
and why `fe/front`'s 0.51-0.58 m had its bumper bolts bypassing the rails). With members at N9's
0.50 m bays on the body: 0.62-0.65 m at 71 ms, restitution 0.25, peak 0.62-0.66 MN (crash_ref,
4 runs, 0 J created); at the tests' mass 0.72-0.74 m at 84-85 ms against the tests' 0.66-0.69 m
at 71-76 ms. Force by 0.1 m of crush at the tests' mass: 64-72, 177-184, 309-311, 371-392,
617-644, 592-618, 254-284 kN (the tests' in §1). What is left: the engine stage 0.1 m late and
its lump's rebound, and the crash rate (Y2) not applied.
