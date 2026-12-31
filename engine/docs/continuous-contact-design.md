# Intersection-free contact for node-beam bodies (design, 2026-11-26; revised from the literature)

See the [CPU elastic impact results](lab-impact.md) for the updated bar tests and the limits of that response.

> **Revision (after `contact-literature.md`):** the guarantee comes from Planar Divide and Truncate
> (Chen, Hsu, Ayman, Macklin, SIGGRAPH 2026, arXiv:2604.15513; in NVIDIA's open-source Newton engine),
> not from CCD rounds and impact zones. Per step:
> 1. Proximity contact as today (the dissipative law), with OGC's feature regions for the normal of
>    each point-triangle and edge-edge pair (the `EDGE_CONE=1` rule, exact once nothing crosses).
> 2. For every pair near enough to meet this step (query radius about 7-8 cm at 2 kHz), a separating
>    plane at the start of the step, between its closest points, its room shared by each side's
>    approach.
> 3. After integration, each node's step is scaled by the smallest fraction its planes allow: only
>    motion toward a surface is cut, tangential motion is free. One parallel pass, no iteration, a
>    minimum (order independent, so bit exact).
> This is a hard non-penetration constraint applied as a projection, an inelastic contact at the
> plane; it removes momentum toward the surface where it binds and never adds energy. Counters
> report how often it binds and the momentum it removes. Runtime CCD, its rounds and impact zones are
> dropped; ACCD stays as a CPU test oracle. Unverified: the arXiv plane-placement formula (followed
> Newton's code), planes moving with a pair's common motion (our extension), the cost (to measure).
> The sections below are the first draft, kept for the record.


**Goal (the owner's bar):** in any crash, car against car, a car against itself, or a rigid body
into a car, no two surfaces ever pass through each other, not even briefly. It must run in real
time on the GPU, create no energy, and be guarded by tests and authoring checks. It goes beyond
BeamNG, which accepts clipping. It is a runtime option beside today's contact, which stays as it is.

## The principle: never let surfaces cross

Today's contact (BeamNG's model) looks at positions only at each step. In a hard hit a panel
passes through another within one step, and the solver then tries to undo the overlap. Undoing
it has no single right answer: which side a node belongs on, which way crossed edges should be
pushed, how deep to follow them. Every symptom we have chased (cars locked together, jitter,
panels left inside each other) lives there.

The principled alternative, used in cloth and deformable-body simulation (Bridson et al. 2002;
Harmon et al. 2008; IPC, Li et al. 2020), keeps one invariant: **surfaces start apart and stay
apart.** Every step checks the motion over the whole step, not only its end. Contact then only
ever happens between separated surfaces, so it is well defined:

- the push direction is the line between the two closest points;
- the gap is a real distance;
- nothing is "inside", so nothing has to be undone.

## The primitives

A triangle mesh against a triangle mesh can only touch in two ways. Both are needed, and nothing
more is.

1. **Point against triangle:** a node against another surface's triangle.
2. **Edge against edge:** two edges, between their nodes.

Edge against face reduces to these two. Face against face does too: it is a set of point-face
and edge-edge contacts.

The two-car point list includes every vertex of a live collision triangle
and every non-retired intervehicle contact point (`ExplicitBeams::finish_contact`).
A JBeam node with collision enabled can hit the other vehicle even if it has no
triangle of its own, or its last triangle has already torn. Both the vehicle
bounds and the motion used to select nearby pairs cover this union. Missing
a point from either test can let it cross a face before the solver sees it.

Self CCD still uses the live triangle vertices and edges. It requires clearance
at spawn for pairs with no shared node. Interior mass and brace points can lie
next to their own panel without that clearance. Give a component that must
stop its own cover a real collision skin, even if it already has intervehicle
contact points. Contact offsets can improve the fit to the drawing. Check the
drawing separately because it can still extend beyond these primitives.

Regression tests are `engine-softbody --test continuous_points` and
`engine-webgpu --test explicit_contact_gpu continuous_intervehicle_point_without_a_face`.
The point in these tests supplies both the overlap of the two vehicle bounds and
the motion that brings the pair together.

Set `DAT_ENERGY=1` before creating the CPU world to record impulse work for
both response modes. In a `crash_ref` run, `all.dat_impulse_work_j` uses the
same sign and velocities as the paired WebGPU trace's `workJ`. Negative work
means energy removed. Older position-mode runs omitted the starting velocities
and reported zero work even on an impact. Keep `all.dat_mechanical_change_j`
beside it. Impulse work alone misses work from changing positions independently
of velocity, while the raw mechanical change includes changes in elastic
energy when a pressed contact stops a beam from unloading. Neither quantity
alone certifies energy conservation.

## Each step (explicit, 2 kHz)

1. **Predict.** Integrate forces as today, giving each node a start `x0` and an end `x1`.

2. **Proximity contact (resting and sliding).** Pairs closer than a thickness `d` get a contact
   along the closest-point direction. This is the existing dissipative law (§37), unchanged.
   `d` is a property of the contact surface: the visible gap at rest. It must be large enough
   that the solver does not try to keep the surfaces too close.

3. **Continuous collision detection (CCD).**
   - **Broadphase:** the swept box of every primitive over the step.
   - **Narrowphase:** each candidate point-triangle and edge-edge pair is tested for a time of
     impact `t*` in [0, 1] at which the gap reaches `d`. That is a gap of `d`, never zero, so the
     surfaces never touch exactly and floating point cannot let one through.
   - **Method:** a conservative CCD such as additive CCD (Li et al. 2021). It may report an
     impact too early, never too late. No impact can be missed: that is a guarantee, not a
     tolerance.

4. **Resolution (inelastic).** Every pair that hits gets an impulse along its normal at `t*`
   that stops the approach: it removes approach speed and never adds any, the same principle as
   §37. Friction is limited by the normal impulse. Impulses are shared over the primitive's nodes
   by their weights and masses, Jacobi with mass splitting on the GPU. The CCD is then repeated
   over the corrected motion, for a few rounds.

5. **Failsafe: impact zones** (Bridson 2002, Harmon 2008). Pairs still colliding after the
   rounds form an impact zone, the connected group of nodes involved. Each zone's motion over the
   step is replaced by its common motion (momentum and angular momentum kept), so nothing in it
   can pass through anything else in it.
   - It only removes relative motion, so it creates no energy.
   - It is rare and local: a hard hit's few fast nodes for one step.
   - It is what turns "no crossing" from a likelihood into a guarantee.
   - The rounds and the zone size are an explicit engine-wide setting. Exceeding the setting is
     reported as an error, never silently degraded (AGENTS.md).

6. **Rigid bodies** take the same CCD against their convex shapes (surface contact already has
   swept casts).

## What stays, what goes

- **Kept:** beams, the dissipative contact law, contact offsets and the paint-depth measures.
  So is today's discrete contact, as the other option.
- **Not used in this mode:** anti-clip's side memory, the crossing depth (`EDGE_DEPTH`), the
  edge-normal-cone question and the contact band's role as a last line of defence. They exist
  only to recover from crossings, and this mode does not cross.

## Prerequisites (authoring)

The invariant has to hold at the start. The generated sedan's collision skin crosses itself 60
times at rest (the vehicle lint's `skin_self_crossing`), and the other designs fail too. Those
must be zero before self-contact CCD can work. The lint's rule becomes a hard gate for any car
that uses this mode. Tearing must keep the mesh free of crossings: a broken triangle is removed,
which is fine.

## The runtime option

`contact: discrete | continuous`, an engine-wide setting (`ExplicitBeamsWorld`, the World's
vehicle definition, a lab control).

- Switching takes effect at a build or restart, not mid-run: a run in discrete mode may already
  have crossings, which continuous mode cannot accept.
- Both modes share the broadphase and the contact law. Continuous adds its own passes.

## Proof, by stage (each stage committed; nothing default until it passes)

1. **The design and the start state.** This document. The lint's crossings at rest go to zero
   for the generated sedan.
2. **CPU prototype, car against car.**
   - Tests: no edge passes through a triangle at any step, in every acceptance scene. That is
     the depth measure at every sample, not only once settled.
   - No energy rise; no jitter (the `JITTER` measure); cars part and slide as today.
   - Pair counts and cost measured early.
3. **CPU, a car against itself, and rigid bodies.** The same invariant tests, self versions.
4. **GPU in Slang.** GPU == CPU bit for bit with bit-exact on; the scenario matrix A/B on CUDA;
   Chrome check of every module.
5. **Performance:** to real time in the lab's scenes, then the option offered in the lab.
   Default only by the owner's decision.

## Cost, honestly

- **CCD per pair:** a few dozen floating-point operations per test, iterated.
- **The broadphase:** close to today's, plus swept boxes.
- **Impact zones:** rare.
- **Estimate:** contact cost about 2-3 times today's in a crash, and about the same at rest.
  This will be measured at stage 2, before any GPU work.

## Stage 2 results (CPU prototype, car against car, 2026-11-26)

`CONTACT_MODE=continuous` (`explicit_contact/dat.rs`). Each step, on every point-triangle and
edge-edge pair between two vehicles within `r_q` = 8 cm at the step's start (collision
triangles, the node mesh):

1. **Speculative inelastic contact** on velocities, Jacobi with mass splitting, 8 rounds
   (`DAT_ITERS`): each pair's closing speed is cut so its gap ends at its paint thickness
   (the two sides' contact offsets at the closest points), or at its start gap when already
   closer. It removes approach and never adds separation, and passes momentum to the struck
   side.
2. **Planar-DAT** as the failsafe (γ = 0.85). A pair whose plane cannot be certified (gap
   within rounding) stops only its nodes moving toward the other side; nodes moving away keep
   their step.

What was learnt on the way:

- **Truncation alone fails.** It stops a node at 85 % of its room each step, so a pushed pair's
  gap decays geometrically. Head 60 km/h: 20,574 pairs went uncertified, the cars froze into
  each other, and 25 mm of paint was still inside at the end. The response must hold the gap;
  truncation only guarantees it.
- **A position-level speculative pass created energy** (+3.9 MJ at head 100), because a step's
  displacement includes the contact's position shifts. The velocity-level form only removes
  energy.
- **Freezing every node of an uncertified pair locks cars together for good** (hood nodes
  frozen for 2,900 of 3,000 steps). Freezing only the approaching nodes lets them part.

Generated sedan, 1 run each, 1.5 s, edge contact on. Depth in mm (worst / after 0.3 s);
crossings are the most edges of one car through the other's triangles at any check (every
20 ms).

| crash | continuous depth | crossings | jitter m/s | discrete depth | crossings | jitter |
|---|---|---|---|---|---|---|
| head 100 | 9 / 0 | 0 | 0.24 | 0 / 0 | 52 | 2.58 |
| head 60 pressed | 5 / 0 | 0 | 0.79 | 22 / 0 | 56 | 2.72 |
| side 60 pressed | 0 / 0 | 0 | 1.40 | 11 / 11 | 0 | 1.70 |
| side 90 | 16 / 0 | 0 | 1.31 | 23 / 4 | 0 | 1.05 |
| head 60 | 0 / 0 | 0 | 0.66 | | | |
| head 30 pressed | 0 / 0 | 0 | 0.18 | | | |
| side 30 | 0 / 0 | 0 | 0.14 | | | |
| side 60 | 0 / 0 | 0 | 1.19 | | | |

Every row passes the adopted bar; the speculative pass removed between 0.8 and 122 kJ in
each. The side rows' jitter includes the struck car's spin, since the measure is about its
centre of mass. Pairs: about 16 a step at head 60, a few a step in side hits. CPU wall time,
head 60 for 1 s: 24 s continuous against 19 s discrete. The prototype rebuilds hash grids
every step and is unoptimised.

Open:

- 8 runs per crash (the bar's count).
- Uncertified pairs still occur at head 100 (981 node freezes).
- A car against itself: its own paint inside its interior solids, up to 52 mm at head 100.
  Stage 3.
- Rigid bodies.
- A test in the suite (the mode as a parameter, not the environment).
- The GPU port.

## Stage 2-3 revised: CCD with inelastic impulses (2026-11-26)

The owner ruled truncation out: it scales a node's step and speed, so momentum is lost where
it binds, and it cut 3,002 node steps of a car simply driving. The Planar-DAT planes remain
only as a detector (`DAT_ENFORCE=1` applies them, a measurement).

The guarantee now comes from physics (`explicit_contact/ccd.rs`, after an expert review):

1. **Contact pass.** The speculative inelastic contact holds each pair at its thickness: its
   paint between cars, 2 mm within a car. It uses mass splitting (Tonge 2012), so every
   pair's impulse is equal and opposite.
2. **CCD response.** Additive CCD (Li 2021, 32 iterations at most) tests every listed
   point-triangle and edge-edge pair's straight paths for the first time its gap closes to
   half its thickness. Each impact gets an inelastic impulse along its normal, mass split.
   Its velocity part cancels at most the velocities' own closing, and the rest moves
   positions only. This repeats for up to 8 rounds.
3. **Impact zones.** Pairs still colliding after the rounds become rigid impact zones
   (Bridson 2002), which keep their linear and angular momentum. The velocity projection
   cannot add kinetic energy. Pairs inside one zone are not re-tested. Pairs still unresolved
   after 16 zone rounds are counted.

**A car against itself.** Every one of a car's own pairs that share no node takes part; none
is left out (owner, 2026-11-26: no seam exclusion, the authoring is checked instead). A car
whose own pairs are under 2 mm apart at spawn cannot run the mode: the CPU reference stops
with an error, and the GPU hosts' `set_continuous(true)` returns one, listing the pairs. The
skin authoring keeps them at 2 mm or more (`lint::SKIN_CLEARANCE`): seam bridges, hole caps
and belly faces are rejected closer, and the doors' edge columns sit 3 cm inside the door's
own outline at each row's height (the rear door's slanted rear edge had put `door_R?_o12`
1.2 mm over the quarter panel's skin). The lint's hard rule `skin_clearance`
(`generated_vehicle_lint`) fails a generated design with any such pair; the sedan has none
(14 before the skin rules, 2 before the door fix).

**Results.** `tests/continuous_contact.rs`, 8 runs each, generated sedan. Every crash passes
the bar with 0 crossings, between the cars and within a car, at every 20 ms check:

| crash | worst (mm) | after 0.3 s (mm) | jitter (m/s) |
|---|---|---|---|
| side 30 | 0 | 0 | 0.30 |
| side 60 | 0 | 0 | 0.48 |
| side 90 | 0 | 0 | 0.57 |
| side 60 pressed | 0 | 0 | 0.26 |
| head 30 pressed | 0 | 0 | 0.63 |
| head 60 | 5 | 0 | 0.88 |
| head 60 pressed | 11 | 0 | 0.17 |
| head 100 | 13 | 0 | 0.72 |
| head 130 | 34 | 1 | 0.72 |
| offset 100 (40 % overlap) | 41 | 0 | 1.12 |

**Conservation, 1 run each.**

- Unresolved impacts: 0.
- Momentum: the largest change in one step of the total linear momentum is at most
  0.0003 N·s, which is rounding.
- Kinetic energy: the response only removed it, 2.4 to 385 kJ per crash. Driving alone it
  removed nothing.

**Compromises, explicit, for the owner's approval.**

- Contact is perfectly inelastic: no bounce.
- Impact zones remove the relative motion inside a zone for that step. Momentum is kept. At
  head 100 there were 3,288 zones over 2,000 steps.
- ~~Seam neighbours under 2 mm at spawn are left out.~~ Removed (owner, 2026-11-26): no pair
  is left out; the authoring keeps them 2 mm apart and the lint and the runtime check it.
- The thicknesses: paint between cars, 2 mm within a car.

**Cost.** The CPU prototype takes about 100 s per simulated second in a hard crash. It
rebuilds hash grids every step and runs ACCD on every listed pair.

**Open.**

- Head 130 leaves 54 mm of own paint inside the interior solids, though the collision surface
  never crosses itself. Those solids' surfaces are not all collision triangles.
- Rigid bodies: reuse `explicit_surface::cast_toi` with impulses in the same solve.
- The Slang GPU port, bit exact.
- The cost on CUDA and in Chrome.
- The lab control.

## Non-rigid impact zones, compared (2026-11-26)

Rigid zones fired 1-2 times a step in hard crashes (5,220 over 2,000 steps at head 100), so
they were no longer a rare failsafe: a frozen zone stiffens the crumpling metal for that step
and removes its relative motion. The non-rigid alternative is Harmon et al. 2008's inelastic
projection (ArcSim's non-rigid zones): `ccd::soft_project`, `DAT_SOFT=N` rounds before the
rigid ones.

- Every pair still colliding after the CCD rounds becomes a constraint row, kept for the
  following rounds so a resolved pair stays resolved (re-linearised when it is hit again).
- Each round projects the step's end positions so that no row's pair is closer along its
  normal than at its impact, and the velocities so that none closes: the least change by
  mass, by projected Gauss-Seidel (32 sweeps at most, rows in order).
- Each row's push is equal and opposite along the gap's direction: momentum and angular
  momentum are kept. The velocities' set is a cone through zero, so every Gauss-Seidel step
  lowers kinetic energy: it cannot create any.
- What is still colliding after the non-rigid rounds goes to the rigid zones (the guarantee).

One run each, generated sedan, the door fix and no seam exclusion; depth = worst paint depth
(mm), zones = rigid zones over the run, energy = what the response removed (kJ):

| crash | rigid only: depth / zones / energy | 8 non-rigid rounds | 16 non-rigid rounds |
|---|---|---|---|
| head 60 | 0 / 1,002 / 9.0 | 0 / 848 / 6.0 | 0 / 1,029 / 6.1 |
| head 100 | 4.6 / 5,220 / 130 | 0.4 / 2,440 / 126 | 0.4 / 1,753 / 123 |
| head 130 | 16.4 / 6,630 / 248 | 0.0 / 2,230 / 269 | 0.0 / 7,078 / 277 |
| offset 100 | 24.0 / 2,629 / 151 | 27.2 / 1,094 / 71 | 28.1 / 738 / 38 |
| side 60 | 0 / 99 / 0.07 | 0 / 41 / 0.07 | 0 / 41 / 0.07 |
| ball 100 | 16.3 / 5 / 0.7 | 19.8 / 14 / 1.2 | 19.8 / 17 / 2.7 |

Every run: 0 crossings (car to car and own), 0 unresolved, 0 from 0.3 s after the hit, the
response only removes energy, momentum changes by at most 0.002 N·s a step (rounding).

- 8 non-rigid rounds cut the rigid zones 2 to 3 times in the hard crashes and remove the
  head-on depth (4.6 -> 0.4 mm at 100, 16.4 -> 0 mm at 130). The offset hit removes half the
  energy (71 against 151 kJ): the rigid zones were damping it. Depth there and in the ball
  hit is 3 mm worse, both within the bar.
- 16 rounds are not better: the rows grow faster than 32 sweeps converge them (head 130's
  rigid zones rise to 7,078).
- CPU time, head 100 alone in the same conditions: 41 s against 48 s rigid only (fewer
  rigid zone rounds).
- Not adopted as the default yet: the GPU's response is rigid only, and GPU == CPU must hold.
  The port is next (one workgroup a group, the rows' Gauss-Seidel in order, as the CPU).

## Offset 100 during the hit: paint thickness, not skinning (2026-11-26)

`continuous_offset_100` (8 runs) fails at 56 mm worst during the hit (bar 50; 0 mm from 0.3 s,
0 crossings). Traced with `PAINT_WHERE=2`:

- Around the front of the sedan the drawn paint sits 3-6 cm outside the collision triangles
  (the contact surface's per-node gaps, 0.027-0.063 m).
- The CCD stops a pair at half its thickness (`CcdPair::xi`); the speculative pass aims for
  the full thickness but a violent hit gets past it. Two cars' collision surfaces then sit
  about half their summed paint thickness apart and their 3-6 cm paint shells overlap.
- Tried and reverted: paint bound to the collision triangle under it (BeamNG's flexbody
  practice, `SKIN_TRI`). The deepest vertex was already on its own triangle; worst rose to
  82 mm in one run.
- Measured (`DAT_XI=0.9`, the CCD at 0.9 of the thickness): 40 mm worst, passes; but the
  response removes 180-765 kJ a run against 21-253 kJ at 0.5: contact, not crumpling,
  absorbs much of the crash. Not adopted: the thickness is one of the owner's compromises.
- The authoring fix: a collision skin within 1-2 cm of the paint (thin paint shells), so the
  thickness the contact must hold is small.

## Continuous contact damps the crash (measured 2026-11-26, open)

Two generated sedans head on at 100 km/h each, 0.6 s, CPU, `vehicle_film c2c` (its SUMMARY
line; FILM_EDGE=1 the run without continuous contact, edge contact on):

| | without | rigid zones | non-rigid zones (8) |
|---|---|---|---|
| beams' permanent set (sum of rest length change) | 44.5 m | 36.6 m | 38.5 m |
| beams bent past 1 mm | 1,447 | 1,401 | 1,428 |
| beams broken | 62 + 63 | 97 + 93 | 85 + 81 |
| removed by the contact response | - | 156 kJ | 173 kJ |
| kinetic energy left | 18.5 kJ | 3.4 kJ | 11.2 kJ |

The response removes about 15 % of the crash's energy and the metal bends 14-18 % less: the
inelastic impact deletes the struck nodes' closing kinetic energy, which in metal goes into
bending the panel round the impact. Against the owner's rule (AGENTS.md, "Contact never
stands in for metal"): a bug to fix, not a compromise. (The run without continuous contact
has 52 crossings, so it is not a perfect reference.)

## Moreau's impact law, e = 1 (CPU, `DAT_E=1`, measured 2026-11-26)

`dat::restitute`: the response's velocity change Δ = v_p − v⁻ (equal and opposite impulses) is
given back e times, v⁺ = v_p + θΔ, θ = e unless the vehicles' kinetic energy would rise above
its value before the pass (an exact quadratic guard). Positions stay non-penetrating.

| | inelastic (today) | e = 1 |
|---|---|---|
| removed by contact, head 100 (2 runs) | 26 % | 2.5-3.1 % |
| removed by contact, side 60 | 8.5 % | 0.1 % |
| head 100, 8 runs | pass, 20 mm | pass, 21 mm |
| side 60, 8 runs | pass | pass, 0 mm |
| offset 100, 8 runs | fail, 56 mm | pass, 36 mm |
| jitter head 100 / offset 100 (m/s) | 0.64 / 0.73 | 0.81 / 1.01 |

0 crossings, momentum to rounding. Off by default until the GPU has it (GPU == CPU). Left: the
guard is one sum over the world (per group on the GPU); rigid proxies (the ball) are not in
Δ yet, so e > 0 there would not keep momentum; the head-on's remaining 3 %.

## Impact law on by default, CPU and GPU (2026-11-26)

`CONTACT_RESTITUTION = 1` (dat.rs; the GPU's tables carry it, `ccRestitute`): the guard per group
of vehicles the listing's near test joins, its sums in 64 fixed stripes then in order, so
GPU == CPU bit for bit (stepping tests, 80 steps). The suite, 8 runs (energy tests 2):

| | inelastic | e = 1 |
|---|---|---|
| energy removed, head 100 / side 60 / ball 100 | 26 % / 8.5 % / - | 2.9 % / 0.2 % / 1.5 % |
| head 130 | 18 mm, pass | 66 mm worst, fail |
| offset 100 | 56 mm worst, fail | 39 mm worst, 25 mm from 0.3 s, fail |
| side 90 | pass | 49 mm, pass |
| the other 9 | pass | pass |

0 crossings, momentum to rounding. The bounce squeezes the 5-12 cm paint shells harder in the
two hardest hits: the generator's paint gaps (CONTACT_OFFSET_LOG) are the next fix.
Found on the way and fixed: the CPU flagged a torn triangle in the next beam pass, the kernel
reads its beams' break marks, which a beam broken by its own load keeps pending until the next
beam update and a break group's members get at their own update (after its master in beam
order: this one; before: the next). The beam pass now records that (`explicit_beams_torn.rs`,
`ExplicitBeams::tri_torn`) and the continuous pass's surface reads it: the listing is bit for bit
at the step a triangle tears (`continuous_pairs_list_like_the_cpu`).

## The acceptance bar (owner, 2026-11-26)

- **Hard: the collision mesh never overlaps.** No edge of one car through the other's
  collision triangles, none through its own, at every 20 ms check of every run (8 runs a crash).
- **Paint: a guard.** The drawn paint is a flexbody over the coarser node-beam mesh and may stand
  a little into the other car while the collision meshes are apart (judged on close-ups of the
  head 130). It is held at or under the worst measured, so it cannot quietly get worse: 7 cm
  during a hit, 3 cm from 0.3 s after it, over 1 cm for at most 0.2 s
  (`tests/continuous_contact.rs`, `PAINT_DURING`, `PAINT_AFTER`).

All 11 acceptance crashes pass it (head 130: 66 mm during, 0 after; offset 100: 39 mm during,
25 mm after; 0 crossings everywhere).

## The impact law's cap above 1, measured (2026-11-26, not adopted)

The response's velocity change Δ is not an exact projection (mass splitting, zones), so θ = 1
leaves energy out: the head 100 loses 2.9 %. The guard's θ is the largest that keeps kinetic
energy at or under its value before the pass; letting θ go above 1 up to a cap recovers the
rest and never creates energy (`DAT_E` = the cap). 8 runs (energy 2):

| cap | energy head 100 | ball 100 | head 130 paint, during | others checked |
|---|---|---|---|---|
| 1 (default) | 2.8-2.9 % | 1.3-1.5 % | 66 mm | pass |
| 1.1 | 1.4-1.7 % | | 42 mm | |
| 1.15 | 1.0-1.1 % | | 3 mm | |
| 1.2 | 0.8-1.0 % | | 75 mm | |
| 1.25 | 0.6-0.7 % | 0.3 % | 75 mm (guard 70) | pass, offset 100 0 mm after |

0 crossings in every run. The head 130's paint depth is chaotic in the cap (3 to 75 mm), not a
trend. 1.25 is the smallest cap that puts every energy test under 1 %; it needs the paint guard
during a hit at 8 cm: the owner's decision.

## Rows with accumulated impulses, CPU reference, first measurements (2026-11-26)

`explicit_contact/ccd_rows.rs`, `DAT_RESPONSE=rows` (off by default): the CCD rounds replaced by
rows (design C of `continuous-response-parallel-design.md`), mass-split Jacobi to a fixed point
a round, e = 1, zones unchanged. The speculative pass still runs before it, apart.

| | today | rows, position row at the impact gap | rows, position row on the path |
|---|---|---|---|
| energy removed, head 100 (2 runs) | 2.8-2.9 % | 1.4-1.5 % | 3.8-4.1 % |
| zones, head 100 | ~700-1,700 | ~3,800-4,700 | ~1,200-1,900 |
| 8-run crashes (head 100/130, offset 100, side 90) | pass | pass, 0 crossings | not run |

- More iterations change nothing (128 and 512 a round: 1.3-1.6 %): not convergence.
- Holding a pair at its impact gap leaves its path closing, so it is hit again every round
  and ends in a zone; removing the path's closing (as today's rounds) keeps zones rare but the
  guard binds in two thirds of the steps: the velocity change is still not one projection,
  because the speculative pass's inelastic changes are in it.
- The speculative pass as rows too (`speculative_rows`, accumulated λ to a fixed point): 4.2-4.8 %.
  Its rows carry a bias b > 0 (closing allowed down to the thickness), and against them giving
  the change back once returns KE(v⁻) − 4·λᵀb, not KE(v⁻): exact projections do not make e = 1
  energy-neutral for speculative constraints.
- Energy removed, head 100 (ball 100), 2 runs each, by what runs (e = 1, cap 1):

  | | head 100 | ball 100 |
  |---|---|---|
  | today (speculative, CCD rounds, rigid zones) | 2.8-2.9 % | 1.3-1.5 % |
  | today without speculative (`DAT_ITERS=0`) | 1.8 % | |
  | rows without speculative | 2.6-2.7 % | |
  | without speculative, 8 non-rigid zone rounds | 1.8-1.9 % | 2.7 % |
  | speculative, 8 non-rigid zone rounds | 2.6 % | 1.3-1.5 % |

  No exact-projection variant reaches 1 %: the loss is spread over the speculative pass (about
  a third), the rigid zones and the projections' remaining inexactness. The energy-exact θ per
  group (the cap above 1, measured above) is what removes it.

## The accurate path, first steps (2026-11-26, CPU, behind switches)

Owner: no cap above 1; validate against physics, not today's solver. Measured (head 100,
e = 1): the rows rebuild every node's change from all rows' whole impulses each iteration
(no rounding build-up: linear momentum to 0.0002 N·s a step); rows, no speculative pass
(`DAT_ITERS=0`), 8 non-rigid zone rounds, 256 iterations:

- energy removed: head 100 1.1-1.9 %, ball 100 0.0 %; rigid zones 190-340 (from 560-760);
- 8-run head 100, head 130, side 60: 0 crossings, within the paint guard;
- angular momentum: 2.1-2.5 N·m·s a step (bar 2): a row's impulse acts along its impact
  normal on nodes that moved on to the step's end, so its two sides are not collinear;
- rigid zones switched off (`DAT_ZONES=0`, a measurement) remove more (3.1-3.4 %): the zones
  are not the main loss.

## Energy against physics, not against ourselves (2026-11-26)

- **Known solution:** two elastic bars head on (`tests/contact_known_solutions.rs`). Elastic
  theory: energy kept exactly. e = 0 keeps it to 0.6 J; **e = 1 as written created 403 J on
  275 J of kinetic energy** (a pressed contact bounced every step): the default is back to 0.
- **The right measure** is the pass's change of the mechanical energy (kinetic, gravitational,
  stored in the beams; `DAT_ENERGY=1`), not its kinetic change. At e = 0: head 100 −18 %, side
  60 **+10 %**, ball 100 **+8 %** of the start's kinetic energy. The pass both removes and
  creates energy: its position-only steps move nodes with no force doing the work, storing or
  releasing energy in their beams.
- So the fault is the response's form, not a tuning: contact must act through impulses on
  velocities with positions following them (x1 = x0 + h·v), or as forces in the node update
  (explicit crash codes' penalty contact). Either is energy-consistent by construction.

## Penalty contact at 2 kHz, measured (2026-11-26, `DAT_PENALTY`, off)

Explicit crash codes' soft-constraint contact: a spring k = scale·m/h² for each pair under its
thickness, forces in the beam pass, the CCD only as a backstop at `min_gap`, no speculative pass.
On the elastic bars (`tests/contact_known_solutions.rs`, exact answer: energy kept):

| scale | energy kept | CCD impacts (backstop) | zones |
|---|---|---|---|
| 0.05 | 1.024 (created) | 439 | 6 |
| 0.1 | 0.972 | 209 | 1 |
| 0.5 | unstable (a node in several pairs: their springs add past the step's bound) | | |

The springs do not stop the bars before the backstop does, and the backstop is the old
position-stepping response, so its energy errors return. The limit is the step: an explicit
spring is stable up to about m/h², so at h = 0.5 ms a contact spring lets surfaces sink about
1 cm at 10 m/s and several cm at crash speeds. Crash codes (LS-DYNA) run h ≈ 1 µs, which allows
springs ~10⁵ times stiffer. At 2 kHz penalty contact needs centimetres of sinking (a cushion,
ruled out) or the backstop doing the work.

## Subcycled penalty contact, first version (2026-11-26, `DAT_PENALTY`, `DAT_SUBSTEPS`, off)

The nodes of the listed pairs move over the step again in sub-steps (exact pair distance each
sub-step, k = scale·m/h_s², kick then drift), the beams' forces held from the step. The elastic
bars with continuous contact the only contact (`BARS_BARE=1`; with the bars' self-collision and
discrete surface and edge contact on, bars at rest gain 147-195 J with no continuous contact at
all, a separate fault):

| bars 5 m/s | energy kept (exact 1) | rebound (exact ~1) | backstop impacts |
|---|---|---|---|
| impulse response, e = 0 | 0.977 | 0.83 | 2000 |
| penalty, 32 sub-steps | 1.101 | 0.85 | 4 |
| penalty, 64 sub-steps | 1.045 | 0.86 | 0 |
| penalty, 32, bars at 20 m/s | 0.648 | 0.48 | 29 |

The contact pass alone adds 636 J (32 sub-steps). Sub-stepping only the contact nodes with their
beams' forces frozen is a splitting that is only energy-consistent when the frozen forces are
slow, and a crashing node's beams are not. Next: the contact nodes and their beams sub-stepped
together, the neighbours' positions interpolated over the sub-steps (Belytschko's mixed-time
integration, crash codes' subcycling).

Second version, measured: contact nodes sub-stepped with their linear beams (the change of
their forces since the step's start), neighbours on their straight path taking back the
beams' averaged change (momentum kept). Elastic bars, 5 m/s, continuous contact alone:

| sub-steps | 1 | 2 | 4 | 32 | 64 |
|---|---|---|---|---|---|
| energy kept (exact 1) | 0.978 | 1.017 | 1.063 | 1.751 | 1.201 |

At one sub-step it is the plain penalty step (the bookkeeping holds); the energy error grows
with the springs' stiffness over the step's: the resonance instability of multiple-time-step
integration with a stiff fast force (Ma, Izaguirre and Skeel 2003). Crash codes run contact at
their global small step rather than sub-stepping it against a long structural step. At 2 kHz
that leaves: the whole of a crashing group's step at the small step during contact (the
solver's cost times the sub-steps), or impulse time-stepping (Moreau-Jean).

## Velocity-only impulse contact (Moreau-Jean), first measurements (2026-11-26, `DAT_RESPONSE=vel`, off)

Fable's recommendation (and the owner's rule: created energy is a bug): impulses on velocities
only, positions following (x1 += h·Δv); each CCD impact a row Σ w n·v ≥ −max(s₀ − ξ, 0)/h, solved
with accumulated impulses to a fixed point; these rows take the speculative pass's place;
Moreau's law e·σ per row, σ the share of its closing that was there before the step's node
update (a pressed contact cannot bounce), the return capped so kinetic energy stays at most its
value before the solve. Elastic bars, continuous contact alone (exact: energy kept 1, rebound 1):

| | at rest | 5 m/s | 20 m/s |
|---|---|---|---|
| e = 0 | 1.0003 | 0.955, rebound 0.65 | 0.441, rebound 0.33, stuck |
| e = 1, true impacts only | 1.0003 | 0.963, rebound 0.71 | 0.469, rebound 0, stuck (826 zones) |

No energy created in any run. The loss at speed is the rigid zones gluing the bars: pairs within
their gap keep being flagged until the rounds run out. Next: why pairs within their gap stay
flagged (their rows are linearised at the impact, the closing test is not), then the zones.

## Velocity contact made exact (2026-11-27, `DAT_RESPONSE=vel`, off; `explicit_contact/ccd_vel.rs`)

What was wrong with the first version, in the order found:

1. **Pairs stayed flagged.** A pair resting within its gap was listed again every round as a
   new row, and the solve's stop test (no λ changes at all) is never met in floats. So every
   step ran its 8 rounds and fell to the rigid zones. Fixes: one row per pair, kept with its λ.
   The solve is settled when no row closes past 1 % of its gap over the step, and no pushing row
   parts faster than its bound by more than 10⁻⁴ m/s (a push past its bound does work).
2. **The measure.** Raw kinetic + elastic energy at the step's end swings with the bars'
   ringing, because ωh ≈ 1. The bars test now judges the integrator's own conserved energy
   (symplectic Euler, kick then drift): E = KE + V + (h/2)·Σ v·F(x). Without contact it is flat
   to 0.1 J over 0.2 s. For the cars, the pass's work on that energy is
   `contact_work` = Σ m·Δv·(v⁻ + v⁺)/2, v⁻ the velocity before the kick. A pressed contact does
   none; an inelastic impact does −½μv². `contact_de` also counts the beams' energy a held node
   keeps, which is not work.
3. **The solve.** Mass-splitting Jacobi needed ~2000 iterations on the bars' 100 redundant rows
   (8 end nodes). Fable's pick, APGD (Mazhar et al. 2015, Chrono): the same sweep with Nesterov
   momentum, the mass-splitting diagonal as preconditioner, a fixed restart every 16 iterations
   (no reduction, so deterministic). With the impact law below it takes about 1.5 iterations a
   round.
4. **The impact law.** With e = 0 the bars lose the end slices' inelastic impact,
   ½·μ·v_rel² = 50 J at 5 m/s (measured 52.6). That loss is inherent to lumped mass.
   - Fable first proposed Cirak–West's momentum reflection, v⁺ = v_f + (1+e)M⁻¹Jᵀλ. It created
     +95 J: v_f is the kicked velocity, so a node its beams press bounces at hF/m every step,
     which does work m·u² on the conserved energy.
   - The law adopted is Newton's on the closing before the kick: J v⁺ ≥ −e·min(J v⁻, 0), as a
     bound in the same rows (the larger of it and the gap's). Its work per row is
     ½(u⁺ − u_f)(1 − e)u⁻: zero at e = 1 and ≤ 0 below. A pressed contact (u⁻ = 0) gets no bounce.

Elastic bars, this contact alone (`VV_RANGE=0 BARS_BARE=1`), e = 1. Exact answer: kept 1, rebound 1.

| | 0.3 m/s | 1 m/s | 2 m/s | 5 m/s | 10 m/s | 20 m/s |
|---|---|---|---|---|---|---|
| energy kept (conserved E over KE₀) | 0.953 | 0.988 | 0.994 | 0.996 | 0.993 | 0.137 |
| rebound | 0.91 | 0.88 | 0.91 | 0.90 | 0.85 | 0.32 |

None is created at any speed.
- At 5 m/s the loss is the integrator's drift without contact: −1.75 J against −1.67 J.
- At 0.3 m/s the 0.09 J lost is that drift on 2 J of kinetic energy.
- At 20 m/s the bars close at 40 m/s, faster than their 37 m/s wave speed, so they are outside
  the elastic regime: they crush and stick.
- The rebound below 1 is the 11-slice bar's dispersion: the energy kept as ringing.

**Two other contact passes create energy on the bars** (pre-existing; they act within a band, a
cushion under AGENTS.md):
- The discrete node-against-triangle vehicle pass adds +0.7 J in one step to two bars at rest
  1 cm apart (`VV_RANGE=0` turns it off).
- Each bar's own node-against-triangle self collision (`candidates`) fights the rows. Together
  with the surface and edge passes, the bars at 5 m/s go from kept 0.996 to 2.89.

Fable's fix for these: retire them where the velocity rows cover the same contact, or bound
each hit's impulse to 0 ≤ J ≤ 2·m_eff·max(0, −u), which gives no impulse at relative rest.

## Velocity contact in the cars (2026-11-27, `DAT_RESPONSE=vel`, off)

Bugs found and fixed, each one a crossing or a cushion:
- **Signed end test.** A row's "ends far enough apart" test was unsigned. An engine node passed
  through the front apron within one step, and 1.1 mm on the far side passed the test. The end
  separation is now measured along the row's own normal.
- **Re-listing.** Impulses can carry a node farther than the reach its pairs and records were
  listed for. Records and pairs are now listed again after the response (`relist_velocity`).
- **Newton's law on true impacts only.** Every row with e > 0 used to get b ≤ 0, so a pair
  that wasn't closing was held where it stood, up to 3 mm apart: a cushion.

Generated sedan at e = 1, after these fixes:

| Scene | Crossings | Zones |
|---|---|---|
| Side 60 | 0 | 2,750 |
| Head 100 | 0 | 4,784 |

Momentum is kept to 1e-3 N·s. The zones are the rounds not finishing.

**Why the rounds don't finish: centred damping.** The node update moves positions with the
velocity before centred damping's correction, then the correction changes the velocity. So the
end positions are not x0 + h·v. A row's bound taken from the step start, (s0 − ξ)/h, then misses
by the correction's share. The pair ends short of 99 % of its gap, is linearised again, and runs
out of rounds.

**Measured, not adopted:** the bound taken from the rounds' start positions, (sb − min(ξ, s0))/h − J·vb.
- Side 60: zones 2,750 → 33, 0 crossings.
- Head 100: the rows must also undo the correction, tens of m/s in the crush. APGD's iterates
  reach 170–270 m/s, the fixed-point velocity sums overflow, and momentum is lost (850 N·s).
  The cars cross 7 times.

Next: reconcile centred damping with the contact pass, for example by applying the correction
before the drift or by passing the correction to the contact pass explicitly. That changes how
the integrator steps, so it is a design decision, measured on the elastic bars and the crash
suite before adoption. Also: a bound on the fixed-point sums' range, so an overflow is an error,
not wrapped garbage.

## Velocity contact: the band passes off, warm starts, a safe preconditioner (2026-11-27, later)

**Correction to the section above.** The mismatch between end positions and velocities was not
centred damping: its correction moves positions too. It was the older contact passes'
position-only steps, `shift_applied` (§37 dissipative contact).

What changed:
- With velocity contact on, the band passes it covers are off: vehicle contact, and each car's
  self collision. Kept on with their own band passes: surface contact, ground, static colliders,
  rigid proxies. Without their position steps, the band passes' forces only dissipate: the
  elastic bars kept 12 % of their energy.
- Warm starts: each pressed pair starts the step from last step's impulse. Impacts are not
  seeded: their impulse seeded into the next step overflowed the sums.
- APGD's preconditioner is Gershgorin's bound, so D ⪰ A. Mass splitting fell under A with
  barycentric weights, and the accelerated steps diverged on 744 rows.
- Impulse sums are 64-bit fixed point. The 32-bit sums wrapped 902 times at head-on 130.
- Over-push is judged by its work, λ·excess ≤ 10 µJ.

Elastic bars with every pass on, velocity contact at e = 1: kept 0.989 at 1 m/s, 0.996 at 5 m/s,
none created; rebound 0.89 / 0.90.

Generated sedan, e = 1:

| Scene | Crossings | Zones | Momentum (N·s) | Contact's work |
|---|---|---|---|---|
| Side 60 | 0 | 737 | 1e-4 | −2.9 % |
| Head 100 | 0 | 2,910 | 7e-4 | −11.5 % |
| Head 130 | 0 | 5,219 | 2e-3 | |
| Offset 100 | 0 | 1,277 | 1.5e-3 | |
| Ball 100 | 0 | 119 | | |

Open:
- The rows on a crushed front converge slowly. One impact row shared its nodes with 88 others
  and overshot its bound by 0.07 % after 1,000 iterations. The rigid zones that catch these
  steps are the energy sink: −11.5 % at head 100, against ≤ 5 %. Next: a solver for dense,
  redundant clusters (a block solve per node cluster, or removing exactly duplicate rows).
- Ball 100: the ball's centre comes 136 mm inside the door's paint, against 17 mm in the
  default mode. Next: surface contact's position steps against the velocity rows.

## Velocity contact: the full paint gap, spheres as bodies, the suite (2026-11-27, later still)

**Changes:**
- **Full paint gap.** Each pair's gap is now its whole paint thickness (`ccd_pairs`'s share 1.0).
  The default mode's speculative pass held the half the CCD's half-gap left. Velocity contact
  has no speculative pass, so with the half gap the paint stood 107 mm into the other car at
  head 100. With the full gap it is 0.8 mm.
- **Spheres as bodies.** On CPU a centred moving sphere enters velocity contact as an extra point body. List each triangle first and its sphere centre last (three vertices against one). The reverse order used to run the segment–segment query and miss a direct face hit. Keep the search allowance in candidate selection only. The physical distance is the sphere radius. Enforce normal velocity to rounding because a fraction of the radius can exceed a slow tap’s entire travel. For a fresh closing hit, solve compression to zero relative speed before restitution. The ordinary node and surface passes skip the sphere. After relisting, accumulate the resolved momentum change on its source shape, including its moment about the window start. The body already received the velocity change. No second force is due. See [X1-2](v1-acceptance.md#rail-and-support) for the CPU controls. The measurements below predate this correction.

**Acceptance suite** (8 runs a scene, generated sedan, e = 1). Every scene has 0 crossings.

| Result | Scenes |
|---|---|
| Pass | side 30, side 60, head 30 pressed, head 60 pressed, head 60, side 90, ball 100 |
| Paint passes, angular momentum fails | head 100 (2.06 N·m·s a step), head 130 (2.3), offset 100 (3.5); bound 2.0 |
| Paint fails | side 60 pressed (52 mm, lasting) |

Linear momentum is kept to 2e-3 N·s in every scene.

**Angular momentum.** A row's impulse acts along its impact normal, but at the nodes' positions
at the step's end, where the pair has turned. The two impulses then make a couple, larger with
a wider gap. Taking the normal along the pair's separation at the rounds' start positions brought
it under the bound (1.4–1.8), but head 100 crossed 10 times: **not adopted**.

**Side 60 pressed.** The lasting paint is car B's front-left door near the pillar. That paint
vertex is skinned partly to `door_FL_i12`, an inner node in no collision triangle. Contact never
holds an inner node, so paint that follows one goes where the skin does not. The fix is in the
generator's skin binding, which is visual only.

## Velocity contact: where the zones come from (2026-11-27, measured)

Head 100, e = 1, full paint gap.

**The zones are the energy sink.** Contact's work is −172 kJ of 1,117 kJ (15.4 %). With the zones
off (`DAT_ZONES=0`, a measurement) the rows alone do −57.9 kJ (5.2 %), but 7 pairs then cross.

**Why the rounds don't finish.** The stuck solves hold rows on shared nodes with nearly
opposite normals: different pairs (no duplicates: 0 or 1 a solve), whose constraints are nearly
parallel. One row over-pushes (λ ≈ 12 N·s while the pair parts 0.3–1.6 m/s faster than its
bound); its neighbour stops just short. An ill-conditioned system like this converges slowly
under every iterative method.

| Variant | Zones | Notes |
|---|---|---|
| APGD (default) | 1,972 | |
| Projected Gauss–Seidel (`DAT_PGS=1`), 32 / 128 / 512 iterations | 1,833 / 2,185 / 1,820 | |
| Over-push bound relative to the row's speed, 1e-5 (`DAT_PUSH_SHARE`) | (above) | kept: the work bound asked a 55 m/s row for 1e-6 m/s, below f32 resolution |
| Rounds stopped when nothing new collides, settled or not, APGD | 1,298 | paint 31 mm |
| Same, Gauss–Seidel | 260 | paint 82 mm, angular momentum 19 N·m·s a step |
| e = 0 (Gauss–Seidel) | 5,033 | not restitution's multi-impact paradox |

Next: a solve exact for these near-parallel clusters. Candidates: a block solve per small node
cluster (a direct LCP of tens of rows); or merging nearly parallel rows that share nodes into
one, which is lossless only if their constraint is the same.

## Velocity contact: two CCD holes, the rounds made to converge, an exact cluster solve (2026-11-27, evening)

Head 100 unless named; one run of 0.3 s for counts, the energy tests' 2 runs of 0.6 s for energy.

**What the unsettled solves are.** `DAT_CLUSTERS=1` prints, for every solve APGD leaves
unsettled, the clusters of rows joined through shared nodes. Every unsettled row there keeps its
gap. What fails is over-push: about 1e-3 J of work past the bound on near-parallel rows, in
clusters of 116–192 rows at first and up to 1,100 rows later in the crush.

**An exact solve of those clusters** (`ccd_exact.rs`, `DAT_EXACT=1`, off). It is the cluster's
LCP in f64, dense A = J M⁻¹ Jᵀ, solved by Lawson–Hanson's active set. It starts from APGD's free
set; a row whose Cholesky pivot is under 1e-6 of its diagonal is dependent and held bound. Its
answer is kept only when the whole solve settles. Sums run in node order (a BTreeMap: with a
HashMap, two runs differed). Head 100's zones fall from 5,187 to 435 in 0.3 s. It is off by
default for what it lets be seen: panels deform where the rigid zones held them, and the paint
doesn't follow the collision skin there yet. Ball 100 paint goes from 42 to 133 mm, side 90
from 0 to 86 mm, side 60 from 0 to 37 mm. Side 60's case is the door top's paint vertex, bound
to `sh_d1_ml`, `door_FL_o21` and `ebody34` across a half-metre triangle, 37 mm into the other
car's hood. It comes back on once the generator fits the paint to the skin there.

**Two CCD holes**, found with `DAT_MISS=1`, which lists every node that ends a step through one of
its own car's triangles and whether that pair was a record and a CCD pair:
- A pair starting inside its gap and parting at t = 0 was never reported, even when it turned
  and passed through later in the step. The closing test ran only at the time of first reach,
  which is 0 for a pair already inside its gap. A node 0.05 mm from its own triangle ended
  0.1 mm through it. Now such a pair is also tested against half its start distance (velocity
  contact only; the position response's kernels keep their test bit for bit).
- A listed row was skipped while its separation along its own normal stayed positive. That
  normal and those weights are from the impact, and a feature that turned since let a node
  0.5 mm through with the rounds "resolved". Now the pair's true closest gap at the end, along
  the row's normal, must pass the same test.
Head 100 went from 0 crossings to 2–12 as trajectories changed under other edits, and back to 0
with both fixes. The engine block's nodes through the front crossmember (`eng_*` through `bf_o02`,
`whefr_f3`, `whefl_f3`) were the first case.

**The rounds made to converge.**
- Two tests disagreed. The settle test allowed closing 1 % of the gap; the re-linearisation
  allowed 1 % of the start distance. A pair inside its gap settled where it was linearised again
  every round, and the rounds ran out into zones ("fresh 1, relin 1, settled true" for 8 rounds,
  `DAT_VDBG`). Now the settle test takes 1 % of min(start distance, gap), and re-linearisation
  waits for twice that (`DAT_RELIN` 0.98).
- A re-linearised row now takes its features at the step's end, where it is tested, while the
  end is on the row's side. Linearised at the end with the node already through, its normal
  pointed through: 8 crossings, found the same way.
- `DAT_CCD` now sets the rounds (`Dat::new` had 8 fixed). 32 rounds changed nothing: the rounds
  had stopped converging, they were not too few.

**Rounding.** A pushing row is also settled when its excess is within its nodes' storage. That
is 4 units in the last place of each node's largest velocity component, plus the fixed point's
unit for each row added there (`Ctx::precision`). Not the impulses' own f32 rounding (ε·Σ|λw/m|):
that grows with λ, so a solve of huge opposing impulses passed by its own size, and their lever
arms turned head 100's cars by 16 N·m·s in a step.

**Energy, measured right.** Velocity contact's measure is the contact's work on the conserved
energy, m·(v⁺ − v_f)·(v⁻ + v⁺)/2. The mechanical energy also counts the stiff beams' share of
the h·Δv position change: +265 kJ against −151 kJ of work in one head 100 run. The energy tests
assert on the work in velocity mode: none created, at most 2 % removed (the owner's target, rule
8). `CcdStats::work_rows` and `work_zones` split it, each phase's change of
g(v) = ½m(v·(v⁻ − v_f) + |v|²).

| e = 0 (default) | Contact's work, of the start's kinetic energy | Rows | Zones |
|---|---|---|---|
| Ball 100 | −2.9 kJ of 43 kJ (6.7 %) | −2.9 | 0 |
| Side 60 | −5.2 kJ of 201 kJ (2.6 %) | −5.2 | 0 |
| Head 100, run 0 / run 1 (exact solve on) | −151.5 / −239.6 kJ of 1,118 kJ (13.6 / 21 %) | −80 / −52 | −71 / −188 |

(Ball and side 60 above were with the exact solve on too; their zones were 0.)

**Restitution, tried and not adopted** (`DAT_E`; `restitute::VELOCITY_RESTITUTION` = 0 and why):
- Newton's law in every row: the bars kept 0.997 (0.905 at e = 0), but coupled rows created
  +591 kJ in a head 100 run.
- Poisson's form (inelastic solve, then e·λ_c on the impacts' rows), with a guard that solves the
  pass again with a smaller e when its rows did positive work: no energy created, but the guard
  fired in hundreds to thousands of passes and head 100 removed more than at e = 0. Impacts were
  first "closing before the kick" (a crush's pressed nodes keep closing), then "newly closing"
  (no row the step before).

**The suite with these fixes, the exact solve off** (one run each; `out/suite/run.sh`, the probe):
every crash 0 crossings and no fixed-point overflow. The paint is 0 mm during and after in all of
them but ball 100, which is 42 mm during and 0 after; it was 54 mm, and side 90 46 mm. Angular
momentum per step is at most 1.1 N·m·s (head 130), where head 100, head 130 and offset 100 failed
the 2 N·m·s bar this morning (2.06, 2.3, 3.5). Side 60 pressed, a lasting-paint failure, passes.

**Why the exact solve stays off.**
- With it, head 100's angular momentum per step rose to 3.6 N·m·s, past the bar (the owner's
  hard rule 2). A row's impulse acts along its impact normal, but the step applies it from the
  start positions, so each row's torque is the start gap's tangential part × λ. Larger, fewer
  impulses move more.
- It also makes the paint above worse.
- Without it, the rigid zones' removal stays (graded rule 8). On the elastic bars at e = 0, velocity
  contact without it falls into 355 zones and keeps 0.29 of the energy (0.905 with it).
  Reverting each of tonight's other changes one at a time, and all together, leaves 298–458
  zones, so they don't cause it.

**Energy with the exact solve off** (the default; 2 runs of 0.6 s), and with a gap-keeping
over-push accepted as resolved (`DAT_OVERPUSH=1`, a measurement, not adopted: mixed):

| Contact's work | Exact solve off | Over-push accepted |
|---|---|---|
| Ball 100 | −7.3 / −7.4 kJ of 43 kJ (17 %); zones 142 | −4.7 / −3.7 kJ; zones 6 / 13 |
| Side 60 | −9.9 / −10.5 kJ of 201 kJ (5 %); zones 2,960 / 2,390 | −7.5 / −11.3 kJ; zones 30 / 191 |
| Head 100 | −134 / −161 kJ of 1,118 kJ (12–14 %); zones 5,209 / 9,046 | −179 / −121 kJ; zones 3,374 / 3,126 |

Side 60's rigid zones did positive work on the conserved energy (+1.7 and +3.4 kJ). A rigid zone
never raises the kinetic energy, but it can raise the integrator's conserved energy, and no
zone can avoid it. Its velocity v⁺ = P·v_f is fixed by keeping the zone's linear and angular
momentum, so there is no freedom to choose. Its work m·(v⁺ − v_f)·(v⁻ + v⁺)/2 with
v⁻ = v_f − hF/m is −½|(I − P)v_f|²_M + ½·(I − P)v_f·hF. The second term is positive where the
beams push a region's deformation outward (a recoil), so a zone frozen there creates energy
(rule 1). The zones have to go, not be tuned. That needs the exact solve, made torque-free:
each row's torque is g_t × λn, g_t the tangential part of its start gap with its impact
weights. Head 100's
rows (e = 0) remove 88–120 kJ by themselves.

**Torque-free rows** (`DAT_LEVER=1`, a measurement). The step applies an impulse from the start
positions (x1 = x0 + h·v), so a row's torque is its start gap g₀ = Σ wⱼ·x0ⱼ crossed with λn. Along
g₀ the torque is zero: frictionless contact's line of action through both points, at the
positions the step uses. It is taken where g₀ is within 60° of the impact's normal.
- Angular momentum per step in head 100 (0.3 s): 3.6 → 0.36 N·m·s with the exact solve, and
  0.6 → 0.14 without it.
- Energy (contact's work, 2 runs of 0.6 s):

| | Ball 100 | Side 60 | Head 100 |
|---|---|---|---|
| Default (exact off) | 17 % | 5 % | 12–14 % |
| Torque-free rows | 20 % | 6 % | 15–18 % |
| Exact solve + torque-free rows | 7–8 %, zones 0–4 | 6 %, zones 130–386 | 19–20 %, zones 1,116–2,361 (zones −151 / −172 kJ) |

Neither is adopted: no combination meets rule 8 in all three, and each makes some crash worse.
The zones that remain under the exact solve now remove more each; they are where the next work
is.

**The acceptance suite, 8 runs each, velocity contact** (`DAT_RESPONSE=vel`, the exact solve off;
M3, `out/suite8/one.sh`, 2026-11-27): all 11 pass. In every run: 0 crossings, every impact
resolved, linear momentum to rounding, angular momentum under 2 N·m·s a step, no fixed-point
overflow.

| Crash | Paint, worst during / from 0.3 s | Wall time (8 runs, parallel) |
|---|---|---|
| Side 30, side 60, side 90 | 0 / 0 mm | 63 / 34 / 50 s |
| Head 60, head 100, head 130, offset 100 | 0 / 0 mm | 74 / 37 / 33 / 55 s |
| Head 30 pressed | 0 / 0 mm | 145 s |
| Side 60 pressed | 14 / 14 mm | 119 s |
| Head 60 pressed | 5 / 5 mm | 85 s |
| Ball 100 | 44 / 0 mm | 13 s |

**Newton's law on newly closing rows** (`DAT_E=1 DAT_RESTITUTE=newton`, a measurement, with the
impact law's guard): J v⁺ ≥ −e·u⁻ only on rows that are true impacts (closing before the kick, no
row the step before). It is the best variant measured, not adopted:

| Contact's work (2 runs of 0.6 s) | Default (e = 0) | Newton, newly closing |
|---|---|---|
| Ball 100 | 17 % | 7–9 % (zones 71–83) |
| Side 60 | 5 % | 4–6 % (zones 1,111–1,396) |
| Head 100 | 12–14 % | 7–10 % (rows −219 / −167 kJ, zones +111 / +91 kJ; 4,662–8,030 zones) |

All of them at once (`DAT_CCD=32 DAT_EXACT=1 DAT_LEVER=1 DAT_E=1 DAT_RESTITUTE=newton`): ball 6 %,
side 60 4–5 %, head 100 15–17 % (zones 1,309–1,515 taking 99–145 kJ). Worse in head 100.

The guard lowered e in 58–231 passes. In head 100 the zones' positive work on the conserved
energy (+91 to +111 kJ) is the plainest sign that the zones break rule 1 and must be replaced.

**Where the remaining zones form** (head 100, 0.3 s; `CcdStats::zones_relist`): all in the step's
first solve, none in the response's re-listed solves.
- Exact solve off: from APGD solves left unsettled.
- Exact solve and torque-free rows on: from rounds that keep meeting new pairs. 8 rounds leave
  2,361 zones, 16 rounds 2,603, 32 rounds 1,470, 128 rounds 1,119. With Newton's law on newly
  closing rows, 128 rounds leave 862, and angular momentum per step reaches 5.8 N·m·s.
  The rounds are not monotone: a re-linearised row replaces its last form, so a pair can cycle,
  and finitely many pairs don't guarantee an end. Replacing the zones needs a response whose
  iterations provably end, not more of them.
- Monotone rounds (`DAT_KEEPROWS=1`, a measurement): a re-linearised pair keeps its earlier row
  beside the new one, so the constraint set only grows.
  - Default otherwise: 4,914 zones.
  - With the exact solve and torque-free rows: 1,131 zones at 8 rounds (half of 2,361). At 32
    rounds 1,243, with the exact solve unsettled 1,425 times as its clusters grow.
  - 0 crossings, paint 11–14 mm, angular momentum per step under 1 N·m·s.
- Speculative rows (`DAT_SPEC=1`, a measurement): every pair within its gap plus both sides' paths
  is a row from the first round, linearised at the start with b = (s0 − ξ)/h ≥ 0. No help:
  4,475 zones alone, 6,812 with the exact solve and torque-free rows.

**The next direction, proposed (not started; a change of method for the owner to approve).**
Every variant measured moved the zone count, and none removed the fallback, because the rounds
have no guarantee of ending. The established method that has one is barrier contact with a
CCD-filtered line search (IPC: Li et al. 2020; GPU versions such as GIPC, 2024):
- its iterations end by construction and never cross;
- the barrier is a conservative potential acting only within a small distance d̂ (about 1 mm),
  so it removes no energy by design (rule 4: elastic, not a cushion that absorbs);
- it is an implicit solve, while the vehicles step explicitly at 2 kHz.

A first CPU prototype (`ccd_barrier.rs`, `DAT_BARRIER=1`, a measurement) minimises the incremental
potential over the step's contact nodes with preconditioned gradient steps, each limited by CCD
and backtracked. Head 100, 0.1 s: not yet a candidate.
- 185 steps hit the 200-iteration cap, and the momentum is kept only at convergence: linear
  momentum moved by 5.8 N·s in a step.
- 3,931 zones: the final positions are clear of every gap, but the CCD then tests the straight
  path from the start to them, which can cross. The barrier's own path is not that line.
- 35 s of CPU for 0.1 s.

Second version: Gauss–Newton directions (matrix-free conjugate gradients on
H = M/h² + Σ κ·max(b″, 0)·JᵀJ), and the solve's own crossing-free path in place of the
straight-line CCD test (every iterate and every move between them is crossing-free, so start
and end are joined without crossing).
- Better: 0 zones and 0 crossings.
- Worse: still not converged. 434 solves hit the 50-iteration cap, linear momentum moves
  4.9 N·s in a step, paint reaches 197 mm, and 0.1 s takes 119 s of CPU.
- Why: the CCD-limited steps shrink as pairs near their gaps. IPC's full form adapts κ and d̂ for
  this; not done here.
- κ and d̂ by hand (head 100, 0.05 s):

| κ × m̄/h², d̂ | Paint | Momentum / angular momentum per step | Solves at the cap |
|---|---|---|---|
| 1, 1 mm | 153 mm | 4.6 N·s / 6.7 N·m·s | 303 |
| 10, 10 mm | 122 mm | 4.0 / 3.5 | 309 |
| 100, 5 mm | 126 mm | 2.1 / 3.1 | 185 |
| 100, 5 mm, start gap 0.9 (not 0.5) of a pressed pair's distance | 51 mm | 6.5 / 5.0 | 198 |

  All have 0 zones and 0 crossings. The paint was the prototype's own fault: a pressed pair's
  gap halved every step. None converges.
- A stop test at a velocity scale (`DAT_BARRIER_TOL=5e-7`, |dx|/h ≈ 1e-3 m/s; 1e-8 m is below
  f32's resolution at a metre): paint 46 mm, linear momentum 1.7 N·s and angular momentum
  2.7 N·m·s per step, 96 solves at the cap. With 200 iterations, 94: the search is stuck (the
  CCD's 0.8·TOI limit and the backtracking), not stopped by its test.

What it needs: a Newton solve (the barrier's Hessian per pair) to converge in a few
iterations; a CCD test that matches the straight path (end positions whose straight path from
x₀ is clear, or the barrier's line search taken from x₀ along x − x₀ alone); and velocities
taken only from a converged solve.

Two ways in: an incremental potential per step on the contact set alone (the beams' forces held
from the explicit step), or the barrier as a stiff conservative force integrated by the explicit
step with a CCD step bound, which is closer to BeamNG's penalty contact but provably non-crossing.

**Open.**
- The rigid zones remain: head 60 7,902, side 90 5,192, side 60 2,969 in 1 s.
- Head 100's contact work is −12 to −14 % at e = 0, past rule 8's 5 %.
- The exact solve waits on the generator's paint at the door top and on a torque-free form of
  the rows.

## Velocity contact on the GPU: the first port (2026-11-27, off by default)

`ExplicitBeamsGpu::set_continuous_velocity` (CUDA: `CudaExplicitBeams::set_continuous_velocity`)
runs velocity contact as continuous contact's response, GPU == CPU bit for bit with bit-exact
results on (`engine-webgpu/tests/explicit_contact_gpu/continuous.rs`,
`continuous_velocity_head_on_steps_like_the_cpu`: the generated sedans head on at 60 km/h each,
80 steps, 175,995 impacts, 880 impact zones, 549 rounds and 17,102 APGD iterations, every count
equal to the CPU's).

**What it is.**
- The kernel: `slang/kernels/explicit_beams_split_cc_vel.slang`, the CPU's `ccd_vel.rs`
  operation for operation:
  - the rows from the CCD's hits, with the re-linearisation and the settle test with its rounding
    floor;
  - APGD with the Gershgorin preconditioner and Nesterov's β as a table (`APGD_BETA_BITS`);
  - the impulses summed per node in 64-bit fixed point as two 32-bit words (the low word's atomic
    add returns the old value and its carry goes into the high word), converted back with one
    rounding as the CPU's f64 path;
  - the half-distance retest in collide; the impact zones reused.
- Its own module, `explicit_beams_split_ccvel` (the edges' module with `EB_CC_VEL`): the
  response alone. The edges' module, which every page with edge contact loads, compiles as
  before. The plan's response op carries `vel` (`GroupOp::Edge`).
- The mode is a word of the tables' statics (`continuous::cc_mode_words`): velocity contact also
  turns off the members' self-collision position steps, the vehicle pass and the edge pass, as
  the CPU's `no_position_steps` and `contact_pass` do.
- The CPU reference changed with it, losslessly:
  - the preconditioner's |w| sums are in fixed point (`GERSH_FIXED`, order free);
  - β comes from the table;
  - `Dat::warm_starts` and `Dat::relist` are switches (on by default; the port has neither yet).

**A tearing bug it found** (it predates the port; every path had it). At each frame's end the
kernels mark the last step's group-broken beams for the read-back (`groupDrops`' mark). That
mark tore their triangles for the next step's contact at once. The CPU tears a group's beams up
to its master at the next pass (`explicit_beams_torn.rs`). So the GPU's tearing depended on how
steps were cut into frames, and it differed from the CPU at a frame that ends right after a
cascade. Now the frame end's marks of those beams are pending (`groupDropsAtFrameEnd`), as a beam
broken under its own load. The contact, jbeam, bitwise, Metal and World suites pass bit for bit.

**The shared kernel changes on the scenario matrix** (CUDA on Modal, T4, strict floats; base
3d4980afe, the commit before the port, against 37dcd0745): all 12 rows bit for bit, none slower
past the 5 % threshold. Deltas: −0.3 to +0.2 %, and head-on +1.7 % (13.09 against 12.88 ms). The
shared changes are the frame-end tearing fix, the loop caps and the edge pass's trim.

**Cost, measured** (Metal, M3 Max, one 34-step frame, the head-on above, `continuous_cost`):

| | ms a frame |
|---|---|
| continuous contact off | 25–31 |
| the position response | 64–114 |
| velocity contact | 850–1,180 |

About 7.7 rounds and 243 APGD iterations a step: the rounds never settle before the zones. Each
iteration is four barrier-separated phases over every row and node of the group, on one
workgroup. Real time is about 100× away.

**What is left.**
- Warm starts and relisting (the CPU's defaults).
- The rigid spheres as bodies (a fast rigid body into a car).
- The cost: the rounds that never settle (the zones' cause, and the energy's), then fewer and
  fused phases.
- The lab's control.

## Why the rounds never settle: iterations and duplicate rows ruled out (2026-11-27, CPU)

Head 100 for 0.05 s, generated sedan, velocity contact, 745 solves:

| | zones | rounds | APGD iterations |
|---|---|---|---|
| default (32 iterations a round) | 2,523 | 759 | 23,672 |
| 128 iterations | 2,369 | 758 | 94,328 |
| 512 iterations | 2,356 | 756 | 371,438 |
| projected Gauss–Seidel (`DAT_PGS=1`) | 2,318 | 756 | 23,558 |
| duplicate rows inactive (`DAT_DEDUP=1`) | 2,115 | 759 | 23,665 |
| PGS, 128 iterations | 2,452 | | |
| duplicates inactive, Jacobi-scaled Gershgorin | 2,434 | | |
| adaptive restart (O'Donoghue–Candès gradient test, `DAT_RESTART=adaptive`) | 2,320 | | |
| adaptive restart, duplicates inactive | 2,332 | | |

Every inner-solver change measured so far removes 5–16 % of the zones, none more.

(A PGS-at-128 row once read as identical to the default: zsh had passed `$cfg` unsplit, so neither
switch was set. Rerun with each switch its own argument.)

- **What is unsettled** (`DAT_CLUSTERS`): every unsettled solve has a pushing row past its bound
  (median work 0.28 J; for example 0.13 m/s past a 31 m/s bound). 72 % also have a row closing past
  1 % of its gap.
- **Duplicate rows** (`DAT_DUPS`): 19 % of the rows are another row's constraint, typically one
  vertex against another vertex seen through every pair of their edges. Making them inactive
  removes 16 % of the zones and changes nothing else.
- **What follows** (corrected the same day, below): the inner solve, not only the outer loop.
  - Of 745 solves, 252 follow a round that changed no row (`DAT_VDBG`: no fresh and no
    re-linearised rows); there the last solve just had not settled.
  - The first unsettled solve run on (`DAT_SOLVE_TRACE=1`, 20,000 iterations): its worst push
    (4.2e-3 of the bound) and its 20 unsettled rows do not change at all for 32 more iterations,
    then all settle by iteration 64 and stay settled.
  - With the exact diagonal scaled by a power-iteration eigenvalue estimate
    (`DAT_PRECOND=power`, a larger step): the same stall, longer (64), settled by 128. Head 100
    for 0.05 s: 2,522 zones against 2,523.
  - So a global step size is not why it stalls.
  - **The row that holds it** (the trace's worst row): λ = 0.071, pushing at 0.129 m/s past its
    31 m/s bound. It drains by g/d ≈ 0.0006 an iteration, about 120 iterations, while its own λ
    barely moves its velocity. Its true diagonal Σ w²/m is small: small weights at nodes many
    rows share. Gershgorin's bound there is |w| times that crowding, hundreds of times too
    large, so the step is that much too small.
  - **Gershgorin on the Jacobi-scaled matrix** (`DAT_PRECOND=scaled`; still diag ⪰ A, the
    kernel's per-node sums): dᵢ = √Aᵢᵢ Σⱼ |wᵢⱼ| mⱼ⁻¹ Σₖ |wₖⱼ|/√Aₖₖ. Head 100 for 0.05 s: 2,460
    zones against 2,523. Only a little: the crowded nodes still limit it.
  - **Neither iterations nor diagonals end the rounds:** 512 iterations a round still leave 2,356
    zones, and 493 of the 745 rounds change rows (fresh or re-linearised). Both the inner solve
    and the outer loop keep the eight rounds from resolving.
  - **Not linearisation error** (Fable's proposal, a time split at the CCD's safe time, and its
    kill test). Head 100 over the same 50 ms at smaller steps (`STEP` rebuilt, a measurement):

    | step | rounds a step | zones | zones a step |
    |---|---|---|---|
    | 0.5 ms | 7.59 | 2,523 | 25 |
    | 0.25 ms | 7.58 | 4,974 | 25 |
    | 0.125 ms | 7.65 | 11,461 | 29 |

    The zones do not fall with the step, so a row frozen at one instant is not why the rounds
    run out, and splitting the step would not help.
  - **What the unsettled rows are** (`DAT_UNSET=1`, 72,482 over the 50 ms): 98 % fail the push
    test, still pushing while they part faster than their bound; 2 % fail the closing test.
    Start separations: 61 % outside their gap (impacts), 25 % at it, 14 % between half the gap
    and the gap; none closer. The work an over-push does is energy created, so the test stands.
    The problem is the solve's convergence of λ on the pushing rows, not the bound.
  - **What the evidence points to:** a block solve per crowded node, or contact that merges a
    node's rows (one vertex against one vertex is one constraint, not twenty), rather than a
    better diagonal.

## The barrier prototype's non-convergence, explained (2026-11-27, CPU, `DAT_BARRIER=1`, off)

Head 100 for 0.1 s, `DAT_BARRIER_TOL=5e-7`:

| | paint during | jitter | capped solves |
|---|---|---|---|
| one global line search | 147.7 mm | 8.41 m/s | 155 |
| each contact component its own (now the default) | 147.9 mm | 8.43 m/s | 270 of more, smaller solves |

- **Why they are capped** (`DAT_BDBG=1`): a capped solve's last iterations are identical. Steps are
  about 1e-6 m, the energy is unchanged to 7 digits, the CCD limit is 1, and the gradient is up to
  12 N. The positions are f32 (1.2e-7 m at 1 m), so the iterate stalls at f32 resolution before the
  step test can pass. It is not diverging.
- **What that costs:** the gradient left unsolved is the momentum drift (1.7–2.7 N·s).
- **What the prototype needs** before it can be judged: the minimisation in f64 (positions and
  closest points), and a stop test on the gradient against the inertia. Both are now in
  (2026-11-27, later): positions in f64, each pair's closest points in f32 relative to its first
  node, and a stop when the gradient over m/h² is below 1e-9 m.
  - **Measured, head 100, 0.1 s:** paint 143.9 mm during, jitter 8.42 m/s, 782 capped solves.
  - **Small clusters** settle to rounding of the stop test.
  - **Large ones** (about 360 nodes, 2,950 pairs) still stall, at a residual of about 7 µm: the
    Gauss–Newton direction (truncated CG, the normal's change left out of the Hessian) converges
    linearly, not quadratically.
  - **Over 0.03 s against velocity contact:** paint 41 mm against 0, momentum 0.12 against
    4e-4 N·s, the response's kinetic energy change −515 kJ against −804 kJ. That last is the raw
    change, not the work measure of rule 8.
- **What it shows meanwhile**, apart from convergence: 148 mm of paint during the crush and 8 m/s
  of jitter. It does not yet meet the paint guard.

## The exact cluster solve with torque-free rows (2026-11-27, late; `DAT_EXACT=1 DAT_LEVER=1`, off)

The one lever measured to remove most zones, with the torque-free rows that answer its angular
momentum. Head 100 for 0.3 s:

| | zones | angular momentum, worst step | linear momentum | crossings | paint during / from 0.3 s |
|---|---|---|---|---|---|
| default | 5,858 | 0.85 N·m·s | 5.5e-4 N·s | 0 | 0 / 0 mm |
| exact | 532 | 10 N·m·s | 1.1e-3 | 0 | 2.9 / 0 mm |
| exact, torque-free rows | 1,151 | 0.29 N·m·s | 5.6e-4 | 0 | 6.5 / 0 mm |

Contact's work (rule 8), 2 runs each:

| crash | default | exact, torque-free | the rows' part | the zones' part |
|---|---|---|---|---|
| ball 100 | 16.1–18.8 % | 8.1 % | −3.5 kJ | ~0 (0–4 zones) |
| side 60 | 4.6–4.7 % | 5.8 % | −7.3 kJ | −4.3 kJ (58–127 zones) |
| head 100 | 12.5–12.7 % | 17.2–23.1 % | −48 kJ (4.3 %) | −144 to −210 kJ (1,172–1,575 zones) |

- **What it fixes:** the rows' own removal at head 100 falls from 115 kJ to 48 kJ (4.3 %), and
  angular momentum is within its bar.
- **What it does not:** the zones left are fewer but larger, and they remove more. The ball's
  paint reaches 131 mm during the hit (guard 70 mm): the door's paint does not follow the skin
  where the zones used to hold it rigid (a generator fix).
- **Where the zones left come from** (`DAT_VDBG`, `DAT_RELINWHY`): the solves settle (669 of 920
  rounds follow a settled solve), but 917 of 920 rounds change rows. About two pairs a round are
  re-linearised. In 1,700 of 1,811 cases the trigger is the true end gap alone: median 0.80 of
  the limit, while the row's own separation is at 1.02. The closest points slide along the
  surfaces, so the pair closes elsewhere than where its row was built, every round.
- **Tried against it:**
  - The true gap's length, not its projection (`DAT_RELIN_LEN=1`): 2,088 zones (worse).
  - Rows kept across rounds (`DAT_KEEPROWS=1`): 1,186 zones and 153 unsettled cluster solves.
  - Re-linearising only below half the limit (`DAT_RELIN=0.5`, a loosened tolerance, measured
    only): 56 zones in head 100's 0.3 s and no crossings, but paint 77 mm (guard 70) and angular
    momentum 2.2 N·m·s a step (bar 2).
- **Energy, the exact solve, torque-free rows, `DAT_RELIN=0.5`** (2 runs, the share of the
  start's kinetic energy):

  | crash | removed | with Newton's law on newly closing rows (`DAT_RESTITUTE=newton DAT_E=1`) |
  |---|---|---|
  | ball 100 | 7.5–7.7 % (0 zones) | 5.3–6.5 % (0 zones) |
  | side 60 | 3.3–3.4 % (0 zones) | 3.5 % (0–7 zones) |
  | head 100 | 14.4–16.4 % (292–523 zones) | 12.8–13.1 % (146–366 zones; zones 73–86 kJ, rows 61–71 kJ) |

  Newton's law there created no energy: the guard lowered e in 138–445 passes.
- **Every row rebuilt at the end each round** (sequential linearisation of the true gap,
  `DAT_RELIN_ALL=1`; a rebuilt row counts as a change only where the old test fails): 3,245
  zones against 1,151. Rows that follow their pair's sliding closest points destabilise the
  rounds rather than end them.
- **Corner rows along the frozen normal, a contact manifold** (Fable's proposal; its kill test,
  `DAT_CORNERS=1`). For the 1,700 pairs the true gap alone sent back (head 100, 0.1 s):
  - 84 % have a corner already below 0 at the start along the row's normal; the median corner
    start separation is −19 ξ;
  - 19 % would be ghost contacts (a corner under the limit while the true gap is at or past ξ).

  The faces are tilted against the normal, and large against the 0.5–2 mm gap, so their far
  corners start "inside" along it. Corner rows would hold separations the step starts far from.
  Killed by its own test; not built.
- **The re-linearisation share swept** (the exact solve, torque-free rows; head 100, 0.3 s; a
  looser share is a loosened tolerance, the owner's call: measured only):

  | share | zones | paint | angular momentum, worst step |
  |---|---|---|---|
  | 0.98 (now) | 1,151 | 6.5 mm | 0.29 N·m·s |
  | 0.9 | 531 | 0 mm | 1.1 |
  | 0.8 | 239 | 61 mm | 1.3 |
  | 0.7 | 74 | 36 mm | 5.7 |
  | 0.5 | 56 | 77 mm | 2.2 |

  - **The paint is erratic in the share**, not graded. That fits Fable's reading: the generator's
    door-top paint, shown where zones stop holding panels, not the band itself.
  - **At 0.9 with Newton's law on newly closing rows:** ball 5.8–6.5 %, side 3.7–3.9 %, head 100
    12.4–14.0 %. Head 100's remaining 518–572 zones remove 77–112 kJ.
  - **At 0.9 with 32 rounds:** 562 zones against 531. More rounds do not end them.
- **The ball's 131 mm of paint was a coverage hole, not the exact solve** (`BALL_WHERE=1`). The
  deepest paint sat on the front door's window frame (y 1.09–1.35 m), bound to frame and shell
  nodes. The ball's centre was tested against triangles only, so it passed between the frame's
  members, whose edges border no triangle on the opening's side, and their paint sank into it;
  the zones had held the door rigid before.
  - The ball's centre is now tested against the surface's edges too (`dat_vel::sphere_pairs`;
    velocity contact only).
  - Ball 100: with the exact solve and torque-free rows, 131 → 42.9 mm (guard 70); by default
    41–45 → 38.6 mm, zones 150–234 → 58–69.
  - The velocity CI guard passes (3 crashes, 2 runs).
- **The combination, with the ball's edge pairs** (exact solve, torque-free rows, share 0.9,
  Newton's law on newly closing rows), measured as a candidate default for velocity contact:
  - ball 100: 7.2–7.4 % removed, 1 zone;
  - side 60: 3.7–3.9 % removed, 9–30 zones;
  - head 100: 12.4–14.0 % removed, 518–572 zones, and angular momentum 4.4 N·m·s in a step
    (bar 2): the CI guard fails.

  Not adopted.
- **Without the zones** (`DAT_ZONES=0`, the exact solve and torque-free rows; head 100, 0.3 s):
  61 crossings, 7,531 unresolved pairs, angular momentum 4.8 N·m·s in a step. The zones still keep
  the collision meshes apart, not only the paint.
- **What remains:** the sliding contact's re-linearisation, which keeps head 100's rounds from
  ending. Its loose setting breaches the paint guard and the angular momentum bar, so it is not
  adoptable as it stands.

## Velocity contact on the GPU (design, 2026-11-27)

The CPU reference (`ccd_vel.rs`, `dat_vel.rs`) is the spec. It takes the position response's
place inside `ccRespond` (`slang/kernels/explicit_beams_split_cc_respond.slang`), behind a step-word
bit, on the same split group path and workgroup per contact group.

**Reused as they are:**
- the listing (`cc_list`) and the pair records;
- `ccCollide`, with the velocity-only half-distance retest added behind the same bit;
- the per-node count and apply passes (`ccCountNode`, `ccApplyAll`);
- the impact zones (label propagation, rigid motion), as the fallback while it exists.

**New, in order each round:**
1. **Rows.** One per CCD hit, in the pair's record words: weights, normal, s0, bound
   b = max(s0 − ξ, 0)/h, λ (warm start from last step's λ for pressed rows), and the flag
   "listed". The re-linearisation tests are the CPU's: the signed end separation and the true end
   gap, against `relin_share`, at the step's end while on the row's side.
2. **APGD iterations.** One thread per row computes its λ from the velocities, then each node's
   velocity is rebuilt as base + Σ impulses. The Gershgorin diagonal is computed once a round from
   per-node |w| sums. The momentum restart is fixed (every 16), so no reduction across the group.
3. **Settle test.** One flag per group, by atomic OR. Closing within 1 % of min(s0, ξ); the push
   work's tolerance; the precision floor (velocity ulps plus the fixed point's unit per row).
4. **Positions** follow, x1 = xb + (v − vb)·h, then the next round's `ccCollide`.

**Sums.** The CPU sums impulses per node in 64-bit fixed point. In 32 bits, 902 sums overflowed
in head 130's accelerated iterates. Core WGSL has no 64-bit atomics, so a node's sum is two 32-bit
words: the low word's atomic add returns the old value, and its carry goes into the high word. That
is order free and exact. The CUDA executor has native 64-bit atomics.

**Rigid spheres** (a shot ball): as bodies of the solve, one row per sphere–triangle pair, the
sphere's velocity in the group's node arrays after the vehicles'.

**Parity:** GPU == CPU bit for bit with bit-exact results on, on `tests/continuous_contact_velocity.rs`'s
three crashes, then the 11. Every float operation in the CPU's order (strict helpers), and the
sums in integers.

**Where it plugs in** (mapped 2026-11-27):
- **The switch.** The GPU's switch is one bool, `ExplicitBeamsGpu::set_continuous`
  (`engine-webgpu/src/explicit_continuous_gpu.rs:12`; CUDA `engine-cuda/src/explicit/continuous.rs:11`)
  setting `FramePlanner::continuous`. No `Dat` setting reaches the GPU: r_q, the clearance and
  the restitution are baked into gStatic by `cc_tables` (`engine-exec/src/explicit_plan/continuous.rs:146,165`),
  and the rounds are Slang constants (`explicit_beams_split_cc.slang:17-21`).
- **The velocity mode bit.** It goes in the free `.z`/`.w` of the statics record `ccVeh(v, 2)`
  (`continuous.rs:165`), which changes neither the params layout (`PARAM_WORDS` 111) nor the
  fixtures. Not `W_PERF_FLAGS`: that word is for lossless switches only.
- **Routing.** Part 0 of the continuous passes (`explicit_beams_split_edges.slang:25-46`) calls
  `ccRespondPass` (`explicit_beams_split_cc.slang:681`), which calls `ccRespond`. The velocity
  response is its own function in its own file, behind an early return there.
- **Buffers.**
  - `gAcc` (`Atomic<int>`) has 9 slots a node: 0–2 velocity sums (2²²), 3–5 position sums
    (2²⁴), 6 the pair count, 7 the zone label, 8 the surface mark. The two-word 64-bit sums need
    6 more: `CC_ACC_NODE` 9 → 15, sized at `continuous.rs:143,157`.
  - The 16-word pair record (`ccPairAt`, `split_cc.slang:89-150`) has the row's weights,
    normal and gap already. λ, s0 and the bound need words of their own: the record grows, or
    a row list sits beside the compact lists (`continuous.rs:149-155`).
  - The per-node scratch in `gBeams` (6 float4s) holds x0, x1, the velocities and x1 before
    the pass.
- **Parity tests.** `engine-webgpu/tests/explicit_contact_gpu/continuous.rs` has three tests,
  bit exact every step against `Dat::new(0.08, 0.85)`. Velocity copies of them come first.
  fast-check and `vehicle_lab --ab-switch` have no continuous case yet. CUDA's
  `engine-cuda/tests/continuous.rs` checks cost and tolerance only.
- **Atomics.** No 64-bit atomics anywhere in the kernels. Every target lowers `Atomic<int>`
  through `slang/physics/atomics.slang` (WGSL methods; Interlocked* on Metal, SPIR-V and CUDA).

**Cost to expect:** each APGD iteration is a row pass plus a node pass. A head 100 crush runs up
to 32 iterations × 8 rounds a step (CPU counters: `row_iters`). Real time needs the measured
counts per step on the scenario matrix's rows; it is the first number to take once the kernel
runs.

## The GPU port (design, 2026-11-26)

**Where it runs.** A GPU frame normally runs each vehicle, or each contact group, for all of the
frame's steps inside one workgroup. Continuous contact needs every node's step finished before
any pair is solved: a cross-vehicle sync point each step. Only the split group path has a
dispatch boundary per step (`schedule::group_split_ops`, `explicit_plan/schedule.rs:846`). So
continuous mode runs on that path, and each step's `Member(s)` splits in two at the CPU's
`dat_start` and `dat_truncate` point:

- **nodes:** the drive and the node update with the centred correction, i.e.
  `contactMemberStepHead`'s node loop;
- **rest:** everything after it.

A new step-word bit selects the half, as `SPLIT_LEVELS` does.

**The passes between the halves**, each a dispatch in a new module `"continuous"` in
`split_modules()`. The positions at the step's start are kept in a snapshot buffer.

1. **`cc_list`.** One thread per surface node, and one per edge. They search a grid built
   from the step's start positions (the edge pass's hash-grid pattern) and write
   point-triangle and edge-edge pairs within r_q of the paint into fixed-capacity per-item
   lists. The lists are kept in ascending candidate order. Overflow sets a flag that fails
   the frame with an error; nothing is ever dropped. This covers pairs between vehicles and
   within one, and excludes pairs sharing a node (only those).
2. **`cc_spec_count`, then `cc_spec_solve`, k rounds.** These are the speculative inelastic
   contact.
   - The count pass gives each active pair's nodes an atomic count.
   - The solve pass computes each pair's impulse with the split masses and adds it per node
     into fixed-point accumulators (`gAcc`, like `shiftAdd`). Integer sums are the same in any
     order, so the result is bit exact.
   - A per-node apply pass then follows.
3. **`cc_ccd`, then the impulse rounds.** One thread per listed pair runs ACCD, with a fixed
   32-iteration cap and strict float helpers. Impacts are accumulated as in pass 2, split
   into a velocity part and a position-only part. Up to 8 rounds run; a dirty flag skips
   rounds with no impact.
4. **`cc_zone`.** Label propagation gives each still-colliding pair's nodes the smallest label
   in their component, in about log n passes. Each zone's mass, centre, momentum, angular
   momentum and inertia are fixed-point sums per label. A per-node pass then sets the rigid
   motion. It runs only when the previous rounds left an impact.
5. **`cc_detect`.** It counts would-be crossings and unresolved impacts into counters the host
   reads back once a frame. This is the health readout and the test hook.

**The CPU reference changes first**, so that GPU == CPU bit for bit:

- the same candidate order, the per-item lists;
- the same fixed-point per-node sums in place of float accumulation;
- zones sorted by label, their sums in fixed point;
- the same strict float operation order.

Then the CPU tests (`continuous_contact.rs`) are rerun to show the change kept the physics.

**Cost expectations, to measure:**

- About 6 to 10 dispatches a step, 17 steps a 120 Hz frame.
- The pair passes are proportional to the listed pairs. At head 100 that is about 200 a step
  between the cars, plus the cars' own pairs near contact.
- A frame with no contact runs `cc_list` and early-outs.

**Order of work:**

1. The deterministic CPU reference.
2. The split seam, with an empty pass between the halves. It must be bit exact against today's
   split path.
3. `cc_list`, checked against the CPU lists.
4. The speculative pass.
5. CCD and the impulses.
6. The zones.
7. The detector.
8. The bit-exact test on the generated sedan head-on.
9. The scenario-matrix A/B on CUDA, then Chrome's WGSL check.
10. The cost table.
11. The lab control.

## GPU cost, measured (2026-11-26)

Two generated sedans head on at 60 km/h each, M3 Max (Metal, native), fast arithmetic. One
frame is 34 steps. Times are ms a frame, including the readback
(`continuous_cost`, ignored test).

| | ms a frame |
|---|---|
| Split path, continuous off | ~29 |
| Continuous on, first GPU port | ~700 |
| Continuous on, now | ~92 |

Where the ~63 ms of continuous contact goes. Each block was run twice in one step: prep
resets the step's state, so the second run gives the same results, and the time it adds is
that block's cost.

| block | ms a frame | per step |
|---|---|---|
| prep | ~1.5 | ~45 µs, about one dispatch's cost |
| grid (count, prefix, fill) | ~7 | ~200 µs, mostly three dispatches |
| listing | ~13.5 | ~400 µs |
| response (one workgroup a group) | ~38 | ~1.1 ms |
| the member step cut in two | ~3 | |

**What did not help** (each measured, each lossless, none kept):

- 128 listing workgroups a vehicle instead of 32.
- 8 cell classes a query instead of 64.
- 16,384 grid buckets instead of 4,096.
- A compacted list of the pairs to test again, alone or with a flattened ACCD loop pulling
  pairs from a shared cursor.
- Zones walked as runs of a list sorted by zone.
- The round flag in workgroup memory.

**What the response's time is.** About 130 barrier-separated phases a step. Each is a short
chain of dependent device loads, run by one workgroup:

- An extra empty phase costs ~4 µs.
- An extra full ACCD pass over the CCD list costs ~60 µs.
- Capping ACCD at 4 iterations (lossy, measured only) saves ~13 ms a frame.
- Barriers alone cost nothing measurable.

A group of two cars uses one of the GPU's cores. Many groups run side by side at the same
cost, so a derby's throughput scales; one crash's latency does not.

**What is left:**

- **Lossless.**
  - A Verlet candidate list: pairs within the reach plus a skin, the exact tests rerun each
    step, rebuilt when the nodes' motion relative to their vehicle's first node passes half
    the skin. This takes most of the grid and listing, about 15 of their 20 ms.
  - One-dispatch grid builds.
- **Lossy (owner's decision).** Fewer rounds were measured only, never adopted. Times are ms
  a frame over frames 2 to 8, averaged; the default is 8 speculative and 8 CCD rounds.

  | speculative / CCD rounds | ms a frame |
  |---|---|
  | 8 / 8 (default) | ~92 |
  | 8 / 2 | ~80 |
  | 4 / 4 | ~79 |
  | 2 / 8 | ~88 |
  | 2 / 2 | ~75 |

  Fewer rounds leave more pairs to the impact zones, which pick up the work. No round count
  comes near the 16.7 ms of a 60 Hz frame. The split path alone is ~29 ms here, and the
  matrix's head-on row without continuous contact is 15.4 ms. A coloured Gauss-Seidel
  response would have the same limit: its colours are phases too.

**On CUDA (Modal, `engine-cuda` `tests/continuous.rs`, 2026-11-26).** The same head-on, ms a
frame with the readback, frames 2 to 8:

| GPU | continuous off | continuous on | its cost |
|---|---|---|---|
| T4 | ~100 | ~130 | ~+30 |
| L40S | ~39 | ~77 | ~+38 |
| M3 Max (Metal, above) | ~29 | ~92 | ~+63 |

CUDA lowers the pass's cost, but no GPU comes near 16.7 ms. On each of them, the split path
without continuous contact is already past it in this test.

**The pass every few steps, measured (CPU, reverted).** One pass every N steps, over the
nodes' paths since the last pass (`h` = N steps in its velocities):

| scene, 8 runs | every 2 steps | every 4 steps |
|---|---|---|
| ball 100 km/h | pass (27 mm, 0 crossings) | pass (23 mm) |
| side 60 km/h | pass (0 mm) | **fail**: 4 crossings |
| head 100 km/h | **fail**: 10 crossings, 3.4 m/s jitter | not reached (5-minute limit) |
| offset 100 km/h | **fail**: 6 crossings, 88 mm, 6.8 m/s jitter | not reached |

Between passes the explicit steps move nodes through each other, and the pass then sees
paths that already crossed. This design breaks the guarantee and is ruled out.

**Conclusion.** At one 2 kHz step a pass, one workgroup a group, a crash between two cars
cannot be real time on this design: the response alone is ~130 dependent phases a step.
Real time needs a change of design, which is the owner's decision. Candidates:
- ~~the response every few steps~~ (measured above: crossings at every 2 steps);
- the response spread over many workgroups with far fewer phases (a different solver);
- continuous contact only for pairs that close fast, with the explicit penalty contact for
  the rest.

**Head on at 130 km/h (expected failure), traced 2026-11-26.** The 17 mm is hood paint drawn
past the collision surface. The paint vertices are skinned to `hd_o32`, `hd_o33` and `hd_i32`.
`hd_i32` is an inner hood node on no collision triangle. When the hood folds, the inner layer
pulls the paint off the outer sheet. Contact holds the surface (no crossings in any run); the
paint is not where the surface is.

Tried and reverted: binding each paint mesh only to its part's collision-surface nodes
(`gen3::skins_with`). It made the result worse: 53 mm worst, 26 mm lasting. The outer sheet
alone fits fenders poorly, and one hood mesh still bound `hd_i32`. The fix belongs in the
skin's fit: weights for paint vertices that keep them on the surface sheet. It is not a
change of contact.

## Three diagnostic measurements: shells, settle tolerances, energy (2026-11-27, night; CPU, off)

Asked "why is our problem different from the crash codes' and cloth's?", I proposed that the
5-12 cm paint shells and the settle test's tight tolerances cause the zones. Measured, head 100,
generated sedan, velocity contact, one run 0.3 s unless stated (runs are deterministic: three
repeats gave 5,858 zones each):

**(c) The paint shells.** `rubbleContactOffset` over the 256 offset nodes: median 36 mm, p90
93 mm, max 120 mm (the cap); bumpers' median 57, fenders' 65. Two bumpers are held about 11 cm
apart. But with the offsets scaled away (`CONTACT_OFFSET_SCALE`, a measurement):

| offset scale | 0 | 0.25 | 0.5 | 1 |
|---|---|---|---|---|
| zones, e = 0 | 4,353 | 4,366 | 5,304 | 5,858 |
| zones, e = 1 | 4,952 | 5,663 | 5,484 | 5,257 |

The zones barely depend on the shells: **the hypothesis is refuted**. 5,410 of the 5,858 come in
the first 0.1 s: the impact itself, not sustained crushed contact.

**(b) The settle test.** `DAT_GAP_SHARE` (closing slack, default 0.01), `DAT_RELIN`,
`DAT_PUSH_TOL` (over-push):

| | zones | paint worst |
|---|---|---|
| default | 5,858 | 0 mm |
| over-push accepted | 3,027 | 0 |
| slack 0.5, re-aim 0.5 | 5,824 | 0 |
| slack 0.9, re-aim 0.1, over-push accepted | 903 (e = 1: 864) | 4.9 mm (12.6) |

0 crossings in every row. But the energy (`continuous_energy_*`, 2 runs, contact's work):

| | head 100 rows / zones | head 100 total | ball 100 | side 60 |
|---|---|---|---|---|
| default (e = 0) | −115 / −25 kJ | 12.5-12.7 % | −7.9 to −8.5 kJ (18-20 %) | 4.6-4.7 % |
| loosened (last row above) | +2 to −12 / −229 kJ | 20-22 % | **+3.8 kJ created** | 1.5-3.6 % (rows +1.6 kJ in one) |

Fewer zones, each larger: the head-on loses more. Accepting over-push creates energy. **Not the fix.**

**What the measurements say.** At e = 0 the rows alone, with almost no zones' share, remove
115 kJ (10 %) of the head-on: the inelastic node impacts themselves, not the fallback. The
impulse at a 2.5 kg lumped node takes, in one 0.5 ms step, the closing energy that in metal flows
into the panel over the contact's duration. Restitution (e = 1) returns it (rows 5.2 %) but
Newton's law is ill-posed for simultaneous contacts and created energy on the elastic bars.
This is the trade-off the crash codes avoid with a µs step (contact lasts many steps) and cloth
accepts (dissipation does not matter there).

## Smaller steps do not change contact's energy or its zones (measured 2026-11-28)

`RUBBLE_STEP_DIV=k` (a build-time measurement, default 1; `engine_softbody::STEP_DIV`) runs the whole
explicit update, beams and contact, at k × 2 kHz, with the crash driver stepping k times per 0.5 ms.
At k = 4 (8 kHz), each step closes a quarter of the distance, so if stacked simultaneous contacts
were what caused the collapse, the zones and the loss would fall. Velocity contact, generated sedan,
CPU; 2 runs of the energy tests, one probe of head 100 for 0.3 s:

| | 2 kHz | 8 kHz |
|---|---|---|
| Head 100, contact's work | −140 / −142 kJ (12.5–12.7 %): rows −115, zones −25 kJ | −148 / −143 kJ (12.8–13.2 %): rows −15, zones −130 kJ |
| Head 100, zones | 6,036 / 4,888 | 27,327 / 28,945 (about the same per 0.5 ms of the 4 steps) |
| Ball 100, contact's work | −7.9 / −8.5 kJ (18–20 %) | −6.0 / −7.4 kJ (14–17 %) |
| Head 100 probe | 0 crossings, jitter 4.3 m/s | 0 crossings, jitter 5.2 m/s |

What it shows:
- **The loss does not depend on the step size.** A quarter of the step leaves head 100's loss
  where it was. Only its split moves, from rows to zones. So it is not an artefact of 28 mm per
  step. It is the impact law: an inelastic impact removes the struck node masses' closing energy,
  however finely the approach is resolved. Time of impact (design 1), which also resolves each
  impact inelastically, would remove the same energy. Only the impact law changes it
  (restitution, above: the best variant measured was 7–10 % on head 100).
- **The zones are not stacked contacts from a large step either.** They form at the same rate
  per unit of time at 8 kHz, and more steps re-form them more often. (Opposite-normal clusters
  were the guess here; the census below measures it: they are 5 % of head 100's zones.)
- Contact substeps are therefore not adopted. The switch stays as a measurement.

## What the zones are: a census (`DAT_ZONE_WHY=1`, measured 2026-11-28)

`ccd::zone_why`, a measurement: each solve's first-round rigid zones, classified, and the
kinetic energy every rigid zone removed (gross, summed over its nodes, every round). Velocity
contact, generated sedan, CPU, one run of 0.3 s:

| | head 100 | side 60 | ball 100 |
|---|---|---|---|
| first-round zones | 2,660 | 1,545 | 31 |
| of one pair | 1,286 (48 %) | 1,007 (65 %) | 5 |
| with a node pushed from opposite sides (normals' dot < −0.5) | 140 (5 %) | 0 | 18 |
| with a car's own pair | 2,527 (95 %) | 1,340 (87 %) | 31 |
| with a node zoned in the solve before | 2,405 (90 %) | 1,438 (93 %) | 25 |
| one-pair zones: inside their gap at the start / edge-edge | 118 / 719 | 27 / 622 | 2 / 3 |
| one-pair zones' end gap ÷ the gap kept: < 0.9 / 0.9–1 / ≥ 1 (dips mid-path) | 16 / 720 / 550 | 1 / 583 / 423 | 0 / 4 / 1 |
| kinetic energy removed by zones of ≤ 4 nodes / larger | 52 kJ / 1,675 kJ | 11 kJ / 384 kJ | 0.02 kJ / 17 kJ |

What it shows:
- **Half the zones are near misses.** One pair, mostly edge-edge, none crossed, none below half
  its gap. 56 % end the step within 10 % of the paint allowance ξ (a few mm at the median 36 mm
  offset), and the rest end above it, dipping below only mid-path. They are many but cheap:
  3 % of the zones' energy.
- **The energy is in large clusters of a car's own pairs** that persist step after step: the
  crumple zone folding onto itself. 97 % of head 100's zone removal, 97 % of side 60's.
  Gross removal there (1.7 MJ in 0.3 s against 1.1 MJ at the start) exceeds the net change
  (contact's work −25 kJ in the zones), so the zones keep freezing motion the beams put back:
  they act as a damper on the folding metal. Non-rigid zones (above) leave the removal where it
  was, so the cause is the inelastic law in self contact, not the zones' rigidity.
- **Opposite-normal clusters (Vouga 2017's excluded case) are not the main cause:** 5 % of
  head 100's zones, none in side 60.
- Crossings: 0 in all three runs.

**Newton's law on a car's own pairs alone** (`DAT_E=1 DAT_RESTITUTE=newton DAT_E_SELF=1`, a
measurement, 2 runs of 0.6 s; contact's work as a share of the start's kinetic energy):

| | default (e = 0) | Newton, newly closing, all pairs | Newton, own pairs only |
|---|---|---|---|
| Head 100 | 12.5–12.7 % | 7–10 % | 11.0–11.1 % (rows −110 / −114 kJ, zones −15 / −9 kJ) |
| Ball 100 | 18–20 % | 7–9 % | 6–12 % |
| Side 60 | 4.6–4.7 % | 4–6 % | 5.8–6.2 % |

Not adopted: no better than Newton on every pair, and worse in side 60. A correction to the
census above: the zones' net work is a small part of the loss (head 100 −25 of −140 kJ). The
rows carry the rest, so the self-contact clusters' gross removal is mostly given back by the
beams. The loss to explain is the rows' inelastic impacts, car against car as well as own.

**The rows' work split by node** (`DAT_ROW_SPLIT=1`, a measurement: each node's term of the
rows' work, by the candidate pairs it is in; 2 runs of 0.6 s summed; the split sums to the rows'
total):

| | own pairs only | pairs across bodies only | both |
|---|---|---|---|
| Head 100 (rows −232 kJ) | −146 kJ | −2 kJ | −84 kJ |
| Side 60 | +16 kJ | +58 kJ | −93 kJ |
| Ball 100 | +7 kJ | −40 kJ | +30 kJ |

- Head 100: the rows' loss is on nodes in a car's own pairs: 63 % on nodes with nothing else,
  36 % on nodes in both. Nodes that only touch the other car lose 1 %.
- Side 60 and ball: rows move energy between node groups (signs of both kinds), so per-node
  attribution does not isolate a cause there.
- With the 8 kHz result: the rows' loss fell from −115 to −15 kJ when the step was a quarter,
  as an inelastic law on held contact should (each step cancels h·a of approach, ½μ(h·a)²,
  so O(h) over a crash). The zones took it over (−25 to −130 kJ). Two mechanisms, then: held
  self-contact rows at 2 kHz, and at finer steps zones re-forming in the same clusters.

## Do the cars back apart? Fusion after a head-on (measured 2026-11-28)

The owner's reframe (2026-11-28): the failure that matters is passing through and then
fusing, cars that cannot back apart after a crash. Brief, shallow overlap is acceptable.
`vehicle_c2c_overlap sedan KMH 0.6` with `REVERSE=2.0` (both drivers at full reverse after
0.6 s) and the new `CONTINUOUS=1` (continuous contact as the crash suite runs it). Generated
sedan, CPU, one run each; edges = the worst count of a car's collision-skin edges through the
other's triangles (every 4 ms); paint = the deepest drawn vertex inside the other's hull during
the run. Logs in `out/meas/fuse/`.

| run | after the reverse | edges through triangles | paint deepest |
|---|---|---|---|
| default, 60 + 60 | 22.3 m apart, separating at 17.6 m/s | 59 / 66 | 93 / 103 mm |
| default, 60 + 60, 0.8 m offset | 17.2 m, 11.4 m/s | | |
| default, 100 + 100 | **fused**: 3.71 m, 0.01 m/s | 104 / 89 | 204 / 162 mm |
| edge contact, 100 + 100 | **fused**: 3.63 m, 0.00 m/s | 36 / 28 | 211 / 140 mm |
| velocity contact + edge contact, 100 + 100 | 42.2 m, 25.8 m/s | **0 / 0** | 33 / 32 mm |
| the same, no rigid zones, 2 CCD rounds (`DAT_ZONES=0 DAT_CCD=2`; 1 s of reverse) | 12.7 m, 6.3 m/s | **0 / 0** | 144 / 147 mm |

- At 60 + 60 the default now backs apart. Known bug S4's lock (0.15 m in 2 s) appears at
  100 + 100.
- Velocity contact removes the fusion at 100 + 100: no skin edge passes through, no node is
  held inside, and the cars reverse apart. Edge contact alone does not.
- Without the zones and with 2 rounds it still never fuses or tunnels (0 edges through). It
  lets the paint sink deeper during the hit, 14–15 cm against 3 cm. That is the cheap
  anti-fusion layer the owner described. The zones and the many rounds are what buy the
  shallow paint, at the cost measured above (energy, GPU phases).
- The 2-round run was slower on the CPU (2.6 s did not finish in 290 s, where the full
  version did). Leaving pairs unresolved costs more in later steps, so fewer rounds is not
  automatically cheaper.
- The 20-30 nodes "inside" by winding number in the velocity runs are counted against a hull
  with 222 open edges. No skin edge crosses a triangle, and none is held.

## The collision skin's open edges, mapped (2026-11-28)

`collision_skin_open_edges` (the ratchet) counts 172 open collision edges of 932 on the
generated sedan. `vehicle_c2c_overlap` with `LOOPS=1` and `OPEN=1` locates them
(`out/meas/fuse/loops.txt`, `open_front.txt`):

- **The front metre has 10 open edges, all on the front wheel arches' rims** (`bf_o00-whefr_ao`,
  `feL_00-whefl_f3`, `feL_02-bf_o06`, ...). The gaps known-bugs S4 traced (the bumper's top and
  bottom, the hood-fender seams, the corners over the lamps, the belly) are closed by the rigger
  already: `fill_holes` closes every loop up to 2.5 m round, on by default since 2026-11-24, plus
  the belly cap and the seam bridges.
- **The rest are loops longer than 2.5 m**, openings rather than faults: the window openings
  (glass is visual only, a generated-vehicle principle), the four wheel arches, the doors' and
  the trunk lid's outlines at their shut lines, and the underside's outlines. The loop walk joins
  some of them through non-manifold nodes (27 non-manifold edges), so one loop can span a wheel
  arch and a window. There are also three zero-area slits of 2-3 collinear edges on the rear
  doors (T-junction cracks).
- **Evidence that they do not cause the fusion:** in the velocity-contact head-on at 100 + 100
  (`vel_100.txt`), 12 nodes per car entered the other's hull without crossing a live triangle.
  Of those, 3 and 1 passed within 5 cm of an open edge (a rear door's outline, the side body
  behind it), and 6 passed more than 20 cm from any. The cars backed apart.
- Closing the openings would change the design rather than fix a fault. Covering the windows
  makes glass a collision surface. Covering a wheel arch flat stands in for the tyre, which
  steers and turns. A wheelhouse liner, as on a real car, needs nodes of its own, and adding
  nodes changes the physics (AGENTS.md).

## Can the GPU solve it in real time? One iteration's cost, measured (2026-11-28)

The CPU's velocity contact needs, per 2 kHz step (`continuous_probe`, 0.3 s, warm starts on):
head 100 4.8 CCD rounds, 119 solver iterations, 701 pairs hit; side 60 4.3 rounds, 103
iterations, 123 pairs. The cost on the GPU is those iterations, one after the other, times what
one iteration costs.

`engine-webgpu --example contact_phase_cost` (Apple M3 Max, Metal; best of 5 over 200
dispatches) times that solve with a crash's state in workgroup memory: 700 synthetic rows of 4
nodes over 600 nodes (head 100's size), Jacobi with mass splitting, fixed-point workgroup
atomics, 2 barriers an iteration (velocities and sums 14.4 KB, under WebGPU's 16 KB).

| variant (120 iterations) | µs an iteration | a step's solve | 17 steps (120 Hz frame) |
|---|---|---|---|
| 256 threads, rows re-read from device memory | 3.59 | | |
| 256 threads, rows held in registers | 3.37 | 0.44 ms | 7.5 ms |
| the same, barriers alone | 0.13-0.25 | | |
| the same, rows computed, no scatter | 2.42 | | |
| 512 threads | 2.73 | 0.37 ms | 6.2 ms |
| 1,024 threads (one row each) | 2.32 | 0.31 ms | 5.3 ms |

- **Barriers are cheap** (0.1 µs each). The earlier port's ~4 µs a phase was its device-memory
  loads, not synchronization.
- **What costs is latency on one core:** one workgroup runs on one of the GPU's cores, and each
  thread's rows are a chain of dependent loads from workgroup memory. More threads shorten each
  chain (3.4 → 2.3 µs). Holding rows in registers barely helps, so device memory is not the
  limit either.
- **Against the frame:** at the CPU's 120 iterations, the contact solve is ~0.3 ms a step, about
  10 ms of a 60 Hz frame's 34 steps. The head-on scenario row without continuous contact is
  already 15.4 ms (T4, CUDA). During a hard crash's ~0.1-0.2 s, then, two cars would run about
  1.5-2× slower than real time. Outside contact the solve costs nothing.
- **Levers, all lossless:** fewer iterations to the same tolerance (better ordering, such as
  Gauss-Seidel by graph colour, which converges in fewer sweeps; warm starts are already in the
  CPU's count); one row per thread with 1,024 threads (Chrome's default limit is 256, so the
  page would have to request more); several crashes run side by side at no extra latency.
  Splitting one crash over several workgroups costs a dispatch per iteration (tens of µs), so
  that is worse.

**Fewer iterations: what the levers give** (2026-11-28). The iteration count is set by the cap
(32 a round) times the rounds, because a round's solve rarely settles inside it (the table
above, 2026-11-27: 23,672 iterations over 745 solves). Projected Gauss-Seidel (23,558), a larger
step (`DAT_PRECOND=power`), the Jacobi-scaled diagonal and adaptive restarts each change the
zones by 16 % or less, so a better ordering or step does not cut the count. The cheap
configuration (`DAT_ZONES=0 DAT_CCD=2`, which backed the cars apart in `vehicle_c2c_overlap`)
was measured on the crash probe, 0.3 s:

| | iterations a step | crossings (car-car and own, every 20 ms) | paint worst |
|---|---|---|---|
| head 100, default | 119 | 0 | 0 mm |
| head 100, zones off, 2 rounds | 66 | **130** | 21.9 mm |
| side 60, zones off, 2 rounds | 35 | 0 | 37.2 mm |
| ball 100, zones off, 2 rounds | 12 | 0 | 42.1 mm |

The cheap configuration halves head 100's work but lets meshes cross (130; `vehicle_c2c_overlap`'s
0 counts car-to-car edges only, and these include the cars' own panels). So it is not a safe
setting: the iterations are what keep the meshes apart. At 119 iterations and 2.3 µs each
(`contact_phase_cost`, 1,024 threads), a hard crash needs about 0.3 ms a step on one GPU core.

**In Chrome, and on a real crash's rows** (2026-11-28). The same kernel and data in headless
Chrome's WebGPU (Dawn/Tint, Apple M3 Max; `tools/contact-phase-cost/chrome.mjs`, 120 iterations,
200 dispatches, best of 5). The real rows are head 100's largest solve, dumped by the CPU solver
(`DAT_DUMP_ROWS=dir`): 661 rows over 239 nodes, about 11 rows a node, with the solver's own
Gershgorin step diagonal.

| | µs an iteration, 256 threads | 1,024 threads | a step's solve (best) |
|---|---|---|---|
| native wgpu (Metal), synthetic | 3.37 | 2.32 | 0.31 ms |
| Chrome, synthetic (700 rows, 600 nodes) | 2.08 | 1.67 | 0.21 ms |
| Chrome, head 100's largest solve | 2.19 | 2.09 | 0.26 ms |

- **Chrome is faster than native wgpu here** (Tint's Metal output against naga's, with the same
  checks on), and this Mac's Chrome allows 1,024 threads a workgroup when the page asks.
- **A real crash's crowding** (11 rows a node) costs the 1,024-thread setting most: more threads
  add into the same nodes.
- **Against the frame:** about 0.26 ms a step at the CPU's 120 iterations, so 4.4 ms of a 120 Hz
  frame's 17 steps, or 8.8 ms of a 60 Hz frame's 34, during a hard crash, on one GPU core. Many
  crashes run on cores of their own at that same latency.
- Not measured: CUDA (it needs the kernel ported), and the World's step around it in the page.

**The step around it** (2026-11-28, `tools/scenario-matrix/run.sh --baseline headon pile2`,
native Metal, M3 Max, generated sedan `sedan_new`, without continuous contact): head-on mid-crush
at 50 km/h each 9.24 ms a 34-step frame (worst 13.5), pile of two 9.03 ms. That is 0.27 ms a step,
against the rows' target of about 1.29 ms a frame. With the contact solve's 0.26 ms a step
(Chrome, head 100's largest solve), a hard crash would take about 0.53 ms a step: 18 ms a 60 Hz
frame (16.7 ms) and 9.0 ms a 120 Hz frame (8.3 ms), about 1.1× over real time for the crash's
0.1-0.2 s, and real time outside it. (The beams were timed natively, the contact in Chrome; the
page's own step has not been timed.)

**Over the whole crash, from sampled real solves** (2026-11-28). The CPU logs every solve's rows,
nodes and iterations (`DAT_SOLVE_LOG=file`) and dumps every 150th solve (`DAT_DUMP_EVERY=150`
with `DAT_DUMP_ROWS`). Head 100, 0.3 s: 2,473 solves, 71,387 iterations, rows median 216, p90
606, max 661. The 17 samples timed in Chrome (best of 256 and 1,024 threads) run from 0.57 µs an
iteration (under 30 rows) to 2.1-2.3 µs (500-613 rows); a line fits them as 0.52 µs + 2.5 µs per
1,000 rows. Applied to every logged solve:

| | contact solve |
|---|---|
| 0.3 s of head 100 in all | 92.5 ms |
| a step, on average | 154 µs |
| a step: median / p90 / max (solves split evenly over the steps) | 137 / 268 / 346 µs |
| a 60 Hz frame (34 steps) at the average | 5.2 ms |
| a 120 Hz frame (17 steps) at the average | 2.6 ms |

Against the beams' 0.27 ms a step (head-on row, native), contact adds about 55 % on average
during the crash and up to 130 % at its hardest steps. The scenario rows' target is about
1.29 ms a frame, and the beams alone are already 7× over it.

**The solver's switches against the iteration count** (2026-11-28, head 100, 0.3 s; energy: 2
runs of 0.6 s; `out/meas/iter_knobs.txt`):

| | iterations a step | CCD rounds | zones | crossings | contact's energy |
|---|---|---|---|---|---|
| default | 119 | 4.8 | 5,858 | 0 | 12.5-12.7 % |
| duplicate rows inactive (`DAT_DEDUP=1`) | 130 | 5.1 | 6,049 | 0 | |
| power-iteration step (`DAT_PRECOND=power`) | 253 | 7.9 | 14,903 | 0 | |
| Jacobi-scaled Gershgorin (`DAT_PRECOND=scaled`) | 101 | 4.4 | 5,210 | 0 | 12.3-15.9 % |
| projected Gauss-Seidel (`DAT_PGS=1`) | 82 | 4.1 | 4,856 | 0 | 10.8-12.2 % |
| adaptive restart (`DAT_RESTART=adaptive`) | 123 | 5.0 | 5,243 | 0 | |

- The Jacobi-scaled diagonal cuts 15 % of the iterations at no extra cost a GPU iteration.
- Gauss-Seidel cuts 31 %, but on the GPU each of its iterations is one phase per graph colour,
  and nodes holding about 11 rows need many colours, so it costs more there, not less.
- None changes the order: the count stays near 100 a step, and the energy stays at 11-16 %.

**Block Jacobi by main node** (`DAT_BLOCK=n`, a measurement, 2026-11-28): rows grouped by their
largest-weight node, each group solved by `n` Gauss-Seidel sweeps with the others held,
groups combined by mass splitting over the groups at each node (momentum kept). Head 100, 0.3 s:

| inner sweeps | iterations a step | CCD rounds | zones | crossings |
|---|---|---|---|---|
| (default APGD) | 119 | 4.8 | 5,858 | 0 |
| 1 | 117 | 4.8 | 5,399 | 0 |
| 4 | 125 | 5.0 | 7,335 | 0 |
| 8 | 95 | 4.3 | 4,955 | 0 |

Not adopted: no real gain. The stalled rows' crowded nodes are the triangle-side nodes with small
weights, and those nodes are shared by many groups, so the splitting still divides their step,
as Gershgorin's bound did. The count is near the cap (32 a round) times the rounds, so most solves
stop at the cap unsettled whatever the inner method.

**One solve a step, tried: speculative rows** (`DAT_SPEC=1`, 2026-11-28, 0.3 s). The aim was one
round a step, so that the work falls about 4× (the owner's bar: real time with headroom at the
hardest step, rejecting a slowdown and cut iterations). Stop rule: under 1.5 rounds a step without
crossings.

| | CCD rounds a step | iterations a step | zones | crossings |
|---|---|---|---|---|
| head 100, default / speculative | 4.8 / 4.8 | 119 / 108 | 5,858 / 4,347 | 0 / 0 |
| side 60, speculative | 4.2 | 99 | 2,520 | 0 |
| ball 100, speculative | 2.5 | 27 | 163 | 0 |

Failed: the rounds do not fall. They come from rows linearised again as their features turn within
the solve (the re-linearisation above), not from pairs missing at the start.

**Why the rounds continue: the solve does not settle, not new rows** (`DAT_VDBG`, head 100, 0.3 s,
2026-11-28; each pass's rounds by their index):

| round | passes still running | hits | fresh rows | re-linearised rows | the solve before settled |
|---|---|---|---|---|---|
| 0 | 662 | 90,630 | 90,630 | 0 | |
| 1 | 300 | 46,233 | 2,413 | 1,246 | 16 |
| 2 | 266 | 46,681 | 458 | 428 | 0 |
| 3 | 261 | 46,988 | 194 | 189 | 0 |
| 4 | 251 | 46,721 | 104 | 104 | 0 |
| 5-7 | 249-241 | ~46,500 | 82-47 | 82-47 | 0 |

- 362 of the 662 passes end after one round. About 250 (38 %) run all eight: their solves never
  settle within 32 iterations, so each round tests the same ~185 pairs again (hits stay ~46,500
  a round) and adds under one row a pass. Those passes are the zones and most of the cost: 8 ×
  32 iterations.
- So the iterations go to one problem: on the hard passes, the solve does not reach the settle
  tolerance. It stalls on rows with small weights at crowded nodes (the trace above). Re-fitted
  rows are a small share.
- The settle test is part of the energy guarantee: a row pushing past its bound does work
  λ·excess/2, so loosening it creates energy (the loosened run, +3.8 kJ in ball 100). The lever is
  a solve that converges on those passes, not a looser test.

**The zones' pairs by how far apart along the beams** (`DAT_ZONE_WHY`, `ccd::zone_hops`,
2026-11-28, 0.3 s; first-round zone pairs; own pairs by the fewest beams between their sides):

| | across bodies (car against car, car against ball) | own, one beam apart | own, two beams | own, farther |
|---|---|---|---|---|
| head 100 (46,657 pairs) | 40,081 (86 %) | 4,485 | 929 | 1,162 |
| side 60 (6,813) | 4,508 (66 %) | 1,938 | 0 | 367 |

A correction to the census above: "with a car's own pair" counted a zone holding any own pair,
and by pairs the zones are mostly car against car (86 % in head 100). Of the own pairs, most are
one beam apart: a node and a feature its own beam ties it to, which the beam holds as well. Not
acted on: excluding those pairs would drop contacts, a lossy change (AGENTS.md).

## Why the hard solves stall: the rows are near-copies (measured 2026-11-28)

**The matrix** (`tools/contact-phase-cost/spectrum.py` on head 100's largest dumped solve, 661 rows
on 239 nodes; the LCP solved in f64 by projected Gauss-Seidel):

| | |
|---|---|
| rank of A = J M⁻¹ Jᵀ | 194 of 661 rows (467 zero eigenvalues) |
| largest eigenvalue, Jacobi-scaled | 79.4 (Gershgorin's bound 80.8: tight) |
| the exact answer's free rows | 91, of rank 74 |
| the free face's nonzero eigenvalues | 6.0 down to 9.6e-9: condition 6e8 |
| f64 Gauss-Seidel, 20,000 sweeps | residual 1e-2: not converged |

Most rows are near-copies of one contact: a node against adjacent triangles of a smooth panel,
and the edges around it. The velocities are unique (the primal, the M-projection of v_f onto the
rows' half-spaces, is strictly convex), but the impulses' split among the near-copies is not.
The per-row push test (each row's λ·g ≤ 1e-5 J) asks for one complementary split to f32 precision
on a face of condition 6e8, and no first-order dual method reaches it in tens of iterations.
The earlier reading (Gershgorin's step hundreds of times too small) is corrected: in the scaled
matrix the bound is tight, and the stall is the face's conditioning.

**Measured switches** (head 100, 0.3 s, generated sedan, CPU; `out/meas/active.txt`):

| | iterations a step | CCD rounds | zones | crossings |
|---|---|---|---|---|
| default (APGD, per-row test) | 119 | 4.8 | 5,858 | 0 |
| step from the rows that can move (`DAT_PRECOND=active`) | 113 | 4.8 | 4,784 | 0 |
| MPRGP (`DAT_SOLVER=mprgp`, Dostál-Schöberl, Jacobi-scaled) | 75 | 3.9 | 5,613 | 0 |
| MPRGP, 128 a round | 231 | 3.9 | 3,937 | 0 |
| MPRGP, Cauchy-step expansion (`DAT_MPRGP_LONG=1`) | 83 | 4.3 | 4,654 | 0 |
| the pass's push work as a whole (`DAT_SETTLE=sum`), APGD | 82 | 4.4 | 3,831 | 0 |
| the same, Gauss-Seidel | 65 | 4.0 | 2,540 | 0 |
| the same, MPRGP | 54 | 4.0 | 923 | 0 (paint 15 mm during) |
| the same, MPRGP, 64 a round, 16 rounds | 94 | 3.9 | 240 | 0 (paint 22 mm during) |

- **The pass-level test** (`ccd_vel::settled_sum`): every row still closes to within its slack,
  and the pass's work past the bounds, ½Σλ·g (a parting row within its rounding or push share
  counted 0), is at most `PUSH_TOL`. The over-push's work on the conserved energy is that sum (the
  pass's work is ½Σλ(u⁻ − b) + ½Σλg), so this is rule 1 for the pass as a whole: a total no larger
  than one row's allowance. Near-copies' pushes past and short of the bound cancel in it.
- **MPRGP's trace** (`DAT_MPRGP_TRACE=n`, per-row test): its free set is 50-230 of 190-760 rows,
  and it settles after 64-1,024 products; the long expansion step makes it worse.
- **Energy, contact's work** (MPRGP and the pass-level test, 2 runs of 0.6 s):

| | default | MPRGP + pass-level test |
|---|---|---|
| ball 100 | 17 % | 6.0 / 5.6 % (zones 0) |
| side 60 | 4.6-4.7 % | 2.4-2.6 % (zones 4) |
| head 100 | 12.5-12.7 % | 20-25 % at 32 a round; 12-13 % at 64 a round and 16 rounds (rows −74 to −84 kJ, zones −58 to −63 kJ) |

  The rows alone remove 5-7 % of head 100: the inelastic impact law, not the solve. The zones
  that remain are fewer but take more each (the hard passes').
- **GPU cost of an MPRGP iteration** (`contact_phase_cost` `MODE=4`, Metal, synthetic 700 rows):
  the product, three reductions and five barriers cost 2.77 µs at 1,024 threads against Jacobi's
  2.27 (4.50 against 3.35 at 256), 1.2-1.3×. At 54-94 products a step against 119, the solve's
  cost is 0.6-1.0× today's: a gain, not the 4.5× the hardest step needs.
- **The rounds stay near 4 a step**: after a settled solve, the push finds new pairs (round 1:
  320 of 475 continuing passes had settled, 5,018 fresh rows); by round 7, 40 passes remain, and
  they are the zones (`DAT_VDBG`, `out/meas/vdbg_sum_mprgp.txt`).

Not adopted (velocity contact is itself off by default): head 100's energy does not improve, and
the cost falls by under 2×. What it shows: the solve's stall was the per-row test on near-copy
rows, and the pass-level energy test with a CG-rate method removes most zones. Next: the rounds,
which now carry the cost (new pairs after the push), and the impact law's 5-7 % in head 100.

**The peak, not the average** (`DAT_PASS_LOG`, products a pass, head 100, 0.3 s, ~690 passes):

| | mean | p50 | p90 | p99 | max |
|---|---|---|---|---|---|
| default | 107 | 25 | 256 | 256 | 256 |
| MPRGP + pass-level test | 47 | 11 | 180 | 260 | 261 |
| the same, 64 a round, 16 rounds | 81 | 14 | 324 | 556 | 1,028 |

The mean halves, but the hardest passes still run every round to the cap, and real time is
judged by the peak step. Their trace (`DAT_MPRGP_TRACE` with the pass-level test): at 32
products 1-11 rows still close past their slack, so they are not yet feasible; they settle
after 64-256.

**One row a group of near-copies, tried** (`DAT_GROUP=c`, a measurement): offline, keeping each
group's most closing row (directions within 0.8°, 203 rows) takes the free face's condition from
6e8 to 2.9e3 (largest eigenvalue 79 → 12; `out/meas/copies.py`). Live, every other row stays
tested and joins the solve when it closes past its slack, so the answer solves the whole problem.
Worse: 3,392-5,293 zones against 923, off rows joining about 1,600 times, the peak unchanged at
264. At crash speeds rows 0.08° apart are different constraints (28 m/s tangential × 1.4e-3 rad =
4 cm/s, far past the slack), so the near-copies are needed, and once one joins, the ill-conditioned
pair is back.

So the hard passes' cost is the problem itself, not the method: a crushed region with nodes
between surfaces of both cars, many nearly parallel but distinct constraints, which every
first-order method measured needs hundreds of products for.

## A direct solve's cost, and what is left: the rounds' cycle (measured 2026-11-28)

**Lawson-Hanson on the dumped solves** (`tools/contact-phase-cost/active_set.py`, f64, the 19
dumps of head 100 including its largest; `out/meas/active_set.txt`): every one solved to
machine precision (worst closing 1e-10 m/s, worst λ·g 3e-12; one at 7e-8), its free set a basic
(independent) set of 3-70 rows of scaled condition about 2e3 (2e5 in the two hardest), with at
most 85 changes. The block form (primal-dual active set, a semismooth Newton, `PDAS=1`) fails on
the near-copies: it cycles or diverges on 12 of 19, its free sets singular.

**Clusters in parallel** (`CLUSTERS=1`): rows joined through shared nodes are independent
problems. The hardest dump has 16 clusters; the deepest needs 36 changes on a free set of 28
(of 541 rows), the next 16 and 10. Over all dumps the largest cluster needs at most 37 changes,
free sets at most 28. A 28 × 28 factor is 3 KB of workgroup memory, and a change is a few
dependent steps of size ≤ 28 (a triangular solve in one subgroup) plus the cluster's gradient:
about 3 µs a change, estimated, not measured. The hardest pass at about 110 µs, against about
600 µs for 256 iterative products, and exact.

**On the CPU** (`DAT_EXACT=1 DAT_LEVER=1`, the exact solve after APGD; head 100, 0.3 s):

| | zones | exact solves left unsettled | rounds a pass | products a pass, mean / p90 / max |
|---|---|---|---|---|
| exact + torque-free rows | 1,151 | 16 | 3.1 | 65 / 160 / 256 |
| the same + pass-level test | 1,681 | 11 | 3.2 | 49 / 142 / 256 |
| the same + monotone rows (`DAT_KEEPROWS=1`) | 1,481 | 162 | 3.7 | |
| the same, 16 rounds | 884 | 401 | 4.4 | |

The solves now settle (`DAT_VDBG`: in rounds 1-7, all but 1-3 passes' last solve settled), but
about 66 passes still reach round 7, each adding about 2.5 rows a round, nearly all re-fitted
(fresh ≈ re-linearised): the same pairs fitted again every round as their features turn within
the step, a cycle. Keeping the old rows beside the new (monotone) makes the clusters larger and
the exact solve fail more.

**Where this leaves the hard passes.** The solve has a GPU-shaped exact answer (clusters in
parallel, depth ≤ 37 changes); what remains is the rounds' termination: a linear row fitted at
one instant cannot follow a pair whose closest features turn within the step, and re-fitting it
cycles. A response whose iterations provably end needs the constraint on the true gap function
(its nonlinearity inside the solve, as barrier methods and nonlinear complementarity do), not a
re-fitted linear row.

**The cycle's cause: the torque-free normal against the true gap** (head 100, 0.3 s, exact solve
and pass-level test; `DAT_RELINWHY`): of 1,543 re-fits, 1,263 pass the row's own end separation
and fail only the true closest gap along the row's normal, 272 fail both, 8 the end alone.

| | zones | angular momentum a step | rounds a pass | products mean / p90 |
|---|---|---|---|---|
| torque-free rows (`DAT_LEVER=1`) | 1,151-1,681 | 0.4-0.6 N·m·s | 3.1-3.2 | 49-65 / 142-160 |
| torque-free, the true gap's length in the test (`DAT_RELIN_LEN=1`) | 1,975 | 0.39 | 3.4 | 59 / 211 |
| torque-free, every row re-fitted at the end (`DAT_RELIN_ALL=1`) | 4,446 | 0.57 | 3.2 | 52 / 238 |
| natural normals | 635 | 6.4 | 2.7 | 37 / 96 |
| natural normals, every row re-fitted (sequential linearisation) | 449 | 3.9 | 2.9 | 40 / 96 |
| the same, 16 rounds | 686 | 3.0 | 3.9 | 79 / 128 |

The angular-momentum bar is 2 N·m·s a step (hard rule 2), so the natural normals are out, and the
torque-free normals cycle. The conflict: a row's impulse moves positions by h·Δv from the step's
start, so its torque is the start gap g₀ × λn and only n ∥ g₀ is torque-free; but the constraint
is tested at the end, where the closest direction has turned (a node sliding at 28 m/s moves
14 mm in a step). One normal cannot be both.

**Next (a method change, measured before anything is proposed): the impulse at its impact.** A
velocity change at the impact time t moves positions by (1 − t)·h·Δv, not h·Δv, and its torque is
the gap at t × λn: torque-free with the natural normal at the impact, and a row re-fitted at the
end acts there. It changes the position update and the rounds' straight-path CCD (the path is
then x₀ → x_t → x₁), so it needs its own crossing check first.

**Torque-free by the weights, not the normal** (`DAT_LEVER=2`, `ccd_active::shift_weights`, a
measurement; Fable's design, 2026-11-28). Symplectic Euler keeps L = Σ x₀ × m v₁ exactly, so a
row's torque is its start gap g₀ × λn, and with the natural normal (∥ the gap at impact time t)
g₀ = g_t − t·h·u_rel: the force is right but acts t·h early, while the pair slides (about 7 mm at
28 m/s; about 2.9 N·m·s a step in head 100, as measured). Any row with Σw = 0 and Σ wⱼ·x0ⱼ ∥ n is
torque-free (the discrete Noether condition: SHAKE's G(qₙ)ᵀλ enforcing g(qₙ₊₁); Ryckaert 1977,
Marsden-West 2001). `DAT_LEVER=1` turns n onto g₀ (the gap then reads short by cos θ: the cycle
above). `DAT_LEVER=2` keeps the natural normal and moves the weights to the start feature's point
under the node along n (a 3 × 3 solve: x₀ − a − u·e₁ − v·e₂ = α·n, or P₂(t) − P₁(s) = α·n), the
turned normal only where that point is missing (α ≤ 0, near-singular, over 10 % outside the
feature). The error moves from the angular momentum to where on the face the impulse lands.

Head 100, 0.3 s, exact solve and pass-level test:

| | zones | angular momentum a step | crossings | paint during |
|---|---|---|---|---|
| natural normals | 449-635 | 3.9-6.4 N·m·s | 0 | 13-74 mm |
| `DAT_LEVER=1` | 1,151-1,975 | 0.4-0.6 | 0 | 0-7 mm |
| `DAT_LEVER=2` | 436 | 0.13 | 0 | 20 mm |
| `DAT_LEVER=2`, every row re-fitted (`DAT_RELIN_ALL=1`) | 1,325 | 0.012 | 0 | 0 mm |

Rounds 2.9 a pass, products a pass mean 41, p90 96, max 256. Re-fits that pass their own end test
and fail only the true gap fall from 82 % of re-fits to 32 % (722 of 2,254).

Contact's work (2 runs of 0.6 s; created energy in none):

| | default | `DAT_EXACT=1 DAT_SETTLE=sum DAT_LEVER=2` |
|---|---|---|
| ball 100 | 17 % | 5.8 / 5.8 % (zones 0) |
| side 60 | 4.6-4.7 % | 2.4 / 2.7 % (zones 0 / 16) |
| head 100 | 12.5-12.7 % | 16.4 / 12.6 % (rows −80 / −74 kJ, zones −104 / −66 kJ; 1,100 / 1,948 zones) |

The best combination measured on angular momentum and the lighter crashes; head 100's zones
return in the crush after 0.3 s, and its rows alone remove 7 % (the impact law). Next: the 0.3-0.6 s
crush's rounds, and Fable's bounded rounds (a row's direction frozen after two re-fits, then only
its bound tightened, so the rounds end).

**Bounded rounds** (`DAT_BOUNDED=1`, a measurement, with `DAT_LEVER=2`, the exact solve and the
pass-level test): a pair's row re-fitted at most twice a pass, then its direction frozen and only
its bound tightened, b ← max(min(b/2, b − deficit/(h·κ)), 0), never below 0 (a row may stop
closing, never push apart), and a pair still failing at b = 0 runs the rounds out to the zones.
Head 100, 0.3 s: 877 zones at 8 rounds and 549 at 16, against 436 without; angular momentum
0.04-0.19 N·m·s a step; 0 crossings; products a pass mean 41, p90 96. Over 0.6 s: 1,111 zones.
Not a gain: freezing a row's direction ends the cycle but does not resolve the pair, which still
ends in a zone. (Zone counts in head 100 swing by about 2× between runs of nearby settings: one
run does not rank two variants closer than that.)

**Do the cars back apart with the new switches, and offset?** (`continuous_backs_apart`, a new
guard `backs_apart_offset_velocity_contact`: 60 + 60 km/h, the second car 0.9 m to the side.)

| | head-on 100 + 100 | offset 60 + 60, 0.9 m |
|---|---|---|
| velocity contact | 20.8 m apart, 17.0 m/s | 11.9 m, 9.7 m/s |
| + exact solve, pass-level test, `DAT_LEVER=2` | 15.8 m, 9.8 m/s | 8.0 m, B 4.4 m past A and 6.7 m aside |
| + MPRGP | 21.0 m, 15.7 m/s | |

With the new switches the offset crash deflected the cars past each other, so full reverse
brought them back toward each other (−1.0 m/s along the centre line). The guard now asserts the
centres' distance alone: two touching sedans (4.7 m long) are at most about 4.7 m apart, so past
6 m they are free, whichever way they move. The exact solve's run took 221 s of CPU against 35 s.

**The exact cluster solve on the GPU, measured** (`engine-webgpu --example contact_cluster_cost`,
Metal, M3 Max, one workgroup of 256, head 100's largest dumped solve: 661 rows on 239 nodes, 36
changes, the free set's factor up to 32 rows). Each change: the product over the rows (scatter,
nodes, gather), a workgroup argmin of the most closing bound row, then in the first subgroup by
register shuffles the factor grown by one row and the free equations solved forward and back,
the impulses published. Synthetic numbers, the real work and dependencies.

| | per change | the hardest pass (36 changes) |
|---|---|---|
| all of it | 14.8 µs (14.6 with the factor in registers) | 533 µs |
| the product, argmin and publishing alone (`MODE=1`) | 2.4 µs | 87 µs |
| 100 dependent shuffles in the subgroup, beside them (`MODE=3`) | 6.4 µs | |
| 100 dependent multiply-adds, beside them (`MODE=4`) | 4.9 µs | |

So the estimate of about 3 µs a change (110 µs a pass) was wrong by 5×: the factor's triangular
solves are about 53 dependent steps a change, and on a lone workgroup a dependent multiply-add
costs about 24 ns and a dependent shuffle about 39 ns (inside the loop: about 10× an ALU's
latency, which suggests the GPU clocks low for one small workgroup; not confirmed). The hardest
pass at 533 µs is no better than the iterative solve's 256 products (about 590 µs). What the
direct solve needs to pay off is no long dependent chain: the free set's inverse kept explicitly
(a change is then a matrix-vector product and a rank-one update, parallel over 32 × 32 entries),
or several independent changes at once (the clusters, which here are solved one after another).

**The explicit inverse, and many crashes at once** (the same kernel, `INV=1`, `GROUPS=n`):

| | per change | the hardest pass |
|---|---|---|
| factor, triangular solves (above) | 14.7 µs | 531 µs |
| the same, 40 workgroups at once (`GROUPS=40`, one a core) | 14.7 µs | 531 µs |
| explicit inverse: H·a, rank-one update, H·c, all threads | 10.1 µs | 363 µs |
| the inverse's skeleton alone, its arithmetic skipped (`SKIP=7`) | 7.8 µs | 282 µs |
| the product, argmin and publishing alone | 2.4-3.1 µs | 87-113 µs |

- 40 workgroups take the time of one: a lone workgroup is not clocked low, the latencies are
  real, and 40 crashes' clusters solve in parallel for the price of one. That is throughput, not
  the hardest pass's latency.
- The explicit inverse removes the long dependent chains (14.7 → 10.1 µs a change), but each
  barrier-separated phase with its reads costs about 1-1.5 µs on this GPU, and a change needs
  four or five of them: the skeleton alone is 7.8 µs.
- So on the M3 Max the direct solve's hardest pass is about 280-360 µs against the iterative
  solve's about 590 µs: 1.6-2× better, exact, and still 3.5-4.5× over the about 80 µs a step that
  real time with the beams leaves contact at the hardest step. Fewer changes a pass (several
  independent rows added together, as the clusters are) is the remaining lever; each change's
  phases are already few.

**Several rows a change** (`active_set.py`, `BATCH=1`): each change frees every violated bound row
that shares no node with a row already chosen in it, most violated first; removals as before.
Over the 15 dumps run: the hardest two take 15 and 18 changes (85 one at a time, 36-37 in their
deepest cluster), the others 1-16; every answer exact (worst closing 1e-10 m/s, one 7e-8; λ·g
≤ 3e-7). A change then adds up to about ten rows: a rank-k update of the inverse with a k × k
Schur complement. At the measured skeleton (7.8 µs a change) the hardest pass would be about
140 µs, and with the k × k solve about 140-220 µs (an estimate from the measured parts, not
measured): 2.7-4× under the iterative solve, still about 2-3× over the about 80 µs the hardest
step leaves contact. Next: measure the batched kernel, then the phases' fixed cost (about 1-1.5 µs
a barrier-separated phase with reads on the M3 Max), which is now what sets the floor.

## Torn sheet keeps the sides that hold (2026-12-30)

**Seen.** In the Kit rally car's 100 km/h head-on the ripped hoods lay through each other. When a
beam along one side of a collision triangle broke, or its break group went, the triangle left the
contact with all three sides. Metal that was still whole stopped colliding.

**Rule.** The triangle's face still goes. Each side whose own beam holds stays a colliding edge,
and its two nodes stay on the surface. A side whose beam broke is open. The side was an edge of
the live triangle one step before, so nothing lies across it when it is listed: no side is
guessed, nothing is pushed out, and no face is put back over a hole. `ExplicitBeams::torn_strips`
on the CPU, `ccStrip` in `explicit_beams_split_cc.slang` on the GPU, with no new buffer.

**Known answers.** `dat_torn_tests` drops a strip on each side of a torn triangle. At a side that
holds, two equal masses at 5 m/s must both leave at 2.5 m/s, and contact must remove 12.5 J. At
the broken side the strip must pass at 5 m/s. Without the rule both pass. The GPU's
`continuous_torn_sheet_keeps_its_whole_sides` runs five such cases beside the CPU (within
5.4e-10 m).

**Two rally cars head on, 1.3 s, velocity contact on the CPU.** The deepest strip of one car
through a triangle of the other, sampled:

| triangle of the other car | 100 km/h before | after | 56 km/h before | after |
|---|---|---|---|---|
| whole | 15.2 cm | **0** | 16.5 cm | **0** |
| torn, two sides hold | 37.6 cm | 6.0 cm | 4.4 cm | 1.2 cm |
| torn, one side holds | 29.7 cm | 13.5 cm | 16.4 cm | **0** |
| torn, no side holds | 9.1 cm | 15.4 cm | 0 | 0 |

What is left at 100 km/h goes through real holes. `examples/torn_faces.rs` prints this table.

**Ten crashes.** Half wall 56, T-bone 56, pole 32, a rigid wall at 64 and the wall at 40 and 56 km/h
are the same to the last bit. The wall at 100 and 190 km/h and both head-ons change. The strips add
contacts: the 56 km/h head-on's median step went from 2.4 to 5.2 ms on one CPU core and the 100 km/h
one's from 3.3 to 3.5 ms (four cores busy, so only the ratio counts).

**A crossing this found, also in contact without the rule.** In one start of eight at 100 km/h a
hood node went 4 mm through the other hood. The sweep saw it. The pair's contact row had been
fitted again at the end of the step, on the far side, so its direction had turned round and it
counted the node as 4 mm clear. Strict mode already refused a row whose pair crosses on the way.
Every mode does now (`sweep_passes`, test `a_row_turned_round_by_a_crossing_does_not_pass_it`).
Eight starts each at 100 and 56 km/h: 0 crossings during the crash and 0 after 1 s in reverse.

**The wrecks hooked together (fixed 2026-12-31).** After 1 s in full reverse the cars had parted by
over 1 m in 2 of 8 starts at 100 km/h and 6 of 8 at 56 km/h. `examples/hooked.rs` lists the contacts
that hold a pair. The other car's frame sat inside the engine, behind its front faces. The engine's
hull lay within 2 mm of other parts at rest, and the generator then left those faces out without a
word. So a solid block was an open box. Rule C11 now checks that every solid is closed, and
`contact_skin/solid.rs` makes the hull smaller, about the same mass, centre and inertia, until it
fits. Bent metal may still hold two cars together; an open engine may not.

| parted by 1 m or more after 1 s in reverse | before | after |
|---|---|---|
| 56 km/h each | 6 of 8 | 8 of 8 |
| 90 km/h each | 4 of 8 | 7 of 8 |
| 100 km/h each | 2 of 8 | 8 of 8 |
| 110 km/h each | 3 of 8 | 6 of 8 |

The three that still hook hold by a tyre's strip faces or a bumper cover. All 32 runs have 0 crossings.

**Two crossings this found in velocity contact.** Both were there before; the closed engine met them.

- *Two edges along each other.* Rounds that do not settle a pair move it as one rigid body
  (Bridson's impact zone). Two bonnet edges half a millimetre apart, 1° from parallel, are nearly a
  line, and what is left of their speeds spins them about it at over a radian a step. Such a zone was
  not moved and not counted, so the edges passed. It now moves as the free rigid body it is, with
  momentum, spin and energy those of the projection (`turning_zone`). One that cannot be moved is
  counted as unresolved.
- *A node on a large flat plate.* Nearer than the gap contact keeps, a step from 0.05 mm on one
  side to 0.05 mm on the other was not seen as a hit, since only strict contact tested for the
  change of side. Velocity contact now does too.
  In the slow press a cover node had gone 113 mm past the plate.

Both have a test that fails without its fix. Strict contact, the default position response and the
GPU are unchanged.

**Which way a touching pair pushes (tried, not kept).** Metal pressed for hundreds of steps ends 0.3 µm apart, a few
roundings of a position. The vector between the closest points then points anywhere, and the slow press's plate went
through the car. Pushing such a pair along the features' own normal cured it before velocity contact took strict
contact's laws. With those laws the press crosses nothing without the change, so it is not in. The cause was the test's
rig: it set the plate's speed anew every step, past any contact. It now pushes the plate with a force.

**Hooked pairs.** A pair that bent metal holds is allowed, one that contact holds is not. `velocity_contact_shifts`
tells them apart: cars still together after a second in reverse are pulled apart with a force that grows to 90 kN, a
heavy recovery winch. At 60 km/h and 0.9 m offset, 1 of 12 starts hooks: a bumper beam behind the other car's radiator
support, which starts to give at 27 kN and is free at 90, with 0 crossings and no energy added.

**Open.** A strip can pass through a hole. A broken side has no lip of its own beyond its two
nodes. The GPU has only the position response, so the crossing fix is for the CPU's velocity
contact.
