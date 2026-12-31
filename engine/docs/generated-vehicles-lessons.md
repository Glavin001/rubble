# Generated vehicles: lessons, conclusions and decisions

A reference so this research never has to be repeated. It records what we learned building crash physics for generated vehicles between 2026-11-07 and 2026-11-12: what was measured, what was concluded, what was decided, and what's still open. Add to it; don't rewrite history. Each entry says whether it is a **Fact** (from code or docs), a **Measurement**, a **Decision** (the user's) or a **Hypothesis**.

**Where the detail lives:**

| Topic | Document or branch |
|---|---|
| How Rubble vehicles work (the model) | [deformable-vehicles.md](deformable-vehicles.md) |
| The pipeline, how to run it, results tables | [generated-vehicles.md](generated-vehicles.md) |
| BeamNG cars measured (five cars, per-part bands) | [beamng-authoring-census.md](beamng-authoring-census.md) |
| BeamNG structure study: sourced guidance, five cars measured, glossary, and the Step 2d body specification (§10) | [beamng-structure-study.md](beamng-structure-study.md) |
| Real crash targets (NHTSA, FMVSS) | [crash-reference-targets.md](crash-reference-targets.md) |
| Known bugs (B1–B3, S1, S2, F1, F7…) | [handoff/known-bugs.md](handoff/known-bugs.md) |
| Soft bodies in the rigid World (the engine side) | [handoff/soft-rigid-world.md](handoff/soft-rigid-world.md) |
| The current plan | `~/.claude/plans/dazzling-honking-iverson.md` (local) |
| Raw measurements (not in git) | `~/Development/rubble-artifacts/{sedan-stiffness,vehicle-gen-physics,solid-parts,etk-strength,ring-phase-through}/` |

**Branches** (as of 2026-11-12; none merged):
- `feat/soft-rigid-world`: PR #105, the base.
- `feat/vehicle-gen-physics`: the rigger.
- `fix/c2c-interpenetration`: the closed collision skin.
- `feat/sedan-stiff`: the BeamNG-style closures.
- `feat/solid-parts`: solid visual parts.
- `diag/sedan-stiffness`, `diag/ring-phase-through`: probes.

---

## 1. Principles (Decisions, 2026-11-12)

1. **One definition, everything derived.** A part is described once in code: shape, section, gauge, material, joints. From that come its visual solid, nodes, masses, beams, joints, collision skin and skin binding. Visuals and physics can't drift apart.
2. **Parts are closed solids** (outer, edges, inner). Each must look and behave right on its own (parts lab: drop, throw, shoot), and better assembled.
3. **A real body structure.** A unibody and mechanical parts as visible solids, with physics one-to-one on them. No hidden invented structure.
4. **Nothing faked.** Real masses and real yield and break forces; nothing unbreakable by decree. The proof is a slow press between plates until the car is flat.
5. **Stiffness at BeamNG (ETK) level,** measured side by side. Nothing that resembles jello. The step is fixed at 2 kHz.
6. **Wheels:** keep the fast raycast wheel and suspension, for scale. Hubs, arms, mounts, rim and hub cap are real, breakable parts. A crushed body moves the wheel.
7. **Glass:** collisions break it, but only visually for now.
8. **Interior parts** have breakable mounts.
9. **Evidence first.** "Looks wrong" is a hypothesis. Fix authoring, never the solver, to suit one car (`physics-evidence-first` skill).
10. **Prove one car end to end** (the Rust generator's sedan). The other designs reuse the parametric rigger.

## 2. The stiffness law at a fixed step (Fact)

For a member with modulus E, density ρ and node spacing L:
- wave speed c = √(E/ρ);
- node mass m = ρAL;
- beam stiffness k = EA/L;
- yield force F = σ_y·A.

The explicit step is stable only while ω·h ≲ 2, and ω ≈ 2c/L. That gives **L ≥ c·h**.

- **At h = 0.5 ms, real steel (c ≈ 5,000 m/s) would need 2.5 m beams.** Every 2 kHz node–beam engine runs softened steel. Our skins carry about 160 m/s.
- **Per node:** k ≲ m·(2/h)²/n, with n spring ends on the node. **Heavier nodes allow stiffer beams.**
- **What can stay real** at any spacing: mass, yield force, break force.
- **What cannot:** wave speed, and so stiffness. Record it as one explicit softening factor per part.
- **Bending stiffness** comes from depth: inner nodes a distance d behind the skin give about k·d².
- **Multi-rate stepping** (finer regions at 4–8 kHz, soft or idle regions at 0.5–1 kHz) would remove the conflict. **Decision: not now; assume 2 kHz.**

## 3. Why a generated car was jello (Measurement, `diag/sedan-stiffness`)

Sedan v2 against the ETK, CPU reference:

| | Sedan v2 | ETK |
|---|---|---|
| Nodes: body / door / hood | 346 / 47 / 48 | 124 / 13 / 23 |
| Node mass (kg): body / door / hood | 1.6 / 0.5 / 0.28 | 4.0 / 1.7 / 1.5 |
| Closure stiffness left by the stability pass | 35–56 % | not cut |
| SUPPORT share | 1.9 % | 7.1 % |
| First modes (Hz): door / hood / lid | 7.8 / 8.0 / 7.8 | 34.9 / 12.5 / 27.0 |
| Kerb wobble, body (mm) | 0.87 | 0.09 |
| Settle (s) | 1.4–2.9 | 0–0.6 |

Real lids measure 17.7–41.5 Hz.

**Conclusions:**
- **More nodes made the car softer, not more detailed.** Light nodes force the stability pass to strip stiffness. It even stripped the door inner frame that was meant to give depth.
- **Seals and stops (SUPPORT) are the main out-of-plane restraint of closures.** Counted as two-way, they'd move closure modes from 5–8 Hz to 21–31 Hz.
- **Low modes ring for seconds** at BeamNG's damping ratios. The ETK's same ratios die quickly because its modes are 2–5× higher.
- **A long visual binding reach amplifies body wobble 2–3× on screen.**
- **Detail belongs in the skinned mesh,** not in node count.

**After rebuilding the closures in BeamNG style** (`feat/sedan-stiff`: door 17 nodes at about 1.1 kg, hood 24, lid 18; seals; 3×3 hinges):

| | Before | After | ETK |
|---|---|---|---|
| Closure stiffness kept | 35–56 % | 79–92 % | — |
| Door mode (Hz) | 7.8 | 15–16 | 35 |
| Body wobble (mm) | 0.87 | 0.41 | 0.09 |
| Settle (s) | 1.4–2.9 | 0.7–1.4 | 0–0.6 |

**Not at ETK level.** The body lattice is unchanged (346 light nodes, 28 % of its stiffness stripped), SUPPORT is at 5.6 %, and the hood and fenders lack depth.

**Conclusion:** rebuild the body at about 130 heavy nodes on real members, with internal stops. That is the same work as principle 3.

**Practical findings:**
- A 13-node door failed the static door test (7.7 kN), so a door needs a closed box: 17 nodes with an inner panel.
- Four near-parallel hinge beams let a door swing on its latch; use 3×3.
- One under-braced node (`rrh0`, 3.8 Hz) moved 30 mm at rest.
- Use `sedan_stiffness MODE_NODES=1` to find such nodes.

## 4. Collision lessons

- **(Decision) The engine owns "solids never interpenetrate"; authoring owns a closed collision skin.** Node spacing sets how a car deforms, never what it touches. Density can't fix slip-through: there is no smallest obstacle, every node costs at 2 kHz, and lighter nodes mean softer cars.
- **(Measurement) The head-on pass-through was mostly authoring.**
  - **How bad:** 23 % of the frontal area had no collision triangle. 32 % had its first triangle more than 0.6 m behind the visible surface. 224 of 264 node entries came through holes.
  - **Causes in the skin builder:**
    - inner nodes were used for the skin;
    - a tilt test checked one render triangle, which sat on a fold;
    - quads got one triangle or none;
    - there was no node row at the grille;
    - patches stopped short of seams;
    - wheels had no geometry.
  - **Fix** (`fix/c2c-interpenetration`):
    - skin from surface nodes only;
    - averaged normals;
    - both triangles per quad;
    - seam bridges;
    - a grille row;
    - wheel cones.
  - **Result:** overlap 1,256 L → 98 L.
  - **The lint had missed it,** because its coverage rule ignored front and rear faces. **Check every face.**
- **(Measurement) Seam bridges must not die with one bolt.** Tying each to its nearest bolt killed 19 bridges when a single bolt broke.
  - **Open:** a triangle should die only when its part has really separated. That needs more than one break group per triangle.
- **(Measurement) Light contact-only nodes plus surface contact can blow up.** Pole-lane nodes of 0.15 kg, used as triangle corners, injected 3.7e29 J in the side-pole test (known-bugs S1). Generated cars use no lanes.
- **(Measurement) Remaining engine-side gaps:**
  - vehicle contact is node against triangle only (about 30 node entries per car came through a live triangle, and edges cross);
  - raycast tyres have no collision shape (the outer 8 cm overlaps);
  - contact against moving World bodies has no penetration push-back (B1: bricks sink 25 cm).

  Each is the user's decision.
- **(Measurement) Surface contact** (triangles and edges against shapes):
  - a static brick stays fully out (0.000 against 21 cm);
  - cost is 0.20 ms a step for one car;
  - it's expensive with many cars (32-car town: 37 ms against 17);
  - it isn't enough against moving bodies until B1 is fixed.

## 5. Nose lift in the head-on (Measurement; known-bugs S2)

- **Symptom:** after the collision skin was closed, both noses rose (front hubs 0.27 → 0.93 m). Real head-ons pitch nose-down.
- **Not the cause:** hoods ramping on each other (vertical contact impulse under 0.6 of 20 kN·s).
- **Cause:**
  - 65 % of the contact impulse entered above 0.6 m, against a centre of mass at 0.57 m;
  - the hood and fenders carried about half the load, and a hood beam yielded at about 10 kN against a rail beam's 2.8 kN;
  - the front structure rotated nose-up about the strut towers;
  - the floor struck the ground, and the ground threw the car up.
- **Reduced to 0.46 m** by making the rails and crash cans stronger (×4) and the upper band weaker. On that lattice, further adjustment trades against overlap.
- **Conclusion:** the frontal load path (bumper beam → crash boxes → rails, at bumper height) must be real geometry, stronger than the hood and fender band. This is part of the body rebuild.
- **Hypothesis:** the remainder may need edge contact between cars.

## 6. Solid visual parts (Measurement, `feat/solid-parts`)

- **Method that works:** inner face on the skin's own topology (one inner vertex per skin vertex) pushed back by a depth field, plus edge walls round every border. All 36 solid parts close; 439k triangles; 352 ms build in wasm.
- **Lessons:**
  - **Smooth the depth field.** Sampling it per vertex on 20 mm cells stair-steps diagonal ribs. Smooth it on the mesh and limit its slope.
  - **Wall rows can't all scale together.** Where a wall is shallow or turns tightly, drop rows down to a plain wall.
  - **Pillars and roof rails** need a channel section: deep jamb walls with a shallow face between. Offsetting thin rows along one direction made pillar walls lean through the doors.
  - **Corner clearances.** Glass and lens slabs need their own clearance at tight corners, because rebates shrink there.
  - **Some defects were in the sheet skin already** (the lens crease at the nose corner, the rear door-card fold). Fix those at the source, not in the solid.
  - **Don't feed solids' bare outer skins to the rigger untested.** A hood node drifted 16 mm. Until the rigger reads the outer tag, it uses the sheet build as its model.
- **Open:** 2,149 triangles past 6:1 (target about 600); glass against rebate at corners; the sail tip; grille plates.
- **Process lesson:** inspect every rendered still. Twice, half were left unread.

## 7. What a BeamNG car has that ours lacked (Fact; the ETK's model files, read as data)

- **A modelled unibody:** floor pan, tunnel, firewall, engine bay, strut towers, inner arches, sills, jambs.
- **Separate mechanical parts,** each also its own JBeam part: subframes front and rear, upper and lower arms, hubs, shocks, steering rack, strut brace, engine, transmission, driveshaft, differential, exhaust, radiator, fuel tank, seat rails.
- **The ETK's JBeam part files** number about 33: body, doors, hood, trunk, fenders, bumpers, glass, lights, interior, engine, engine mounts, transmission, differential, exhaust, fuel tank, radiator, suspension F/R, brakes, and more.

Our first sedan was an outer shell with panels and placeholder boxes; its structure existed only as invisible nodes. See principle 3.

## 8. BeamNG against Rigs of Rods, and what "matching BeamNG" can mean (Fact / Measurement)

- **Same family, different solver.** JBeam content is tuned for BeamNG's closed solver. A JBeam car converted to `.truck` broke at rest in Rigs of Rods.
- **Equivalence to BeamNG can't be proven without recording BeamNG itself.** Our baseline is the public documentation plus measured properties of the best cars, judged in our harness against real crash data.
- **The ETK in our solver** (56 km/h wall): 0.55 m crush, 67–70 g, restitution 0.37, residual 233 mm. That's stiffer and springier than NHTSA sedans (0.62–0.75 m, 34–47 g, 0.13–0.20), because four front subframe mounts stay elastic in its data. BeamNG cars are tuned to look right, not derived from materials. That's a weakness we can beat.
- **Loose 25 kg bricks peak at about 100 kN.** The ETK's front yields near 600 kN, so it barely crumples through a brick wall. The coupling was correct.

## 9. Driving and drag (Measurement)

- **Per-node drag (the Rigs of Rods rule, 0.05·|v|·v on every node) scales with node count.** A 987-node car gets 127× real drag and tops out at 41 km/h. Generated cars use triangle aero sized to the design's C_d (0.30); the sedan reaches 213 km/h.
- **The soft car's raycast wheels** are the rigid vehicle model applied as forces on hub nodes inside the 2 kHz step. In the World their rays also see rigid bodies and other cars and push back on them (F7, fixed 2026-11-18: `wheels_hit_bodies`).
- **Camera jitter** on the drive page is suspected to come from readback pacing, not physics (body shake 0.15–0.25 mm).

## 10. Process lessons

- **Rest fidelity first.** A generated car must sit within 1 mm / 1° of its art model, parked, before crash numbers mean anything.
- **Lint with a synthetic failing car per hard rule.** A rule without a failing test will miss things; the coverage rule did.
- **Stop and report when a bar isn't met.** Don't render clips of a car that fails its exit criteria.
- **One agent per set of files.** Queue work that touches the same rigger or generator files; parallel agents only on disjoint files.
- **Agents run out of context on large geometry tasks.** Give ordered, separately committed items, and require a push after each.
- **Clips so far are CPU reference renders (Blender),** not the web page. Say so.
- **GPU, Chrome and determinism lessons** are in [handoff/soft-rigid-world.md](handoff/soft-rigid-world.md) and the skills in `.cursor/skills/`.

## 11. Open questions and next steps (2026-11-12)

1. **The BeamNG structure study** (public docs plus five cars), leading to the body specification.
2. **Body-in-white and mechanical parts** in the generator, with the body lattice (about 130 heavy nodes) placed on them. Aim: ETK-level stiffness and a real frontal load path.
3. **Binding:** both faces of a solid part to one node set, with thickness and poke-through metrics. An optional crumple-detail visual layer, off until judged from stills.
4. **Parts lab** (each part alone), then the press test (nothing faked).
5. **The generated sedan in the web demos;** then one PR. PR #105 merges first (the user's go-ahead).
6. **Engine decisions pending:**
   - B1 penetration response;
   - edge contact between cars;
   - a tyre collision shape;
   - S1;
   - surface contact as the default;
   - the stiffness row cap (BeamNG content runs at rows 1.1–4; ours is capped at 1.0).

## 12. The body rebuilt from definitions: first findings (2026-11-13, `feat/sedan-body`)

State and tables: [generated-vehicles.md](generated-vehicles.md), "Body structure and mechanical parts". The definitions and the shell's lattice exist and are tested. The rigger does not use them yet, so there is no stiffness or crash measurement of the new body.

- **(Fact) There is no room for a second pillar or roof-rail box.** At the roof rail the shell's solid is already 30 mm deep, the headliner sits 40 mm under the skin, and the door frame closes beside it. The upper A-pillars, C-pillars, roof rails, headers and bow are that section; their nodes sit inside it. Redrawing the shell's own walls as channel sections (section 6) is still open.
- **(Fact) The floor pan's skin is the shell's.** Its solid has an end wall 30 mm high at each door line. Members on the pan stop inside those walls; the heel kick stands on the rear one.
- **(Measurement) A wheel-well liner with a small centre hole blocks every arm.** The inner wall's opening was 0.55 r (0.206 m). Arm legs from the rail's stations cross that wall at 0.21–0.22 m. The solid build opens it to 0.74 r.
- **(Measurement) The rear rail has to arch over the half-shaft.** With the floor step where the bench allowed, the rail cut the shaft. The step moved 3 cm forward and the rail rises with it in upright sections.
- **(Measurement) Inner bumper ribs reach 71 mm behind the rear skin.** The rear impact beam sits 80–130 mm in, and the rails stop behind it.
- **(Measurement) A k-nearest lattice leaves roofs and pillar middles flat.** After bracing each node to ten neighbours, the roof bow's centre had a direction spread of 0.003 and four nodes were in no tetrahedron. Each flat node needs a fourth corner along its weakest axis, and the study's six long cabin braces are exactly enough on the reference car when the flattest nodes take them first.
- **(Measurement) The zone table's springs sit under the node budget in the cabin and tail.** With the table's values the median Σk/m was 5.5e6 s⁻² and the shell's ω·h 1.64. Letting each beam rise to the budget (8.5e6 per node, at most 7e6 N/m per beam) gives a median of 8.5e6 and ω·h 1.73 for the shell alone, with no global softening needed.
- **(Fact) Where the stiffness cap is.** `Car::assign_springs` (`engine-softbody/src/authoring/gen2/build.rs`) has two limits. The row cap is `row_cap()` × `ROW_BOUND` (line 252: `GEN2_ROW`, default 3.0; `ROW_BOUND` 4.8). The whole-car limit is `OMEGA_H` 1.85 (line 282), enforced by power iteration that softens the beams carrying the top mode by 3 % a round. On this branch the row cap is 3.0, not 1.0, so the binding limit is the whole-car 1.85. A row of 1.0 is Σ(h²k + 2hc)(1/m + 1/√(m·m′)) = 4.8, which for equal masses and no damping is Σk/m = 9.6e6.
- **(Measurement) The front's load path by height depends on the band's edge.** Rule 13's low band ends at 0.45 m, the ETK's rail and engine height. With rails centred at 0.47 m half of each rail counted as middle band (39 % low for the shell alone). With rails at 0.44 m and the mechanical parts counted, the reference car is at 59 % low and 2 % high. The short preset is at 52 %.
  - **Open (the user's decision):** whether the band should follow the car's own centre of mass.
- **(Measurement) The merged base fails one existing test.** With the solid parts and the census rigger together, `gen3_rig`'s wall test gives stretch p99 1.64 against 1.6 (`VG_SHEET=1`: passes). Each branch passed alone. It is the binding of the solids' walls (plan step 2b), not the structure.
- **Process:** zsh expands `$M:u` as a modifier. Write `${M}:view` when a shot list is a shell variable.

## 13. The new body crashed, against the ETK (2026-11-13, `feat/sedan-body`)

Tables: [generated-vehicles.md](generated-vehicles.md), "Crash character and the frontal crashes against the ETK".

- **(Decision, the user's) The primary bar is the ETK's look and feel; the real crash bands are the guard.** The crash character is one setting, `Physics.crash`, with presets `beamng_feel` (default) and `real_crash`.
- **(Measurement) The sedan as defined is nearer NHTSA's wall bands than the ETK is,** and crushes 15–20 % deeper than the ETK with 40–70 % more residual crush. Front members at 1.8 times their defined crush force, towers and cabin at 1.5 and panels at twice the census yield strain bring the three frontal scenes within 25–60 mm of the ETK's dynamic crush.
- **(Measurement) Part of an "over-crush" seen on the page was the contact mode.** With node contact only, a 40 % barrier's edge passes between nodes and the offset's cabin travel is 900 mm against 720 mm with surface contact. Generated cars have a closed collision skin; the page turns surface contact on for them.
- **(Measurement) Measure intrusion in the cabin's own frame.** An offset hit turns the car about 7°; against the rear floor's centre that reads as 85 mm of "intrusion" on the struck side and −60 mm on the other. `sedan_frontal` fits the rear floor's nodes rigidly first.
- **(Measurement) A side impact needs a carrier.** A car launched sideways on raycast wheels is stopped by its tyres' lateral grip before the pole.
- **(Measurement) Mass a part by its geometry.** A 136 mm centre cap at a full wheel cover's 0.6 kg broke its own clips in every frontal crash, at the far wheels too.
- **(Measurement) An occupant's mass belongs where the belt takes it.** A quarter of the driver on each top corner of the seat's back folded the back 240 mm forward in the wall.
- **(Measurement) "The exhaust's skin" was not the parked normal's fault.** Print the worst mesh (`GEN3_WORST=1`) before fixing: it is a hub cap following the wheel's frame nodes.
- **(Measurement) A stronger front breaks the fenders' bolts.** Both front bolt groups break in the full wall at `beamng_feel`; none did as defined. Hardware has to be checked whenever the character changes.
- **(Fact) The page's beam count is the solver's records:** 3,467 JBeam beams + 2 aero records per collision triangle (726) + 2 per torsion bar (24) + 7 couplers + 4 raycast-wheel ties = 4,228.
- **Process:** a web build reads the sources while it runs; do not edit Rust until its host and wasm compiles have finished. Never use the shared Browser pane while the user tests; `engine/crates/engine-webgpu/page-shot.mjs` opens a URL headless.

## 14. The car that flew apart: energy bombs (2026-11-13, `feat/sedan-body`)

Record: [handoff/known-bugs.md](handoff/known-bugs.md) S3; spec §39.6; `examples/sidepole_sweep`, `examples/spin_probe`; `tests/sedan_energy.rs`, `tests/centred_damping_objective.rs`.

- **(Measurement) Two causes, found with the energy ledger on the CPU reference.** The page's reports (side pole 186 km/h, a 31 m drop at 189 km/h, a 42° wall at 106 km/h, a 25 km/h bump in the yard) all reproduce: 20 of 59 runs of the scene matrix diverge on the 32cbc954 export.
- **(Fact) A BOUNDED beam's limit spring acts on its whole extension.** A "gapped stop" written as a bounded beam with no base spring is a force wall where it engages (2e6 N/m × 0.34 m over a 2 cm zone) and a tether at its long bound: 100 lengths is 55 m, and a torn-off wheel gets there in 0.7 s. Write a stop as a push-only spring whose rest length is the length it engages at (SUPPORT, `beamPrecompression` = that share), inside the step's bound, that lets go when stretched.
- **(Measurement) The solver's centred damping added energy to anything that spins** (a hub cap: 3.75 J to 1,800 J in 0.75 s). Its correction read a turning beam as shortening. The objective form fixes it. Since 2026-11-13 the GPU kernels carry it too (bit for bit with the CPU reference, per-vehicle frame, contact groups and wide passes) and it is on by default (`ExplicitBeamsSettings::centred_objective`; spec §39.6 "The kernels"), so the page no longer needs it switched on; `centred_objective = false` gives the old form for comparison.
- **(Measurement) With both, 82 runs never exceed their starting energy** (walls ±20/42/60° at 56/106/150 km/h, side poles 32-320 km/h at two places, drops 5/15/31 m at 0/100/189 km/h, surface contact on and off). What is left are single-step rises of the discrete energy, in the beams: 0.3-4 kJ where an engine mount's bound is crossed in one step (the lint's `bound_wall` gives 1.3 kJ a beam), and up to 28 kJ at 320 km/h on a 0.47 kg body edge node (`ebody13`): the light edge nodes on soft ties that the jello work removes.
- **(Decision, the user's) Catch the class in the lint,** statically (`bound_wall`, `tether`) and dynamically (tear every part off, fling and spin it; the ledger never rises).
- **(Measurement) A hub cap leaves at a 25 km/h bump onto its wheel** (9 clips of 600 N a beam, the study's value). Not changed: open whether real clip retention holds at that load.
- **Process:** write the test from the physical invariant first and commit it failing. Set energy bounds against the plain step on the same body: single precision alone moves an undamped body's energy by 0.3 % a second.

## 15. Jello and collisions inside one car (2026-11-13, `feat/sedan-body`)

Tables: [generated-vehicles.md](generated-vehicles.md), "Jello against the ETK, and parts that collide inside one car".

- **(Measurement) Ask each mode which springs hold it.** `sedan_stiffness` with `MODE_BEAMS=1` prints a mode's strain energy by spring, `MODE_NODES=1` its shape. The doors' softness was one spring: the latch's coupler (55 % of the energy), not the door's lattice.
- **(Fact) A coupler is as stiff as its nodes are heavy.** `coupler_rates`: k = 0.16·μ/h², ω·h 0.4 on the reduced mass. A latch on two light tag nodes is a soft spring. Give the latch and striker nodes their hardware's mass, the striker's from the member it stands on.
- **(Measurement) "Nearest n" breaks symmetry by rounding.** A hub cap's nine clips took one of two equally near frame nodes per corner; two corners shared one and the cap was a pendulum (2–22 Hz, a different value per wheel, never at rest). A mount's beams are chosen by a rule that is the same on every wheel, or all of them are taken.
- **(Measurement) The order hardware is built in is a rule.** Seals made before bolts took the bolts' pairs (`has_beam`): a fender leg hung on a push-only beam.
- **(Measurement) A node whose ties lie in one plane swings across it, whatever their stiffness.** Check the spread before making the node, not after (`EDGE_SPREAD`).
- **(Measurement) A tie sized by a sheet rule on a light node is stripped by the stability pass.** Size it by the node's budget.
- **(Measurement) Removing the body's edge nodes removes its collision skin's corners** (126 triangles; coverage p99 0.16 → 0.25 m). A stiffness fix has to be checked against the lint, not only the modes.
- **(Measurement) The kerb gap to the ETK is input and mounting, not panel stiffness.** Panels ripple a third as much about their own fit as about the body's; the body's worst nodes are the strut towers, loaded through a rigid strut link where the ETK has its spring.
- **(Measurement) A scene has to drive the door into its opening to show a door passing through the cabin.** A pole to the ground and a ram over the sill both push the sill and pillar through the door's stops, and the seat moves with the floor. A second car into the door at 50 km/h showed it: the sill's top edge and the A-pillar through the door's triangles.
- **(Fact) Self-collision is node against triangle, and a pair inside 2 cm at spawn never collides.** Give every solid faces on its own nodes (hulls for seats, panel, engine, tank; boxes for doors; faces for the sills, floor, tunnel and firewall) and make its nodes contacters. Edges still cross between nodes, and neighbouring panels' edge nodes at a 5 mm shut line are excluded for good: both are the solver's, not authoring's.
- **(Measurement) Interior collisions changed the frontal crashes for the better.** With the hood landing on the engine the wall's residual crush fell from 299 / 215 to 239 / 169 mm (the ETK 228 / 192) and the pole's flipped triangles from 616 to 80.
- **(Measurement, 2026-11-15) A part's one damping value is not a damping ratio.** The parked sedan's empty passenger seat rocked on its feet at 12 Hz and decayed at 0.6/s (modal ζ 0.008, 0.07 mm still 4–5 s after spawn; at 10 s 0.004 mm: a slow decay, not a limit cycle: no beam crossed an engage point, no plasticity, no contact). Its definition gave every beam 38 N·s/m, on springs set by the node budget (2.6–3.8e6 N/m): ζ 0.006–0.03 a beam against the census 0.04. Every defined spring now takes at least [`ZETA`] on its final spring (`build::defined_damping`; stops and rubber mounts keep theirs): 1,027 of 4,251 beams, no spring changed, the seat's modal ζ 0.012 and 0.037 mm. A heavy part rocking on short mounts is still the car's least damped mode.
- **Process:** this shell (zsh) does not split `$cfg` into words: pass each value as its own variable.

## 16. Hinges that snap instead of bending (2026-11-14, `integration/lab-skin`)

Measurement: [measurements/hinge-breaks.md](measurements/hinge-breaks.md).

- **(Measurement) A break group is as weak as its weakest beam.** One beam past its strength sets off the whole group, so a hinge of nine unyielding beams (deform FLT_MAX) snapped at the first beam's 17-29 mm of stretch while the door or lid was barely bent (2-6 % plastic strain). Hardware that should bend needs a finite deform below its strength (now 0.4 × strength, the census's door band) and a bounded bend.
- **(Measurement) With a fixed spring per beam, the long beams of a mount reach their strength first,** and a beam to a crush member changes length when that zone folds whatever the panel does. Mount reach and crush members are rules (`HINGE_REACH`, `crush_member`).
- **(Fact) The solver keeps a JBeam rest length at 0.1 m or more (`MIN_REST`):** a shorter beam cannot yield in compression and breaks on its strength. Hardware beams are 0.12 m or longer.
- **(Measurement) A per-step observer finds the trigger:** `examples/hinge_breaks` (CPU reference, `CpuLab::step_observed`) names the beam past its strength, its force and stretch, and the panel's state at that step. One mountain run is one sample: compare seeds.

## 17. Dark patches and dots in a crushed car's paint (2026-11-16)

- **(Measurement) They are back faces, not z-fighting, tears or shadows.** On a heavily wrecked sedan (230 of 4,251 beams broken) the paint showed black blocks with jagged triangle edges and regular dots. The same state drawn several ways (`vehicle-lab-speckle.mjs`): the tear field is 0 there, the car's shader samples no shadow map, and every dark pixel is a back-facing paint triangle. A panel is a closed solid whose inner face sits millimetres behind its skin and follows other nodes; a crush pushes it out through the skin, and the shader drew a paint back face as a dark "inside".
- **(Decision) A closed solid has no inside to see while it is whole.** Every ray meets a front face first, so a paint back face in view is the solid turned through itself: not drawn, and the skin behind it shows. Round a tear (tear field over 0.05) the cavity is open and stays dark. Sheet-built cars (the authored sedan, imported mods) keep their dark insides.
- **(Fact) The renderer learns "closed solids" from the model, not the page:** the generator writes `_SURFACE` only on solid parts; `beamng-mod.mjs` `closedSolids()` reads it and sets `visual.closedPanels`.
- **Mixed kit meshes.** Untagged skinned models can have both sealed paint and open sheets. At load time `closed-paint.mjs` checks each connected painted region at each level of detail for balanced edges and positive volume. Only exactly coincident positions count as a seam. This sets the existing back-face flag without changing the mesh, bindings or collision geometry.
- **Reproduction.** Run `vehicle-lab-speckle.mjs` with `--variants page,before,closedBacks,noScratch` on the same frozen frame. Pink in `closedBacks` identifies the inner faces skipped on intact paint. Differences elsewhere need a separate diagnosis.
- **(Process) A picture someone saw depends on the files they ran.** The page's default run rests on its roof, lightly damaged, and shows nothing; the wreck came from a local `__mods/sedan_new` whose body JBeam was two days older than the generator's. Check the mod folder a checkout links to before trying to reproduce.

## 18. Adding a vehicle (2026-11-24)

A design is one Rust file in `engine/crates/engine-vehiclegen/src/designs/` plus one line in `designs::REGISTRY` (`designs/mod.rs`: name, title, defaults, build). Nothing else names a design (CLI, wasm designer, web build, tests, lab); the gates read the registry, so a registered design is checked without editing any test.

- **Variant or standalone.** A *variant* wraps a design and overrides what differs: `police.rs` (194 lines: livery and a function adding parts), `wagon.rs` (226: key-line tables, tail face, tail layout, roof rails) and `mach1_gasser.rs` (162: livery, running gear, pose, parts) delegate every `Design` method to the base. The sedan exposes `Variant` hooks (keys, rear face, panel rule, tail, tailgate, rear lines: `Sedan::with_variant`); Mach 1 exposes `Running` (`Mach1::with_running`). A *standalone* design (`mach1.rs`, `suv4x4.rs`) brings its own params struct (serde, `#[serde(default)]`, `validate`), tube, layout, caps and parts. Port the Python (`tools/vehicle-gen/designs/`) piece by piece; its pinned numbers (`tests/mach1.rs`) are for the legacy sheet build (`BuildOpts { solid: false }`).
- **What the rigger needs from a design** (all in `RigSpec` and the two definitions; never a design's name in the rigger):
  - `structure::Lines` (`structure()`): reference-frame door, screen, B-pillar, seat and rear lines, the wheel-well liner (`well_x`, `well_r`), `wheel_y` (the opening's centre), `y_pan` (the floor pan, a little over the skin's floor line: the sills and the firewall's foot stand on it). Reference z is the sedan frame's: a design with its own proportions maps its z through its `Frame` (`f.zi`), as `suv4x4.rs` does; the `Frame` also lifts the floor (`dy`) and scales the roof (`kr`).
  - `mechanical::Gear` (`mechanical()`): track, wheel centre and axles, tyre and rim sizes, the nose and tail faces; `Gear::rear` when the rear axle's wheel differs.
  - `RigSpec::doors` (two- or four-door), `rear_closure` (`"trunk_lid"` or `"tailgate"`; a tailgate's `hinge_tailgate_*` / `latch_tailgate` markers are read as the lid's), `arches`, `front_z` / `rear_z`, `physics`.
  - Rear lines for a tailgate car: the back light's top and base on the centre line (the rear header and the parcel shelf stand there); they must be ahead of the tailgate's skin (`tests/every_design_structure.rs` fails a node outside it).
  - `Design::pose()` and `RigSpec::pose` for a posed car (a pitch about the rear axle and a lift). Build every part in the body frame, wheels included: the build places the whole car by the pose; the rigger rigs the body frame. `RigSpec::rear_wheel` (with `Gear::rear`) for different front and rear tyres.
- **The gate** (run from `engine/`, `--release`, no GPU): `cargo test -p engine-softbody-authoring --test every_design -- --nocapture` (every registered design rigs, parks 3 s on raycast wheels: drift within 5 mm of design, 0 broken, 0 bent, the lowest point on the ground within 30 mm, then drives 3 s); `cargo test -p engine-vehiclegen` (`tests/registry.rs`: every part builds and every solid is closed; `tests/every_design_structure.rs`: the body-in-white lies inside its skin, members 8 mm under it; `tests/build.rs` and `tests/mach1.rs`: the pinned sedan and Mach 1 builds). A stale test binary can omit a new design: `touch crates/engine-vehiclegen/src/lib.rs` and rerun, and check that every registered design prints a line.
- **Gate results (2026-11-24, same build):**

| Design | Nodes | Beams | Mass | Worst drift | Rust |
|---|---|---|---|---|---|
| sedan | 548 | 4251 | 1410 kg | 2.0 mm | `sedan.rs` 1,212 lines |
| police_sedan | 548 | 4251 | 1410 kg | 2.0 mm | `police.rs` 194 |
| wagon | 531 | 4064 | 1410 kg | 1.8 mm | `wagon.rs` 226 |
| mach1_1969 | 478 | 3548 | 1363 kg | 2.6 mm | `mach1.rs` 1,198 |
| mach1_gasser | 478 | 3550 | 1363 kg | 2.7 mm | `mach1_gasser.rs` 162 |
| suv_4x4 | 539 | 4090 | 1410 kg | 2.7 mm | `suv4x4.rs` 816 |

- **(Fact) Two things a tall or posed car taught the rigger,** each fixed at its source and neutral for the earlier designs (their results are bit for bit the same): a tailgate over 0.9 m tall had nodes only along its top edge and its foot, one plane, so no flexbody skin fit was well posed ("no well-posed fit": it now has rows up its face); and the shell's brace lengths (1.25 m, and 0.9 m before a beam counts as long) were the study's for a cabin up to 1.07 m from the tunnel to the roof bow, so a 4x4's roof bow centre had no beam with a vertical part and sagged 42 mm (they now scale with a taller cabin).
- **(Process)** A gate that only compares a car with its own design cannot see a car that fell through the ground, since a rigid fit removes the fall: `every_design` also asserts the parked car's lowest point is at the ground.

## 19. The collision skin is checked at build time (2026-11-24, S4)

- **(Process) Defects are detected, not discovered.** The S4 crash study found the
  generated sedan's collision-skin defects by hand: holes over the lamps, doubled layers
  at seams, a skin through itself at rest. The vehicle lint (`authoring::lint`) existed
  but ran only by hand (`vehicle_lint` example), so even its hard `skin_coverage` rule
  failed unseen (p99 0.149 m against 0.127 m).
- **(Decision) Every generated design is linted in CI.**
  `tests/generated_vehicle_lint.rs` rigs each design in `engine_vehiclegen::designs::REGISTRY`
  and gives every hard rule a test of its own; `every_hard_rule_has_a_test` fails when
  the lint gains a hard rule with no test. Failing rules sit on
  `tests-expected-failures.txt` with their measured values (CI fails on a new failure
  and on a listed one that starts passing). A design added to the generator goes in
  `DESIGNS` and is linted from then on.
- **(Rules) The collision skin's own** (`lint::collision_skin`, proven on synthetic
  boxes in `tests/host/vehicle_lint.rs`: a sound skin passes, each broken one fails its
  rule): `skin_winding` (outer edges walked oppositely by their two triangles),
  `skin_facing` (outer triangles face out; one under a second layer within 5 cm is
  tagged), `skin_self_crossing` (no edge through the skin at rest), `skin_holes` (no
  loop of open edges under 2.5 m round), and warnings for inner faces' winding,
  edges on three or more triangles and slivers.
- **(Process) The rig tool prints the verdict.** `vehicle_gen_rig` ends with the lint's
  rules that need no render skin on what it wrote, and a warning with the count of hard
  failures.
- **(Measurement) The generated sedan today:** coverage p99 0.149 m; 15 outer edges
  wound the same way and 27 outer faces under a doubled layer (hood–fender and
  body–rear-bumper seam bridges over the parts' own triangles); 89 crossings at rest
  (sill and floor faces through the dash, rear bumper through the body); 12 holes under
  2.5 m round (door edges, the corners over the lamps).

- **(Fix, 2026-11-24) The lint's first findings, fixed in the rigger** (`gen2/rig.rs`):
  seam bridges and zipper triangles may not fold over the triangle they share an edge
  with or cross the skin (`RIG_BRIDGE_OVERLAP=1`: as before); a body-shell triangle
  crossing another part's goes (`RIG_HULL_KEEP_CROSSING=1`); `fill_holes` closes holes up
  to 2.5 m round, split where a loop meets itself, each patch running against its rim
  (on by default; `RIG_FILL_HOLES_M=0`); interior solids are placed before the shell's
  faces and a shell face takes a diagonal that does not cross. Outer winding 15 → 0,
  facing 27 → 2, holes 12 → 1, closed interior solids 5 → 8; crossings at rest 89 → 60
  (dropping the crossing sill faces took them to 6 but let the T-bone's door pierce the
  sill, `sedan_parts_collide`: they stay). Every other authoring and generator test as
  before. Six runs of the 60 + 60 head-on: node-only contact 71 → 66 nodes inside,
  191 → 145 L; with edge contact 26 → 33, 49 → 55 L (within the spread).

- **(Fix, 2026-11-27) Two coplanar overlaps in the shared rigger** (`gen2/rig/zones.rs`;
  the lab refuses a car whose own skin primitives sharing no node are closer than 2 mm at
  rest, the lint's `skin_clearance`). Both laid a second surface in the plane of the first,
  which `tri_crosses` cannot see (coplanar edges meet, they do not pass through):
  - *A hull face with a point inside it.* `hull_faces` orders a face's points by angle
    round their centre; the rear seat's `sear_c` *is* the centre of its four corners, so its
    angle was noise. On the sedan it happened to sort first (a fan round the centre); on the
    Mach 1s and the 4x4 it sorted between two corners, the polygon folded over itself and
    its fan laid `sear_rl,sear_fr,sear_rr` across the centre's triangles (0.00 / 0.07 mm).
    **Rule:** a point strictly inside its face starts the face's polygon, so the fan is the
    centre's to each rim edge (fill_holes closes the last one, as on the sedan).
  - *A quad given both diagonals.* On the Mach 1s the outer skin already had the first
    floor-pan quad (`sh_c1_1o*`, `sh_c1_2t*`, one diagonal); `interior_skins` found that fan
    "crossing" something else and took the other diagonal over the same quad. **Rule:** a
    face one of whose fans is already on the skin whole is not laid again.
  Sedan, police_sedan and wagon rig byte for byte as before (neither case occurs there).
  Mach 1 / gasser `skin_clearance` 4 → 0, the 4x4's `sear_*` pairs gone (15 → 13; the rest
  are the hood/fender and `sh_e5` seams). With the doubled quad gone, the Mach 1s' floor pan
  also comes out whole in rows 3–4 (open edges 172 → 160, 169 → 157), which leaves
  the tunnel's open rear end (`sh_c1_5t*`–`sh_c3_5`, two open edges, open on every design
  including the sedan, where it runs into a larger opening) standing alone: the Mach 1's
  `skin_holes` now reports it, as the gasser and 4x4 already did for the tunnel's front end.

- **(Fix, 2026-11-27) The 4x4's own skin clearance** (`gen2/rig.rs` `fender_top_x`,
  `gen2/rig_fill.rs` `cover_bare`; the PR preview refused to spawn the 4x4 with continuous
  contact on):
  - *A fender's top row under the hood's edge.* The fender's top row stands 2.5 cm out from
    the fender's inner edge, and the hood's edge row 2.5 cm in from the hood's edge, both on
    the top surface. The 4x4's flared fenders narrow at their ends (x 0.65 against the hood's
    0.78), so the two rows crossed at the same height, 0.47–1.6 mm apart (10 pairs).
    **Rule:** a fender's top row is never inside the hood's own edge (|x| ≥ the hood's
    half-width there).
  - *A bare node's cover across a skinned quad.* `cover_bare` gives a skin node in no
    triangle a fan to its two nearest skin neighbours and nearest shell node. At the 4x4's
    rear the fan's shell edge was the other diagonal of a quad already skinned, 0.3 and
    0.6 mm from that quad's diagonal (and one edge 0.8 mm from the rear bumper's).
    **Rule:** the nearest choice whose faces keep `SKIN_CLEARANCE` from every placed face
    (`near_skin`), nearest neighbours first.
  - Sedan, police sedan, wagon and Mach 1 rigs are byte for byte as before. Every design
    now passes `skin_clearance`. The lint test checks every design, not only the sedan, so a
    car the lab would refuse fails at build time.

## 20. Glass binding: a pane interpolates its frame (2026-11-27)

- **(Measurement) The 4x4's windscreen spike.** After a roof crush (vehicle lab, shoot, a
  1.5 m steel sphere at 6 m/s from above, or a 0.1 m one at 49 m/s), a grey cone of the
  windscreen rose 0.7–0.9 m above the car. On the CPU reference
  (`engine-world-lab --example skin_spike_probe`) it is one region of the pane, its top
  middle (vertex 3064 of `glass_windshield`, 18 cm below the header). Its weighted skin
  (`.rskin`) had Σ|A| 4.46: −1.45 on the header's middle node `sh_d4_h`, +0.95 on each
  header corner, +0.40 on the roof's next row, −0.28 on the roof's rear, the cowl 0.01.
  The roof crush pushed `sh_d4_h` down 0.5 m more than the corners, so the vertex went up:
  0.86 m past its rest distance from its nodes (the rest of the car: 0.37 m at most).
- **(Cause) Extrapolation, not a bad node.** No node broke off and no weight went to
  another part: the moving-least-squares fit (`flexskin::bind`) reached only the roof's
  sparse nodes (long kernels) from the pane's top; the cowl's dense nodes (short kernels)
  were out of reach, so the affine fit extrapolated below the roof plane with large
  weights of both signs. A glass pane spans an opening with no nodes in it, so it is
  where this happens. Panels have nodes on them.
- **(Fix) `gen3::GLASS_AMP_MAX` = 3.0** (`flexskin::bind_with`, `amplification`): a glass
  mesh with a vertex past Σ|A| 3 grows its kernels, like an ill-posed fit, until the frame
  on every side is in reach. The 4x4's windscreen now binds at Σ|A| 1.32 (its rear glass
  3.02 → 1.45, its quarter lights 3.43 → 2.64); after the same crush its worst vertex is
  0.20 m past rest (from 0.85 m), the small shot's 0.14 m (from 0.67 m). Glass is visual
  only: no physics changed.
- **(Decision) Other designs unchanged.** Their glass reaches at most 2.98 (the wagon's
  quarter lights) and none spikes under the same crush (glass 0.10–0.13 m past rest, below
  their body shell's). Sedan, police sedan, wagon and both Mach 1 rigs are byte for byte as
  before.
- **Checks:** `every_design` fails a design with a glass vertex past the bound;
  `flexskin::tests::a_pane_across_an_opening_interpolates_its_frame` holds the case (a
  sparse roof, a dense cowl: unbounded the pane rises 0.89 m as its header falls 0.3 m,
  bounded 3 cm).
- **Open:** the same measure is high on some non-glass pieces (the 4x4's fenders 8.1, the
  rigid headlamps 4.6–9.1, rigid pieces' centroid weights); none was seen to spike, but a
  rigid piece's frame extrapolated that far turns with the nodes' bending.

## 21. Paint binds to the collision skin (2026-11-27)

- **(Measurement) The side 60 pressed paint failure.** In velocity contact (`DAT_RESPONSE=vel
  DAT_E=1`) `continuous_side_60_pressed` failed its paint guard, 52 mm lasting against 30 mm,
  with 0 crossings. `PAINT_WHERE=1`: car B's front-left door paint, bound to `door_FL_f1`,
  `door_FL_o22` and `door_FL_i12`, the last an inner-panel node on no outer collision triangle.
- **(Fact) Contact holds the outer skin only.** A car meets another's live outer triangles (the
  paint guard's surface, the contact offsets, edge contact). The paint was bound by
  `flexskin::bind` over every structural node of its part, inner panels and frames included.
  Before the fix, on every design, almost all body paint had weight off the skin:

| Design | Body-paint vertices | Weighted off the outer skin | Most Σ\|A\| off it |
|---|---|---|---|
| sedan, police_sedan | 301,290 | 289,942 | 2.60 |
| wagon | 319,902 | 317,337 | 2.02 |
| mach1_1969 / gasser | 403,137 / 371,901 | 385,397 / 354,161 | 7.26 |
| suv_4x4 | 304,660 | 302,779 | 2.13 |

- **(Fix) `gen3::binds_to_skin`, `flexskin::bind_sheet`.** A body-paint mesh (deforming, not
  glass, a `paint` primitive) binds only to nodes on the outer skin (`gen3::outer_skin_nodes`):
  its own part's, and where the outer triangle nearest a vertex is another part's, that
  triangle's nodes.
  - *The triangle under it.* The B-pillar's own nodes (`sh_b*`) are inside the doors' skin:
    with the shell's skin alone its paint followed the roof rail and the sill 0.5 m away and
    stayed out while the pillar crushed (side 60 pressed: 154 mm during the hit). A door's paint
    past its own skin's edge (the front door's top rear corner by the pillar) is the same case:
    with the door's skin alone the ball went 94 mm into the paint there, against 63.
  - *A sheet's fit.* Skin nodes lie in one surface, where the volume fit (`bind`) has no third
    direction: it fails (the Mach 1's trunk lid, 10 nodes) or reaches the paint's height with
    weights of both signs. The sheet fit damps M⁻¹ to (M² + τ²)⁻¹M, τ = `SHEET_SPREAD`²·W:
    smooth, affine along the surface, the height left to the offset, well posed where the nodes
    spread in two directions. `SHEET_SPREAD` 5 cm, not `EIG_MIN`'s 12 mm: a door's edge column
    bows 2–4 cm, and fitting that made its jamb paint (15 cm in from the skin) weigh it −2.0 and
    +2.4 (Σ\|A\| 5.95), and side 90's door paint, tied to the C-pillar through it, stayed out as
    the door went in (83 mm during the hit; 46 with 5 cm).
  - *No amplification bound.* `GLASS_AMP_MAX`'s 3.0 has no fit for the 4x4's tailgate (10
    nodes) on the way there; panels had none before either. `RIG_PAINT_ANY_NODE=1`: as before.
- **(Result)** 0 body-paint vertices weighted off the skin on every design. Rest: every vertex
  within 0.002 mm of the art before and after (the offset makes rest exact by construction).
  The jbeam and `.pc` of every design are byte for byte the same (`DUMP_DIR` and `diff`); only
  the `.rskin` changes (the sedan's 123.8 → 120.9 MB: fewer nodes a vertex). Amplification
  (Σ\|A\|), before → after: sedan doors 3.83 → 1.42 and 2.54 → 1.57, body 3.28 → 1.87, hood
  1.89 → 1.18, trunk 3.09 → 1.23, front bumper 2.20 → 2.26; wagon doors 3.83 → 1.42, tailgate
  2.47 → 1.15; Mach 1 fenders 5.42 → 2.53 / 3.17, headlamp housings 7.26 → 1.9, body
  3.40 → 4.48 (the one rise); 4x4 fenders 8.06 → 1.62, front bumper 3.82 → 1.95.

- **(Result) The acceptance suite** (`tests/continuous_contact.rs`, 8 runs, generated sedan;
  worst during the hit / from 0.3 s after it, mm; 0 crossings in every run, before and after;
  physics unchanged, so only the paint numbers can move):

| Scene | Velocity contact, before | after | Default mode, before | after |
|---|---|---|---|---|
| side 30 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| side 60 | 6 / 3 | 0 / 0 | 0 / 0 | 0 / 0 |
| head 30 pressed | 3 / 0 | 0 / 0 | 8 / 8 | 0 / 0 |
| head 60 pressed | 7 / 0 | 0 / 0 | 39 / 0 | 21 / 0 |
| head 60 | 7 / 0 | 0 / 0 | 8 / 0 | 9 / 0 |
| side 90 | 46 / 0 | 46 / 0 | 47 / 0 | 47 / 0 |
| ball 100 | 63 / 0 | 54 / 0 | 19 / 0 | 39 / 0 |
| side 60 pressed | 52 / 52 **fail** | 48 / 48 **fail** | 0 / 0 | 4 / 4 |
| head 100, head 130, offset 100 | | | 22, 30, 59 / 0 | 13, 43, 26 / 0 |

  Every scene passes in the default mode, before and after; the energy tests fail as listed
  (`tests-expected-failures.txt`), unchanged.
- **(Open) Side 60 pressed, velocity contact, still fails, on run 0 alone.** Runs 1–7 went from
  7, 42, 7, 52, 25, 12, 0 mm to 0. Run 0 is 48.2 mm before and after: car B's front door paint at
  its lower rear, bound to its own skin nodes only (`door_FL_o20`, `o21`, `o10`). It stands
  31–56 mm off its own triangle, within that triangle's contact offsets, and 47 mm into car A's
  sill: the two cars' offset surfaces overlap there. That is the contact's or the skin fit's,
  not the binding's. Another case of the same kind: the door's paint over its top rear corner
  stands 4 cm past the skin's top node `door_FL_f1`, whose offset is 2.7 mm (generator: fit the
  skin to the paint there).
- **Checks:** `tests/paint_binds_skin.rs` fails a design whose body paint puts any weight on a
  node off the outer skin, or sits over 1 mm from the art at rest;
  `flexskin::tests::a_sheet_fit_follows_its_surface_and_keeps_the_height_in_the_offset` holds
  the sheet fit (one layer of nodes: the volume fit finds no fit, the sheet fit binds at Σ\|A\|
  1.00, rest and rigid motion exact, a dent never moves a vertex more than the node). Also run:
  `gen3_rig` rest fidelity (spawn 0.13 mm, parked 0.54 mm / 0.81°, bar 1 mm / 1°), `every_design`,
  `generated_vehicle_lint` (as listed: holes, other designs), `flexskin` unit tests: all as before.
- **Not changed:** glass (visual only, spans openings with no node: `GLASS_AMP_MAX`), rigid
  pieces (mirrors, lamps: one frame at the centroid), the interior and the running gear.

## Changelog

- 2026-11-27: section 21, paint binds to the collision skin (side 60 pressed's door paint on an inner node).

## 22. The 4x4's kerb mass, and crash zones from the definitions (2026-11-27)

- **(Fact) Source of the 4x4's kerb.** `suv_4x4` had the sedan's `Physics::default()`
  (kerb 1450 kg). Its wheelbase is 2.70 m (wheel axle node to axle node). The closest
  published match is the 2012 Nissan Xterra Pro-4X 4WD, a mid-size body-on-frame 4x4 on the
  same 2.70 m (106.3 in) wheelbase. Its curb weight is 4,417-4,425 lb (AP fact sheet;
  cars.com and Guide Auto list 4,417-4,418 lb for the manual 4WD), which is 2,004-2,007 kg.
  The 4x2 is 4,143 lb (1,879 kg). The design now says `kerb` 2000 kg
  (`designs/suv4x4.rs` `SUV_KERB_KG`).
- **(Measurement) The rigged mass did not change: 1410 kg, every JBeam byte as before.**
  Cars built on the body definitions (all six designs) take their masses from those
  definitions: the shell groups (`structure::GROUPS`), each `MechPart`'s nodes and the
  closures' `Physics` masses (`body2::masses`). Only the earlier census rigger
  (`rig.rs`, "the rigger's own masses") reads `kerb`, putting the remainder in a
  front-end module. So the 4x4 is the sedan's masses on a taller body: the sedan's shell
  groups, the sedan's running gear and powertrain (`mechanical::sedan_parts`), the
  Accord's closures and engine. The lint's `mass` rule now fails it at −26.5 %
  (1410 kg against 1920 kg ± 10 %), inside the already-listed
  `every_other_design_passes_every_rule`.
- **(Fix, 2026-11-27) The 4x4's mass, built up part by part** (`designs/suv4x4/mass.rs`;
  each figure says whether it is published or an engineering estimate, with its
  uncertainty; none was fitted to the kerb, nothing is scaled by a factor). What a
  body-on-frame mid-size 4x4 has that the unibody sedan lacks or has heavier, each on the
  part that is it or the nodes where it is: the ladder frame's middle section (+100 kg: a
  140 kg frame less the horns the unibody's own rails carry, half on each subframe's inner
  nodes), a 4.0 L V6 (+40), a heavier automatic (+30) and a transfer case (+35) with its
  skid plate (+6), a front differential and propshaft on the front crossmember (+40) and
  its skid plate (+10), front CV shafts and brakes (+11 a hub), a solid rear axle's carrier
  (+25) and tubes, shafts and half-leaves (+18 a hub), 265/75 R16 steel wheels (+10 each),
  an 80 L tank full (+30) and its skid (+4), the V6's exhaust (+5): +423 kg of mechanical
  parts. Rock sliders (+20) and the roof rack when fitted (+12) on the shell. Taller doors,
  a steel hood, flared fenders, steel bumpers and a full-height tailgate (`Physics` closures,
  +39.3), and the spare wheel on the tailgate when fitted (+32): +526 kg in all.
  **Measured:** rigged 1,447.7 → 1,974.0 kg (nodes 1,410 → 1,897 kg: the lint's `mass`
  passes at −1.2 % of 1,920 kg); topology unchanged (539 nodes, 3,509 beams), stability
  ω·h 1.848 → 1.841. Parked 4 s (`tests/suv4x4_rest.rs`): 0 broken, 0 bent, ride height
  still within 0.09 mm after 1.5 s, kinetic energy decaying (0.015 J → 0.003 J). The gate's
  worst drift rose 2.7 → 4.9 mm (the bar is 5 mm): the 15.5 kg front bumper's lower row
  (`bf_g2`) sags on its bolts; the same row hangs forward after S02 (below). Open. GLB, `.rskin`, `crash.json` and every other design's
  output byte for byte as before (the look is unchanged: no visible part was added).
- **(Measurement) The axle split is the sedan lattice's, not an SUV's.** Before 49.6 % front
  / 50.4 % rear, after 48.7 / 51.3 (the spare, the tailgate and the tank sit behind the rear
  axle). A front-engined body-on-frame 4x4 is nearer 52-55 % front (engineering estimate);
  the sedan the 4x4's lattice comes from is itself 49.6 % front, where a front-drive mid-size
  sedan is about 60 % (estimate). Not retuned: the masses are where the parts are; the
  inherited layout (engine 0.09 m ahead of the front axle, a rear differential the
  front-drive Accord does not have) is the open question.
- **(Fact) The ladder frame is mass only.** The shared part builders have no frame (its
  rails, crossmembers and rubber body mounts), so its stiffness and strength are not
  modelled; the unibody lattice carries the load.
- **(Fact) Strengths were checked, none changed.** The generator derives a member's
  strength from its section, gauge and grade (`Member::crush_n`, the crash boxes' and
  rails' deform), never from mass; the mechanical parts' mounts, the hardware and the
  closures' hinges and latches are literals (the study's, FMVSS for the seats). Heavier
  nodes only raise the springs the node budget gives (Σk/m). Open: whether the engine
  mounts (90 kN, set for 170 kg) and the tailgate's hinges and latch (with 54 kg on them
  now) hold a 2,000 kg car's loads.
- **(Measurement) A re-massing rule that was not kept.** A shell member's sheet goes with
  its sheet area at the same gauge, so its nodes could be re-massed by this car's area over
  the sedan's. On the 4x4 that takes 12 kg off: the shared definition gives its rear pillar
  (`c_pillar`, the rear header to 0.16 m above the back light's base) 0.014 m² against the
  sedan's 0.154 m², a 0.14 m pillar where the 4x4's D-pillar stands 1.1 m tall, and its
  upright A-pillar is shorter than the sedan's raked one. The definition does not describe
  a two-box body's rear pillar; the shell keeps the sedan's group masses.
- **(Measurement) S02 with the 4x4 at 2,000 kg** (CPU, 8 runs each of discrete, edge,
  continuous): crush 0.25-0.27 m, rebound 0.25-0.31 (the 1,448 kg 4x4: 0.33), no energy
  created; "the crush stays" reads −0.10 to −0.19 m because the car ends longer than it
  started: the front bumper's lowest row (`bf_g0`-`bf_g4`) ends 0.08-0.18 m ahead of where
  it began relative to the centre of mass. At the old mass the same measure was 0.000.
- **(Fact) `crash.json`** (`gen2/crash_zones.rs`, written beside the JBeam by
  `vg_input::files_with` and `web_files`). This is the crash reference suite's zone map
  and gauges. Each node's zone comes from what it belongs to, by one rule. A shell node
  takes its member type's zone (`engine_vehiclegen::crash::member_zone`, checked for
  every design's members by `engine-vehiclegen/tests/crash_zones.rs`). A mechanical part
  takes its own `MechPart::zone`, which every part states when it is made. A panel takes
  `crash_zones::part_zone` (an exhaustive match). Any other body node (shut-line edge
  nodes, strikers) takes the zone of the nearest shell node. The names are written as the
  fewest prefixes that give every node its zone (100 % of nodes on all six designs).
  The gauges are picked from geometry. `tests/crash_zones.rs` (authoring) holds both.

## 23. A heavy vehicle: the 4x2 tractor unit `truck_cab` (2026-11-27)

For the crash reference suite (a truck T-boning a sedan at ~70 km/h, a sedan crushed
against a parked trailer). Design `designs/truck_cab.rs`; parts `engine-vehiclegen::heavy`
(ladder frame, beam axles and raycast wheels, cab, front underrun, box parts, mounts: the
trailer reuses them); rigger `gen2::parts_rig`; tests `engine-softbody-authoring/tests/truck_cab.rs`.

- **(Fact) The class and its published figures.** A European 4x2 tractor of the Renault
  Trucks T class, from its personalised specification sheet (T High T4X2 13L, model code
  NLT_10XA036STD00, 17 Sept 2025, renault-trucks.co.uk): wheelbase 3,800 mm, front overhang
  1,365, rear overhang 825, overall chassis length 5,990; frame width 851 mm (rear),
  side member height 266 mm and thickness 8 mm; frame top 938–958 mm unladen; fifth wheel
  1,152 mm over the ground, 675 mm ahead of the drive axle; track 2,109 / 1,854 mm; width
  over the rear wheels 2,518 mm; cab width 2,534 mm; centre of gravity 1,159 mm behind the
  front axle and 960 mm up; kerb 8,499 kg = 5,930 front + 2,569 rear (69.8 % front; full
  AdBlue, 90 % fuel, a 75 kg driver; high sleeper cab 3,845 mm). Front underrun
  protection: UN R93, its lower edge at most 400 mm over the ground (its test loads,
  up to 160 kN at a rail's line). Not on the sheet, typical values: flange 90 mm, tyres
  315/70 R22.5 (1,013 mm) on 9.00 × 22.5 steel wheels, frame steel S500MC-class
  (500 / 600 MPa).
- **(Decision) Ours:** a day cab with a standard roof (3.0 m), kerb 7,500 kg at the
  sheet's split (5,233 / 2,267 kg). Mass budget (kg): cab with interior, glass and
  driver 1,400; engine, gearbox and cooling 2,000; front axle with springs and steering
  600; drive axle with air springs 1,000; wheels 2 × 105 front, 2 × 200 (twins) rear;
  frame 840 (rails' steel 308, cross-members 125, frame-mounted equipment 407); bumper
  with underrun beam 120; fuel tank 350; batteries/AdBlue/silencer box 400; fifth wheel
  180. `ballast_kg` adds a stated gross on the fifth wheel.
- **(Fact) The car rigger cannot rig a ladder-frame vehicle.** `rig::rig_with` (~3,000 lines)
  lays a unibody lattice on a tube body with doors, hood, boot, fenders and the study's
  131-node shell. A design made only of defined parts (`MechPart`s, an empty
  `Structure`) goes to `gen2::parts_rig` instead (`parts_rig::applies`, a hook in
  `vg_input::rig_only`): the definitions' nodes, masses, beams, mounts and links; springs
  from the node budget under the step's bound; one closed convex collision hull per
  colliding part (so a colliding part is convex in its nodes: the frame is two rails, not
  one part); raycast wheels on `wheel_<corner>` parts; reference nodes on the frame.
- **(Measurement) The census node budget is too soft for a heavy frame.** At Σk/m 8.5e6
  (the cars') the truck's whole-car ω·h was 1.50 and the frame parked 6 mm out of shape
  (18 mm at 10 bays). The step's bound, not the census, is the limit: the parts rig asks
  for 2.0e7 and the power iteration takes back 15 % (ω·h 1.84). Fewer, heavier stations
  also help: a chord's EA at the budget grows as the station spacing squared (node mass and
  length both grow), so the rails have 7 stations (0.95 m) and one diagonal a face, not two.
  Worst parked drift 18 mm → 4.5 mm.
- **(Measurement) A part's mount must hold it in all three directions, not only in a
  plane.** Tanks mounted at one station hinged (15 mm); on two stations with every beam
  in the stations' planes they slid along the rail at 2 Hz (kinetic energy 0.25 J
  decaying 10 %/s); fore-and-aft bracket legs between the stations fixed both (0.006 J).
  Mount beams are at least 0.12 m (`MOUNT_MIN_LEN`; the solver's `MIN_REST`).
- **(Measurement, the tests)** 160 nodes, 918 JBeam beams (1,330 in the solver), 216
  collision triangles. Parked: worst drift 4.6 mm, 0 bent, 0 broken, lowest point −0.3 mm,
  ride height steady to 0.01 mm from 2 to 4 s, kinetic energy peaks per second 0.20 /
  0.034 / 0.019 / 0.012 / 0.009 J (never rises). Axle loads parked 5,203 / 2,293 kg
  (69.4 % front; target 5,233 / 2,267). 30 km/h full-width rigid wall (260 kJ): rails
  shortened 13.1 mm dynamic, 1.4 mm residual, no frame beam broken; bumper 193 mm dynamic;
  the cab's front reaches the wall (the bumper stands 65 mm proud of it): both front cab
  mounts (6 beams each) and the right belt rail between the cab's front and door pillars
  break. Lint: every hard rule passes (coverage p99 0.072 m, ω·h 1.858).
- **(Fix, an explicit setting) The raycast suspension was sized for the mean wheel load**
  (`pack::core_plan`: one k and c for every wheel). The truck's front axle carries 1.39 ×
  the mean, so it parked 38 mm nose-down past its design (`every_design`'s lowest point
  −38 mm, its tyres drawn into the ground). `Physics::suspension_by_load` (off by default;
  the truck turns it on) is written as the wheels' `rubbleSuspensionByLoad` and makes
  `core_plan` size each wheel's spring and damper for its own axle's static load (the lever
  rule between two axles; the same frequency and damping ratio, so the same sag): lowest
  point −0.3 mm. With it off the six cars' generated files are byte for byte those of the
  base (51f90c713) and their `every_design` lines identical.
- **(Measurement) A mirror-symmetric rig was not given mirror-symmetric springs.** Two
  causes: the underrun bumper's middle column stood 10 mm off the centre plane (`f64::signum(0.0)`
  is 1: fixed), and the step's bound (`Car::assign_springs`' power iteration softens the beams
  carrying the top mode) finds a pair of equal left and right modes as a combination of the
  two and softened one side more (184 mirrored beams differed; at the census budget, with no
  softening, 0). The 30 km/h wall then broke the left front cab mount alone. The parts rig now
  gives each mirrored pair the lower of its two springs (`parts_rig::mirror_springs`: only
  lower, so the bound holds): 0 differ, and both front mounts break. What still differs left
  to right in the wall (one belt rail, one of the bumper's two middle beams) is at its
  threshold: once one of two equal beams breaks the load leaves its mirror, and which goes
  first is decided by float-level differences (the solver's summation order, the collision
  hulls' diagonals, which the ear clipping does not mirror; the battery box's 400 kg against
  the tank's 350 kg). With the masses made equal the same beams break.
- **(Measurement) The frame's bending strength against the section's.** The published
  side member, a C 266 × 90 × 8 mm in S500MC (σ_y 500 MPa): A 3,440 mm², I 3.44e7 mm⁴,
  elastic modulus 2.59e5 mm³ (M_y 129 kN·m), plastic modulus 3.11e5 mm³ (two flanges
  2 × 720 mm² × 129 mm plus the web 8 × 250² / 4), M_p = σ_y·Z_pl = 155 kN·m a rail. The
  rigged rail is four chords of σ_y·A/4 = 430 kN at its corners, 0.266 m apart: it yields in
  bending at 2 × 430 × 0.266 = 229 kN·m, 1.47 × M_p (1.77 × M_y), and breaks at 275 kN·m
  (σ_u 600 MPa). The four 90 mm section ties (the flanges' width, under the solver's 0.1 m
  `MIN_REST`) never yield, so the section cannot distort; its webs and diagonals yield at
  215 kN. A real rail of this section is slender in its flanges (outstand c/t 10.3 against
  the class-3 limit 14ε = 9.6 at 500 MPa) and buckles locally before M_y. Not changed: chords
  of M_p / (2 × 0.266) = 292 kN would match the bending but put its axial squash at 1,168 kN
  against the section's 1,720; a decision for the crash scenes.
- **(Open)** Twin tyres are one raycast wheel 665 mm wide; the raycast wheel is the
  loader's 20 kg (the rest of each wheel is on its part's nodes), so its spin inertia is
  a twentieth of a real truck wheel's. A mesh with two materials' primitives had half its
  vertices (the other primitive's, in no triangle of this one) counted as paint by the
  coverage rule; the truck's meshes have one material each.
- **(Crash zones)** The underrun bumper is `FrontLower`, the cab `Cabin`, axles and wheels
  `Wheel`; the ladder frame, engine, tanks, battery box and fifth wheel `Other` (a ladder
  frame has no counterpart among a car body's sections). `crash.json` gauges:
  wheelbase each side, cab width and height, frame length, front overhang
  (`parts_rig::gauges`).

## 24. A parked semi-trailer `box_trailer`, its rear impact guard, and a laden tractor (2026-11-27)

For the crash reference's S04 (a sedan under the trailer's rear), S05 (the tractor T-bones a
sedan) and S06 (a sedan crushed between the tractor and the trailer). Design
`designs/box_trailer.rs`; new part builders `heavy/guard.rs` (`RearGuard`, `rear_guard`) and
`heavy/trailer.rs` (`CargoBox`, `RearFrame`, `LandingGear`); tests
`engine-softbody-authoring/tests/box_trailer.rs`.

- **(Fact) The class and its figures**, the US standard 53 ft dry van (the IIHS underride
  tests use US trailers; its tandem fits the rigger's four wheels):
  - length 53 ft (16.154 m), width 102 in (2.591 m), height 13 ft 6 in (4.115 m): the US
    federal width and the usual height;
  - kingpin 36 in (0.914 m) behind the front (a Vanguard VXP listing's "36 in pin setting");
  - a sliding tandem, 49 in (1.245 m) spread (listings: Utility 4000D-X, Vanguard VXP);
  - 40 ft (12.19 m) from the kingpin to the rear axle (the California kingpin-to-rear-axle
    limit), so the rear overhang is 3.05 m;
  - empty 14,000 lb (6,350 kg; a Con-way 53 ft dry-van brochure; 53 ft vans run
    13,500-15,500 lb, otrucking.com);
  - floor 50 in (1.27 m) over the ground: *estimate* (47-50 in is usual; a Con-way figure of
    48.25 in could not be attributed to its label);
  - tyres 295/75 R22.5 (1,014 mm) twin on 8.25 × 22.5 steel wheels, 1.82 m track: *estimate*;
  - landing gear 1.70 m behind the kingpin, its legs at ±0.60 m: *estimate*; a pair's static
    rating about 700 kN (*estimate*, the usual 155,000-160,000 lb).
- **(Fact) The rear impact guard's rules** (49 CFR 571.223 and 571.224, read 2026-11-27 at
  law.cornell.edu; 223 as amended in 2022 to CMVSS 223's levels). FMVSS 224: the guard's lower
  edge at most 560 mm over the ground across its width, measured unladen; its ends within
  100 mm of the sides and not past them; its rear face at most 305 mm ahead of the rear
  extremity. FMVSS 223: a horizontal member at least 100 mm high; a forward quasi-static push
  at 2-9 cm/min; at P1 (3/8 of the guard's width from the centre plane, either side) and at P2
  (the centre plane), both 50 mm above the guard's bottom, 50,000 N with no more than 125 mm
  of deflection; a uniform distributed load (a rigid block 203 mm high, wider than the outer
  supports) of at least 350,000 N, absorbing at least 20,000 J plastically within the first
  125 mm (or more than 700,000 N without the energy requirement); in every test no load path
  eliminated. Ours models FMVSS 223/224 as amended (CMVSS 223 has the same 350 kN and 20 kJ;
  UN R58, Europe's, is not modelled). The pre-2022 FMVSS 223 had other point loads (from
  memory, not checked against the old text: 50 kN at P1 and P3, 100 kN at P2 with 5,650 J):
  not used.
- **(Decision) The guard is the minimally compliant one; nothing in it is a free number**
  (`heavy/guard.rs` derives each value):
  - lower edge 0.52 m at design, ends 75 mm in from the sides, rear face 0.10 m ahead of the
    rear extremity (*estimates* inside the regulation's limits);
  - the bar: the lightest standard 100 mm square tube whose plastic moment carries P1's 50 kN
    outboard of a support, 100 × 100 × 6.3 mm in ASTM A500 Grade C (345 / 427 MPa): M_p
    28.7 kN·m (5 mm: 23.4). Its four chords yield at M_p / (2·d), so the bar yields in
    bending at the tube's plastic moment; each face's diagonal at the face's plastic shear;
  - two supports at ±0.70 m (outboard of the rails, *estimate*), each a post (the bar's top to
    the rails' last station) and a brace (to the station ahead), four beams each: their yields
    from one statically admissible distribution of the 350 kN (the bar a rigid body on beams of
    equal EA), each member's beams at its largest share, so the guard collapses at no less than
    350 kN (the lower-bound theorem); breaking at σ_u/σ_y × yield, the connections
    capacity-designed (*estimate* of the margin: the regulation only says nothing breaks in its
    tests);
  - 100 kg (*estimate*: the bar 44 kg plus supports and brackets).
- **(Measurement) The guard against FMVSS 223** (`the_guard_carries_fmvss_223s_loads_before_its_attachments_fail`:
  the trailer held, a kinematic platen at 0.08 m/s, the force the supports' beams hold):
  | point | at 125 mm | largest before an attachment broke | energy in 125 mm | first break |
  |---|---|---|---|---|
  | P1 (50 kN) | 44 kN | 234 kN (none broke in 0.4 m) | 2.8 kJ | none |
  | P2 (50 kN) | 22.5 kN | 98 kN (none broke in 0.4 m) | 1.4 kJ | none |
  | uniform (350 kN, 20 kJ) | 464 kN | 604 kN | 48.9 kJ | the left brace at 206 mm |

  Every point carries the regulation's load before an attachment fails (the asserted test).
  P1 and P2 do not reach 50 kN within 125 mm: the bar's elastic stiffness is the step bound's
  (§2: a 100 kg bar's light nodes cap its springs; its P2 stiffness is about 180 kN/m where a
  real 100 × 100 × 6.3 tube simply supported over 1.4 m is 48·EI/L³ ≈ 12 MN/m, about 65 times
  stiffer). Its strength
  is real, its stiffness is not; a finding, not a band to widen.
- **(Measurement) What a moving static box does to a point load.** Pushing a `StaticBox` 0.2 m
  wide through the bar let the two P1 nodes slip out over its top after 26 mm (the force read
  4 kN where the bar carries 50). A rigid platen is kinematic: the nodes it reaches are carried
  with it.
- **(Measurement) Ringing and drift, fixed in the layout** (each a rule now in the builders):
  supports under the rails left the bar's ends cantilevered 0.8 m, ringing in plan at 6.7 Hz
  with about 0.5 % modal damping for tens of seconds after the spawn's 2 cm drop; at ±0.70 m
  the ends ring at about 3× the frequency and die in about 5 s (the bar's first modes take their
  damping only from the beams' relative damping). An axle hung from one rail station hinged
  (19 mm): the hangers reach two. The deck's 10.5 t on floor nodes at the walls only, tied to
  the rails by near-level beams, left the rails over the tandem 18 mm off the box's line: floor
  nodes over each rail seat it on the rail's station below (the box's stations now on the rails'
  0.80 m). The landing gear on the rails alone drifted 18 mm: its brackets also take the floor's
  nodes over it, and fore-and-aft braces stop the legs swinging as cantilevers. The 250 kg
  kingpin plate on near-level bolts rocked: it bolts to the floor over the rails too.
- **(Fix, the shared rigger) A hull face's ear clipping left a node on a triangle's edge.**
  `parts_rig::hull` clips the best-shaped ear first; on the box's long sides (17 then 21
  stations of collinear edge nodes) it cut an ear whose new edge ran over another ring point,
  so one node sat on a triangle's edge (lint `skin_clearance`, 0.00 mm) and the last three
  points were collinear (a triangle short, an open hole). An ear whose new edge passes over a
  ring point is not taken (`on_segment`); test `a_long_box_with_collinear_edge_nodes_has_a_closed_hull`.
  The truck's (and every other design's) generated files are byte for byte as before.
- **(Measurement, the tests)** 374 nodes, 2,339 JBeam beams (3,547 in the
  solver), 560 collision triangles, ω·h 1.849; 15,000 kg (nodes 14,920 + four 20 kg raycast
  wheels). Parked 10 s: 0 bent, 0 broken, lowest point −0.1 mm, box height steady to 0.03 mm
  from 2 to 10 s, kinetic energy per second 27.5 → 0.08 J (never rising), every node but the
  guard's under 0.025 m/s at the end (the guard 0.06 m/s); `every_design` worst drift 4.5 mm (the
  guard bar). Support split parked: the tandem 9,228 kg, the landing gear 5,773 kg, against the
  lever rule on the design's own centre of mass (3.92 m ahead of the tandem's middle) 9,163 /
  5,837 kg. Lint: every hard rule passes.
- **(Finding) The raycast springs are sized for the mean wheel load, and a trailer's wheels do
  not carry all of it.** `pack::core_plan` sizes every wheel for total/4 (and the per-axle
  lever rule, `suspension_by_load`, needs exactly two wheel axles carrying everything: on a
  tandem with the centre of mass 3.9 m ahead it would give a negative load). The tandem
  carries 61 % of the trailer, so its springs keep 39 % of their 97 mm sag unused and the rear
  stands about 40 mm high: the guard's lower edge parked is 0.570 m (0.525 m in the template,
  FMVSS 224 at most 0.560). Proposed fix (engine-softbody `pack.rs`, not in this change): a
  vehicle standing on non-wheel supports sizes its wheels for their share of the static load
  (the lever rule between the wheel group and the other supports' line).
- **(Measurement, not kept) A laden tractor.** The crash reference's templates are a design's
  defaults, so a ballasted tractor needs a registry entry of its own. `truck_cab_laden`
  (4,500 kg on the fifth wheel, 12 t, M/m 8.3) rigged and linted clean but failed
  `every_design`: parked, its frame stood 13.5 mm out of shape at the rear rail (5 mm the bar;
  cab 9 mm, tanks 9-10 mm), the 2 kHz node budget's soft frame (§23) under 4.7 t on two
  stations. Not registered; S05 and S06 use `truck_cab` at its kerb (7.5 t, M/m 5.2). The
  trailer's default is laden (`ballast_kg` 8,650: 15 t gross), since the trailer exists for
  the crash scenes, and it passes the gate laden.
- **(Crash zones)** The guard is the trailer's `Rear` (the crash reference reads it as
  `trailer.zone.rear.*`: its bar's and supports' beams, bent, broken and plastic work); box,
  rear frame, landing gear, kingpin plate and frame `Other`; axles and wheels `Wheel`.
  `crash.json` gauges: the tandem's spread (as `wheelbase_left/right`), `kingpin_to_axle` (the
  kingpin plate's rear edge to the rear axle), `box_width`, `box_height`, `frame_length` and
  `guard_drop` (the rear sill's lowest node to the guard's: its change in a crash is the guard
  pushed against the trailer).
- **(Open)** Brakes: the crash scenes set no inputs, so a parked trailer's tandem rolls free
  (a parked trailer's spring brakes are on) and only the landing gear's feet grip. The lamps'
  lens tints are not drawn in the studio renders. The cargo box's walls are mass and stiffness
  only (no panel to dent: `members` 80 / 160 kN a beam, *estimate*).

## 25. The front crash structure's rules (2026-11-27, `crash-ref/front-fixes`)

The audit [sedan-front-audit.md](sedan-front-audit.md) found the sedan's front 4–9 × its own
sections in the lattice and proposed six generator changes; the owner approved all six. Each is
now a rule of the generator, a switch of the design's physics block
(`engine_vehiclegen::physics::FrontRules`, `"front_rules": {...}`), so a car can be generated
with any combination and compared with the car before. **With every switch off every design's
files are byte for byte the earlier ones** (8 designs, 465 files, SHA-256 against the kept
`~/Development/rubble-artifacts/sections/gen-before-33b57f525/`). The definitions' side is
`engine-vehiclegen/src/front_rules.rs`, the rigger's `gen2/front_rules.rs`. Every measurement
below: CPU reference, the generated sedan (`beamng_feel` unless marked), S11/S12 run 0 with edge
contact, the slow push of the audit; the full tables are the audit's §8.

Tools (from `engine/`): `tools/sections/front_ab.sh TAG [rule ...] [crash=PRESET]` generates the
sedan with those rules into `out/gen/sedan_<TAG>/` and measures it (lattice cuts, push, S11, S12,
elastic energy by member); `front_ab.py TAG ...` prints them side by side (`--plot DIR`);
`front_ab_all.sh` runs the study's variants; `front_hard_rules.sh` the hard rules (8 runs × 3
contact settings × S11, S12, S01, S02, S08); `front_files.sh` which generated files a rule
changes on every design; `front_gates.sh` the gates under `RUBBLE_FRONT_RULES` (a measurement
switch: the designs' default rules for one run). `crash_ref --params design=FILE`,
`vehicle_gen_rig DESIGN --defaults`.

**25.1 The subframe mounts on the rail at its own corners** (`subframe_mounts_off_crash_box`).
- **(Fact)** `mechanical::sedan_parts` mounted the front subframe (16 beams a side, 157 kN
  yield, 400 kN strength) on the crash boxes' rear nodes too (`sh_a2_d*`, `sh_a2_u*`): beams
  from its front corners 0.38 m forward and up, across the rail's whole first bay, 277 kN a
  side beside a rail chord of 111 kN (audit §1). A front subframe bolts to the rails under its
  own corners (`sh_a4_*`, which the mount already lists). The rule takes the crash boxes' rear
  nodes off the mount's list; the mount keeps its 16 beams among the rest.
- **(Measurement)** The rails' bay loses 346 kN of yield (subframe–crash box beams 553 → 0 kN,
  both sides) and the rail's second chord shortens 48 mm by 0.39 m of push (19 mm before). Not as
  the audit predicted: the push's plateau stays at 520–530 kN from 0.3 to 0.4 m and S11's t_m,
  crush and peak do not move (restitution 0.342 → 0.322; peak 661 → 721 kN). The rails can
  shorten now, but the rest of the bay (braces, panels and the never-yielding stops, ~1.9 MN of
  yield and 1.3 MN of springs across the plane) still holds the front up.

**25.2 The crash box's bay carries the crash box alone** (`crash_box_bay_alone`).
- **(Fact)** The shell's bracing joins each crash box's front nodes to the radiator support,
  the rail station behind the box and the upper rail (`shell::lattice_defined`'s nearest-node
  bracing and the rail chain's skip beam `a1_d`–`a4`): five beams a node at the zone's 18.9 kN,
  224 kN across the bay against the boxes' own 194 kN. The rule sets every beam with one end on
  a box's front nodes and the other behind its rear nodes so that together they carry, along the
  car, [`CRASH_BOX_BAY_BRACE_SHARE`] = 0.10 of the box's chords (equal axial force each;
  **engineering estimate**: the brackets between a box's front flange and the radiator support
  fold at a small fraction of the box).
- **(Measurement)** Braces 224 → 18 kN; the push drops to 254 and 235 kN at 0.2 and 0.3 m (the
  Camry's first plateau is 200–300 kN); S11 t_m 44 → 53 ms, crush 0.39 → 0.47 m, residual 0.20 →
  0.29 m, restitution 0.342 → 0.306; S12 restitution 0.48 → 0.33.
- **(Finding) Those numbers come from a mechanism, not from the box folding.** At 0.39 m of push
  the crash box's chords are 0.19 m long (rest 0.18) while its front has moved 0.25 m back
  along the car: the box swings about its rear nodes. Its lattice cell is four nodes in one
  vertical plane (x = 0.43 m, `structure::unibody`): it has no depth across the car, so only the
  braces this rule weakens hold it in line. The same swing happens in the car before the rules,
  later (the box's span along the car reaches 0 at 0.55 m of push; 0.45 m with the braces along
  the car weakened alone, `FRONT_RULE2_ALONG=0.7`, a measurement). **Proper fix (proposal):** the
  crash box's cell at its section's four corners (70 × 110 mm, chords on both side walls), so
  its bending is its own and the braces can be weakened without leaving a hinge
  (section-matching.md §2: chords at the section's points). It adds 4 shell nodes a side.
- **(Measurement) It also breaks a hard rule:** S08 with edge contact creates more energy than
  its bar (340 J) in 5 of 8 runs (up to 2.8 kJ; 0 of 8 before, worst 203 J). That is the edge
  contact's known energy fault (`crash-reference.md`, S03/S14), which the swinging fronts' edges
  reach; it stays off until the fault or the cell is fixed.

**25.3 The crash box's stroke** (`crash_box_stroke`).
- **(Fact)** The rule gives the crash box's four chords `deformLimit` 0.73
  ([`thin_wall::crush::EFFECTIVE_CRUSH_FRACTION`], *to be verified* for the stroke use) and
  `deformLimitStress` = their yield, so the force is flat over the stroke (the solver's
  `min(limit_k.max(tc))`: no 1/L hardening). Defined beams can now carry both
  (`Car::fixed_limits`, written by `export::jbeam_files`).
- **(Deviation from the approved design, for the owner.)** The approved rule also asked for
  chords of at least 0.37 m, so the solver's `MIN_REST` of 0.1 m allows 73 %. The crash box is
  0.18 m long in its definition (and in the drawn car), and its nodes are its ends: no chord of
  the box can be 0.37 m without (a) a longer box, which changes the approved look, or (b) moving
  its rear nodes 0.19 m into the rail, which makes the rail's first bay 0.19 m long (it then
  loses its own stroke to `MIN_REST`) and gives the box's force to 0.19 m of rail. Neither was
  built. The chords lock at `MIN_REST`: 0.08 m of stroke (44 %) instead of 0.13 m; the
  shortfall is 0.05 m a box.
- **(Measurement)** Small, as the audit expected: the upper chord shortens to 0.115 m by 0.39 m
  of push (0.128 before), the push's force at 0.3 m 538 → 514 kN; S11 restitution 0.342 →
  0.355, elastic at the stop 47.3 → 50.2 kJ (not lower: the flat chords lock at their yield,
  not 1.8 × it, but the box still swings, §25.2). **S08 with edge contact creates 674 J in one
  of 8 runs** (bar 340 J): a hard rule that held before. Off.

**25.4 Stops in the crush zone yield** (`yielding_stops`).
- **(Fact)** The rigger's SUPPORT stops and seals (`Role::EdgeStop`, `Role::Bearing`: deform ∞,
  strength 150 kN) across the bumper cover's, hood's and fenders' seams never yield, so they give
  back all they hold. The rule gives each such stop ahead of the firewall (its midpoint ahead of
  the `sh_b1_*` nodes) the yield of **the strongest panel or frame beam at its weaker end**: a
  stop cannot press harder than the sheet it bears on before that sheet gives way, so the stop's
  yield comes from the panels' own definitions, not from a new constant. On the sedan it gives
  2–17 kN (the bumper cover's 6 stops 7.2 kN, the hood's 32 2.1–7.9 kN, each fender's 7
  7.2–16.8 kN): the audit's "a few kN".
  Confidence: the rule is a bound by construction; a real clip or rubber stop is weaker still.
- **(Measurement)** Never-yielding capacity across the crash-box bay 1,606 → 229 kN and across
  the rails' bay 1,334 → 129 kN; S11 restitution 0.342 → 0.282, elastic at the stop 47.3 → 35.3
  kJ, t_m 44 → 50 ms, residual 0.20 → 0.24 m; the 4 ms peak 50 → 55 g (the stops no longer
  cushion the first 10 cm). As the audit expected for the rebound (3–5 kJ less released: 12 kJ
  less held at the stop).

**25.5 The hood's fold row and the panels' buckling force** (`hood_fold_row`).
- **(Fact)** A row of hood nodes [`HOOD_FOLD_ROW_M`] = 0.20 m behind its front row (a crush
  bead's line, 0.15–0.25 m in the audit, *estimate*); its nodes are named `hd_o3*` and the front
  row becomes `hd_o4*` (5 rows of 5). The hood's and both fenders' beams that run along the car
  (|cos| ≥ 0.5) are scaled together so the largest cut across the panel carries no more than its
  sheet's buckling force × the character's panel multiple: Σ over the strips between the panel's
  lengthwise node lines of σ_y·t·b_e, b_e Winter's effective width
  (`thin_wall::crush::winter_effective_width`, AISI S100 / EN 1993-1-5 §4.4, confident), each
  line a stiffener (`engine_vehiclegen::front_rules::panel_buckling_force`). The sheet is an
  **estimate** (no closure has a defined gauge yet): mild steel 180 MPa at 0.7 mm, the hood two
  skins (outer and inner: 2 × 0.7 mm over 1.6 m² is 17.6 kg against the design's 17.9 kg), a
  fender one. A thin strip keeps about b_e ≈ 1.9 t √(E/σ_y) ≈ 44 mm whatever its width: the
  hood's four 0.33 m strips carry 44 kN (× 2 in `beamng_feel`: 89 kN against the 272 kN the
  lattice held), a fender's one 0.23 m strip 5.5 kN (11 kN against 151 kN).
- **(Measurement)** Hood and fenders across the crash-box bay 401 → 92 kN; S11 restitution 0.342
  → 0.247 (the only rule alone that meets the cited ≤ 0.25 in run 0), elastic at the stop 30 kJ,
  t_m 49 ms, residual 0.25 m, the cabin's share of the plastic work 6.1 % → 1.5 % and the front
  door opening's change at the peak 151 → 97 mm (the firewall-to-cabin span shortens 36 mm by 0.39
  m of push, 109 mm before): the panels no longer push the cabin. The audit expected "little in
  S11 (the hood lifts)": the hood and fenders together were a larger share than that. The rest
  pose's collision surface and the drawn car do not change (`crash_outlines` stills, the GLB
  byte for byte; the skins `.rskin` do, they bind the new nodes).

**25.6 The crush members at crash rate in `real_crash`** (`crush_from_section`).
- **(Fact)** With the character's front multiple at 1 (`real_crash`), the crash boxes' and
  front rails' chords take their section's mean crush force × the crash-rate factor
  (`engine_vehiclegen::front_rules::crash_rate_factor`: `thin_wall::crush::dynamic_factor` at
  [`CRASH_RATE_SPEED`] = 15.6 m/s, the Camry deck's C = 8,000 s⁻¹, p = 8): ε̇ = 0.33 V/C = 57 s⁻¹
  (the 0.33 is *to be verified*), × 1.54 for both (70 × 110 mm, C 0.09 m): crash box 45.4 → 69.9
  kN, rail 61.6 → 94.8 kN. `beamng_feel`'s 1.8 stays (the owner's choice, §13), and the rule
  changes nothing in it (the generated files are byte for byte the same). The solver has no rate
  law, so the rate is fixed at the NCAP speed: a slower crash sees the 56 km/h force.
- **(Measurement, `real_crash`)** S11 restitution 0.235 → 0.225, crush 0.480 → 0.477 m, peak 508
  → 519 kN; the push's chords crush as before. The rear rails are not included (not measured).

**25.7 Not as the audit predicted, and what is left.**
- The plateau after the crash boxes did not fall to 200–300 kN with the subframe's mounts alone;
  it fell with the bay's braces (§25.2), by a mechanism. With rules 1, 4 and 5 (those whose
  crash box does not swing early) the push is 363–527 kN from 0.2 to 0.4 m.
- **The engine never reaches the firewall** in any variant (S11: 0.22–0.25 m left), so the
  Camry's 830–920 kN peak at 30 ms has no counterpart; the front still stops the car at 0.43–0.49
  m (Camry 0.66–0.69). The audit's item 8 (the engine's place) is next, with the crash box's
  four-corner cell (§25.2).
- **The crash box swings in every variant** (§25.2): its cell is planar. This is the largest
  remaining defect of the front and blocks rules 2 and 3.
- Unverified: the folding coefficient 0.33 V/C, the 0.73 stroke fraction, the closures' sheet
  (gauge, grade, skins), the brace share 0.10 and the fold row's 0.20 m are estimates; one S11
  run per variant in the tables (8 runs in the hard-rule tables).

**25.8 Defaults (decided from the measurements, 2026-11-27): every rule stays off.** The bar
was the coordinator's: a rule is on by default only if, alone and with the others, it holds
every hard rule (`deciding-tradeoffs`) and every gate that passed before. None does:

| rule | breaks (held before) | before → with the rule |
|---|---|---|
| 1 subframe mounts | `every_design` (parked drift ≤ 5 mm) | the 4x4's front bumper row `bf_g2` 4.9 → 5.5 mm (the stability bound re-spreads the springs; the row was 0.1 mm under its bar, §22) |
| 2 bay alone | no energy created, S08 edge | 0 of 8 → 5 of 8 runs over 340 J (up to 2.8 kJ); and the box swings (§25.2) |
| 3 stroke | no energy created, S08 edge | 0 of 8 → 1 of 8 (674 J) |
| 4 yielding stops | paint inside the other car, head 60 pressed (`gen_sedan_paint`, bar 50 mm) | 21 → 53 mm (head 100: 61 → 117 mm, already failing) |
| 5 hood row, panels | paint, head 30 pressed (bar 10 mm from 0.3 s) | 8 → 21 mm; S08 continuous "turns the same sense" (angular momentum) 0 → 1 of 8 |
| 6 crash rate | `real_crash` only: momentum along and across the road, S08 edge | 0 → 1 of 8 each (it also removes `real_crash`'s own energy creation: S11 edge 717 J and S08 discrete 387 J before) |

What each gains is in the audit's §8 (rule 5 alone: S11 restitution 0.342 → 0.247, the S02 hood
folds; rule 4: paint side 60 pressed 16 → 2 mm; rule 5: paint side 90 55 → 22 mm). Every
failure above is either the solver's (the edge contact's energy, the paint's binding to a
collision skin that now folds more) or a margin that was 0.1 mm from its bar; none is fixed here
by working around it. Next, in order: the crash box's four-corner cell (§25.2), which rules 2
and 3 need; the paint's guard in the folded hood (rule 5) and the softer seams (rule 4); the
4x4's bumper row (rule 1, §22's open item).

## 26. The crash box as a closed cell (2026-11-27, `crash-ref/crash-box-cell`)

The owner's decision after §25: rebuild the crash box's lattice cell as a box first, then
re-measure the six rules. The rule is a switch like them, `crash_box_cell`
(`gen2/crash_box_cell.rs`, `engine_vehiclegen::front_rules::impact_beam_on_crash_box_corners`);
off, every design's files are byte for byte those of `33b57f525` (465 files, checked after each
change).

**26.1 The cell.**
- **(Fact)** Each crash box end gets a node at every corner of its 70 × 110 mm section: the
  definitions' nodes (`sh_a1_u*`, `sh_a1_d*`, `sh_a2_*`, on the rail's lane) move 35 mm to the
  outboard corners and an inboard pair is added (`sh_a1_ui*`, `sh_a1_di*`, `sh_a2_ui*`,
  `sh_a2_di*`): 4 more shell nodes a side, 139 in all (study rule 1: 110–140). Each corner pair
  shares its node's group mass (A1 3.5 → 2 × 1.75 kg, A2 4.0 → 2 × 2.0), so the car's mass and
  centre of mass do not move. A side's cell: four corner chords; each end face closed (four edges,
  both diagonals); one diagonal on each long face (outboard, inboard, top, bottom): it carries
  axial load, bending about both axes and torsion. Every other beam between two of its eight
  nodes is removed; the springs are fitted to the node budget again (`shell::budget`). The front
  impact beam mounts on all four front corners (its 8 beams a side kept).
- **(Decision, from section-matching.md §2 rule 3, "by role") It matches the axial mean crush
  force.** A crash box is loaded along its axis, so the cell's axial yield, the four chords plus
  the long faces' diagonals along the car, is the section's P_m (`Member::crush_n`,
  Abramowicz–Jones, 45.4 kN) × the character's front multiple (× the crash rate with rule 6 in
  `real_crash`). The diagonals keep the zone's yield (`Zone::CrashBox`, 5 kN × 1.8 = 9 kN, as the
  planar cell's), 32.1 kN along the car together; the chords take the rest, 4 × 12.4 kN
  (`beamng_feel`).
- **(Consequence) Its bending is under the section's**, as section-matching.md §2 says corner
  chords at P_m must be: about a horizontal axis the chords' 2·F·h = 2 × 12.4 × 0.11 = 2.7 kN·m
  plus the top and bottom diagonals' ~0.9 kN·m, ~3.6 kN·m, against the section's σ_y·Z = 340 MPa ×
  19,979 mm³ = 6.8 kN·m (9.6 kN·m as the same character's gauge, 1.8^0.6). A pin-jointed cell
  cannot have the wall's shear strength without the axial capacity that comes with it: with the
  long faces' diagonals at the walls' shear yield (τ_y·b·t / sin θ, `CELL_DIAG_SHEAR=1`, a
  measurement) they carry 382 kN along the car, 4.7 × P_m.
- **(Fact) The rail's first bay from the box's four rear corners.** With the closed box on the
  rail's single chord (`sh_a2_d*` → `sh_a4_*`) the box turned about its rear end; the rule makes
  that bay a pyramid from the four rear corners to the rail station behind them, together the
  rail's P_m × the multiple (4 × 28.4 kN).

**26.2 Does it fold? (Measurement, the slow push, the box's span along the car against its
chords' lengths, m.)**

| variant | 0.1 m: span / chords (m) | 0.2 m: span / chords (m) | 0.3 m: span / chords (m) | 0.4 m: span / chords (m) | 0.5 m: span / chords (m) | 0.6 m: span / chords (m) | 0.7 m: span / chords (m) |
|---|---|---|---|---|---|---|---|
| off | 0.179 / 0.177, 0.179 | 0.173 / 0.173, 0.173 | 0.123 / 0.138, 0.125 | 0.078 / 0.129, 0.113 | 0.010 / 0.142, 0.147 | -0.000 / 0.143, 0.151 | -0.000 / 0.144, 0.151 |
| cell | 0.178 / 0.178, 0.178 | 0.169 / 0.173, 0.169 | 0.119 / 0.145, 0.126 | 0.055 / 0.129, 0.119 | 0.000 / 0.135, 0.125 | -0.000 / 0.137, 0.125 | -0.000 / 0.146, 0.141 |
| cellshear | 0.176 / 0.179, 0.176 | 0.167 / 0.169, 0.167 | 0.133 / 0.147, 0.137 | 0.095 / 0.125, 0.109 | 0.006 / 0.088, 0.093 | 0.001 / 0.092, 0.099 | 0.003 / 0.090, 0.100 |
| cr1 | 0.178 / 0.178, 0.179 | 0.172 / 0.174, 0.172 | 0.136 / 0.151, 0.138 | 0.096 / 0.137, 0.119 | 0.001 / 0.148, 0.133 | 0.000 / 0.165, 0.127 | 0.000 / 0.167, 0.127 |
| cr2 | 0.178 / 0.178, 0.178 | 0.130 / 0.180, 0.176 | -0.091 / 0.184, 0.189 | -0.093 / 0.190, 0.185 | -0.101 / 0.189, 0.184 | -0.100 / 0.185, 0.192 | -0.095 / 0.184, 0.194 |
| cr3 | 0.178 / 0.178, 0.178 | 0.169 / 0.173, 0.169 | 0.117 / 0.143, 0.124 | 0.051 / 0.116, 0.107 | -0.002 / 0.120, 0.110 | -0.002 / 0.122, 0.110 | -0.002 / 0.122, 0.111 |
| cr4 | 0.178 / 0.178, 0.178 | 0.165 / 0.169, 0.166 | 0.100 / 0.136, 0.124 | 0.060 / 0.137, 0.132 | -0.000 / 0.143, 0.133 | -0.000 / 0.144, 0.133 | -0.000 / 0.147, 0.139 |
| cr5 | 0.178 / 0.178, 0.178 | 0.168 / 0.169, 0.168 | 0.098 / 0.135, 0.124 | 0.000 / 0.134, 0.127 | 0.000 / 0.134, 0.127 | -0.000 / 0.136, 0.127 | -0.000 / 0.139, 0.141 |
| cc12 | 0.178 / 0.178, 0.178 | 0.132 / 0.179, 0.176 | -0.089 / 0.181, 0.188 | -0.099 / 0.188, 0.183 | -0.112 / 0.189, 0.182 | -0.115 / 0.187, 0.184 | -0.135 / 0.185, 0.187 |
| cc123 | 0.178 / 0.178, 0.178 | 0.134 / 0.179, 0.176 | -0.085 / 0.183, 0.190 | -0.098 / 0.189, 0.186 | -0.103 / 0.187, 0.185 | -0.103 / 0.188, 0.185 | -0.109 / 0.188, 0.185 |
| cc1234 | 0.178 / 0.178, 0.178 | 0.140 / 0.180, 0.176 | -0.078 / 0.183, 0.189 | -0.098 / 0.185, 0.187 | -0.103 / 0.184, 0.186 | -0.099 / 0.183, 0.185 | -0.099 / 0.182, 0.183 |
| cc12345 | 0.178 / 0.178, 0.178 | 0.148 / 0.180, 0.176 | -0.078 / 0.185, 0.183 | -0.093 / 0.185, 0.183 | -0.096 / 0.184, 0.182 | -0.096 / 0.184, 0.182 | -0.095 / 0.183, 0.182 |
| call | 0.178 / 0.178, 0.178 | 0.148 / 0.180, 0.176 | -0.078 / 0.185, 0.183 | -0.093 / 0.185, 0.183 | -0.096 / 0.184, 0.182 | -0.096 / 0.184, 0.182 | -0.095 / 0.183, 0.182 |
| rc_cell | 0.179 / 0.178, 0.179 | 0.160 / 0.166, 0.160 | 0.084 / 0.115, 0.103 | 0.037 / 0.107, 0.103 | -0.000 / 0.113, 0.120 | -0.000 / 0.121, 0.122 | -0.007 / 0.129, 0.147 |
| rc_cr6 | 0.178 / 0.178, 0.178 | 0.163 / 0.171, 0.164 | 0.098 / 0.150, 0.131 | -0.011 / 0.163, 0.146 | -0.028 / 0.168, 0.158 | -0.029 / 0.172, 0.167 | -0.027 / 0.173, 0.169 |
| rc_call | 0.178 / 0.179, 0.178 | 0.127 / 0.180, 0.177 | -0.069 / 0.181, 0.181 | -0.091 / 0.183, 0.181 | -0.093 / 0.183, 0.180 | -0.087 / 0.183, 0.180 | -0.085 / 0.183, 0.179 |

**No. The box still turns:** at 0.5 m of push its front and rear nodes are both at the wall's
face (span 0) while its chords are 0.13 m long. The closed cell keeps its section (chords 0.12–
0.15 m, not stretched) and turns as a whole, front corners 0.11 m down and 0.06 m outboard of its
rear corners: a bending collapse of the box and the rail's first bay at a few kN·m (26.1), not a
hinge of a flat cell. With the diagonals at the walls' shear (`CELL_DIAG_SHEAR=1`) it turns the
other way (up), at the same depth. What drives it (measured): the impact beam slides off the
boxes' ends (beam to box front +28 mm at rest, −80 mm by 0.45 m), so the wall loads the boxes'
corners eccentrically. A crash box folds axially only while the bumper beam stays square on its
front plate and the rail behind it is stiff in bending; ours has a rail of one chord (§25) and a
bumper beam on mounts that yield at 20 kN. **Next (proposals, not built):** the rail's own
four-corner cell to the firewall (6 more nodes a side) and the bumper beam's mount to the box's
plate as a stiff joint, then this cell again.

**26.3 The cell with the six rules (S11 run 0, edge).** Alone the cell makes the front stiffer:
the new nodes take the shell's nearest-node bracing too (braces across the bay 224 → 298 kN),
S11 restitution 0.342 → 0.346, peak 661 → 704 kN, the cabin's plastic share 6 % → 10 %. Rule 5's
gain disappears with it (0.247 alone, 0.358 with the cell); rule 2's mechanism stays (the box
turns from 0.2 m). Full tables: the audit's §9.

**26.4 Stroke within the approved geometry (rule 3; Fact and arithmetic, nothing changed).** The
box is 0.18 m long in its definition and in the drawn car; its chords run from its front plate to
its rear plate, so the cell does not lengthen them. The solver keeps every JBeam beam's rest at
`MIN_REST` = 0.1 m or more (`explicit_beams.rs`, and in the CPU JBeam extension and four Slang
kernels: `explicit_beams_beam_phase`, `_jbeams` twice, `_centred`); it came with the solver
(785e5c91a, "a beam yielding in compression keeps at least this rest length"), with no stated
reason; the evident one is that a beam shorter than a few steps' travel can be passed through
(its direction flips at zero length).

| option | crash box stroke (of 0.131 m at 73 %) | what changes | cost, risk |
|---|---|---|---|
| leave it | 0.080 m (44 %) | nothing | 0.051 m a box unused: at 82 kN 4.2 kJ a box, 8.4 kJ of S11's 177 kJ (4.7 %) goes elsewhere (the rails, the cabin) |
| `MIN_REST` a setting: engine-wide 0.05 m, or per beam (a JBeam key) | 0.131 m (73 %, the `deformLimit` then binds) | the solver and its kernels (5 places), bit for bit CPU = GPU | the explicit bound depends on k/m, not the rest length: ω·h unchanged at 2 kHz. Pass-through: at 56 km/h a node moves 7.8 mm a step, a closing pair ≤ 16 mm: 0.05 m is 3 steps (0.1 m is 6); contact's 2 cm range: nodes 5 cm apart stay outside it. A rest under 0.05 m (`deformLimit` 0.73 on a 0.18 m beam is 0.049) needs the floor at most 0.048 m |
| a longer physics member: the box's rear corner nodes 0.19 m into the rail (chord 0.37 m) | 0.131 m with `deformLimit` 0.35 (or 0.27 m at 0.73: twice the box's) | the rail's first bay 0.38 → 0.19 m, its stroke 0.28 → 0.09 m | the drawn car stays (physics nodes only); 0.19 m of rail then crushes at the box's force or not at all: the front's travel is the same, its force order is not the car's |
| the box's front nodes on the impact beam's rear face | none: the beam's rear face is the box's front plate (z within 1 mm) | – | – |

Hard rules on 8 runs × discrete/edge/continuous × S11, S12, S01, S02 (the 4x4), S08, judged by
`crash_reference::verdict` (`crash_verdict`; known failures listed in the scenarios do not fail,
new ones do; `off` is ok everywhere). Variants with one file are S08 edge only, the setting where
the edge contact's energy fault shows:

| variant | settings judged | new failures (scenario, setting: criterion, runs) | known failures that now pass in every run |
|---|---|---|---|
| off | 15 | none | – |
| r1 | 15 | S08 continuous: turns the same sense as the other 2/8 | – |
| r2 | 1 | S08 edge: no energy created 5/8 | – |
| r3 | 1 | S08 edge: no energy created 1/8 | – |
| r4 | 15 | none | S08 continuous: the common centre of mass stays still |
| r5 | 15 | S08 continuous: turns the same sense as the other 1/8 | S08 continuous: the common centre of mass stays still |
| all | 15 | S08 edge: no energy created 1/8 | S08 continuous: the common centre of mass stays still |
| c12 | 1 | S08 edge: no energy created 5/8 | – |
| c123 | 1 | S08 edge: no energy created 8/8 | – |
| c1234 | 1 | S08 edge: no energy created 3/8 | – |
| c12345 | 1 | S08 edge: no energy created 1/8 | – |
| rc_off | 15 | S08 continuous: momentum across the road 2/8, S08 continuous: turns the same sense as the other 5/8, S08 discrete: momentum along the road 1/8, S08 discrete: no energy created 2/8, S11 discrete: no energy created 1/8, S11 edge: no energy created 1/8, S12 continuous: no energy created 1/8 | S11 discrete: restitution within the 56 km/h sedan fleet's; S11 edge: restitution within the 56 km/h sedan fleet's |
| rc_r6 | 15 | S08 continuous: momentum across the road 1/8, S08 continuous: turns the same sense as the other 5/8, S08 edge: turns the same sense as the other 3/8 | – |
| cell | 15 | S08 continuous: momentum across the road 2/8, S08 continuous: turns the same sense as the other 2/8, S08 edge: turns the same sense as the other 1/8 | – |
| cr1 | 1 | none | – |
| cr2 | 1 | S08 edge: turns the same sense as the other 2/8 | – |
| cr3 | 1 | none | – |
| cr4 | 1 | S08 edge: no energy created 2/8 | – |
| cr5 | 15 | none | S08 continuous: the common centre of mass stays still |
| call | 15 | none | S08 continuous: the common centre of mass stays still |

With the cell, rules 2 and 3 no longer create energy in S08 edge (worst 296 and 69 J against 2.8
kJ and 674 J without it); rule 4 still does (2 of 8). The cell alone fails S08's own laws in 2 of
8 continuous runs (momentum across the road, 540 N·s against the 450 bar) and its "turns the same
sense" in 3 runs; with rule 5 or with every rule on, S08 holds every criterion in every setting.
S08's laws are chaotic in our runs (the same variant's run-by-run spread decides them), so the
one-rule-at-a-time standard reads them run by run.

Gates (`front_gates.sh`, `RUBBLE_FRONT_RULES`; `gen3_rig` on the generated sedan), before / the
cell alone / all seven switches:

| test | before | cell | all seven |
|---|---|---|---|
| `engine-vehiclegen` lib (63), `crash_zones`, `mechanical`; authoring `crash_zones`, `truck_cab`, `box_trailer`, `sedan_energy` (6), `crash_invariants` (9), `rig_export` (2), `skin_lint` (3), `paint_binds_skin` (1) | pass | pass | pass |
| `every_design` (≤ 5 mm parked, nothing bent) | pass (4x4 `bf_g2` 4.9 mm) | pass | pass |
| `generated_vehicle_lint` | the two listed failures | the same rules on the same designs, every line identical | the same two tests fail; inside them (rule 5's hood row and triangles): Mach 1 skin winding 4 → 6 edges (`bb_o10-11`, `bb_o15-16`), Mach 1 gasser inward-facing triangles 54 → 56, the 4x4's contacter pairs inside the contact range 21 → 23, more open edges on the Mach 1s and the 4x4 (holes 1 each, as before) |
| `gen3_rig::rest_fidelity_at_spawn_and_parked` (≤ 1 mm, ≤ 1°; fails before) | spawn 0.105 mm / 0.05°, parked 0.065 mm / 1.090° | 0.105 mm / 0.05°, 0.065 mm / 1.110° | parked 0.065 mm / 1.097° |
| `gen_sedan_contact` | the six listed failures | the same six | the same six |
| `continuous_contact` | the three listed | the same three | the same three |
| `gen_sedan_paint::accept_head_30_pressed` (10 mm from 0.3 s) | pass, 8 mm | pass, 2 mm | pass |
| `gen_sedan_paint::accept_head_60_pressed` (50 mm) | pass, 21 mm | pass, 14 mm | pass |
| `gen_sedan_paint::accept_side_90` (listed failing) | fails, 55 mm | **passes**, 48 mm | **passes** |
| `gen_sedan_paint::accept_side_60_pressed` (listed failing) | fails, 16 mm | **passes**, 0 mm | **passes** |
| `gen_sedan_paint::accept_head_100` (listed failing) | fails, 61 mm | **passes**, 32 mm | fails |
| `gen_sedan_paint::own_paint_ends_apart` (listed) | fails | fails | fails |

The visual mesh: every design's `.glb` byte for byte the same with the cell (and with every
rule); the collision surface at rest is the same in the stills (`stills_S11_side_off_vs_cell.png`);
the skins change (`.rskin`: the body binds the new nodes) and the rest fidelity holds as before.

**26.5 Defaults.** **Every switch stays off by default, the cell included.** The standard (the owner's): on only if,
alone and together, it holds every hard rule and gate that held before.

| switch | alone: what stops it | category |
|---|---|---|
| `crash_box_cell` | S08 continuous: momentum across the road 2/8 (540 N·s, bar 450) and "turns the same sense" 2/8; S08 edge "turns the same sense" 1/8. And it does not do what it is for: the box still turns (§26.2) | (c) S08's own laws (momentum, the yaw symmetry), not the edge energy fault |
| 1 subframe mounts | `every_design`: the 4x4's bumper row 5.5 mm (bar 5); S08 continuous "turns the same sense" 2/8 | (c) |
| 2 bay alone | S08 edge no energy created 5/8 (2.8 kJ) | (a) the edge contact's energy fault |
| 3 stroke | S08 edge no energy created 1/8 (674 J) | (a) |
| 4 yielding stops | paint, head 60 pressed 53 mm (bar 50) | (b) the owner's paint limits |
| 5 hood row, panels | paint, head 30 pressed 21 mm (bar 10); S08 continuous "turns the same sense" 1/8 | (b) and (c) |
| 6 crash rate | `real_crash` only: S08 continuous momentum across 1/8, "turns the same sense" (edge 3/8) | (c) (`real_crash` before the rule already fails S08's and S11's laws: momentum, energy) |

**Together:** the cell with rule 5, and all seven switches on, hold every hard rule in all 15
settings and every gate that held before (and three listed paint failures pass with the cell;
side 90 and side 60 pressed with all seven). The one-at-a-time standard still keeps them off,
because the cell alone fails S08's momentum in 2 of 8 continuous runs: those laws are decided run
by run by chaotic two-car contact, so a set can pass where its members fail. That is a conflict
the rule does not order: the owner's call. **All seven together** measure (S11 run 0): t_m 54.5
ms, crush 0.507 m, restitution 0.315, residual 0.307 m, peak 535 kN at 40 ms; S12 t_m 66 ms,
restitution 0.301 (Camry 69–75 ms, 0.11–0.15). The cell is necessary for rules 2 and 3 (their
energy creation goes away with it) but not sufficient for the box to fold.

**If the owner switched a set on, what would have to change** (none was changed here):
`tests-expected-failures.txt` loses `gen_sedan_paint::accept_side_90` and `accept_side_60_pressed`
(they pass; with the cell alone `accept_head_100` too); S08's known failure "the common centre
of mass stays still" in continuous contact passes in every run with rules 4 or 5 and with all
seven (`crash_verdict`: "remove the entry"); in `real_crash` without rule 6, S11's discrete and edge
restitution known failures pass; the scenario matrix's car (`out/gen/sedan_new`), its saved
states and the portable fixtures, the site's `__mods/*_new`, and the crash reference's
`crash-reference.md` §4.3 rows are regenerated; the generated vehicles' JBeam and `.rskin` files
change (the `.glb` does not).

## 27. The front load path from the Camry's (2026-11-27, `crash-ref/front-load-path`)

The owner's decision after §26: stop adding switches on the old lattice; read how a real car's
front is connected and design the load path. Full account: [front-load-path.md](front-load-path.md).

- **(Fact, the 2012 Camry's deck)** The crash box is the rail's own front (92 × 163 mm, 1.7 mm,
  0.205 m, gauge steps to 2.06 and 2.65 mm behind it); the bumper beam (B-section 61 × 116, 1.16 mm,
  1300 MPa) is **bolted** (three a side) to a short box bracket on it; the subframe hangs under the
  rail just behind the crash zone and under the toe pan at the kick-down; the upper rail is its own
  thin member to the A-pillar; the rail ends at the firewall and continues under the floor. Free
  distances: beam to engine 0.337 m, engine to firewall 0.249 m. The members through the calculator
  reproduce the tests' sequence (first plateau ≈ 295 kN from the two crash zones and upper rails,
  the engine's peak at 0.40–0.43 m, the second at the firewall at ≈ 0.62 m).
- **(Fact) What the generator lacked**: a planar bumper beam on 20 kN mounts to the box's two lane
  nodes; a single-chord rail; the subframe mounted on the crash box, the apron and the radiator
  support; braces across every bay; engine stops that load the block after 10 % of their length; the
  engine 0.08 m further back than the Camry's proportion (drawn: not moved).
- **(Rule) `front_rules.load_path`**, one switch (off: every file byte for byte as before; on: no
  `.glb` changes): closed four-corner cells from the box to the firewall, each bay at its section's
  P_m, flat, end faces held in shape, diagonals at most a quarter; nothing else across a bay above
  the brace share; the beam on a bolted plate on the box's four front corners; the subframe on the
  rail stations above its corners; the upper rail at its own section; rules 1, 4, 5 called; the
  engine's stops engage at the block's gap. `LOAD_PATH_STEPS` builds steps one at a time.
- **(Measurement)** S11 run 0: t_m 44 → 73 ms (Camry 71–76), crush 0.39 → 0.70 m (0.66–0.69),
  residual 0.20 → 0.54 m (0.55–0.58), mean deceleration 35.9 → 21.7 g (21.0–22.7), restitution
  0.342 → 0.246 (0.06–0.10), peak 661 kN at 20 ms → 491 kN at 44 ms (830–920 at 30 ms). S12 is now
  too soft (t_m 99 ms, crush 0.55 m against 69–75 ms and 0.48 m).
- **(Finding) The cells turn, they do not fold.** Each bay shortens in order and the beam stays on
  the boxes, but a bay loses its span while its chords keep their length: a pin-jointed cell
  crushing at its section's P_m has no bending reserve (every chord at its yield), where the real
  section folding at ≈ 0.3 of its squash keeps most of σ_y·Z (Camry crash zone 16.9 kN·m against the
  cell's ≈ 4.5). Any eccentricity (the subframe at `a4`, the kick-down at `a5`) turns it. Fixing
  that needs the solver's beam law (a compressive yield below the tensile, or a peak then a plateau)
  or many more nodes: the owner's decision.
- **(Measurement) Hard rules**: S08 edge creates 1.45 kJ in 1 of 8 runs and S12 continuous 107 J in
  1 of 8 (bars 340 and 89 J): **off by default**.

## 28. A lattice rail buckles before it folds (2026-11-27, `crash-ref/rail-content`)

Full account: [beam-yield-law.md](beam-yield-law.md) §9 (`front_fold`, `tools/beam-law/fold.sh`).

- **(Measurement)** With load path + crush law, no crush cell yields in any mode in S11 or S12:
  the rail's moment at `a4` reaches 11 % of its collapse moment, its axial force 38 % of its peak.
  The bays shear, turn and yaw elastically (span −0.07 to −0.26 m, chords within 2 cm of rest);
  the subframe's load at `a4` is moderate (20–46 kN). The §27/§5.3 hypothesis (a bending hinge at
  the subframe station) is refuted.
- **(Rule, not a fix) Judge a lattice member by its stiffness against its strength**, not by its
  strength alone: the elastic rotation to its collapse moment, M_c/(k·h²), and its shortening to its
  peak, P/k, must be small (a steel rail: 0.02 rad, 0.6 mm). The sedan's rail cell: 0.9 rad and
  52 mm, because the chords' k (1.3 MN/m, set by the 2 kHz node budget) is 69 × below E·A/4/L. A
  member whose lattice buckles as a whole below its crush force will not fold whatever its yield
  law; check this before tuning yields.
- **(Measurement) What content cannot do**: Camry sections (the moment and the lever grow
  together), the chords' share of the budget (k × 2 at most), compression-strong face diagonals
  (the bays then turn whole), no first-buckle peak (the boxes fold 4–5 cm, still turn): none folds a
  rail bay. The rear rail as cells was not built (no nodes behind `a5`; it cannot change the
  above). Folding needs a solver or cost decision (implicit cell modes, sub-stepping, or heavier
  or more stations).

## Changelog

- 2026-12-02: §30, every car on one scale (`crush_profile.py`): the converted cars' and BeamNG's patterns the generated sedan lacks, as rules.
- 2026-11-27: section 28, the lattice rail buckles before it folds (measured mode by mode; content does not reach it).
- 2026-11-27: section 27, the front load path read off the Camry and built behind one switch (measured; the cells turn; off).
- 2026-11-27: section 26, the crash box as a closed cell (built, measured: it still turns; the six rules again; stroke options; defaults).
- 2026-11-27: section 25, the front crash structure's rules (six switches, measured alone and together; defaults; the crash box's planar cell).

- 2026-11-27: section 24, the parked 53 ft dry van `box_trailer` (sources, the FMVSS 223/224 guard and its strength test), the laden tractor, the hull's ear fix.
- 2026-11-27: section 22, the 4x4's mass built up part by part (1,410 → 1,897 kg of nodes; the lint's `mass` passes), the axle split, strengths checked, S02 at the new mass.
- 2026-11-27: section 23, the heavy tractor `truck_cab`, the parts-only rigger, published figures.
- 2026-11-27: section 22, the 4x4's kerb (2000 kg, the Xterra's) and why the rigged mass stays 1410 kg; `crash.json`.

- 2026-11-27: section 20, glass binding: a pane interpolates its frame (the 4x4's windscreen spike).
- 2026-11-27: section 19, two coplanar overlaps fixed in the rigger (a hull face's inside point, a quad's second diagonal).
- 2026-11-24: section 18, adding a vehicle (the registry, variant or standalone, what the rigger needs, the gate); mach1_gasser (pose, per-axle wheels) and suv_4x4 registered.
- 2026-11-16: section 17, dark patches in a crushed car's paint (closed solids' back faces).
- 2026-11-14: section 16, hinges that snap instead of bending.
- 2026-11-13: section 14: the GPU kernels carry the centred damping's objective form; on by default for CPU and GPU.
- 2026-11-13: section 15, jello against the ETK (modes in band, kerb not), collisions inside one car.

- 2026-11-13: section 14, energy bombs: the gapped stops, the centred damping on spinning parts, the lint's rules and the tests.

- 2026-11-13: section 13, the new body crashed against the ETK; the crash character setting.

- 2026-11-12: first version.
- 2026-11-12: linked the BeamNG structure study (`beamng-structure-study.md`): every node at Σk/m ≈ 7–10e6 s⁻² (whole-car ω·h 1.80–1.90), the 131-node shell specification and 24 lint rules.
- 2026-11-13: section 12, the body rebuilt from definitions (structure, mechanical parts, shell lattice); the rigger integration and all measurements still to do.

## 29. The strength target is the real car; real steel mapped to 2 kHz (2026-11-27, `claude/crash-reference-suite`)

- **(Decision, owner, 2026-11-27) The target is real crash data, not another game's car.** "Real"
  means instrumented tests of real cars (NHTSA's films, load-cell walls and accelerometers:
  `engine/docs/crash-reference/`) and finite-element models of them. A car's strength is calibrated
  to that. The solver stays explicit at 2 kHz, as BeamNG and Rigs of Rods are: that trade-off is
  accepted, never worked around with an implicit solve or a smaller step. What the step cannot
  carry (real steel's stiffness) is adjusted in the generator, as a stated mapping from the real
  section to the lattice, never in the solver or in contact.
- **(Change) The default crash character is `real_crash`** (`physics::CrashFeel::default`): every
  member at its own section, gauge and grade. It was `beamng_feel` (front 1.8, towers and cabin
  1.5, panel yield strain 2.0: the ETK's level, the 2026-11-13 bar). `beamng_feel` stays as a
  named preset for comparison. This replaces §13's "the ETK's look and feel is the primary bar,
  the real bands are the guard": the real bands are the bar.
- **(Fix) The four-doors' front seats stand beside the front door.** `Lines::seat_row`
  (`Gear::seat_row`): the floor row of the front seat's front cross member, 2 for the sedan,
  wagon, police sedan and 4x4 (feet on rows 2 and 3: mid footwell and the B-pillar), 3 for the
  two-door Mach 1 (as before). Until now every car used rows 3 and 4, which put a four-door's
  front seats, and the driver's 75 kg, behind the B-pillar beside the rear door (the sedan's
  seat 1.64-2.25 m behind the front axle; its front door 0.57-1.60 m). Now 1.10-1.64 m. The front
  cross member meets the floor longitudinal there, so it is in two lengths butted to the
  longitudinal's flanges. Found by the side pole (S13), whose aim had been read from the seat.
  - Sedan mass centre: 1.430 m → 1.393 m behind the front axle (0.505 → 0.492 of the wheelbase);
    1,409.7 kg unchanged. S13's pole moved with it (impact line 1.318 m, still 0.075 m ahead of
    the centre of mass).
  - `reference_sedan_is_pinned`'s triangle total 465,982 → 465,926 (the cross member's hidden
    ends); every named part's count unchanged.
- **(Measurement, not changed) The axle split is a rear-drive car's.** By part
  (`sedan/*.jbeam`, node weights): body 487 kg at 0.60 of the wheelbase, engine 170 kg at −0.03,
  transmission 45 kg at 0.21, differential 42 kg and rear subframe 42 kg at 1.0, tank 40 kg at
  1.15. 50.8 % front. A front-drive Camry is 58 % front (centre of mass 0.42 of the wheelbase):
  it has no rear differential or driveshaft and its transaxle sits on the front axle. This is the
  sedan's layout (§22's open question), not a misplaced part, so it is not changed here; a
  comparison with a front-drive car has to allow for it (S13 does, by aiming on the centre of
  mass).
- **(Measurement) The mapping, as a table** (`examples/strength_map`, the sedan as defined; it
  reads the generator, changes nothing). A chord's yield force is its section's real mean crush
  force; its spring is what the step allows (Σk/m ≤ 8.5e6 s⁻², ω·h ≤ 1.85), 24 to 76 times softer
  than E·A of the section. So it stretches that much further before it yields:

  | member | section, gauge | real E·A (MN) | real mean crush (kN) | real strain at that force | lattice k·L (MN) | lattice yield (kN) | lattice strain at yield | softer by |
  |---|---|---|---|---|---|---|---|---|
  | crash box | 70 × 110, 1.5 mm HSLA | 111.5 | 45.4 | 0.04 % | 1.46 | 45.4 | 3.1 % | 76 × |
  | front rail | 70 × 110, 1.8 mm HSLA | 133.4 | 61.6 | 0.05 % | 3.17 | 61.6 | 1.9 % | 42 × |
  | rear rail | 60 × 90, 1.6 mm HSLA | 98.6 | 47.6 | 0.05 % | 4.17 | 47.6 | 1.1 % | 24 × |

  By zone, the elastic energy the shell holds with every beam at its yield (what it can give
  back): crash box 0.3 kJ, front rail 2.3, towers 1.2, cabin 16.0, sill and door-frame primaries
  29.8 (median yield 57.5 kN at 17 mm, 3.1 % of length), pillars 4.7, bows 0.7, rear rails 1.5,
  tail 2.4: 58.9 kJ in all. The 56 km/h wall brings 175 kJ and the car leaves with 9-12 kJ
  (restitution 0.23-0.26); a Camry leaves with 1-2 kJ (0.06-0.10).
- **(Reading, not yet a fix)** The rebound is elastic energy stored at forces below yield, and
  most of the capacity is in the cabin and the sill primaries, which in a frontal are loaded
  well below their yield and so return all of it. Two things follow for the mapping, both in
  the generator and both within BeamNG's method: (1) what a soft chord must carry over from the
  real member is its mean crush force and the energy it absorbs, not its first peak, which it
  cannot reach before buckling (§28); (2) the energy a zone returns is set by its beams'
  damping and by how far below yield it works, so the cabin's rebound is a damping and
  load-path question, not a strength one. Neither is changed here: the next step is to measure
  the elastic energy by zone at maximum crush in S11 (`sedan_s11_stored_energy`) on this car
  and set the cabin's return against it.
- **(Results, CPU reference, 8 jittered runs, the sedan as defined with the seats moved)**
  against the Camry tests (S11 and S13 edge contact, S14 discrete):

  | | `beamng_feel`, run 0 (before) | as defined, 8 runs (now the default) | Camry |
  |---|---|---|---|
  | S11 dynamic crush (m) | 0.39 | 0.46-0.50 | 0.66-0.69 |
  | S11 restitution | 0.34 | 0.23-0.26 | 0.06-0.10 |
  | S11 time of maximum crush (ms) | 44 | 57-58 | 71-76 |
  | S11 wall force peak (kN) | 661 at 20 ms | 505-530 at 32-36 ms | 829-921 |
  | S13 pole force (kN) | 275 | 258-275 | 191-197 |
  | S13 crush at the pole, peak / residual (mm) | 341 / 110 | 348-397 / 165-223 | 379-394 residual |
  | S14 struck side's crush, peak / residual (mm) | 156 / 51 | 171-293 / 79-181 | 258-275 residual |
  | S14 struck car's lateral speed change (m/s) | 9.27 | 8.83-9.26 | 6.6-6.8 |

  S11's asserted restitution rule (at most 0.25) failed 8 of 8 runs before and now fails 3 of 8
  (4 of 8 with continuous contact): recorded as intermittent. New on this car, recorded for
  review: continuous contact creates energy over the 0.1 % allowance in S11 (1 run, 178 J against
  177) and S13 (2 runs, 67-74 J against 57), and one car of S08's two turns the other way in 1
  of 8 runs with edge contact and 2 of 8 with continuous (`engine/docs/crash-reference.md`,
  "Currently failing").

## 30. Every car on one scale: what the converted cars and BeamNG's have that the generated sedan lacks (2026-12-02)

The owner's question: the cars converted from the government's finite-element models look,
act and crumple well; the BeamNG cars do; the generated sedan is good but does not always
crumple right. Which patterns do the first two share that the generator does not yet build
in? Measured here on one scale, with one tool, so that the answer becomes rules the
generator holds by construction and not a car tuned by hand.

**The tool.** `tools/beamng-structure-study/crush_profile.py DUMP.json ... [--html PAGE]
[--json OUT]` reads the `structure_dump` files `analyze.py` reads (any JBeam folder: the
generated designs, a converted car's folder, a BeamNG mod; `run.sh` shows the dump's
command, `RUBBLE_CENSUS_CARS="name=<folder>,<model>,<file.pc>"`). It classes every beam by
its part (structure, closure, subframe, lump, running gear, interior), leaves the lumps'
own beams out (an engine block's are hundreds of kN each and hide the body's), and reports
the body's yield force across 20 planes nose to tail, by height, across the cabin's width
and down through the roof, the elastic energy held at yield, and each node against the
2 kHz budget. `--html` draws every car the same way on one page: side, top and floor-level
views with each beam coloured by its yield force, seven cross-sections, and the profiles
overlaid. The page holds the cars' geometry: local only, like the dumps.

The yield force of a plane is an upper bound (a lattice buckles before every member
yields): it ranks cars and zones, it is not a crash force.

**Cars:** the generated sedan (main, 2026-12-02), five converted cars (the acceptance
run's, `docs/handoff/fe-import.md`), and BeamNG's ETK K-series, CCF, Vertex and full-size
SUV (`beamng-structure-study.md`'s).

### 30.1 What was measured

Body structure and closures only, kN:

| | generated sedan | converted (Camry, Rogue, Taurus, Yaris) | BeamNG (ETK, CCF, Vertex) |
|---|---|---|---|
| front (median plane, nose to 25 % of the length) | 777 | 393, 620, 608, 599 | 511, 1028, 873 |
| cabin (35 to 65 %) | 2,058 | 1,955, 2,843, 1,320, 1,520 | 1,967, 4,728, 1,372 |
| **cabin over front** | **2.65** | **4.97, 4.59, 2.17, 2.54** | **3.85, 4.60, 1.57** |
| hood and fenders, along the car, in the front | 262 | 40, 58, 82, 72 | 196, 0, 422 |
| median yield of a front beam | 7.2 | 2.8, 2.7, 3.1, 3.8 | 7.4, 4.8, 8.5 |
| median yield of a cabin beam | 10.9 | 9.5, 7.0, 4.5, 7.9 | 12.0, 15.0, 7.0 |
| share of a cabin plane in its 8 strongest beams | 20 % | 34, 39, 38, 31 % | 17, 29, 17 % |
| strongest door beam crossing the cabin | 26 | 128, 39, 54, 78 | 30, 53, 29 |
| across the cabin's width (side impact) | 311 | 643, 798, 487, 432 | 846, 1,046, 413 |
| down through the roof, over the car's weight | 41 | 61, 39, 26, 57 | 57, 97, 67 |
| mass in the front quarter | 30 % | 41, 43, 35, 34 % | 28, 28, 35 % |

The pickup (body on frame) is flat by design: 1,284 front, 2,030 cabin, 1,651 rear.

The same 56 km/h wall (S11, one run each, default contact; `crash_ref S11 --run 0 --json`):

| | generated sedan | converted Camry | converted Rogue |
|---|---|---|---|
| front beams bent | 35 % | 61 % | 64 % |
| plastic work in the hood band (front, upper) | 33 % | 17 % | 19 % |
| plastic work in the cabin | 3.8 % | 13.9 % | 21.5 % |
| cabin beams bent | 6 % | 24 % | 30 % |
| door opening, peak / left over (mm) | 137 / 47 | 39 / 14 | 146 / 43 |
| wheelbase shortens, peak (mm) | 44 | 212 | 337 |
| dynamic crush (m), peak deceleration (g, CFC 60) | 0.46, 39 | 0.50, 64 | 0.58, 68 |

What the 2 kHz step leaves is the same for every source: with every beam at yield the body
holds 120 to 170 kJ of elastic energy, 75 to 90 % of a 56 km/h crash's (sedan 154, Camry
144, ETK 124), and the yield strain is 1.2 to 3 % against steel's 0.2 %. The springs cannot
rise (the node budget; the converted cars sit at 0.77 of it at the median and exactly at
it at the 95th percentile, by construction). So nothing below asks for stiffer beams: every
rule is about where the yield force and the mass are.

### 30.2 The patterns, as rules a generator can hold

1. **A flat, soft front, then a step.** The converted Camry's body carries 370 to 460 kN
   at every plane of its first 20 %, then 650, 1,400 and 2,000 kN across the firewall; the
   ETK is 500 to 650 kN for 30 % and then 2,000. The sedan climbs through its front (350,
   750, 780, 810, 1,280) and its step is 2.65 times, where the passenger cars built from
   real steel are 4.6 to 5. *Rule: the cabin's median plane is at least 4 times the
   front's; the front's planes between the bumper beam and the firewall stay within
   ±30 % of each other.* (The Taurus and the Yaris are at 2.2 and 2.5: a 2001 design and a
   small car with a short nose; the rule is the modern sedan's.)
2. **Panels are skin.** The converted hoods and fenders carry 40 to 82 kN along the car;
   the sedan's carry 262, and its hood band takes a third of the crash's plastic work
   (the converted cars' a sixth). The typical front beam yields at 2.7 to 3.8 kN on the
   converted cars and 7.2 kN on the sedan, which is why 61 to 64 % of their front beams
   bend in the wall and 35 % of the sedan's: their front crumples everywhere, the
   sedan's in fewer, stronger members. *Rule: outer panels' yield comes from their own
   sheet (thickness times yield stress times the width a beam stands for), not from a
   zone's table; hood and fenders together carry at most a fifth of the front's lengthwise
   yield.* (§25.5's `hood_fold_row` is this rule for the hood; it is off.)
3. **The safety cage is a ring of a few strong members.** On the converted cars 31 to
   39 % of a cabin plane is in its eight strongest beams (sills, the floor's tunnel and
   cross-members' ends, roof rails), at 80 to 130 kN each; on the sedan 20 %, its strongest
   57 kN. The strength is the same in total (2,058 against 1,955 kN) and spread thin.
   *Rule: sills, A and B pillars, roof rails and the door ring take their yield from their
   closed section at the grade their steel has (the press-hardened ring is 1,000 to
   1,500 MPa; the front rails 350 to 600), and the panels between them from their sheet.*
4. **Doors carry a beam.** The converted doors have a member of 39 to 128 kN along the
   car at the belt or below (the side-impact beam); the sedan's strongest door beam is
   26 kN. With it the cabin's width carries 430 to 800 kN across; the sedan's 311.
   *Rule: every side door has an intrusion beam from hinge pillar to latch pillar, its
   yield from its tube; the cabin across its width carries at least 430 kN on a 1.4 t
   sedan (the lowest of the converted passenger cars).*
5. **The wheels and the engine move.** In the wall the converted cars' front wheels are
   driven back 0.21 to 0.34 m (the wheelbase shortens); the sedan's 0.04 m. Their front
   quarter holds 34 to 43 % of the mass (engine with transaxle 290 to 590 kg, from 3 to
   30 % of the length, plus a subframe of 140 to 180 kg); the sedan's 30 % (engine 299 kg
   from 7 %). A sedan's subframe beams carry 800 to 1,500 kN across the front planes,
   more than its rails and panels together. *Rule: lumps have their real mass at their
   real place; a subframe and its mounts yield at their own section's and bolts' force, so
   the wheel and the engine travel into the firewall's foot in a crash and the footwell,
   not the hood, is where the cabin is tested.* (§25.7 and §27 record the engine's
   position; this adds the wheel's travel as the measure.)
6. **Break ratios are narrow.** Where a beam can break at all, its break force is 2 to
   3.8 times its yield on the converted cars and on the sedan; BeamNG's range is 0.8 to
   8. No new rule: the converter's is the sedan's.

### 30.3 What follows for the generator

The converted cars hold these patterns because nothing in them comes from a table: each
beam's yield is a cut through the real sheet between its two nodes (`fe_import::strength`:
area, thickness, flow stress, the section's mean crush or collapse force), each node's mass
is the steel nearest it, each spring is fitted to the 2 kHz budget, and 108 band rules fail
the conversion when one is broken. The generator's shell takes its yields from nine zones
(`gen2/shell.rs` `Zone::values`), which is where the even green of its drawing comes from.

So the route to "a shape in, a car out, every best practice held" is one back end, not more
zone numbers: a generated design is already solid parts with a sheet thickness and a
material (`generated-vehicle-principles`: one definition a part gives its drawing and its
physics). Written out as the converter's neutral summary (parts as triangles with thickness
and material, joins, lumps with their mass), it goes through the same reduction, strength
cuts, fit and rule gate as a government model. The rules of 30.2 then hold for the same
reason they hold on the Camry, and the same page and tables check any new car. What the
generator must add is what a styling surface does not carry: the members inside the skin
(rails, sills, pillars, the door beam, cross-members) as closed sections with their grade.
Rules 1 to 5 are the checklist for that list.

### 30.4 Built: a generated design through the converter's back end (2026-12-02)

`gen2::fe_summary` writes a design as the converter's neutral summary; `fe_convert` reduces
it unchanged:

```text
cargo run --release -p engine-softbody-lab --example gen_summary -- sedan --out out/gen-fe/sedan/summary
cargo run --release -p engine-softbody-lab --example fe_convert -- out/gen-fe/sedan/summary --out out/gen-fe/sedan/car --park 1
```

What is written, all from what the design states: each body-in-white member with a solid as
sheet at its gauge and grade; the body shell's faces shared among the members that are its
skin (pillars, rails, floor, quarters) by the nearest of their nodes, a closed section taking
both walls and a pressed panel the outer; closures as their two panels at 0.7 mm (the one
table: the generator has a mass for a door and no gauge), their mass the design's; glass as
glass, covers and trim as plastic; bumper beams and subframes as sheet, their gauge from
their mass; every other mechanical part a block of its mass; hinges, latches and bolts at
the design's markers; mounts at the nodes they reach (only the engine and its transmission
are one block). Added by rule, not stated by the design: a side door's intrusion beam
(§30.2 rule 4). Meshes are refined to 25 mm edges.

The sedan: 128 parts, 1,449 kg. The reduction finds the body (53 parts), four doors, hood,
lid, both bumper beams, the engine and five other lumps, four hubs and wheels with no
hint: 403 nodes, 3,009 beams, no hard lint failure, parked 1 s with 8.8 mm of drift and
nothing broken. Host test `fe_summary`.

| | sedan (zone table) | **sedan (back end)** | converted Camry | converted Rogue |
|---|---|---|---|---|
| front / cabin yield (kN), ratio | 777 / 2,058, 2.65 | **234 / 1,087, 4.65** | 393 / 1,955, 4.97 | 620 / 2,843, 4.59 |
| S11 crush (m), stop (ms), peak (g) | 0.46, 58, 39 | **0.51, 57, 54** | 0.50, 53, 64 | 0.58, 56, 68 |
| front beams bent | 35 % | **67 %** | 61 % | 64 % |
| plastic work in the hood band | 33 % | **18 %** | 17 % | 19 % |
| wheelbase shortens (mm) | 44 | **172** | 212 | 337 |
| door opening, peak / left over (mm) | 137 / 47 | **72 / 6** | 39 / 14 | 146 / 43 |
| cabin beams bent, plastic work in the cabin | 6 %, 3.8 % | **42 %, 19 %** | 24 %, 14 % | 30 %, 22 % |
| restitution | 0.23 | **0.34** | 0.25 | 0.24 |
| energy created (J) | 0 | 0 | 0 | 0 |

Rules 1, 2 and 5 of §30.2 now hold with no number tuned: the step is the Camry's, the front
crumples everywhere, the panels are skin, the wheels move. What does not: **the design
declares half a real car's steel.** Its body-in-white sums to 200 kg of sheet (a sedan's is
300 to 350): one wall where a real member has an outer, an inner and a reinforcement (the
B-pillar's sheet is 1.1 kg, a real one 6 to 8; a sill 9 kg against 15 to 20; the roof panel
has no nodes and so no sheet of its own here). So the cabin's planes carry 1,087 kN where
the Camry's carry 1,955, the side 154 against 643, the roof 228 against 839; 42 % of the
cabin's beams bend in the wall and the car rebounds more (0.34). The reduction says the
same in its own rules: nine not met, of which Y5 (the least cabin station holds 0.78 of
what the front's peak asks) and Y1 are this, C1 and C9 are the collision skin (160
triangles where the band is 236 to 414: the generator's 25 mm refinement of large flat
faces is not a real model's mesh), M2, M3 and N5 are mass shares within 2 % of their bands.

**Later the same day.** The bridge gives the pillars, the roof's rails, headers and bows
both of the shell's walls (they are closed sections; the design's `Section` says `Panel` for
every member on the shell, so the member's kind decides) and the roof panel the shell's
upward faces at roof height (it has no node to be found by). Body sheet 370 kg. Across the
cabin 257 kN (154), through the roof 357 (228), the door opening 57 mm at its peak and
21 left (the Camry's 39 and 14), and rule Y5 is met; the cabin's planes 1,154 kN,
restitution 0.34 and 38 % of the cabin's beams bent are as they were. The steel crossing a
cabin plane, measured on the summaries: the design's 84 cm² against 150 to 170 cm² on four
real models, the floor the largest part of the difference (30 cm² against 37 to 74).

The design's own drawing is bound to the car (`gen_summary` writes `visual/<design>.glb`,
`tools/fe-import/gen_visual.py` names each mesh's group from the reduction's report,
`fe_convert --visual`): 103 meshes, rest error 0.001 mm, panes as glass.

`tools/fe-import/compare_video.sh OUT BEFORE_CAR AFTER_CAR [SCENARIO ...]` films two car
folders in the same reference crashes side by side (`fe_bind_check` takes any crash of one
car against fixed boxes with `FE_FILM_SCENARIO`). The zone-table sedan against the back-end
sedan in S11, S01 and S13, looked at: **the back-end car is not yet the better picture.**
Its nose shortens with the hood staying a flat sheet where the zone-table car's hood
buckles; a pale panel leaves the roof; a door's trim card shows through its skin; in the
side pole its front door stands open. These are the drawing's binding and the closures'
own beams (a 0.7 mm hood of two walls reduced to 24 nodes), not the cabin: next after (1).

**The picture's faults, traced (same day).** (a) The panel leaving the roof was the
headliner bound as one rigid piece; the trim through a door's skin was the trim card riding
the body. `gen_visual.py` now binds what spans a group (headliner, the body-in-white's
solids, trim cards, liners, subframes) to the group's nodes and gives a door its own glass,
trim, handle and mirror. (b) The flat hood: a design draws a closure as a slab 5 mm thick,
and the strength cut read two walls 5 mm apart (a hood's beams yielding at 0.37 kN, the
converted Camry's at 0.96, the zone table's at 3.3). `fe_summary` now stands a closure's
inner panel at its real depth inside the skin (door 0.10 m, hood 0.035, lid 0.04; a fender
is one skin). With it: cabin over front 4.89 (the Camry 4.97), the cabin's planes 1,314 kN,
across the cabin 298, restitution 0.28 (0.34; the Camry 0.25), crush 0.52 m, and the hood
creases in S11 and S01.

Filmed again (`out/video/compare2`), still not right: in the side pole (S13) the whole body
bends about the struck door and the far door stands ajar, which is the cabin's missing
sideways strength (298 kN across against 430 to 800) and its floor (30 cm² of steel across
a cabin plane against 37 to 74); in the wall the tail lifts; the bumper cover stays a
smooth box. So (1) below is next, with the floor and the cross-car members first.

Next, in the order the measurements give: (1) the members' real build in
`engine_vehiclegen::structure` (outer, inner and reinforcement walls for sills, pillars,
roof rails and the door ring; the roof panel's and floor's own sheet), which is the cabin's
missing half; (2) the collision skin's rules C1 and C9 on a generated mesh; (3) the render
mesh bound to these nodes (`fe_convert --visual`: the design's own `.glb` and a
`visual.json` naming each part's group), so the car is drawn; (4) the other designs. Until
(1) to (3) the zone-table sedan stays the shipped car.

### 30.5 Scored against the reference cars, and four rules the score found (2026-12-02)

`tools/fe-import/realism_card.py OUT --subject NAME=CAR --ref NAME=CAR ...` runs one car and
the reference cars through the same five crashes (wall at 40, 56 and 80 km/h, the 64 km/h
offset block, the side pole; CPU reference, one run each) and prints every measure with the
references' range and whether the car is inside it: energy created, pitch, yaw, roll,
sideways drift, crush, front and cabin beams bent, the door opening (peak and lasting), roof
height, the pole's two sides and the cabin's width. Two more tables when the files are
there: how each closure and cover is fastened (`connect_profile.py DUMP --json`: break
groups and what breaks them all) and how far the drawn car's seams open in the 56 km/h wall
(`seam_gaps.py FILM --json`). The references here are the converted Camry, Rogue, Taurus and
Yaris (local, never committed); each range is widened by a stated tolerance because they
are four.

The back-end sedan started at 42 of 46: at 80 km/h it pitched 15°, yawed 11° and drifted
0.38 m sideways. Every miss traced to how the summary was written, and each fix is a rule
in `gen2::fe_summary`, none a number of this car's:

1. **A mount is its own part.** The finite-element decks write an engine mount as a
   bracket, a rubber and a tube, so the block and its subframe are never joined directly.
   Ours joined them directly, and the reduction (lumps joined together are one) made the
   engine, the gearbox, the subframe and the rack one rigid block 1.2 m long with its mount
   beams uneven left to right (1,340 kN against 906). Now each mount of a block on a steel
   member is a rubber bush of its own; the subframe is a lump, as the Camry's is. Pitch at
   80 km/h 15.1° to 9.7°, yaw 10.8° to 8.2°, drift 0.38 to 0.13 m, door opening 110 to
   53 mm.
2. **A gearbox behind its engine is a second block.** A transverse engine and gearbox are
   one compact block (the converted cars'). In line, the pair as one box is as wide as the
   engine and stands through the firewall into the tunnel: it cannot move back, and the
   car stopped in 55 ms with 107 g between 0.3 and 0.4 m of travel (the references peak at
   0.5 to 0.6 m and stop in 74 to 102 ms). Written as two blocks bolted through the bell
   housing: crush at 80 km/h 0.55 to 0.73 m (references 0.66 to 0.91), cabin beams bent
   49 % to 38 % (Camry 36 %).
3. **A front rail has roots.** The design's rail ends at the toe board and its floor
   member starts 0.13 m behind it, so the dash plane carried 59 kN (yield force by
   station; the Camry 1,383, the Rogue 1,571). Added by rule, from the three members'
   ends: the rail's extension into the floor member at the rail's gauge and a torque box
   to the sill at the sill's. Yaw at 80 km/h 5.8° to 2.9°, drift 0.10 to 0.04 m. This
   belongs in `engine_vehiclegen::structure` once the back-end car is the shipped one.
4. **What is fastened is written as fastened.** Head lamps and the grille are the front
   cover's, tail lamps and wipers the body's (the converted cars host them so; unjoined,
   each was mass on the nearest node and its drawing did not move with its holder). A
   bumper cover has its four bolts and four clips where it wraps (wheel arch ends, top
   edge): seven fastenings found each end, the converted cars' seven to eight (it had
   four, breaking at 456 kN against 840 to 1,130).

A pipe or shaft (length over eight times its other extents) is a thin tube, not a block
(an exhaust written as a block was a rigid bar the length of the cabin).

With these, against the four converted cars and BeamNG's ETK K-series (five references):
**61 of 61 measures inside the references' range**, no energy created in any crash, seams
open past 30 mm on 13 % of seam pairs (the converted cars 6 to 21 %; it was 26.5 %), doors,
hood and lid on three break groups each as on all four converted cars, the collision skin's
coverage rule C1 met. Against the four converted cars alone it is 60 of 61: after the
80 km/h wall the door opening is 10 mm longer where theirs are 37 to 171 mm shorter (the
ETK's 6 mm shorter; the sedan's peak change, 57 mm, is inside either way). The ETK is run
from its own files in a local folder (`RUBBLE_LOCAL_MODS`, a `files.json` naming its
`.jbeam` files and `.pc`, and a `crash.json` whose `door_left` gauge is the two body nodes
carrying most of the door's two break groups, at sill height; its zones are by position);
it has no bound drawing here, so it has no seam number and its picture is
`crash_outlines`'. Reduction rules not met: M2 (body share of the mass 41.3 % against
39.5 ± 0.5) and B3 (two sill nodes at the torque boxes whose beams lie near one plane).

Where the 80 km/h wall's plastic work goes now: the front 130 kJ (references 113 to
128; it was 76 before rule 2), its hood band 27 kJ (30 to 43), the cabin 25 kJ (31 to 80);
peak 67 g, stopped in 60 ms (74 to 102). Not right yet: in the film (front quarter, 80 km/h)
the nose, the cover and the lamps crush with it and the cabin and doors hold, but the hood
shortens in a smooth hump where the Camry's creases; and the door opening's lasting change
against the converted cars (above).
Measured, not adopted: the upper rails at twice their gauge and the aprons at 1.5 times
bring that change to -15 mm (inside the range) and the door's peak to 42 mm, which says
the upper load path into the hinge pillar is what the design lacks; its real section is
the next rule to write. `GEN_FE_GAUGE=kind=factor`, `GEN_FE_SKIP=part` and `GEN_FE_ROOTS=0` are switches
to measure a rule before it is written, never a car's tuning.

### 30.6 The hood and the nose: measured shapes, a crown, and the rail's root (2026-12-02)

The owner, on the 56 and 80 km/h films: the hood and the front crumple zone are "very
clearly mechanically different" from the converted Camry's (shape, outline, how it breaks).
Two tools make that a number and a picture.

`tools/fe-import/part_shapes.py` follows a panel's centre line through a filmed crash in
the cabin's frame: chord, surface length, how far it stands off its chord, folds, the rear
edge's rise; also the nose's silhouette (`nose`) and a fender's top (`fender`). 56 km/h wall:

| | hood chord | hood surface | off its chord (mm; at rest) | sharpest turn | rear edge rose (mm) | nose surface | fender surface |
|---|---|---|---|---|---|---|---|
| sedan, flat hood (§30.5) | -17 % | -17 % | 45 (12) | 1° | -29 | -12 % | -14 % |
| sedan, this section | -17 % | -15 % | 128 (57) | 4° | +6 | -14 % | -14 % |
| Camry | -19 % | -11 % | 126 (49) | 152° | +154 | +2 % | +2 % |
| Rogue | -27 % | -9 % | 118 (62) | 166° | +94 | -7 % | -3 % |
| Taurus | -24 % | -12 % | 187 (48) | 108° | +220 | +14 % | -4 % |
| Yaris | -30 % | -15 % | 74 (46) | 163° | +234 | +8 % | +0 % |

Sheet metal keeps its surface and folds; the sedan's panels lost a sixth of theirs in their
own plane. `tools/fe-import/part_breakdown.py` (Blender) draws any summary's body by steel
strength on one scale, and every part pulled apart. Beside the converted cars the design's
body is 280 kg of members and flat sheets (36 % mild, 60 % at 340 to 380 MPa, no 210 to
330 MPa class) where theirs are 392 to 492 kg with 41 to 55 % in that class and a nose of
sheet (inner fenders, aprons, a radiator frame, a cowl box) where the design has four rails
and two towers. (§30.5's "38 kg of sheet ahead of the axle against 49 to 59" was unfair:
the references' band took in their firewalls and cowls; without those they are 33 to 45.)

**Rule 5: the hood has a crown** (`SedanParams::hood_crown`, 0 by default: the shipped
sedan is unchanged; the back end sets 60 mm, `fe_summary::HOOD_CROWN`). The design's hood
was nearly flat (12 mm on 1.4 m, under 1 %; the converted cars' 46 to 62 mm, 4 to 6 %).
Pushed from the nose a flat hood's beams yield along their length; a crowned one bows.
Measured first on the FE sheet alone, then drawn by the design (keys 7 to 9 raised between
the cowl and the nose, nothing at the shut lines). Not the cause, measured: fold
initiators pressed into the inner panel (no change).

**Rule 6: a rail and its root are one member.** With the crown the front can send the
cabin more (its peak section 197 to 265 kN), the cabin's weakest station held 1.04 times
that (the converted cars' 2.1 to 4.1), and the skin fit stopped at every body count. The
cause was in §30.5's rule 3: written as two short parts beside the rail, the roots got no
node pair in the reduction, and the reduced rail ended 0.3 m ahead of the cabin on one
beam yielding at 0.8 kN. Body beams crossing the plane between the strut towers and the
firewall (Σ yield along the car): 40 kN, against the Camry's 543 and the Rogue's 1,286;
across the dash 246 kN against 1,394 and 2,194. The nose hung on its subframe. Written
into the rail's own sheet: 146 kN and 314 kN, the cabin holds 1.39 times, the skin fits.
`tools/fe-import/plane_beams.py CAR/coarse.json Z ...` (the beams crossing a plane, by part and role)
is the quick check for this; it should become a reduction rule with the converted cars'
band.

Scored again (one run each; `realism_card.py`): 61 of 61 measures inside the five
references' range, energy created 0 in the walls. 80 km/h wall: pitch 4.3°, crush 0.73 m,
door opening 53 mm at its peak and +18 mm lasting (converted cars -37 to -171, the ETK
-6), seams open past 30 mm 10.8 % (13.3 before; 6.0 to 21.3).

Still different, by the table above: the sedan's hood bows as one smooth arc (no fold
over 15°; theirs kink by 108 to 166°) and its rear edge stays at the cowl (theirs rise 94
to 234 mm); its nose and fenders still shorten in their own plane; the body's beams at the
two planes are a quarter of the converted cars'. What the pictures say to try next, as
rules: the nose's sheet (inner fender and apron boxes joining rail, tower and upper rail),
the 210 to 330 MPa class for panels and inner members, and the hood's inner frame as ribs
with a soft line across (where a production hood is made to fold). Measured, not adopted:
the roots at 1.275 times the rail's gauge (the reduction's chords did not carry it: Y1
0.34) and the fixed panes joined to the body (M2 then passes, the 26.8 kg of glass being
the whole of its 1.7 points, but the panes become outer surface the skin does not cover:
C1 0.215). Reduction rules not met: M2 and B3 as in §30.5.

### 30.7 The nose grows stronger toward the cabin: the rail's root, two gauges, panel steel, bonded glass (2026-12-02)

The reduction's own station forces (real sections, kN, bumper to dash) say what §30.6's
plane count could not: the sedan's nose was 62, 113, 261, 174 and 379 at the dash, a dip
behind the towers and a dash weaker than a cabin should be; the converted Camry's is 189,
348, 350, 574 and 1,477. A real nose grows stronger toward the cabin, so it crushes from
the front. Four rules, each from the converted cars' own sheet (`tools/fe-import/cut_parts.py`
lists the steel crossing a plane by part), all on the back-end route only:

- **Rule 7: the rail's root has its own gauge** (`fe_summary::RAIL_ROOT`, 1.4). The
  converted rails are tailor-welded: 1.75 to 1.9 mm to the strut tower, 2.5 to 2.65 mm (or
  2.1 mm at 800 MPa) from there under the toe board. From the tower back the rail is a part
  `rail_root` at 1.4 times the tip's gauge. (A second wall inside the rail, tried first, did
  nothing: a cell's crush force goes with gauge to the 5/3, not with area.)
- **Rule 8: two members at the references' gauge** (`fe_summary::GAUGE`). The upper rail
  1.5 mm (1.2: its cell was 26 kN, under the 30 kN a section needs to be a member of the
  reduced car) and the floor longitudinal 1.7 mm (1.2: 29 kN, so the reduced rail ended at
  the toe board and 498 of the 506 kN crossing the dash had no beam standing for it; Y1
  0.71). With both, the reduced rail runs on under the floor on four nodes.
- **Rule 9: closures are panel steel** (`Grade::Bh`, 240 MPa; `fe_summary::PANEL`). The
  converted hoods, fenders, doors and lids are 0.7 to 1.1 mm at 190 to 250 MPa (flow 300 to
  390); the table had 0.7 mm of 180 MPa throughout. A fender is its outer face alone (both
  faces of its drawn slab were 6.1 kg; theirs weigh 3.0 to 3.5).
- **Rule 10: the bonded panes are the body's.** Windscreen, rear window and quarter lights
  are joined to the body. §30.6 measured this and could not adopt it (C1 failed); with
  rules 7 and 8 the skin fits.

Result: stations 61, 187, 273, 367, 451, then 1,490 in the cabin; body beams crossing the
plane behind the towers 355 kN (146; Camry 543); the structure at the firewall 0.96 of the
bumper's (0.53; Camry 3.0). **Every reduction rule passes** (M2 and B3 had failed since
§30.4). Switches to measure each rule: `GEN_FE_RAIL_ROOT=1`, `GEN_FE_GAUGES=design`,
`GEN_FE_PANEL=old`, `GEN_FE_GLASS=apart`.

Scored (one run each): **58 of 61**. 80 km/h wall: pitch 8.2°, crush 0.76 m, door opening
148 mm at its peak and **-52 mm lasting** (+18 before; converted cars -37 to -171: inside
their range for the first time), offset block -31 mm (-14 to -168); seams open past 30 mm
17.7 % (6.0 to 21.3). Outside:
- 56 km/h wall, energy created 0.36 % (644 J) in run 0, none in runs 1 to 3 and none in
  either single-rule variant. `energy_probe --ledger`: one step at 175.5 ms, the contact's
  position step moved body node b18l (1.2 kg, inside the nose, not on the skin) 102 mm out
  of the wall. That is a repair of a crossing, which contact must not do; open.
- 80 km/h wall, sideways drift 0.16 m (references -0.07 to 0.03); not yet explained.
- offset block, roof height change 1 mm (references 14 to 176; 15 before rule 10).

`tools/fe-import/part_compare.py NAME=CAR,SUMMARY ...` compares cars part by part (sheet,
collision model, strength, drawing). What it shows that no rule covers yet: a nose beam
yields at 1.8 kN in the median against 4.3 to 8.6, a tail beam 1.1 against 3.7 to 4.4, a
hood beam 0.5 against 0.9 to 2.2, a lid beam 0.3 against 1.9 to 3.0; the tail's sheet is
0.87 mm at 208 MPa against 1.04 to 1.14 mm at 265 to 320; the bumper beams are 2.4 mm at
380 MPa against 1.2 to 1.3 mm at 1,170 to 1,300; and **the cabin's floor has almost no
collision skin** (0.2 m² against 2.9 to 3.4).

A correction to §30.6's table: the references' "sharpest turn" of 108 to 166° is the jagged
centre line of their drawn hoods, there at rest as well; it is not a fold, and the sedan
lacking one is not a difference. What is real in that table: their hoods' rear edges rise
94 to 234 mm (the whole hood rides up and back) and the sedan's stays at the cowl (+15 mm
now); its surface change, -13 %, is now inside theirs (-9 to -15).

### 30.8 The exhaust's flex joint, the panes' lower frames, and the score over three runs (2026-12-02)

§30.7's three misses, each traced to its cause.

- **Sideways drift at 80 km/h (0.16 m): the exhaust was welded to the engine.** The summary
  joined the pipe to the block, so the reduced body's nodes on the exhaust (left of the
  tunnel only) were held to the engine by beams of engine-mount strength; the engine's
  push went into the body's left side. **Rule 11: a pipe hung on the body meets a block
  through a flex joint, not a join** (`fe_summary::joins`; the driveshaft, hung on blocks at
  both ends, keeps its joins; `GEN_FE_FLEX=0` measures the weld). Drift 0.04 m (references
  -0.07 to 0.03). A pipe's wall is also capped at 1.6 mm, the rest of its mass riding on it
  (`PIPE_GAUGE`; the converted cars' pipes are 1.5 to 1.7 mm); on this car that changes
  nothing in the reduced car.
- **Energy created at 56 km/h (0.36 % in one run of four): the contact's position step.**
  The default wall contact of `crash_ref` (`edge`) has a step that moves a node that is
  through the wall back out; it moved an inner nose node 102 mm in one step. With
  `--contact continuous` (prevention only) the same run creates none. The references
  created none in 8 runs with `edge`, so it is rare, and it is the engine's to fix (a repair
  layer; AGENTS.md "Contact prevents crossing"), not the car's. With rules 11 and 12 no run
  of the sedan creates energy with either contact.
- **Rule 12: a bonded pane's lower edge sits on steel** (`fe_summary::pane_frame`,
  `PANE_FRAME`; `GEN_FE_PANE_FRAME=0`). With rule 11 the reduction failed C1 (0.216 m against
  0.127): the lower half of the rear window had no collision triangle (0.29 m²), and no
  count of extra skin nodes closed it. Cause, found with a probe of the reduction's node
  candidates: the lid's leading edge stands 3 cm proud of the glass's base, so the lowest
  10 cm of the glass is not outer surface; where the visible glass ends, the nearest steel
  was the flat parcel shelf 7 cm below (the rule that lets a node stand on a glass's free
  edge asks for steel within 5 cm), so the opening's lower edge could take no node and the
  hole stayed over the 2.5 m a hole may be filled at. §30.7 passed only because one node
  happened to sit on the roof's centre line. The converted cars' backlights and windscreens
  are bonded along their lower edge to a flange of the deck or cowl that follows the glass
  under its dark band; the frame is that flange: the pane's outer face over its lowest
  100 mm, 12 mm under it, 0.8 mm mild steel, part of the body-in-white (0.8 kg a pane).
  C1 0.095 m, every reduction rule passes, and the fit needs 16 extra body nodes, not 24.

`realism_card.py --runs N` scores the median of N runs of each crash (energy: the most of
them) and `--contact` chooses the wall contact. **Three runs each: 60 of 61** on §30.5's five crashes.

| 80 km/h wall | sedan | references |
|---|---|---|
| pitch at its most | 8.8° | -5.1 to 11.1 |
| sideways drift | 0.04 m | -0.07 to 0.03 |
| crush | 0.73 m | 0.57 to 0.91 |
| door opening, peak / lasting | 102 / -40 mm | lasting -6 to -171 (converted cars -37 to -171) |
| energy created (any speed, any run) | 0 | 0 to 0.17 % |

Offset block: door opening lasting -28 mm (-1 to -168); pole: -22 mm (-26 to +12). Seams
open past 30 mm: 7.9 % (6.0 to 21.3); fastening counts and strengths all inside.

**Every speed** (`realism_card.py` now also runs the offset block at 40 and 80 km/h and the
pole at 20, 56 and 80): **91 of 95**, no energy created beyond the references' in any run,
door openings, cabin beams bent, crush, the far side's motion and the cabin's width all
inside at every speed (pole at 80 km/h: struck side crushed 1.30 m, references 0.72 to 1.58;
cabin 0.60 m narrower, 0.34 to 1.07).

The four outside are one measure, **the roof's height over the floor**: offset block 64 and
80 km/h 3 and 7 mm (references 14 to 176 and 48 to 203), pole 56 and 80 km/h 2 and 15 mm
(57 to 242 and 61 to 267). Its cause is in the reduction, not the design
(`energy_probe --track A,B,..`, named nodes' positions every 10 ms, and
`out/structure/roof_posts.py`): a skin node on a flat panel is held out of its plane by
beams to the nearest nodes that lean out of it, and for a roof's middle those are on the
tunnel, 1.0 to 1.2 m below, through the cabin's air. Every reduced car has such posts; the
references have 2 to 6 of them yielding at 4 to 33 kN together, the sedan 16 at 101 kN,
because four of its roof's skin nodes sit in one cluster on the windscreen's upper edge with
three posts each. So the sedan's roof cannot come down on its floor where theirs can. A
thicker roof rail (1.6 mm, the references' reinforcements are 1.2 to 1.9 mm) leaves the
posts as they are. The remedy is a reduction rule (a hold may not cross the cabin; it goes
to the panel's own frame), which changes every reference car's reduction as well: its own
piece of work, with the references reconverted and rescored.

Still different, measured and not covered by a rule (56 km/h wall, `part_shapes.py`, whose
"sharpest turn" is now the turn that is new since rest): the hood shortens 16 % (references
19 to 30) on a chord of 1.36 m (theirs 0.57 to 1.00), bows 146 mm (74 to 187) as one arc
with no new fold (theirs 1 to 10 folds of 21 to 60°), and its rear edge stays at the cowl
(-9 mm; theirs rise 94 to 234). §30.7's list of part strengths and the cabin floor's
missing collision skin (underside to skin 0.29 m mean; theirs 0.07 to 0.10) also stand.

### 30.9 The roof's height under the pole: two states, neither the references' (2026-12-02)

The score over three runs stands at **91 of 95**; the four outside are the roof's height
change (the tape from the tunnel to the windscreen header) at the offset block, 64 and 80
km/h, and at the pole, 56 and 80: the sedan's 0.2 to 1.4 cm against the converted cars'
5.7 to 24 cm at the pole at 56. The gauge sits at the same place on every car (near the
front of the roof), so it is not the gauge.

**What was found.** The measure has two states and the sedan is in one or the other:

| the sedan's reduction | roof ties to the tunnel | pole 20 / 32 / 56 / 80 (m) |
|---|---|---|
| as committed | 14 beams, 75 kN | 0.001 / 0.004 / 0.002 / 0.014 |
| the same ties at their weaker end's strength (`FE_BRACE_WEAK_END=1`) | 14, weaker | 0.008 / 0.006 / 0.007 / 0.023 |
| no tie through the cabin's air (`FE_HOLD_AIR=1`) | 2 beams, 4 kN | 0.21 / 0.30 / 0.59 / 0.56 |
| the converted cars | 0.5 to 10 kN | 0.002-0.12 / 0.01-0.19 / 0.057-0.24 / 0.061-0.27 |

- The ties are the skin nodes' out-of-plane braces (`skin_nodes.rs`): a roof skin node's
  brace goes to the nearest node off its plane, which in the sedan is on the tunnel, a
  post through the cabin. The converted cars' roof nodes at the gauge carry 0.5 to 10 kN
  downward in total; the sedan's 18 to 26 kN.
- Without the posts the roof is not weak, the floor is: in the pole strike the sedan's
  floor centre goes down 17 cm (the converted cars' rise 5 to 13 cm), the car tips onto
  the pole (far sill +24 cm; a converted car's far side goes down 14 to 16 cm) and the
  header rises 0.20 to 0.31 m (theirs 0.10 to 0.29). The gauge's excess is the floor.
- The floor's across-car strength sits below the sills in the sedan (at 0.27 to 0.29 m
  with the sill's nodes at 0.34) and at or above them in every converted car (0.32 to
  0.45 against 0.30 to 0.43). (Not the cause: §30.10.)
- Whether the posts exist flips with unrelated changes to the export (the same reduction
  switches, a different hood join: 14 ties or 2), so no result near the references' range
  by strength of the posts is a rule: every setting tried lands at about 0 or at 0.4 to 0.6.

**Tried and not adopted** (each measured over pole 20 to 80, offset 64 and 80, wall 80):

- Seat cross members raised to the sills' height, by rule from the sills' tops: the
  reduction did not carry their strength (across-car floor 163 to 76 kN), the floor still
  dropped, and a band rule failed. Removed.
- A B-pillar reinforcement (`side_ring`, off unless `GEN_FE_PILLARS=1`): the sedan's
  pillar is one 7 cm strip of 7 to 9 cm2, the converted cars' 12 to 21 cm along the car
  and 14 to 36 cm2, and the cabin's side carries 250 kN upward at 0.6 of its height where
  theirs carry 580 to 930. With it: 920 kN, the belt's width change at pole 56 goes from
  -0.40 to -0.59 (theirs -0.58 to -0.77). It is the right steel, but with it and the
  hood's hinge arm the reduction loses the posts and the score is 89 of 95 (roof height
  out at wall 40 and 56 and all four pole speeds). It waits on the floor.
- The roof's cross members' gauge times 2 and 3, the side frame's trusses
  (`FE_SIDE_FRAME=1`), ties at the weaker end's strength: none moves the measure between
  the two states.
- Checked and not the difference: the roof's crown, the roof rails' steel, the roof's own
  across-car strength, the number of frame nodes at the roof, the share of mount nodes.

**The hood's hinge arm** (`HOOD_ARM`, off unless `GEN_FE_HOOD_ARM=1`). A converted car's
hood is held at its rear corner and at a point on its side edge 0.15 to 0.42 of its
length ahead (the hinge's arm bolts along the edge). The sedan's summary joined the hood
at the hinge's pivot, so the reduction held two nodes of the rear edge. With the join
written along the arm the held nodes are at 0.18 and 0.43 of the length on the side edge.
Measured in the 56 km/h wall (`part_shapes.py`, the hood's centre line):

| | chord | surface | fold height (mm) | folds | rear edge rose (mm) |
|---|---|---|---|---|---|
| held at the pivot (as committed) | -16 % | -13 % | 146 | 0 | -9 |
| held along the arm | -30 % | -29 % | 60 | 0 | +148 |
| the converted cars | -19 to -30 % | -9 to -15 % | 74 to 187 | 1 to 10 | +94 to +234 |

The arm frees the rear edge and it rises as theirs do, and the chord comes inside; but the
hood then shortens in its own surface by 29 % (it is squeezed, it does not fold across:
it tents along the car instead, 197 mm across its middle), and the conversion fails a
band rule on two nodes (B3). Not adopted: the hood has no node at its rear corner (the
nearest is at 0.90 of the half width), so "the rear corner and a point ahead" cannot be
held as the converted cars hold it, and nothing in the generated hood starts a fold across it.

**Open.** The floor's across-car members at the sills' height in a form the reduction
carries (its chords take their strength from closed cells of 30 kN and more; 256 of the
sedan's chords have no steel under them against 93 in a converted car), then the pillar
rule, then the posts' removal as a reduction rule for every car, with the references
reconverted and rescored. The energy rows are inside over three runs; single runs of the
trial cars showed 0 to 250 J gained at the offset block, to be watched.

### 30.10 The seats were the posts: a seat as a seat, and the heel kick (2026-12-02)

§30.9's lead (the floor drops) traced to its cause. In the pole strike the tunnel went
down 16 to 20 cm at one station only, the front seats', and nowhere else. The export wrote
each seat as one rigid block (a steel-dense solid 0.87 m tall, 19 kg), which the
reduction made a rigid box with 29 mounts from the tunnel's nodes up to the pillar at
1.23 m: the door pushed in by the pole turned the box and its inner foot pushed the
tunnel down. A converted car's seat is a dozen parts of 2 to 8 kg that ride on the floor
as mass, or a frame 0.15 to 0.4 m tall. §30.9's "a floor below its sills bends downward"
is withdrawn: the best pole reference has the sedan's floor layout and its tunnel rises.

Also corrected: the converted cars do have ties from the roof down (20 to 42 beams, 80 to
150 kN in all, the sedan 19 and 82); what they lack is a tie between the two gauge nodes
of any strength (0 to 5 kN; the sedan 9) and anything rigid between floor and pillar.

**Two rules tried first, in the export only** (measuring switches; the adopted form is below):

- `GEN_FE_SEATS=1`: a seat is written as foam under a cover, a sheet that is not steel,
  so it rides on the floor as mass and its 56 kg stay where they were.
- `GEN_FE_HEEL=1`: the heel kick, the cross member the tunnel and the sills end on, from
  sill to sill at the tunnel's end, at the tunnel's height and a seat cross member's
  width, gauge and grade (6.4 kg). Without it the tunnel's and sills' rear ends had a
  node only where the rear seat's block was mounted, and with the seats as seats the
  cabin's rear station carried 0.70 of its steel (band 0.75); with it every band passes.

**Measured.** Roof height change (m), single runs, then the score over three runs:

| | pole 20 / 32 / 56 / 80 | offset 64 / 80 | score |
|---|---|---|---|
| as committed | 0.001 / 0.004 / 0.002 / 0.014 | 0.003 / 0.007 | 91 of 95 |
| both rules | 0.003 / 0.007 / 0.009 / 0.085 | 0.021 / 0.031 | 89 of 95 |
| both rules, no hold through the cabin's air (`FE_HOLD_AIR=1`) | 0.005 / 0.039 / 0.075 / 0.18 | 0.002 / 0.003 | not scored |
| the converted cars | 0.002-0.12 / 0.01-0.19 / 0.057-0.24 / 0.061-0.27 | 0.014-0.18 / 0.048-0.20 | |

With both rules the roof's misses go from four to two (offset 80: 0.033 against 0.038 at
least; pole 56: 0.009 against 0.047), but four measures the blocks were holding go out:
the door opening's peak at pole 32 (0.100 m against 0.080 at most) and its lasting change
at pole 80, the share of seam pairs open past 30 mm (0.30 against 0.26) and the seam gap's
90th percentile (106 mm against 95). **Not adopted: 89 is fewer than 91.** The rigid seats
were bracing the door openings and the seams as well as the roof.

With the air rule as well the roof is inside at all four pole speeds and rises with speed
as the converted cars' does, but that rule changes every car's reduction (the converted
cars' too: their coarse models differ with it), so it is judged only with all five cars
reduced and scored under it. That, and what holds the sedan's door openings and seams
once the seats no longer do (the B-pillar reinforcement of §30.9 is the candidate), is
the next piece.

**All five cars under the air rule: 84 of 95, rejected.** The four converted cars were
reduced again with `FE_HOLD_AIR=1` (one misses a band by 4 mm of node spacing) and scored
with the sedan (both rules) over three runs. The sedan's roof is inside at all four pole
speeds (0.005 / 0.039 / 0.075 / 0.18 m), but the rule moves the references more than the
sedan: one converted car's roof then changes 0.23 to 0.25 m in a wall at 40 to 80 km/h
(0.001 to 0.003 before), the range's floor rises to 0.02 to 0.10, and the sedan's 0.001
to 0.002 is outside in all six wall and offset crashes. A roof that moves a quarter of a
metre in a 40 km/h wall is not a car's; the holds through the cabin's air stand in for
structure the reduction otherwise lacks. The rule stays a measuring switch. Energy
created, over three runs on all three cards: none by the sedan in the wall and the pole,
0.03 to 0.05 % of the crash's energy at the offset block (the converted cars up to 0.15 %).

**With the B-pillar reinforcement as well: 82 of 95, rejected.** Seats as seats, the heel
kick and §30.9's reinforcement, the committed reducer, three runs: the roof's height then
changes 0.09 to 0.74 m in the wall and 0.25 to 0.55 m at the pole (outside in nine of ten
crashes, above the range), and the cabin's width at the pole 0.28 and 0.43 m (0.03 to
0.37). The reduction of that export has lost the roof's ties (§30.9's flip), so the roof
is in its other state. The pillar does not hold what the seats held.

**Where this leaves the roof.** Four exports, two reducer settings, three scored cards
beside the committed one (91; 89; 84; 82): the roof's tape is either held (0 to 1 cm) or
free (0.2 to 0.7 m) and no rule tried puts it between at every crash. What decides it
is whether the reduction's braces out of the roof's plane land on the floor, which the
export's unrelated details flip. The piece of work that would settle it is in the
reduction, for every car: the roof panel braced by its own bows and rails (in its part,
at its steel's strength) so that its state does not depend on where a brace lands; then
the seats and the heel kick, which are right on their own evidence, can be scored again.

**Tried after that, and removed:** with no hold through the air, a flat panel's node braced
to what stands beside it at any lean (the roof's rails and bows). The sedan's reduction
did not change at all (its roof nodes already have a steep brace that is not through the
air), and a converted car's roof still changed 0.25 m in the 40 km/h wall with it, so that
car's loose roof under the air rule is not a missing local brace. Its cause is not found.

**Adopted: a seat as a frame and its foam, and the heel kick: 92 of 95.** Three of the four
converted cars carry a seat as a low block (its frame, 0.15 to 0.42 m tall) between the
sill and the tunnel, with the foam riding. Written so (`seat_frame`: the lower 0.30 m of
the seat's solid is the block, 13 kg; the rest foam under a cover that rides on the body)
the block no longer reaches the pillar, and it still stands between sill and tunnel, which
is what was holding the door openings and the seams. With the heel kick, every reduction
band passes and the score over three runs is **92 of 95** (the committed car's 91):

| | as it was | frame seats + heel kick | the converted cars |
|---|---|---|---|
| roof height, offset 64 (m) | 0.003, outside | 0.008, inside | 0.014 to 0.18 (± 0.01) |
| roof height, offset 80 | 0.007, outside | 0.014, outside | 0.048 to 0.20 |
| roof height, pole 56 | 0.002, outside | 0.002, outside | 0.057 to 0.24 |
| roof height, pole 80 | 0.014, outside | 0.006, outside | 0.061 to 0.27 |
| every other row (pitch, drift, door openings, cabin width, seams, fastenings) | inside | inside | |
| energy created, most of any run | 0.05 % at the offset block | 0.001 % | up to 0.15 % |

Both rules are on in the export (`GEN_FE_SEATS=0` and `GEN_FE_HEEL=0` write the car as it
was, to measure them; `GEN_FE_SEATS=1` the whole seat as foam). The three rows still
outside are the roof held where the converted cars' gives: the reduction's tie between
the gauge's two nodes (9 kN; theirs 0 to 5) is what is left, and it is the reduction's,
not the generator's.

On the adopted car the two reducer switches again fall either side (single runs, pole 20 /
32 / 56 / 80 m): braces at their weaker end's strength 0.014 / 0.008 / 0.020 / 0.021
(below the range from 56 up); no hold through the air 0.15 / 0.25 / 0.49 / 0.48 (above it
everywhere). Neither is scored further.

**The B-pillar reinforcement on the adopted car: the roof goes loose again.** With
`GEN_FE_PILLARS=1` the roof's nodes find a lean among their nearest holds (the pillars' new
nodes just below the roof's plane), take no brace, and the roof has 2 ties of 2 kN in all
(20 of 111 kN without): 0.21 / 0.28 / 0.47 / 0.53 m at the pole, 0.10 and 0.15 at the
offset block, 0.17 in the 80 km/h wall. So the picture is complete: a roof in this
reduction is a sheet of beams in one surface with no bending stiffness of its own, and it
is what its braces make it. The converted cars' braces go to the belt at the sides (12 to
33 of their 20 to 42 ties), the sedan's to the tunnel (16 of 20) or nowhere. What a real
roof has and the reduction's body panels do not is depth: bows and rails under the skin.
A closure gets that depth from its rigidifier nodes; a body's roof gets none. **The open
piece is in the reduction: a body's roof panel given its bows' depth as a closure's panel
is, for every car, then all five reduced and scored.** No generator rule reaches it.

### 30.11 The roof measure is the floor's: the tunnel snaps down under the side pole

Every floor node across the gauge's section was tracked through the 56 km/h pole
(`energy_probe --track`, local `floor_track.sh`). Between 110 and 160 ms the sedan's tunnel
(foot and top together) drops 0.19 to 0.25 m while its sills stay; the converted Camry's
tunnel rises 0.08 m and the Taurus's 0.13. With the roof tied to the tunnel the roof is
dragged down with it (the gauge reads 0); without the ties the roof rises 0.2 m as the floor
falls 0.2 m (the gauge reads 0.45). Tie strength is not the lever: at 30 kN of ties in all
(the weak-end rule) the roof still follows the floor, where the Camry's 82 kN stretch 6 cm
(its two gauge nodes are also joined by one beam, of 5 kN).

Why it drops: a design's floor longitudinal ends under the front seat. Behind it the reduced
floor at the gauge's section was a sill node (0.31 m up), the tunnel's foot (0.23), the
other foot and the other sill: hinges in a shallow V that the pole's push closes downward.
The converted cars have a floor member's nodes between sill and tunnel the cabin's whole
length and a tunnel node at its top only.

Two rules on the back-end route, measured, off by default (`GEN_FE_FLOOR`):
- `1`: each floor member is carried on to the heel kick at its own section, gauge and grade.
  The tunnel's drop goes from 0.22 to 0.12 m.
- `2`: also a saddle at each seat cross member's row, from one floor member up the
  tunnel's wall, over its top and down to the other.

Roof height change (m), one run each, pole 20 / 32 / 56 / 80, offset 64 / 80 (range's top
0.12 / 0.19 / 0.24 / 0.27, 0.18 / 0.20):

| car | pole | offset |
|---|---|---|
| pillars alone (30.10) | 0.21 / 0.28 / 0.47 / 0.53 | 0.10 / 0.15 |
| floor members + pillars | 0.14 / 0.19 / 0.27 / 0.36 | 0.11 / 0.16 |
| floor members + saddle + pillars | 0.09 / 0.16 / 0.25 / 0.33 | 0.10 / 0.17 |
| floor members, no pillars (roof tied) | 0.001 / 0.001 / 0.01 / 0.03 | 0.006 / 0.013 |
| floor members + no ties through the air (reducer switch) | 0.06 / 0.19 / 0.30 / 0.34 | 0.07 / 0.17 |

**Scored (three runs): floor members + saddle + pillars is 92 of 95, as the adopted car is,
on different rows.** The roof is inside at offset 80 and pole 56 (it was outside); outside
are the roof at pole 80 (0.33 against 0.28) and the door opening at pole 32 (0.102 m peak
against 0.080, -0.063 lasting against -0.051). Not adopted yet: equal score. What is left
is one thing, the side at the pole: the tunnel still drops 0.12 m.

**The shipped sedan on the same card** (three runs, the same reference runs): 85 of 92
(its seams were not measured, three rows fewer). It misses the same three roof rows as the
adopted back-end car (offset 80: 0.007 m; pole 56: 0.032; pole 80: 0.038) and four fastening
rows the back-end car meets: what breaks a front door's fastenings (4,280 kN against 1,020
to 1,180) and a rear door's (5,360 against 1,020), the front cover's count (10 against 2 to
8) and the rear cover's strength (3,850 kN against 864 to 2,600). Every pitch, drift, door
opening, cabin width and energy row is inside on both. So on the scored rows the back-end
car is the better one by the fastenings, and no worse anywhere.

Seat cross members' ends as tall as the walls they meet (`GEN_FE_FLOOR=4`, with the floor
members, the saddle and the pillars; one run): roof 0.11 / 0.21 / 0.27 / 0.37 at the pole,
the door opening at pole 32 back inside (0.073 m). The roof at the pole is the same in
every variant without ties to the tunnel (0.33 to 0.37 at 80 km/h): what is left there is
the roof's own rise as the cabin narrows (0.18 m at 160 ms), not the floor.

**Scored: floor members, saddle, cross members' ends and pillars: 91 of 95** (roof outside
at pole 32, 56 and 80; door opening at pole 20). A card's three-run medians equalled the
single runs to three digits, so one run a variant is enough to rank.

**The roof's strength across the car** (beams of the body above 0.85 of its height crossing
x = 0.3 m, their yield across): the sedan 32 to 42 kN, the converted cars 49 to 137, and the
roof's rise at the 80 km/h pole follows it car by car (49 kN: 0.27 m; 97 to 137 kN: 0.06 to
0.09 m). A design's headers and bow are patches of the roof's sheet 0.67 to 0.86 m wide
under a roof of 1.3. `GEN_FE_ROOF=1` writes each as a closed cell (8 by 4 cm, its own gauge
and grade) from rail to rail under the crown. Measured (roof at pole 20 / 32 / 56 / 80,
offset 64 / 80; door opening's peak at pole 32, the range's top 0.080):

| car | ties roof to floor | pole | offset | door |
|---|---|---|---|---|
| roof cells + floor + saddle + pillars | 2, 2 kN | 0.06 / 0.10 / 0.25 / 0.32 | 0.10 / 0.14 | 0.108 |
| roof cells + floor + saddle | 15, 48 kN | 0.001 / 0.005 / 0.033 / 0.043 | 0.017 / 0.019 | 0.096 |
| the same, braces at their weaker end | 15, 30 kN | 0.005 / 0.015 / 0.031 / 0.038 | 0.028 / 0.032 | 0.082 |
| roof cells alone | 20, 79 kN | 0.004 / 0.014 / 0.017 / 0.016 | 0.007 / 0.008 | 0.088 |
| roof cells, braces at their weaker end | 20, 45 kN | 0.002 / 0.008 / 0.032 / 0.024 | 0.009 / 0.015 | 0.087 |

**Where the roof measure stands.** It has two states and a cliff between them: with 30 to
110 kN of ties from the roof to the floor it reads 0.02 to 0.04 m at the 56 and 80 km/h
pole (the range begins at 0.047 and 0.051 with its tolerance), with 2 kN it reads 0.25 to
0.36 (the range ends at 0.25 and 0.28). Tie strength between 30 and 110 kN moves it by 0.01.
Nine generator rules and three reducer switches were measured (§30.9 to here); none lands
inside at all of pole 56, pole 80 and offset 80, and each floor rule opens the door at pole
32 past the range (the stiffer side moves in less, 0.17 m against 0.26, so the opening's
shortening, the B-pillar drawn 0.08 to 0.10 m toward the pole in every car and in the
converted ones, is no longer offset). (The gauge's place is not the difference: the sedan's roof node is on its windscreen
header, and the converted cars' are within 0 to 0.11 of a wheelbase of their roofs' front
edges too. What differs there is the ties on that one node: 9.1, 7.3 and 2.1 kN on the
sedan's, 0.5 to 1.3 kN on three of the converted cars' and two of 5 kN on the Camry's.) The adopted car stays the
frame-seat and heel-kick car, 92 of 95; `GEN_FE_FLOOR`, `GEN_FE_ROOF` and `GEN_FE_PILLARS`
stay off.

**Pillars and ties together put the roof inside; the ties are the reduction's.** The one
combination no generator rule gives: the B-pillar reinforcement (the pole's push reaches
the roof as it does in the converted cars) with ties from the roof down (its rise is
limited). With the pillars the reduction leaves the roof's nodes no brace (their holds
lean on the pillars' new nodes), so a measuring switch forces one (`FE_ROOF_TIE=1`: a body
node in the top tenth of its height always takes its brace). One run each, roof at pole
20 / 32 / 56 / 80, offset 64 / 80:

| car | pole | offset | door, pole 20 / 32 |
|---|---|---|---|
| floor + saddle + pillars + tie | 0.045 / 0.066 / 0.12 / 0.20 | 0.012 / 0.018 | 0.060 / 0.094 |
| floor + saddle + ends + pillars + tie | 0.043 / 0.078 / 0.14 / 0.23 | 0.008 / 0.026 | 0.057 / 0.080 |
| the same, braces at their weaker end | 0.035 / 0.084 / 0.17 / 0.22 | 0.036 / 0.064 | 0.064 / 0.082 |
| the same, roof cells | 0.043 / 0.097 / 0.20 / 0.24 | 0.039 / 0.071 | 0.066 / 0.081 |

All seven roof rows are inside the committed references' range on the last two (the door
opening at pole 20 and 32 is then 1 to 13 mm past it).

**But the switches change the yardstick: five cars under them score 89 of 95.** Reduced
with `FE_ROOF_TIE=1 FE_BRACE_WEAK_END=1` the Taurus's roof gains ties (59) and its rise at
the pole falls from 0.12 / 0.19 / 0.24 / 0.27 to 0.02 / 0.05 / 0.11 / 0.14; the range's
top at pole 56 and 80 falls to 0.11 and 0.17, and the sedan's 0.20 and 0.24 are outside it
again (with pole 20 and 32, and two door rows). The Rogue misses band N9 (0.224 against
0.22). Not adopted. What it shows: the roof row's range is itself set by where the
reduction happened to place each car's roof braces (the Taurus's 0.27 m was a roof without
them), so the row measures the reduction more than the car. The sedan's three roof rows
stay open on the adopted car; every rule and switch here stays off.

**The drawn mesh by strength** (`node_beam_breakdown.py --mode drawn --glb F --rskin F`):
each drawn vertex takes the mean strength (kN/m, `surface`'s measure) of the skin nodes
it rides on, weighted by its own binding's weights; nothing fitted. It prints a check of
the binding it read (a vertex is 0 to 4 mm, median, from the weighted centre of its
nodes) and a table per drawn part. The sedan's drawn mesh: median 72 kN/m; a converted
car's 337.

Not done in §30.1 to §30.3: no generator change (30.4 is the first). Open before one: the acceptance cars' runs above are
one run each with the default contact (the wall-contact switches are off by default); the
Rogue's door opening (146 mm peak) is as large as the sedan's, so rule 4's number is the
Camry's and the Yaris's; BeamNG's cars are not consistent with each other on rules 1 to 4
(the Vertex has the sedan's step and a stronger hood), so the converted cars, which come
from real steel, are the reference and BeamNG's the cross-check.

### 30.12 The door ring: 95 of 95 with five rules adopted together (2026-12-03)

**Result.** The back-end sedan scores 95 of 95 on the realism card (three runs a crash;
§30.11's adopted car scored 92, the shipped sedan 85 of 92). Its roof height change is inside
the converted cars' range at every crash (offset 80: 0.042 m, range 0.048 to 0.20 ± 0.01;
pole 56: 0.099, range 0.057 to 0.24; pole 80: 0.165, range 0.061 to 0.27), its door opening
change at the pole is inside (pole 20: 0.038 m against a limit of 0.053; pole 32: 0.071
against 0.080), every reduction band rule is met (Y1 included), and no crash creates energy
past the tolerance (largest share 0.0009).

**The rules, all on by default on the back-end route** (`fe_summary.rs`,
`fe_summary_measured.rs`; each `=0` takes one out to measure it):

| Rule | Switch | What the design had | What a car has |
|---|---|---|---|
| Rocker outer | `GEN_FE_ROCKER` | the sill's inner box alone, 7 cm wide, 0.13 m inboard of the pillars' outer faces | one closed section out under those faces (the converted cars' sill nodes lie within 0.05 m of them across the car) |
| Pillar feet | `GEN_FE_FEET` | pillars standing on the sill's top face (the reduced joints: 0.1 and 3 kN) | pillars lapped down over the rocker to its bottom |
| A-pillar reinforcement | `GEN_FE_APILLAR` | a strip of the shell 5 cm above the hinge pillar and inboard of it (upper hinge node held along the car by 16 to 41 kN; theirs 51 to 234) | a closed member from inside the hinge pillar up the A-pillar to the roof rail |
| B-pillar reinforcement | `GEN_FE_PILLARS` | a strip 7 cm along the car (§30.9) | three sheets, 12 to 21 cm along the car |
| Floor members to the heel kick | `GEN_FE_FLOOR` | members ending under the front seat (§30.11) | members the cabin's length |

The steel these add (58 kg) comes out of what rides on the car, every part's share alike
(`keep_kerb_mass`): the car weighs what it did, 1,489.5 kg.

**How it was found, and what not to repeat.**

- *A trial takes one minute, not thirty-five.* Reduction is 45 s and a crash 0.2 s. For
  hours the rules were tried three combinations at a time on an assumed duration that was
  never timed. All 192 combinations of the eight switches then ran in a quarter of an hour
  (`out/structure/sweep_one.sh`, twelve at a time; `sweep_score.py` scores roof height, door
  peak and door lasting over seven crashes against the card's ranges, 21 rows, with the band
  rules and the energy created). Time a trial before planning around it, and sweep the
  combinations once there are more than three switches.
- *The rules do not add.* Of 192 combinations 2 had no row outside, 9 one, 29 two; the
  median had four. The roof measure has two states (§30.11) and each rule moves the cliff:
  cabin stiffeners across the car (floor members, B-pillar reinforcement, roof cells) bring
  the roof inside and take the door at the pole out (0.09 to 0.11 m at pole 32); the rocker
  brings the door in (0.070) and alone holds the offset roof out (0.005 m). One rule at a
  time, each looked like a failure.
- *The adopted set's neighbours are close.* Without the feet, with the cowl side, or with the
  roof cells: one row outside each. It is not a lone point.
- *The door's mechanism.* Under the pole the door between its hinge and latch pulls both
  pillars' outer faces toward itself: the hinge node went 0.07 to 0.08 m rearward and the
  latch node 0.05 forward while the sill under them moved 0.01 to 0.02. Holding the hinge
  node harder along the car (48 to 69 kN with a cowl side and an A-pillar reinforcement) did
  not move the row; putting the rocker under the pillars' outer faces did.

**Measured, not adopted** (switches, off): the roof's headers and bow as closed cells
(`GEN_FE_ROOF=1`: with the adopted set the roof at pole 80 goes past the range's top, 0.30 m
against 0.277); the cowl side (`GEN_FE_COWL=1`: the hinge pillar 17 cm along the car; one
roof row outside with the set). Removed: the A-pillar's stub join (superseded by the
reinforcement), the upper rail's lap onto the hinge pillar (the hinge node lost its forward
tie with it), the hinge pillar's foot brace (door worse).

**Filmed frames, every crash of the card** (`out/structure/frames_all.sh`: `fe_bind_check
--film` with `FE_FILM_SCENARIO`/`FE_FILM_SET`, stills by Cycles on the CPU, 10 s a crash, no
GPU lock; the new car beside the shipped one, wall 40/56/80, offset 40/64/80, pole
20/32/56/80). Looked at, end frames:

- Wall: the nose crumples back to the wheels at 40, to the screen's base at 80; the hood
  bows up; the cabin, the screen's frame and the door openings keep their shape at all three.
- Offset: the struck corner folds, the wheel is pushed back and out, the cover hangs at 80;
  the cabin keeps its shape. The shipped car's nose stays flatter and wider at 80.
- Pole: 20 and 32 dent the door; at 56 and 80 the car wraps the pole to its middle (cabin
  width shrinks 0.33 and 0.51 m; the car before these rules: 0.48 and 0.62) and the far
  side's door frames stand clear of the roof rail, which has leaned toward the pole. No door
  fastening breaks. The converted cars at the same speeds wrap the same way and gap at
  the far pillar.

**Open.** The hood's hold and ribs were adopted after this (§30.13; 94 of 95). The far doors' frames standing clear of the
roof at pole 56 and 80 is drawn large; measured since (`seam_gaps.py` on the pole films of
the sedan and the four converted cars; each door's seam to the body, near and far side):
the sedan's are inside what the references' doors do at both speeds, so this is how these
cars' doors behave, not a fault of the sedan's.

| door to body seams (mm) | medians, seam by seam | all seams' median | all seams' 90th percentile | share open past 30 mm |
|---|---|---|---|---|
| sedan, pole 56 | 20 to 64 | 41 | 109 | 60 % |
| references, pole 56 | 0 to 243 | 39 to 115 | 98 to 272 | 50 to 80 % |
| sedan, pole 80 | 38 to 158 | 72 | 219 | 78 % |
| references, pole 80 | 3 to 204 | 57 to 91 | 148 to 249 | 59 to 80 % |

The whole car's seams likewise (median 9 and 12 mm against 2 to 11 and 5 to 21; open share
26 and 34 % against 10 to 32 and 19 to 42). The ETK has no drawn seams to measure here:
the local mod is its node-beam files alone (no body mesh of it is on this machine, checked),
so there is no drawing to bind and film; it is in the card's crash rows only. The shipped sedan is unchanged until the owner's review.

### 30.13 The hood: held at its corners (2026-12-03)

The outcome is at this section's end (the corner hold, 4 ribs and the hinge's
reinforcement adopted, 94 of 95); what follows is how it was found, in order, with the
earlier findings left as written.

`part_shapes.py` on the adopted car's 56 km/h wall, the hood's centre line: chord -20 %,
surface -16 %, stands 135 mm off its chord, no fold (sharpest turn 3°), rear edge -27 mm.
The converted cars: chord -19 to -30 %, surface -9 to -15 %, 74 to 187 mm, 1 to 10 folds
(21° to 60°), rear edge +94 to +234 mm. Chord and height are inside; the hood still loses
a little too much surface in its own plane, does not fold and its rear edge stays down.

Swept (`out/structure/hood_one.sh`, 41 combinations, each with the card's 21 roof and door
rows): the hinge's arm (`GEN_FE_HOOD_ARM`, five positions) by the crown (40 to 120 mm), and
inner ribs (`GEN_FE_HOOD_RIBS=N,S`, new: N hat sections along the car under the skin, left
out about S of the length for a soft line) by the arm.

| | chord | surface | off its chord (mm) | rear edge (mm) | folds | card rows outside (of 21) |
|---|---|---|---|---|---|---|
| adopted (no arm, 60 mm crown) | -20 % | -16 % | 135 | -27 | 0 | 0 |
| 4 ribs | -27 % | -11 % | 322 | -45 | 0 | 0 (95 of 95 on the full card) |
| 4 ribs, soft line at 0.33 | -19 % | -14 % | 178 | -54 | 0 | 0 |
| arm 0.20, 0.40 | -25 % | -21 % | - | +313 | 0 | 1 (roof, offset 80) |
| arm 0.10, 0.20, 40 mm crown | -33 % | -31 % | 61 | +18 | 3 | 1 (roof, offset 80) |

- Ribs bring the surface inside (the reduced hood's beams along the car were 0.3 kN; the
  converted cars' 0.6 to 1.9) and the hood then stands up as one arch 0.32 m tall, past the
  references' 187: one measure in, one out. Not adopted; the switch stays.
- Every arm position puts the roof at offset 80 under its range (0.012 to 0.036 m against
  0.038), and none gives a fold with the surface kept.
- No combination has more than three of the six hood measures inside.

What this says: the fold is not a matter of these three knobs. The reduced hood is 24 nodes
on 1.4 m (the converted cars' hoods are 1.0 to 1.1 m on the same 24), its rear edge is held
at four points across, and the drawn skin between nodes is smooth, so a sharp turn cannot
show. Next to measure, not guess: the hood's node spacing along the car against theirs, and
where the reduction holds each reference hood's rear edge.

**Measured since (same day; 23 more combinations, 64 in all).**

- Not the hinges: every car's hood hangs on 12 hinge beams of the same hardware (16 kN yield,
  40 kN break; 83 to 151 kN along the car).
- Not the hood's strength as a column (`out/structure/hood_column.py`: the yield force its
  beams carry along the car across five cuts): the sedan's 10 to 21 kN is under the three
  mid-size references' 19 to 44, but the smallest reference's is 3 to 9 and its hood folds
  and lifts like the others. With 4 ribs the sedan's is 31 to 43.
- Where it is held: the design's hood is a rectangle with a straight rear edge and its hinge
  markers 0.11 m in from the side edge, so the reduction holds it on its rear edge at 0.45
  and 0.90 of the half width, and one hinge beam reaches a firewall node 0.36 m below. The
  references' rear edges are bowed (the centre 0.03 to 0.19 of the length ahead of the
  corners), held at the corner itself and at a point 0.16 to 0.28 m ahead on the side edge,
  to body nodes at the cowl side at the hood's own height.
- The table's "rear edge" is therefore not like for like (the references' centre line ends
  ahead of their corners). By station, in the cabin's frame, at rest after the 56 km/h wall
  (`out/structure/hood_track.py`; rise in mm):

| | rear corner | 0.3 of the length, centre | 0.3, side edge | middle, centre | nose |
|---|---|---|---|---|---|
| references | +23 to +143 | +129 to +227 | +87 to +201 | +136 to +223 | -5 to +153 |
| adopted | +45 | +67 | +194 | +101 | +65 |
| corner hold, 4 ribs | +142 | +166 | +157 | +237 | +125 |
| corner hold, 4 ribs, cowl side | +116 | +175 | +145 | +265 | +151 |
| corner hold 0.32 m long, cowl side | -69 | +108 | +145 | +160 | +63 |

  The adopted hood rises at its side edges and stays low along its centre (three of the four
  references are highest along the centre).
- The references' hold, written exactly (`GEN_FE_HOOD_ARM=-0.04,0.20` with
  `GEN_FE_HOOD_EDGE=1`, new: the arm's bolts on the hood's own side edge, from the rear
  corner), with 4 ribs puts every station inside but the middle (14 to 42 mm past), and one
  card row outside (roof at offset 80 without the cowl side member, door at pole 32 with
  it). One combination of the eight keeps all 21 rows (cowl side, hold 0.32 m long, no
  ribs); its corner drops 69 mm. No drawn fold in any (sharpest turn 3 to 10 degrees
  against 21 to 60).

**What the profiles show (`out/shapes/hood_now.png`, local).** The references' drawn centre
lines are jagged at rest (their surface is 7 to 44 % longer than its chord before the
crash; the sedan's 1 %): their "folds" (1 to 10) and "sharpest turn" (21 to 60 degrees) are
mostly that line's noise, not creases, and are not a target. What the references do is
dome: held at its corners and pushed back at its nose, the hood rises along its centre
(three of four are highest there; across the car at mid-length the rise off the chord grows
from 65 to 85 mm to 124 to 146). The adopted sedan's goes flat across (73 to 23 mm): its
rear edge is held a third of the way in and tied down to the firewall. With the corner hold
and 4 ribs it domes (73 to 80 across). The sedan's hood is 1.36 m against 0.57 to 1.00, so
for the same crush its dome is taller: as a share of the chord at rest the references' are
0.13 to 0.19, which on the sedan is 175 to 255 mm; the corner hold with 4 ribs stands 240
to 252.

**The corner hold on the full card, and with the body's rules (54 more combinations; the
hood's rules by A-pillar reinforcement, pillar feet, cowl side, roof members, tunnel
saddles; `out/structure/hood_body.sh`, `hb_score.py`).**

| | hood: chord, surface, off chord (mm) | stations inside (of 5) | card |
|---|---|---|---|
| adopted | -20 %, -16 %, 135 | 3 | 95 of 95 |
| corner hold, 4 ribs | -26 %, -18 %, 240 | 4 | 93 of 95: roof at offset 80 (0.028 m, under 0.038), seam gap's 90th percentile (105 mm, past 95) |
| corner hold, 4 ribs, cowl side | -24 %, -14 %, 252 | 4 | 93 of 95: door opening at pole 32 (0.083 m, past 0.080), cabin width at pole 20 (0.164, at its limit) |

- Without the cowl side member every corner-hold car's roof at offset 80 moves less than
  the references' least (0.006 to 0.031 m against 0.038); with it, the door opening at
  pole 32 is 2 to 3 mm past. The tunnel saddles change neither.
- One combination of the 48 keeps all 21 roof and door rows, and only without the A-pillar
  reinforcement; its hood stands 291 mm.
- The adopted car's roof row at offset 80 is inside with the hood tied to the firewall:
  part of that row's pass rides on a hold no real hood has.

With the cowl side member as a post a door-opening row goes outside, and door opening is
what the car is judged on first: not adopted in that form (below).

**Why the cowl side member costs the pole rows (found by comparing the two reduced cars).**
With the member (a post from the sill's bottom to the hood line) the reduction places one
of the body's 133 structure nodes on the post and no longer places the sill's node under
the front door, where the pole strikes: the cabin's left side has 70 beams for 78 and 7 %
less yield force, and the cabin width change at pole 32 goes from 0.18 to 0.27 m. It is
node placement, not the member's steel. Written as its top 0.20 m alone (`GEN_FE_COWL=2`,
the hinge's reinforcement) the sill keeps its node and the pole rows are inside, and the
roof at offset 80 is again under its range (0.016 to 0.033 m in six hood variants).

**Adopted: the hood's corner hold, its ribs and the hinge's reinforcement.** On the full
card (three runs) the car with all three scores 94 of 95: every row but the roof height at
offset 80 (0.029 m; the references' 0.048 to 0.203, least allowed 0.038).

| 56 km/h wall, the hood | before | adopted | references |
|---|---|---|---|
| chord | -20 % | -26 % | -19 to -30 % |
| surface | -16 % | -17 % | -9 to -15 % |
| off its chord, as a share of the chord at rest | 0.10 | 0.18 | 0.13 to 0.19 |
| rise: rear corner (mm) | +45 | +144 | +23 to +143 |
| rise: 0.3 of the length, centre | +67 | +167 | +129 to +227 |
| rise: 0.3, side edge | +194 | +158 | +87 to +201 |
| rise: middle, centre | +101 | +238 | +136 to +223 |
| rise: nose | +65 | +123 | -5 to +153 |
| across the car at mid-length, off its chord (mm; at rest 73) | 23 | 79 | 124 to 146 (three of four) |

Why adopted with one row outside, where two days of rules were held to 95 of 95:
- the hold is not a tuned number but where a hinge is: the old one tied the hood's rear
  edge to the firewall, which no car does, and the card's hood-blind rows could not see it;
- the row that goes outside is the cabin giving less than the references' (the gauge from
  the tunnel's top to the roof changes 2.9 cm where theirs change 4.8 to 20.3); the old
  car's 4.2 cm was inside with the hood pushing on the firewall, and with the other sign
  to three of the four converted cars (theirs shorten and stay shortened by 4 to 16 cm,
  the sedan's lengthens by 2);
- every measure the car is judged on first stays inside: pitch, door opening at every
  crash, seam gaps (90th percentile 85 mm, the limit 95), fastenings, energy (largest share
  0.001).
`GEN_FE_HOOD_ARM=0 GEN_FE_HOOD_RIBS=0 GEN_FE_COWL=0` writes the car as it was (95 of 95).
The ETK had no roof gauge (the row read "nan"); it has one now by the converter's own rule
(the body's centre node at 0.2 of its height to the one at its top; local, in its
`crash.json`): 0.049 m at offset 80, inside the converted cars' range, so the row stands.

Filmed again, all ten card crashes (`out/video/ring/new_hood`, local): the front crumples
and the cabin and door openings keep their shape at every wall and offset speed; the hood
buckles up with its rear corners lifted. One change to know: at offset 64 the bumper
cover's struck end now tears off with its lamp (the same fastenings broke at offset 80
before the change, and none at 64): 7 % of the front's beams broken, where the references
break 0 to 3.5 %. The three switches set to 0 write the previous car byte for byte
(checked).

The cover's fastening itself is the references' (read from the reduced cars, after the
films): seven fastenings on the front cover against their seven to eight, every beam of
them yielding at 6.0 kN on every car, 54 to 72 kN a fastening against 54 to 102, at the
same places (the wheel arch ends and the top edge, 0.85 to 0.95 of the car's length). So
the tear is the load the cover's end now takes, not a missing or weak fastening; no rule
about the cover follows from the references, and none was added.

**What the roof row at offset 80 reads (measured after the adoption).** The gauge runs from
the body's centre node at 0.2 of its height to the one at its top, both at the middle of
the wheelbase. Its foot is alike on every car (on the tunnel, 0.23 to 0.27 of the height,
188 to 1,250 kN of beams). Its top is not: the sedan's cabin sits far back, so the middle
of its wheelbase is under its windscreen header (a node held by 42 kN, and the reduced
roof has no centre node between the header and the rear header), where three of the four
converted cars' is a roof panel node 0.19 to 0.36 of the roof's length back (3 to 133 kN).
Theirs sink and stay sunk 4 to 16 cm (the panel dents); the two cars read at the header
lengthen instead (the sedan +2.0 cm lasting, the Rogue +4.3). Ruled out as causes, each
measured: the ETK (0.049 m with its new gauge, inside), firewall contact behind the engine
(no car has collision surface there), the engine to gearbox joint (201 kN along the car;
the gearbox to the body 603), and the roof skin's steel (`GEN_FE_ROOFSKIN=1`, new and off:
the roof and quarters at 0.8 mm bake-hardening steel as the converted cars' are; the row
stays 0.029 m). The row is therefore a header against roof panels: what would close it is
a node in the middle of the sedan's roof, which is the reduction's placement, not a rule
of the car.

The roof's cross members rail to rail (`GEN_FE_ROOF=1`) with the adopted hood, on the full
card: the roof at offset 80 comes inside (0.046 m) and the roof at the 56 km/h wall goes
out the other way (0.14 m; the references' most 0.082, allowed 0.092): 94 of 95 again, a
different roof row. (In seven hood variants it kept all 21 roof and door rows of the
offset, pole and 80 km/h wall crashes; the 56 km/h wall is not among those.) Not adopted.
The sedan's roof gauge is either a header that barely moves or a centre node that moves
too far: the reduced roof has too few nodes for that gauge to sit between.

**Why the two readings differ (read from the reduced cars).** On the default sedan the
reduction joins the gauge's two nodes to each other: a beam from the tunnel's node up
through the cabin to the roof node on each side of the centre (2.6 kN each). With the
roof's cross members written that beam is not made, and the gauge is free. One converted
car has the same pair of beams between its gauge's nodes (5 kN each) and reads as the
default sedan does in the walls (1 to 3 mm at 40, 56 and 80 km/h, where the three without
it read 21 to 149 mm); every reduced car has some floor-to-roof beams near the centre
(four to seven). So the row measures the reduction's tie as much as the roof: the default
sedan sits with the tied reference in nine roof rows and 9 mm short of it at offset 80.
No generator rule follows; the tie is the reduction's, for every car.
The tie is not a fault of the reduction either: it is the rulebook's long cabin brace (B6,
the structure study's §3.5: each flat node gets a fourth corner along its weak axis, up to
six long braces across the cabin, as BeamNG's cars have), made by `connect::shell_rule`
on every reduced car. Taking it out would change every reference and a rule adopted from
the study, to move one row by 9 mm; not done.

**What the freed roof does: the greenhouse racks (measured on films of the 56 km/h wall, 5 ms
a frame, in the cabin's frame; `out/structure/rack_track.py`, local).** The roof travels
forward over the floor and, the pillars being raked, its front dips and its rear lifts:

| car | roof's travel forward at its most (mm) | front dips, rear lifts (mm) |
|---|---|---|
| default sedan (cabin brace holding) | 31 | 12, 24 |
| with the roof's cross members (no brace) | 65 | 45, 67 |
| with the whole cowl side post (`GEN_FE_COWL=1`) | 12 to 18 | |
| the four converted cars | -14 to 7 | 0 to 92, 16 to 52 |

So the sedan's roof is held along the car by its cabin braces more than by its pillars; the
converted cars' are not (theirs do not travel with or without that brace). The pillars'
yield along the car is not short (661 to 721 kN across the glass against 273 to 959), so
this is their elastic give. Below the belt the sedan carries less along the car than every
reference (379 to 406 kN at 0.35 to 0.45 of the height against 437 to 1,287).

**The whole cowl side post with the adopted hood (tried for the owner's "can 94 be 95").**
On the 21 roof and door rows it brings the roof at offset 80 inside (0.061 m) and the
hood's surface too (-14 %), and leaves the door opening at the 32 km/h pole 3 mm past
(0.083). Standing the post on the sill's top (`GEN_FE_COWL=3`) loses the roof row again
(0.030). Its length along the car at the foot (`GEN_FE_COWL_FOOT`, pillar and cowl side
together; 0.17 m as written, a real one 0.2 to 0.3): 0.14 m kept all 21 rows, 0.20 m lost
two pole roof rows, 0.25 and 0.30 m the pole 32 door row. On the full card 0.14 m is 94 of
95 again: the cabin's width at the 20 km/h pole 0.168 m (limit 0.164). Four lengths, four
different rows out by 1 to 4 mm: at this margin the rows follow where the reduction puts
its nodes, not the rule. Not adopted; the default car is unchanged (card byte for byte).

**The lock pillar (`GEN_FE_LOCK=1`, measured, off).** Where the lower body carries less
along the car: at 0.4 of the height the sedan's side behind the rear door carries 3 to 7 kN
where the converted cars' carry 82 to 233 (their C-pillars run on below the belt to the
sill; the design's ends at the belt and the side there is skin alone). Written as a box at
the C-pillar's gauge and grade, 10 by 6 cm, from the C-pillar's lower front end to the
sill's rear end (3.9 kg a side). With the adopted hood: the roof rows at offset 64 and 80
read 0.001 to 0.015 m (further below the references than without it), the hood's rear
corners and nose no longer rise (+2 and +12 mm), band rule B3 is not met, and the roof
still travels 42 mm forward at the 56 km/h wall. A member a real car has, and the reduced
car is worse with it on every measure it was meant for; not adopted. What it shows: the
back-end sedan's scores at this margin turn on the reduction's node placement, which any
added steel moves.

**The owner's reading of the two hoods side by side (2026-12-03; `out/video/ring/sheet_compare_*.jpg`,
local).** The corner-held hood's rear edge flicks up in front of the windscreen as a flat
lip (at 40, 56 and 80 km/h into the wall) and looks worse; the previous hood folds across
its middle, folds onto itself and stays held at the rear, which reads as the more real
crumple. The station numbers had called the corner hold the closer one (its rear corners
rise as the references' do); the picture says the rise is a rigid lip, not a dome. Both
cars are kept; neither is the shipped car. The rise numbers alone do not judge a hood:
look at the filmed frames beside the previous car's before adopting.

**Decision (2026-12-03): the previous hood is the back-end sedan's default again.** 95 of 95
on the card (checked on the full card after the change; the default summary is the
previous car byte for byte), and the better picture in all three sheets: in the offset
crashes its hood folds where the corner-held one lifts as a sheet, and in the 56 and
80 km/h pole the corner-held car's rear door frame and roof kink at the C-pillar where the
previous car's hold their line. The corner hold, its hinge reinforcement and its ribs are
switches (`GEN_FE_HOOD_ARM=1 GEN_FE_COWL=2 GEN_FE_HOOD_RIBS=4,0` writes that car byte for
byte). Known and open on the default: the hood's hold is a point a third of the way in on
its rear edge tied to a firewall node below it, which no real hood has; at offset 80 its
bumper cover's struck end tears off; in the side pole the door frames open at the top.
The rule from the owner the same day: a panel rule is never adopted from numbers; the
frames of the old and new car are looked at side by side first.

**The construction check (`tools/fe-import/construction_check.py`; the default back-end
sedan against the four converted cars, 2026-12-03).** What the reduced body can carry, cut
by cut (each body beam crossing a plane adds its yield times its direction's share along
the load), before any crash: 23 of 39 cuts inside 0.8 of the references' least to 1.25 of
their most. Outside:

| cut | sedan (kN) | references (kN) | |
|---|---|---|---|
| level, 0.2 / 0.3 / 0.4 of the height, along the car | 505 / 450 / 377 | 1,180-2,136 / 617-1,319 / 503-1,101 | under |
| cross, 0.2 of the length (ahead of the firewall) | 250 | 489-726 | under |
| cross, 0.7 / 0.8 / 0.9 of the length (the rear) | 219 / 186 / 91 | 566-1,241 / 242-335 / 225-397 | under |
| side below the belt, rear third of the cabin | 4 | 101-256 | under |
| level, 0.5 of the height, across / upward | 825 / 1,780 | 346-529 / 861-1,176 | over |
| level, 0.6 / 0.7 of the height, along the car | 714 / 799 | 362-505 / 314-633 | over |
| level, 0.7 of the height, across / upward | 651 / 1,170 | 192-402 / 340-923 | over |
| side, middle of the cabin, below / above the belt | 200 / 124 | 40-130 / 29-80 | over |

Read together: the sedan is a strong ring at its B-pillar and belt (the pillar rules of
§30.9 to §30.12 overshoot the references there) on a lower body and a rear end that carry
a quarter to a half of what the references' do along the car. The card did not show this:
its rows are crash outcomes of the front and the cabin's middle. This table is what the
body is rebuilt against (a part per missing load path, from the references' own part
lists), before the card and before any film.

**Where the steel is (the FE summaries' steel shells by their centres; the sedan against
three converted cars' summaries).** The sedan writes 480 kg of steel sheet in 84 parts;
the references 716 to 854 kg in 592 to 1,036 (theirs count running-gear steel too: rims,
arms, exhaust; the sedan's are mostly lumps, so the totals are not like for like, the
zones below are the body's):

| kg by fifth of the length, nose first | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| low third of the height: sedan / references | 37 / 87-122 | 36 / 54-76 | 117 / 67-101 | 31 / 111-156 | 37 / 28-54 |
| middle third | 47 / 49-69 | 8 / 58-81 | 39 / 46-55 | 46 / 86-95 | 16 / 12-30 |
| top third | 0 / 0 | 15 / 6-7 | 22 / 23-34 | 10 / 9-31 | 19 / 2-41 |

The same picture as the cuts: the sedan has the cabin's middle (and more floor there than
the references) and lacks most of the steel around both axles: the second fifth's middle
(wheel houses, towers, cowl and firewall, upper rails: 8 kg against 58 to 81) and the
fourth fifth (rear floor, rear rails, rear wheel houses, the quarter's inner and the
C-pillar's foot: 77 kg against 197 to 251). Those are the parts to write first.

**Correction (2026-12-03, `tools/vehicle-kit/part_table.py`, `steel_table.py`): the table
above is not the body's.** It counted every steel shell by its centre, and around both
axles most of the references' steel sheet is running gear a generated car carries as
blocks: wheels and brakes 65 to 93 kg, suspension 33 to 49, seat frames 23 to 62,
powertrain covers 20 to 39, steering, exhaust, tank (226 to 316 kg in all against the
sedan's 28). With every sheet classified to a catalog part (98.8 to 99.5 % of each
reference's sheet) and the body counted alone:

| body steel, kg | sedan | four references |
|---|---|---|
| front structure / cabin / rear structure | 85 / 183 / 64 | 74-111 / 124-189 / 65-94 |
| body in all | 332 | 274-391 |
| closures | 120 | 87-142 |

The body's steel is inside the references' range in total; it is in the wrong places.
Under: the tenth of the wheelbase behind the front axle (17 kg against 28 to 36: towers,
wheel houses, the rails' roots), the rear axle's tenth and the two behind it (14, 8 and 7
against 19-30, 12-21 and 9-21: rear wheel houses 3 kg against 12 to 24, rear rails 10
against 15 to 24, no rear cross member), the roof's fifth of the height (30 against 32 to
53: roof panel 7 against 11 to 17, roof rails 4 against 7 to 9), the one-piece body side
(11 against 28 to 34). Over: the lowest fifth (112 against 68 to 95: floor pan 22 against
7 to 14, sills 39 against 12 to 29, floor members 23 against 9 to 17), A-pillars (17
against 5 to 9), B-pillars (23 against 12 to 18, at 1,000 MPa against 319 to 633). The
construction cuts of the reduced cars (above) include the references' running gear the
same way and are to be redone on body steel. `docs/vehicle-part-table.md` has every part.

Still outside or open: the hood's surface (-17 %, 2 points past), its middle's rise (15 mm
past, inside as a share of its length), its dome across the car (79 mm against 124 to 146);
the roof gauge at offset 80, which says the cabin floor between the seats gives less than
every reference's; the hood's hinge markers in the design itself (the shipped route still
reads them 0.11 m in from the edge).

**The kit's rear structure, and what it showed (2026-12-03).** The first kit parts
(`engine-vehiclegen/src/kit/rear.rs`: rear rails as closed sections to the sill, rear wheel
houses with their upper panel, the cross member ahead of the axle; every value from
`vehicle-part-table.md`) put the rear's body steel inside the references' range (28 of 31
judged rows of `steel_table.py`). Three lessons:

- **Added steel can starve other steel of nodes.** With the rear parts alone the cabin got
  weaker (roof height change at the 56 km/h wall 0.9 to 43 mm). Cause, from the reduction's
  node-use table: the body's structure has a fixed count (133), mounts and hardware are
  placed first, members after them in order of strength; the longer rear rail took 12
  nodes and the sill fell from 8 to 2, losing its lower chord. Read `node_use` in
  `reduce_report.json` before blaming a part.
- **A mechanical part is fastened by its real bolts** (`kit/mech.rs`). The design lists
  every body node a mount's beam web reaches (16 for one subframe); written as fastenings
  they took 49 of the 133 nodes, over twice a reference car's share. A kit vehicle writes
  each part's hardware count (a subframe four bolts and two strut tops, a seat four feet)
  at the outermost points of the design's pattern: 29 nodes, the sill 14, and the hinge
  pillar a member's nodes for the first time. The cabin holds again (0.9 mm).
- **A stiffer rear exposed the front's low load path.** At the 80 km/h wall the kit car
  with the rear parts alone pitched 9.9 degrees and stayed there (the design's own body
  6.5, the references under 5): the old rear bent (7 kJ of work there, then 2 kJ, the
  references between), which hid it. Seen in the pictures first
  (`tools/vehicle-kit/sheets.sh`: previous, new and reference side by side), then in
  `car.pitch_peak_deg`.
- **Where a body can carry force, by height** (`tools/vehicle-kit/load_path.py`: the body
  beams' yield crossing planes behind the nose, in three bands of height). Across the
  planes at the strut towers the reduced sedan's body carried 40 to 70 kN above rail
  height; a reference several times that. The upper rails were in the steel and inside the
  references' range, but the lightest member is the last the reduction gives nodes to, and
  steel with no node pair along the car carries nothing along it. A deeper front rail
  alone (the references' section, 0.07 by 0.16 m in dual-phase steel: `kit/front.rs`) made
  the pitch worse (12.7 degrees): more force, all of it low.
- **Member joints are hard points.** The upper rail as a kit part with its ends and its
  seat on the tower as hard points: pitch at the 80 km/h wall 12.7 to 5.8 degrees, at the
  64 km/h offset 6.9 to 3.5 (inside the references' range), and peak deceleration rose
  toward the references' in all three frontal crashes.
- **Then the next weakest ring shows.** With the front carrying more, the roof kinked
  above the rear door and the door opened at the C-pillar (pictures; the stretch report
  named `body_shell`, `headliner`, `glass_rear`). The joint of C-pillar and belt had lost
  its node, and the design's C-pillar ends at the belt where the references' run down to
  the wheel house. The lock pillar (`kit/rear.rs`: the C-pillar carried down round the arch
  to the sill, its belt joint and top hard points) closed the rear door's ring: cabin width
  change at the 56 km/h wall 66 to 29 mm, at 80 km/h 110 to 66 mm, pitch 3.9 degrees, and
  the roof and rear door stay shut in the pictures.
- **Open after these parts** (five crashes against one reference: 54 of 87 rows; the
  design's own body 49): front crush is 12 to 20 % longer than the reference's and peak
  deceleration lower at 56 km/h; the firewall station fails the rulebook's Y1 (the reduced
  car carries 0.54 to 0.83 of the real sections there, the weakest station of every
  version); the side pole pushes in half as far as the reference's (the cabin's over-heavy
  sill, floor and pillars, table above); the fender's rear flap swings out. Not adopted as
  the sedan: `sedan_kit` is a design name of its own.

**Placement order is not a lever (measured, removed).** Two attempts to pass the firewall
station's force rule by moving nodes instead of steel, then a grid of six:

- The upper rail run on into the hinge pillar makes the station pass (0.54 to 0.84), but
  the rail and the A-pillar then read as one member of twice the length, it outranks the
  sill, and the sill's stations fall from 12 to 4: the door opening at the offset block
  nearly triples.
- Naming the sills "primary" (their stations placed before any other member's) gives them
  18 and takes the B-pillar's: the roof drops 54 to 128 mm in every frontal crash.
- The grid (rail into the pillar or not; first the sills, the B-pillar, both or neither;
  five crashes each): 42 to 54 rows of 87, the best the order the reduction already has.

The reference cars spend the same share of their structure nodes on members (30 to 75 of
about 130; the kit sedan 56), so the budget is not short: any member put first takes
another's. Both changes are removed. A station whose force is low is short of steel
crossing it, and is fixed by writing that steel (here the cowl, the firewall and the front
wheel houses), not by reordering nodes.

**The towers' line, and why patching the sedan's design has stopped paying.** Cut at the
strut towers, a reference has about the same steel area above rail height as the kit
sedan, but as a closed housing 0.3 to 0.7 m long along the car under a thick top plate;
the design has a 0.2 m cap and a flat inner panel, which the strength rule counts as a
buckling plate (a tenth of the housing). The catalog now has the cowl with its tray to the
towers, the wheel house's inner panel carried back to the cowl, and the tower as that
housing with hard points at its ends (`kit::front::Cowl`, `kit::tower`). On the sedan's
design they do what they are for (the body above rail height at the towers 71 to 88 kN
before, 126 to 153 kN with them; the firewall station's force 0.54 to 0.83, inside the
band) and the card falls (54 rows of 87 to 44): the four new nodes come out of the sill
again (12 to 8), and the design's layout is not a reference's (its firewall stands 0.2 m
further behind the axle, its rail lower and a third of the section). They are not in the
sedan's part list.

What this says about method: each part put into the old design is judged through that
design's other faults, so a right part can score worse. The parts are to be proven on a
twin of a reference (same layout, part by part against its summary: mass, gauge, extent,
steel across each plane), where every number has one right answer, and the sedan then
built from the proven parts.

**The twin's first crashes, and what they separate.** `twin_midsize` with the reference's
gauges on the design's shapes and the kit's roof rail: the reduction now puts its nodes
where it puts the reference's (six along each sill between the pillars, seven to nine along
each roof side; the kit sedan had twelve and five), and the car is worse than the kit
sedan: at 80 km/h into the wall it folds at the cowl and the rear lifts (pictures:
`out/kit/twin_midsize/<hash>/sheets`). Node placement is therefore not the difference to
the reference; steel is. Across planes through the cabin the twin's body and doors carry
what the reference's do, within a fifth, except in front of the door: 0.15 of the wheelbase
behind the front axle the twin's body carries under a quarter of the reference's above a
quarter of the roof height and 60 % below it. A reference's hinge pillar is 0.2 to 0.3 of
the wheelbase long at its foot (the cowl side, with the upper rail landing in it); the
design's is a 9 cm box at the door line. The kit sedan's twelve sill nodes were covering
for that. Tool for the comparison: body and door force by height at stations through the
cabin (to be added to `load_path.py`).

**A block as thick as the reduction's smallest is not a part's shape (2026-12-26).** `fit_lumps.py` makes no
lump thinner than 14 cm (`LUMP_HALF`), because the older solver takes none thinner, and as wide as all that rides on it. For
the steering that gave a solid of 1.4 m by 14 cm, bolted to the subframe and to the dash. In the new crash
solver it filled the gap between engine and firewall and propped the dash off the subframe. A 56 km/h wall then read
like a real one in the default mesh, and stopped the car twice as hard as a finer one. The new solver's builder draws a rack
instead (`engine-crash-lab/src/car/rack.rs`); the older one still has the block. Two rules follow. Before a
lump is trusted in a crash, look at what it stands between. And solve finer before a match is
believed: this one was two errors that cancelled.
