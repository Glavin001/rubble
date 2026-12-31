# Rupture and recontact specimens

[Source](../crates/engine-softbody-authoring/tests/host/physics_lab/bench/rupture.rs) · [Lab](physics-lab.md) · [Checklist](physics-lab-checklist.md)

Run from `engine/`. Open `out/lab-rupture/index.html` and orbit toward the edge of the coupon to see the probe cross the plane.

```sh
RUBBLE_LAB_OUT=out/lab-rupture cargo test --locked --offline --profile fast -p engine-softbody-authoring --test host physics_lab::bench:: -- --nocapture
```

## A tear must change the next collision

The CPU reference runs a free strip and an independent spring probe from launch through withdrawal at 2,000 steps/s. Surface, edge, self and continuous contact are on. These specimens select velocity response, a 0.5 mm interbody band matching the continuous minimum gap, exact beam lengths and still air without drag. The recorder copies solver coordinates. It never prescribes the break, rebound or retirement of a face.

### What creates the opening

The earlier 600 × 200 mm strip had three equal cells. The first two links failed at 9 ms, dropping 40,000 mm² of visible sheet. The last diagonal was still carrying load until 19.5 ms. A probe aimed at the middle could pass even if far too much material had disappeared.

The revised strip keeps eight 1 kg nodes, 13 axial members and six collision triangles. Moving the two inner rows to ±2 mm puts the intended tear in a 4 mm band between two 298 mm panels. Two 4 N m/rad torsion restraints resist folding about the narrow cell during an intact strike and release with its edges. They prevent the intact strip folding through itself under the off-centre probe. These are fixture choices. Moving the nodes changes the path and timing of load transfer. The fixture does not establish a material toughness or predict a natural crack path.

The halves launch at ±5 m/s in the tear cases. The 10 kN/m axial links have a 100 N proof load and the imported expansion limit setting is 0.32. The [tensile coupon mechanism](../crates/engine-softbody/tests/hood_rupture.rs) decides which links fail. The first two fail at 1.5 ms. Their faces stop colliding at 2 ms. The final diagonal releases at 23 ms. All five probe nodes start with 5 m/s of normal speed. In the lip tests the probe also starts 45 mm off centre with the corresponding half's initial lateral speed. This tests a normal strike in the moving frame.

| Probe path | Tear complete | First impulse | Smallest live face gap along Z | Exit at 90 ms | Contact work |
|---|---:|---:|---:|---|---:|
| Intact middle | — | 29 ms | 0.496 mm | 129.3 mm clear | −0.096 J |
| Torn middle | 23 ms | None | — | All five nodes behind | 0 J |
| Adjacent detached face | 23 ms | 29 ms | 0.471 mm | 133.8 mm clear | −0.074 J |
| Left lip | 23 ms | 29 ms | 0.476 mm | 146.2 mm clear | −0.068 J |
| Right lip | 23 ms | 29 ms | 0.474 mm | 121.2 mm clear | −0.068 J |

### Inspect the tear

Open **Tear · open seam** in Engineering. Switch between **Earlier seam**, **Gap**, **Left lip** and **Right lip** to keep the same time and camera. Select **Contact opens** to see the diagonal still attached and **Separated** to see independent fragments. Cyan and violet distinguish connected components. Coral marks faces still active for contact after their visual supports broke. The two pending faces each persist for one 0.5 ms step. Compare **Probe hit** in a lip test against the centre shot.

- The [area audit](../crates/engine-softbody-authoring/tests/host/physics_lab/bench/rupture/skin.rs) sums original triangle areas independently for surviving supports and live collision faces at every step. Both retain 119,200 of 120,000 mm² (99.33%). Both must keep at least 99%. Stretch cannot offset missing material. The opening grows with separation. No drawn face may span distinct fragments or lack collision support.
- The first impacts map back to 48.8 and 53.9 mm from centre in the undeformed strip, within the old missing region. In the old layout both tips pass through under the same launch conditions. The four original contact controls still run independently. A one-sided pull checks that a partial crack preserves a connected path. A parallel fitting with triangle breaking disabled releases while all six faces survive.
- The [capture checks](../tools/physics-lab/verify-sheet.mjs) reconstruct component ownership with the vehicle renderer's sheet graph. They measure indexed paint area and inspect vertex supports at one and 64 visual triangles per face from the same recording. The lab uses the vehicle skin renderer and recorded face changes. It does not run vehicle rim splitting, arbitrary remeshing or GPU contact physics.

### Why the gates matter

- The 0.5 kg probe has a 5 g tip, four spring legs and a braced square base. The legs store and release energy during contact. A freely hinged two-node probe could buckle sideways and made withdrawal sensitive to the launch point. The truss carries lateral load without a guide or a scripted reverse velocity.
- At 5 m/s the 145 mm launch gap closes in 29 ms. The collision window includes one step for the gap and one for launch phase. Check every probe node against every live face at each step endpoint by independently projecting onto XY. Reject a signed Z crossing and any loss of projected winding. Closest approach must be within one step of travel plus the 0.5 mm gap. Require final global clearance over 10 mm, four free-flight steps. A clear passage instead requires ballistic tip travel within 0.01 mm and no blocked nodes.
- Reversing the probe's centre-of-mass motion requires at least 2.5 N s of normal impulse. An elastic reversal at unchanged speed transfers 5 N s. The struck fragment must gain transverse angular momentum, while the untouched half receives less than 0.0001 N s of net normal impulse. Sum all node momenta and angular momenta around the moving system mass centre. Subtract uniform gravity's impulse for the completed kicks, since the first step starts with zero force. Bound drift at 0.0001 N s and 0.001 N m s, below 0.01% of incident momentum and 0.5% of its moment over a 100 mm arm, respectively. Require unchanged mass every step.
- Normal probe motion contributes 6.25 J. Record normal work separately against that, even when the tensile launch adds 100 J. Compare the continuous impulse work with the ledger independently, count the ordinary pass and self-contact, and reject net mechanical gain over 0.001 J. Beam loss is about 10.2 J for the revised tear cases. It includes plastic work, released elastic storage and integration error. This is a mechanism check, not a material fracture-energy calibration.
- The additional test repeats all six paths at +0.73 and −1.3 radians about Z with quarter- and three-quarter-step launch shifts. Tensile speeds are 4.5 and 5.5 m/s respectively.

With an earlier 10 g tip, the default position response failed the tighter momentum check on the detached face in exploratory testing (0.00049 N s and 0.00198 N m s drift). The velocity path passes. This is CPU evidence for a prescribed tear path and a subsequent collision in flight. Landing, arbitrary crack paths, resolution-independent toughness, production rendering and GPU equivalence remain separate checks.

## Mounted glazing and a second strike

A 0.3 kg triangular fragment connects to a fixed frame by six brittle links. After failure those links must release all six surrounding faces, leaving the central triangle collidable. Three additional 5 kN/m film ties in the second specimen retain the fragment. The nominal probe hits at 10 ms. Both specimens run for 90 ms.

- A 300 N tie at 200 kN/m first fails at 1.5 mm extension. A centred normal displacement of a rigid triangle with 261.5 mm radial links gives approximately 28.05 mm at first failure by Pythagoras. Allow 6 mm, one step at the speed a single 0.1 kg node would reach if it took all 6.25 J. Check every tie against its actual extension every step. After onset the fragment can rotate and unload individual ties, invalidating the symmetric formula for the last failure.
- With the 5 g tip both nominal specimens release at 22 ms. First failures occur at 28.01 mm bare and 27.94 mm backed. The bare shard travels 399 mm and the probe finishes 116 mm beyond the frame. Film limits travel to 80 mm and carries up to 123 N per tie against a 250 N limit.
- All eight paired rotations and launch offsets pass for each construction and each tip mass. At 5 g the bare and backed contact work is −0.05599 and −0.08764 J. At 10 g it is −0.05515 and −0.10865 J. Keep the total mass at 0.5 kg, record losses independently and keep the maximum gain per step at 0.1 mJ.
- The [independent second point](../crates/engine-softbody-authoring/tests/host/physics_lab/bench/rupture/glazing_second.rs) approaches at 5 m/s, reaching the original frame at 80 ms. At ±25 mm the bare opening admits the point. The backed fragment returns it at 83.5–85 ms. At −180 mm both let it through. Compare the pane with a first-strike-only run until contact. Bound work against the second point’s **own** 0.0625 or 0.125 J. Verify the moving face stays on the correct side throughout every drift. These 12 trials test a predetermined glass fragment. Local cracks, appearance and exported vehicle glazing still need evidence.

Run `python3 -B tools/acceptance/roadmap.py V6` from `engine/`. Open **V6-9** or **V6-second**, select the lane, then compare **Both released**, **Second impact** and **End**. The scene stays MISSING until the production evidence exists.

### Contact mass and clearance

The earlier sampled tie and inelastic stop lost 0.48005 J with the 10 g tip. At 44 ms the moving triangle received 0.080148 N·s. Stopping the tip cost 0.28344 J against 0.11494 J remaining. Reproduce that historical failure with `RUBBLE_LAB_GLASS=sampled RUBBLE_LAB_PROBE_TIP_G=10 cargo test --locked --profile fast -p engine-softbody-authoring --test host physics_lab::bench::specimen_matrix -- --exact --nocapture`.

The [one-step tests](../crates/engine-softbody-authoring/tests/host/physics_lab/bench/rupture/glazing_impact.rs) distinguish approach from compression by the spring. The ideal elastic fixture reflects only incoming relative speed on a new crossing. A spring can reverse an outgoing tip within a step. Returning at the opposite speed gives zero centred work. Allow that return only when one axis separates every corner from the tip at both ends of the linear drift. The axis may come from either endpoint. Reusing the same material weights avoids a duplicate impulse on relisting.

The separate zero-radius point has no spring. An impulse at the numerical clearance alone cost 0.06133 J of its 0.125 J before the second hit. With `Dat.point_particles` and `surface_impacts`, a body without beams or triangles can coast across the band only if the entire drift is certified clear. Every redirected path is checked again. Finite-band and point controls start at 2.75 mm. After one step the former reaches 0.5 mm at 4.5 m/s and the latter reaches 0.25 mm at 5 m/s. Both reflect on the next step. This does not change the default response, painted offsets, sphere radii or steel contact.

### Experimental final impulse for brittle ties

With elastic surface contact alone, the bare 10 g probe at a quarter-step launch loads two adjacent ties to 300.03 and 299.50 N at step 43. Removing the entire impulse from the failed tie while keeping the other for the full 0.5 ms unloads its neighbour to 204.46 N. That tie stays attached. Two backed launches release the last tie too late to demonstrate a fresh return.

The [CPU experiment](../crates/engine-softbody/src/brittle_impulse.rs) integrates the final force over the part of the centred kick before a linearly rising load reaches strength. It applies only to independent, undamped plain JBeam members with fracture before yield. The isolated pair must gain no kinetic energy from that impulse. A forecast into the next half step affects force only. Topology still requires a measured threshold crossing. The glazing test checks each forecast against the next sample. Coupled loads and reversals need separate validation before wider use.

From `engine/`, run the analytical trapezoid and work controls, the independent fine-step calculation and then the actual 2 kHz World.

```sh
cargo test --offline --locked --profile fast -p engine-softbody --lib brittle_impulse::
cargo test --offline --locked --profile fast -p engine-softbody-authoring --test host \
  physics_lab::bench::rupture::glazing_reference::convergence -- --exact --ignored --nocapture
for grams in 5 10; do
  RUBBLE_LAB_PROBE_TIP_G=$grams \
    cargo test --offline --locked --profile fast -p engine-softbody-authoring --test host \
    physics_lab::bench::rupture::glazing_rotated_and_between_steps -- --exact --nocapture
done
```

The [independent calculation](../crates/engine-softbody-authoring/tests/host/physics_lab/bench/rupture/glazing_reference.rs) uses 16× and 64× finer steps, Hooke springs and frictionless tip impacts on the central triangle. At 10 g it predicts six releases by 22.1 ms and late film recontact. Other collision pairs are outside this calculation. Use it for the event sequence only.

The glass fixture enables terminal integration for the six brittle links only. Applying the experimental law globally gave −11.66 and +4.12 mm steel plug clearance against a 10 mm minimum. Keep the material choice local. All 58 non-glazing standard recordings were unchanged.

A preliminary one-node pane with two immovable corners per triangle also exhibited excessive contact loss during rigid impact-zone formation. Its support was directly inside the collision stencil. The mounted specimens instead isolate a finite moving fragment with separate perimeter supports. The simpler stencil remains an engine investigation.

The return test requires a fresh CCD hit and at least 0.001 N s of positive normal impulse on the whole probe, after over 3 mm of separation. Check the 1 mm proximity condition on both the incoming unconstrained path and the actual endpoint. An elastic response can already be beyond that gap at the end of one step. Nominal peak return impulse at 5 g is 0.234 N s. This measurement does not replay a solver step.

## Grazing and edge-only contact

Aim the tensile control's probe 5 mm inboard of the two outer boundaries at free-flight intersection and add 5 m/s along the plate. The probe has to strike at 29 ms, retain nonnegative live-face clearance and pass the corner laterally. Keep normal and tangential work distinct. Measured work is −0.067 J and lateral clearance is 250 mm at 90 ms. A preliminary normal hit exactly at an outermost vertex slipped around the edge with excessive contact work (−1.248 J). That singular trajectory is outside the passing grazing case and merits a separate investigation.

The three **Edges** scenes use two free 0.5 kg spring-backed triangles. Their 120 mm leading edges are perpendicular. Each endpoint is clear of the opposite triangle, so a node-only test cannot resolve the central impact. At 10 m/s closure over 100 mm the first hit is due at 10 ms. Require it within one step of the nominal or phase-shifted arrival. Bound minimum clearance by one step's relative travel plus the collision gap, zero triangle crossings at every step, net reversal impulse from 2.5 to 5 N s, at least 10 mm of final separation and an independent work balance for the 12.5 J launch.

| Ownership | Minimum clearance | Separation at 70 ms | Normal impulse | Contact work |
|---|---:|---:|---:|---:|
| Two bodies | 0.500 mm | 382 mm | 4.59 N s | −0.235 J |
| Two pieces in one body's self-contact | 2.000 mm | 387 mm | 4.94 N s | −0.265 J |

Slide one edge laterally past the other by 5 mm for the near-miss control. Both ownership modes must then report zero CCD hits, ballistic travel to 0.01 mm and zero work to 0.0001 J. Eight paired orientations and launch phases per ownership and path give 32 checks of the complete scenario. The same-body fixture represents disconnected pieces sharing a self-contact list. A still-connected sheet folding back on itself is a distinct test.

- Check signed clearance where projected edges intersect. A tilted pair had 25.7 mm of overlap between its extreme Z coordinates, but the extremes were at different XY positions. Also check for actual segment/triangle crossings.
- The wing springs ring after impact. Use the [elastic bar reference](../crates/engine-softbody-authoring/tests/contact_known_solutions.rs) energy convention, adding half a step of instantaneous power to kinetic plus potential energy to account for the staggered positions and velocities. At 5.11 radians and 0.875 step offset the raw final sum rose by 0.466 J, the half-step term was −0.801 J and the resulting energy change was −0.336 J. Gate this estimate separately from the contact work. This correction is exact for quadratic potentials, approximate for rotating springs.

## Uniform sheet

**V7 release requirement.** A contributor supplies a panel, material, attachments and loading. For ordinary panels the impact location must be unknown to the authoring step. Engineered seams and real fasteners warrant explicit representation where they exist. A passing seam, clip or designed plug cannot qualify load-selected tearing.

Run `python3 -B engine/tools/acceptance/cpu.py V7` from the repository root. Open the printed **V7-sheet** page. Select **Uniform sheet · hard left** in Engineering. Compare **Largest loss**, **First rigid zone** and **Lip released**. A **First intersection** button appears only when the probe pierces a live triangle at a sampled step. Toggle **Hard right** at the same step and then the light controls. With Original on, coral on the undeformed grid marks material that stopped being drawn. See the live contact count separately. The **V7-range** page isolates recontact on a different, deliberately patterned sheet.

The [CPU test](../crates/engine-softbody-authoring/tests/host/physics_lab/bench/rupture/uniform.rs) builds one 600 × 600 mm sheet before choosing an impact. Each launch clones all 49 nodes, 120 links, 72 triangles and the clamped perimeter. The alternating diagonals mirror across the centre. Every link uses the same tensile law as the plug fixture. This is a single skin. The original prescribed indentation experiment uses a double skin with webs. Neither fixture represents a measured steel grade.

Only the launch changes. The 1 kg tool coasts toward x = ±135 mm from 10 ms away. The light shot checks contact without rupture. The harder shot exercises a large overload. Neither speed defines a real perforation threshold. At 2 kHz, inspect all 181 states through 90 ms. A tool segment piercing a live face is a geometric failure even if a point-only collision model never checked that segment.

| CPU observation | Light left and right · 0.6 m/s | Hard left · 15 m/s | Hard right · 15 m/s |
|---|---:|---:|---:|
| First sampled intersection | None | None | None |
| First broken link | None | 28 ms | 28 ms |
| Unsplit original faces remaining | 72/72 | 69/72 | 69/72 |
| Rest area represented by faces and retained sectors, paint and contact | 100% | 100% | 100% |
| Loss / historical 5% marker | 0.00476 / 0.009 J | 21.145 / 5.625 J | 21.112 / 5.625 J |

**Contact regression.** Before `648ed31c9`, both hard shots first pierced intact faces at step 50 (25 ms). Over the entire run the left and right shots recorded 387 and 234 segment/face intersections respectively. Both now record zero. The independent [replay check](../tools/acceptance/replay.py) re-tests the positions against live faces, including after rupture. Counts describe sampled states. The [single-step test](../crates/engine-softbody/tests/continuous_points.rs) separately challenges a strut crossing with both endpoints clear. The standard test also repeats both lanes with rotated, fractional-step arrivals.

The CPU solver sweeps live axial members of triangle-free bodies with edge contact enabled and both endpoints flagged for contact. Internal braces of a skinned vehicle stay internal. Around a tear, a side whose own beam still holds stays a colliding edge and a broken side is open. No other brace joins the skin's edges. When an endpoint also hits a face, solve that point first and sweep again. A [whole-step bound](../crates/engine-softbody/src/explicit_contact/ccd_strut.rs) proves when the closest point stays at the endpoint and an existing face sweep already covers the edge. Using the endpoint at just the start and end can miss a rotating strut. Counting every incident member separately can pin the tip against the sheet.

**What strikes the sheet?** V7-15 identifies the 18 ms collision as a 248.75 g rear corner following the 5 g tip. A free sweep reaches the sheet even at zero thickness. The coupled impulse calculation predicts 7.348 J removed for each lane, within 0.001 J of the ledger. The original tool remains a multiple-contact test. For a tip-only experiment, separately verify that the rear and struts stay clear throughout the stroke. Keep the same stock and both lanes.

**What tears first?** V7-16 measures 33.649 mm extension at 28 ms on links 21–22 and 26–27 in opposite lanes. The 32 mm plastic travel and 0.659 mm elastic extension are exhausted at the clamps. This explains the observed break under the fixture law. It does not demonstrate local tearing at the impact.

**Investigate in order.**

1. Select **Largest loss** in Engineering with Guide enabled. At 18 ms all 72 faces still exist. The left tool's node 4 loads face 22/30/29. Normal speed changes from −11.16 to −0.36 m/s under 1.276 N·s. That one impulse accounts for −7.348 J, already beyond the entire 5.625 J allowance. On the right, node 3 loads 26/33/32. Both precede the first rigid fallback. At 17.5 ms a candidate with zero impulse on the left had incorrectly marked that pair as already loaded. Only positive impulses now count for impact history. This matters for restitution. The default zero-restitution response still loses the energy.
2. At step 56 the first failure mirrors between the outer clamps. The midpoint is 115 mm from the lane. The one-grid-pitch (100 mm) criterion asks whether this fixture exercised a local tear. It is a **coverage requirement**. A stressed clamp can fail legitimately. Establish the load path before diagnosing material strength. Do not weaken links at the aim point.
3. One original triangle is 5,000 mm², or 1.39% of the sheet. Deleting even one fails the ≥99% retention requirement. The CPU lab now replaces each retired face with owned material sectors for paint and point contact. Count their original areas exactly once. Verify both the [live lips and clear opening](v1-acceptance.md#moving-torn-edges). A coupled strike between a tool strut and a retained sector remains unsupported and fails the test.
4. Before claiming release, use an independent off-grid location and direction, a second triangulation, a no-hit control and a repeated strike on the actual exported vehicle panel. Derive both lip probes and the gap from the resulting crack. Verify no spurious bridges, no unearned passage, no energy creation and unchanged physical results under visual refinement. A through-hole requires the whole tool to clear through separated material. These last cases remain open.

The v1 requirement concerns the outcome. Start with local connectivity changes at the existing resolution and preserve the plastic history, surface ownership and live contact on both sides. If grid alignment dominates on held-out hits, evaluate local refinement. [Pfaff et al., Adaptive Tearing and Cracking of Thin Sheets](https://jamesobrien.com/papers/Pfaff-ATC-2014-07/index.html) refine near likely cracks and coarsen elsewhere. This is a design reference. Its runtime and stability at our timestep have not been established.

## Wall punch and second strike

The [punch fixture](../crates/engine-softbody-authoring/tests/host/physics_lab/bench/rupture/puncture.rs) starts with a closed 600 mm square panel. Its mesh includes a 3 mm band around a 140 mm square plug. All links share a tensile law. The layout selects a possible fracture path. The solver decides whether and when it releases. This differs from the [prescribed centre travel wall](physics-lab.md#original-specimens). Neither case predicts where a new crack will form in uniform steel.

On the CPU at `02293390b`, the 1 kg punch at 0.6 m/s produces plastic response without release. At 5 m/s, four links fail in two stages. The plug separates at step 37 (18.5 ms) and the tool clears at step 107 (53.5 ms). The fixture retains 99.52% of both original sheet and collision area with zero bridging faces or detected punch crossings. Signed contact work is −0.00126 J of 0.18 J and −0.43922 J of 12.5 J respectively. The latter is 3.51%, under the 5% ceiling and above the 2% goal.

Run the **separate** second-strike test from `engine/`. The default visual matrix omits the later probe. The V7 runner enables the additional recorded comparisons.

```sh
cargo test --locked --profile fast -p engine-softbody-authoring --test host both_sides_stop_a_later_probe -- --nocapture
RUBBLE_LAB_FAST_RIM=1 cargo test --locked --profile fast -p engine-softbody-authoring --test host both_sides_stop_a_later_probe -- --nocapture
```

The nominal 0.5 kg witness hits at 0.6 m/s on both sides in separate runs. Run `python3 -B engine/tools/acceptance/cpu.py V7` from the checkout root for the 5 m/s diagnostic. The replay includes both sides and the same punch without a witness. **Left rim**, **Right rim** and **Punch alone** keep the same step and camera. The graph accumulates whole-world continuous work after step 80 (40 ms) through step 180 (90 ms). **Outside budget** goes to the first sample beyond the final allowance.

At `ffbf6a72f` both probes first react at step 91. Work crosses the historical −0.3125 J marker on the left at step 111 and on the right at step 124. Final later work is −2.03421 J and −2.92191 J respectively. With the punch alone it is 0 J. Total contact work also fails on both sides. These are observations for debugging. Keep the 5% allowance and identify the individual pairs before attributing the entire loss to one contact.

### Small anchored contact clusters

From `engine/`, compare the normal **V7-range** run with this experimental CPU run. It is expected to return nonzero. Both runs keep the same launch, material, contact width and assertions.

```sh
DAT_EXACT=anchored RUBBLE_LAB_FAST_RIM=1 RUBBLE_LAB_OUT="$PWD/out/anchored-rim" \
  cargo test --locked --profile fast -p engine-softbody-authoring --test host \
  physics_lab::bench::specimen_matrix -- --exact --nocapture
```

A rigid fallback containing an immovable node pins all its members. The experiment first tries the active-set normal solve on unsettled clusters of up to eight rows touching an immovable support. It keeps the original settling requirements. For a 1 kg slider closing at 5 m/s between two frictionless faces with normals (±0.6, 0.8, 0), each normal impulse must be 3.125 N s. The 3 m/s tangent component must survive. The unit test checks this in both row orders.

The later left and right work improves to −0.09127 and −0.09429 J. **Full punch clearance still fails** at −21.48 and −17.56 mm against a minimum +10 mm. A bent rim corner now reaches farther down the launch axis than the rear of the punch. This compares extrema anywhere on the wall and punch. It does not prove intersection. Keep the original check. The independent [punch reader](../tools/acceptance/punch_gap.py) measures the closest distance between all ten punch struts and the eight surviving rim faces. Run `python3 -B tools/acceptance/punch_gap.py out/anchored-rim/specimens.json` from `engine/`. These final gaps were +4.72 and +23.00 mm, compared with +61.05 and +57.19 mm on the default path. A positive spatial result cannot prove passage. A punch that never got through can also end far from the wall. Use the travel direction, plug separation and pre-break crossing checks alongside the final distances. The anchored trial remains below the required axial clearance.

### Reading the impulse marker

The rings mark the two weighted points on the displayed geometry. The label identifies body-local nodes. The marker shows the most negative **individual** compression contribution, while the timeline selects the most negative **whole step**. Other impulses, rebound and the rigid fallback can change the total. A later solver pass can also change the displayed points' final speed.

For an impulse λ and signed relative normal speeds u before the step and v after this compression solve, the first pass contributes λ(u + v)/2. On a subsequent pass add λ times half the normal speed change from earlier passes. This is the discrete work in the solver ledger. A two-kilogram mass slowing from 3 to 2 to 1 m/s loses 5 J then 3 J. The later impulse must account for just the last 3 J.

For an experimental comparison only, prefix the uniform-sheet command with `DAT_RESTITUTE=surface DAT_E=1 DAT_EXACT=anchored`. This tries a Newton bound when incoming motion would cross the zero-thickness plane during the free step. A clearance-only encounter or a stationary point pressed by a beam cannot trigger rebound. The energy guard still applies. Lower sheet losses alone do not qualify this response. Check punch clearance and rotated glazing controls before considering any default change.
