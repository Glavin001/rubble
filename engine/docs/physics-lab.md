# Physics Lab • From a material to a working assembly

## Goal

**Prove that Rubble can build convincingly destructible vehicles from independently tested parts.** Use BeamNG as a real-time baseline and physical laws and measurements as the reference. Use crash footage to identify missing behaviors. Avoid tuning to individual frames.

Give each foundational P0 on the [capability checklist](physics-lab-checklist.md) a reproducible, visualizable experiment with justified pass criteria. Vary loads, orientations and resolution. Show that assemblies deform, fail progressively and separate as predicted, and make authoring reject invalid configurations.

Stop when the CPU tests pass, including elastic impact, and the evidence, limitations and GPU gaps are documented. Leave whole-vehicle refinement, production GPU parity and performance for later milestones.

## Evidence

Run `bash engine/tools/physics-lab/check.sh` from the repository root for all selected CPU tests. The [visual bench](#visual-specimen-bench) records 42 experiments with 336 checks. Additional controls and independent numerical references run outside the replay.

| Question | Evidence |
|---|---|
| Can a proposed section support its loads at this timestep? | [Axial materials and stability](lab-materials.md) |
| Where does a structure bend, twist, crush or retain a dent? | [Section tests, free punch and detachable panel export](lab-sections.md) |
| Does the next attachment take load after one fails? | [Bracket, joints, latch and hinges](lab-assemblies.md) |
| Can an object pass through a tear and still hit the detached surface? | [Rupture, glazing and edge collisions](lab-rupture.md) |
| How much energy and speed return after elastic impact? | [Rods and braced bars](lab-impact.md) |

## First principles

Run from `engine/` with the regular CPU test harness. No vehicle files or recordings required.

```sh
cargo test --locked --profile fast -p engine-softbody-authoring --test host -- \
  invariants_small:: physics_lab:: --nocapture --test-threads=1
```

The [existing analytical cases](vehicle-test-strategy.md) test individual mechanisms.
The [assembly cases](../crates/engine-softbody-authoring/tests/host/physics_lab.rs)
include import and the explicit CPU solver. Predictions below are independent of
the measured output. Margins are fixture accuracy requirements, not uncertainty
estimates for a real car.

| Case | Independent prediction | Pass condition |
|---|---|---|
| Strip, clamped ends | 500 × 20 × 1 mm, E = 200 GPa, yield = 250 MPa. EA/L = 8 MN/m. Yield at 5 kN and 0.625 mm. | Half-load within 0.1%, first set within one displacement step, plateau within 1%. |
| Same section, different subdivisions | At twice yield travel, ideal plastic set = 0.625 mm and loop work = 5,000 N × 0.000625 m = 3.125 J. | Each of one strip, 25/75 split and four equal strips meets both targets within 1%. |
| Crush zone in series with a stronger member | Springs of 100 and 400 kN/m in series give 80 kN/m. At 1 kN the pair recovers 12.5 mm. Closing by 42.5 mm leaves 30 mm of set. | Within 0.1 mm of set, zero set in stronger member, grip reactions within 1 N over final 25 ms at each hold. Repeat in reverse order. |
| Parallel fasteners on a guided slider | Two equal springs share 400 N. The 300 N clip breaks at 600 N total. The surviving bolt takes 800 N, unloads, then breaks at 1,200 N. | Break loads within two maximum ramp increments (2.8 N). Held travel within 0.01 mm. After release, axial restoring force below 0.01 N. |

The strip prescribes displacement and exercises the actual force pass. It cannot
establish timestep stability. Its slight hardening and finite sampling explain why
the ideal plastic work target has a margin. The two JBeam assemblies advance a
free slider at 2 kHz. Only the grips or applied forces are prescribed. The runs
contain no scripted release, simulation rewind, car-specific constants or camera targets.

**Export precision.** The compact Skeleton truck writer groups material lines by
rounding coefficients to two significant digits. In this example that turns
1,250 + 3,750 N into 1,300 + 3,800 N. Use `Skeleton::to_truck_precise_beams()`
to retain the computed beam values. Both export modes are tested. This option
does not change vehicle defaults, coordinate precision or the kit JBeam exporter.

## Visual specimen bench

The [matrix](../crates/engine-softbody-authoring/tests/host/physics_lab/bench.rs)
puts a small specimen under a known load or displacement. The test evaluates
the CPU reference solver at every step. To also record a replay, run from
`engine/` with an explicit output directory.

```sh
RUBBLE_LAB_OUT="$PWD/out/physics-lab" cargo test --locked --profile fast \
  -p engine-softbody-authoring --test host physics_lab::bench:: -- --nocapture
```

Open `out/physics-lab/index.html` directly. The page embeds the measurements.
The [viewer template](../tools/physics-lab/viewer.html) can also open
`out/physics-lab/specimens.json` offline. Use a different output directory to
keep an earlier run. Without the variable the matrix skips recording and file
output. The small recording regression test always runs its own in-memory check.

For a viewer screenshot and 13 comparison boards, run `nvm use` at the repository root
then `node engine/tools/physics-lab/capture.mjs engine/out/physics-lab`.
The script uses a single headless Chrome session with software rendering.
Set `CHROME` to override the executable. It reads the standalone recording and
writes the images beside it. The wall section joins actual mid-row nodes of
both skins. Each view labels its displacement magnification.

Start with **Steel wall · dent**. Orbit to the side, jump to **Unclamp**,
then **End**. Compare the final centre depth and the orange links with
**Steel wall · elastic**. For **Spot welds · peel**, select a break and step
back one sample to see which connections still carried the load. Use 25× motion
for the strip. Magnification also scales prescribed travel and can distort large
rotations. Return to 1× to inspect physical geometry.

| Specimen | Boundary conditions | Independent expectation or behavior check |
|---|---|---|
| Steel strip | Grips prescribe extension and unloading | Half-yield force 2.5 kN, 0.625 mm set, 3.125 J work |
| Bare and film-backed glass | Grips open a joint across five brittle ties | First break around 1.5 mm. At 20 mm, bare reaction is zero and five surviving 5 kN/m film links carry 500 N in total |
| Roof support | Free apex between two pin-ended struts, vertical load then unload | Resolve the two axial forces vertically at 40 mm sag. Each support takes half the load. Residual sag ≤0.1 mm |
| Column below and above instability | Symmetric compression, then a transverse pulse at the free joint | With half-height h, half-length L and lateral springs kₛ, loss of stability occurs at h = Lk/(k + kₛ). Check final offset within 0.5 mm and settling speed ≤1 mm/s |
| Elastic and dented wall | Two 7 × 7 grids with webs, perimeter clamped, centre driven 2 or 50 mm and freed | Light stroke leaves ≤0.1 mm and no set. Heavy stroke leaves ≥1 mm and plastic set. Both check symmetry and intact links |
| Clip and bolt | Free bracket under force control | Clip releases at 600 N total, bolt carries 800 N alone then releases at 1.2 kN on reload |
| Four spot welds and seven distributed bonds | Prescribed opening gradient, then unload | Total nominal capacity fixed at 2 kN. Local opening of 10 mm triggers release. Check every site within one ramp increment plus rounding and count two or three releases respectively |
| Free hinge | Tangential initial velocity on a braced leaf | Rigid limit of 1.25 rad in 0.5 s, radius within 0.5 mm, angular momentum within 0.1% and peak mechanical energy within 0.1% of 1 J |
| Latched hinge | Grips impose opening and return | Retainer releases at 10 mm extension within one sample, leaf stays connected, latch stays released |

**When to measure a dent.** The panel can still be vibrating a second after
release. Require every node to stay at or below 1 mm/s for 200 consecutive
milliseconds before scoring residual depth. This spans more than one observed
oscillation. Fail the settling check after 15 seconds of free response.

**Scope of the original 13 cases above.** These specimens use isolated node-beam fixtures with 1 kg nodal masses,
exact lengths, no ground, gravity or drag. Prescribed tests exercise the force law.
Dynamic tests integrate free degrees of freedom. The effective panel properties,
glass ties and fastener strengths are example inputs. The wall tests recovery and
permanent damage under prescribed centre travel. It has no punch contact solver.
The pane tests retention across a chosen joint. Crack paths, fragment generation,
continuous sheet buckling, bolt preload and real weld metallurgy need other tests.
The drawing faces are visual guides only. The earlier assembly tests separately
exercise the authoring and import paths.

**Recording contract.** Schema 1 stores the timestep in seconds, link endpoints
and roles, display triangles, measured checks with inclusive bounds, and frames
with positions in metres and grip, changed-rest-length and broken-link indices.
The plot follows the quantity and unit named in the case. The recorder saves
every 20th step, both sides of state changes, the largest absolute signal and the
final step. Replay uses recorded times. Ordinary failures are exported before the
test fails. A non-finite state aborts immediately. Check the command result before
using a report left in a reused directory.

## Path to vehicle acceptance

1. Reuse these fixtures for backend checks. Compare each backend with the same
   analytical targets and apply the repository's separate parity requirements.
2. Pull the generated bumper, lamp, fender and mirror through the existing
   [component controls](../tools/vehicle-kit/front-trial.sh). Use both sides,
   low-load controls, surviving attachment counts and independent release events.
   Record the actual export fingerprint and identify optional assemblies.
3. Carry one integrated default midsize export into the [crash suite](crash-reference.md).
   Check the front versus cabin load paths, permanent crush, contact work and
   actual withdrawal from touching. Confirm in Chrome WebGPU with self-collision
   and eight jittered runs per applicable case. Keep independent holdouts.
4. Verify that visible surfaces follow physical ownership after separation. Use film
   to find missing checks. Never tune to a silhouette or count missing evidence as a pass.

Use the [checklist](physics-lab-checklist.md) to distinguish a verified mechanism from a measured material rating or a qualified vehicle. The CPU replay is a schematic view. It does not measure browser physics performance or validate production rendering.
