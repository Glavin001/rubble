# Physics Lab • From a material to a working assembly

Start with [how we develop vehicle destruction](destruction-validation.md) for priorities, decision points and stopping rules. The [checklist](physics-lab-checklist.md) tracks evidence and open failures.

## One experiment on two solvers

From the checkout root run `python3 engine/tools/physics-lab/portable.py both`. Use `cpu` or `gpu` to isolate one backend. Each run prints a fresh local page under `engine/out/`. The two-solver page switches recordings at the same time and camera. Try **Tether · held**, then **Tether · released**. Step back once from **Tether break** to see the last intact sample. The graph compares the measured change in distance with the dashed prediction. After release that distance can keep growing even though the link carries zero force.

Both adapters run [the same Rust experiment](../crates/engine-softbody-authoring/tests/invariants_common/lab.rs) from the initial conditions. The free masses have 0.5 kg reduced mass. A spring with 2,000 N/m stiffness reaches 60 N at 30 mm. At 0.5 m/s per mass the initial relative energy is 0.25 J, below the 0.9 J required to release. At 2 m/s each it is 4 J. The discrete oscillator predicts the first step above threshold and the subsequent free flight. Every step is graded even without the viewer.

The published CPU matrix includes the two experiments. Only these two currently use the paired recorder. The native wgpu test is opt-in and requires hardware. A missing device, a stopped kernel, zero selected cases or incompatible recordings fail the paired command. Rendering a recording in Chrome does not exercise the browser physics solver. Other lab cases still need shared adapters, particularly for driven grips, reaction forces and contact topology.

The full CPU recording adds **Chain · held** and **Chain · released**. Open **Clip break** to see how the other spring keeps working while the released weight coasts. The [worked example](v1-acceptance.md#worked-example--a-dynamic-assembly-with-an-exact-answer) derives the release times, motion and replay checks. The shared simulator interface allows another backend to run the same experiment. The paired GPU recording still covers only the two tether cases.

## Goal

**Prove that Rubble can build convincingly destructible vehicles from independently tested parts.** Use BeamNG as a real-time baseline and physical laws and measurements as the reference. Use crash footage to identify missing behaviors. Avoid tuning to individual frames.

Give each foundational P0 on the [capability checklist](physics-lab-checklist.md) a reproducible, visualizable experiment with justified pass criteria. Vary loads, orientations and resolution. Show that assemblies deform, fail progressively and separate as predicted, and make authoring reject invalid configurations.

Qualify each mechanism only for the range its controls cover. Keep failed diagnostics visible. Promote passing uses to assemblies and separately verify production parity, whole-vehicle behavior and performance.

## Evidence

Run `bash engine/tools/physics-lab/check.sh` from the repository root for all selected CPU tests. For a fresh recording and totals use `python3 engine/tools/physics-lab/audit.py`. The [current counts](physics-lab-checklist.md#evidence-and-reproduction) distinguish the checks inside one matrix test from the other tests. Additional controls run outside the replay.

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

## Choose a recording path

| Question | Physics source | Committed tools |
|---|---|---|
| How did a lab specimen respond to the load? | CPU test recording | [Interactive bench](#visual-specimen-bench) and [surface renderer](../tools/physics-lab/specimen-render.js). WebGPU and the CPU preview draw the same samples. |
| How does a CPU vehicle crash look in a high-quality offline render? | [Rust vehicle film exporter](../crates/engine-softbody-lab/examples/vehicle_film.rs) | [Blender and FFmpeg renderer](../tools/vehicle-gen/render_film.py). The exporter writes the deformed mesh for every sample. Blender supplies the camera and shading. |
| How does the offset crash compare with NHTSA 7371? | Chrome WebGPU Vehicle Lab, experimental kit rig | [Camera capture](../crates/engine-webgpu/vehicle-lab-offset-views.mjs), [paired video encoder](../tools/vehicle-kit/impact/detail/offset_film.py) and [recording procedure](../../.cursor/skills/vehicle-contact-debug/SKILL.md#matched-slow-motion-at-1000-frames-per-simulated-second). Use the original rig and measured impact step. Reference footage is a separate input. |

Keep generated recordings under `engine/out/`. Label each clip with the solver, renderer, asset revision, simulation time per sample and playback rate. For [GPU parity and timing](destruction-validation.md#from-cpu-proof-to-gpu-parity), use solver results and live timing logs. Playback speed is independent of simulation cost.

## Visual specimen bench

The [matrix](../crates/engine-softbody-authoring/tests/host/physics_lab/bench.rs)
puts a small specimen under a known load or displacement. The test evaluates
the CPU reference solver at every step. To also record a replay, run from
`engine/` with an explicit output directory.

```sh
RUBBLE_LAB_OUT="$PWD/out/physics-lab" cargo test --locked --profile fast \
  -p engine-softbody-authoring --test host physics_lab::bench:: -- --nocapture
```

Open `out/physics-lab/index.html` directly. A successful [web build](../scripts/build-web.sh) also includes the standalone replay at `/physics-lab/`. The site uses the standard inputs. The optional range diagnostics run separately. The page embeds the measurements.
The [viewer template](../tools/physics-lab/viewer.html) can also open
`out/physics-lab/specimens.json` offline. Use a different output directory to
keep an earlier run. Without the variable the matrix skips recording and file
output. The small recording regression test always runs its own in-memory check.

### Three views of one recording

Switch views during playback or while paused. All three share the sample, orbit,
zoom and motion magnification. Open `index.html#event=Peak&view=engineering`
for the wall at maximum stroke. Use `test` in the URL fragment for a different
experiment, e.g. `#test=Tear%20%C2%B7%20open%20seam&event=End`.

- **Realistic** draws a surface bound to the replay. With **Guide** on, small
  gold markers track input points. Blue marks the support or target. Both
  inputs are gold for opposed motion. Arrows follow the recorded command.
  A marker remaining after unloading identifies the location of the input
  and says nothing about its current magnitude. Turn Guide off for a clean view.
  The standalone file embeds
  Vehicle Lab's WebGPU renderer and dependencies. The wall subdivides each
  recorded triangle into 36 paint triangles for the vehicle shader. The tear
  strip uses 64 paint triangles per surviving physical face. In a
  browser without a suitable adapter, **Triangle preview · CPU** shows the
  faceted surface with simpler lighting. Use `?cpu=1` to exercise that path.
- **Engineering** layers the rig labels, starting outline, held points, yield
  and failure markers over the same surface. The wall shows the near grid
  and all yielded links. Use the side profile to read small changes.
- **Node-beam** shows both layers, including the internal braces. Toggle
  Surfaces, Links and Original to inspect the structure.

The [surface adapter](../tools/physics-lab/specimen-render.js) uses the
recorded nodes and excludes drawing triangles spanning broken links. Hardware,
member cross sections, finishes and the studio background illustrate the rig.
Extra vertices and orientation points never enter the solver or checks. A
rendered opening alone cannot establish that a collision face deactivated.
These replays exercise surface binding, not vehicle wear, procedural fracture
or GPU physics.

In [Tear · open seam](lab-rupture.md#inspect-the-tear), switch between the
earlier seam, gap and lip probes at the same time and camera. Engineering
shows the actual collision faces over the visible sheet. The area readouts
use the original dimensions even as the pieces stretch and separate.
Compare `seam-surface.png` and `seam-comparison.png` by event,
`seam-matched.png` by elapsed time, and `lip-contact.png` for withdrawal.

After `nvm use` at the repository root, use one of the following from `engine/`.

```sh
# Hardware replay on the Mac. Require a named, non-fallback Chrome WebGPU adapter.
RUBBLE_LAB_HARDWARE=1 python3 scripts/with-gpu-lock.py --limit 120 -- env RUBBLE_GPU_LOCK=0 node tools/physics-lab/capture.mjs out/physics-lab
# Optional software preview for testing controls on a machine without a GPU
node tools/physics-lab/capture.mjs out/physics-lab
```

For a failed V6 or V7 [CPU run](v1-acceptance.md), set
`RUBBLE_LAB_DIAGNOSTIC=1` alongside `RUBBLE_LAB_HARDWARE=1` and replace
`out/physics-lab` with its printed range directory. The log identifies the
adapter used to draw the recorded positions. The recording identifies the
solver. Only the latter establishes which backend ran the physics.

Set `CHROME` to override the executable. Captures are written beside the
recording. Use separate directories for comparisons. Inspect `modes.png`,
`seam-views.png` and `surfaces-{Start,End}.png`. The capture checks that
view changes preserve the frame and camera, tests each change of broken
or slack links, and seeks back across seam release. In WebGPU mode it also
checks that the wall's painted triangle origins follow their recorded nodes
within 0.01 mm (a rendering tolerance) and checks finite vertex positions
and normals at the start and end of each experiment.

### Reading the guide

Read the gold input alongside the green response. Click the gold curve to
seek. The cursor follows the same instant in all three views. Motion gain
only changes the drawing. The numbers always use physical units.

- For a force, the arrow follows the applied direction and shortens as the
  load decreases. Compare lengths only within one experiment. Read the
  value in newtons for magnitude. A dot points toward you, a cross away.
- For prescribed travel or rotation, the arrow shows which way the rig
  drives the specimen. It reverses on a driven return. The grip can still
  exert a force when stationary. Where provided, the grip reaction is the
  magnitude of the axial force at the grip.
- For a launch, the arrow appears only at the initial instant. Contact and
  internal forces can still change the motion after the launch.

| Example | What the rig does | What to watch |
|---|---|---|
| Warren truss | Ramp downwards from 0 to 40 N in 2 s, hold for 400 ms, then ease to zero in 2 s | At 3.4 s the truss is rising while the force still points down. |
| Torsion tube | Drive to 1.322° in 200 ms, then drive back to 0.661° over 100 ms | At Max twist the direction changes. The final torque is near zero, but the angle is still constrained. Choose **Free recovery** to see the tube move after release. |
| Steel wall · dent | Drive to 50 mm in 500 ms, hold for 100 ms, then release the centre in one 0.5 ms step | The grip reaction disappears. Watch the wall settle with the rim still clamped. |

The capture script saves these sequences as `truss-input.png`,
`twist-input.png` and `wall-input.png`.

Start with **Steel wall · dent** in **Engineering**. At **Start**, the gold arrow shows the initial direction of the prescribed displacement. At **Peak**, the test rig has moved the centre 50 mm. **Release** frees the centre while the rim stays fixed. At **End**, compare the settled depth with **Steel wall · elastic**. The profile uses the centre row of the front skin in its original X–Z plane and magnifies vertical displacement three times. Use Node-beam for the internal braces. The physical measurements always use the unscaled positions.

Try **Punch · permanent** next. A separate tool now hits a free fold. Compare the dent when the load first drops to zero with the point on the graph at the end of the recording. These measurements can differ. For a collision that should never happen, compare **Tear · open seam** with **Tear · intact control**.

The signal above the drawing is the current sample. The result at right comes from a check over the recorded run. A failure takes precedence over the selected check. Consult the full table and test method for all limits. Older recordings without inputs only show the initial guide direction. Older schema 1 recordings without guides keep the original playback controls and test description.

### Free recovery and permanent set

Select **Free recovery** on the strip, a stock coupon, the shear panel or
the tube. The original prescribed test remains available through **Compare**.
Jump to **Release** to see the first free step. The response chart shades
the period with the drive disconnected. The dashed line shows the predicted
final position. The gold curve stops at release. In a recovery run, the
green number is the measured displacement or angle. During loading, the
smaller line gives the grip reaction or torque.

Each [cycle](../crates/engine-softbody-authoring/tests/host/physics_lab/bench/recovery.rs)
starts with fresh nodes and the same material branches as its source.
For axial stock the predicted elastic travel is peak stress times length
divided by Young's modulus. For the panel and tube it is the yield travel
from the [section solution](lab-sections.md#shear-and-torsion). Subtract
elastic travel from peak travel to predict permanent set.

1. Drive to peak and hold for 50 ms. Check the held reaction against the predicted load.
2. Return **half** the elastic travel over 100 ms. Check the unloading curve. The specimen still resists the grip when the drive disconnects.
3. Remove the driven constraints in one 0.5 ms step, leaving only the base fixed. The solver integrates the next 600 steps. Check free travel and every position in the last 50 ms within 2% of the elastic stroke, and every moving point's speed below 1 mm/s in that window. Require zero breaks.

The 2% reaction tolerance uses the peak load. The position tolerance uses
elastic travel so a large permanent extension cannot mask a stuck grip.
For the tube the end angle averages the four signed rotations measured
from the initial corners. At 350 ms the rig has turned back to about
0.992°. The free end must find about 0.661° by itself. See
`springback.png` beside the captured replay.

**Fixture limits.** The 2 kHz step cannot resolve the bare 200 mm steel
coupon after release. The separate recovery rig adds a passive carriage
to each moving point. Its mass in kg is the greater of 0.01 and
4 × step² × the largest incident stiffness sum. This bounds the stiffest
linearized mode using twice that stiffness sum. The added masses include
42 kg for DP600-HR and about 333 kg per moving tube point. Viscous drag
per unit total moving mass is 1,000/s for axial tests and 200/s for
sections during release. The panel and tube also have elastic edge links
that constrain mechanisms left by the shear diagonals. Their extension
is second order in small shear. The original flow and work tests keep
their original fixtures. The recovery results validate equilibrium for
these idealized laws. Recovery times and frequencies depend on the fixture.

Other tests use their own boundary conditions. The sudden-release truss
drops 40 N in one step and tracks seven seconds of vibration. The columns
reduce compression to 10 mm before releasing both ends. The crush boxes
reload to 63.75 mm after the work checks, then free all four corners with
100 N·s/m passive drag each. They must settle within 0.075 mm of 60 mm.
The walls already release their centre at maximum stroke. Rupture cases
check broken links, and launch cases start with an initial velocity.
A detached fragment has no unique unloaded position.

### Adding a guided experiment

Every `Scene` must select a `Protocol`. For stock and membrane tests use
`Protocol::Cycle` with an independent peak, elastic travel and load.
The constructor generates the release run and its checks. The guide inherits
anchors, camera and orientation from the source. Only add a guide for the
source. The silent matrix checks phase order, required measurements and
pairing. A release label must coincide with a reduction in actual held nodes.

Add a matching entry in [guides.json](../tools/physics-lab/guides.json) when adding a bench case. Copy a related guide and supply the following.

- Ask one question. Name the input and identify what is controlled, what moves freely and whether contact drives it. Explain the independent prediction and its relevance. Keep fitted or synthetic limits explicit.
- Pass the actual [rig input](../crates/engine-softbody-authoring/tests/host/physics_lab/bench/input.rs) to `Run::sample` alongside the response. Record phase changes on the step they occur. Check the samples immediately before and after a release or pulse. Never infer the command from the resulting motion.
- Set `check` to one unique acceptance label. The viewer reads the result and bounds from the solver output. Never duplicate the run's observed value in the guide.
- Attach the driver and target labels to node indices. Give the initial world-space direction in `vector`, optional opposite input via `opposed`, camera yaw and pitch in radians, optional display gain (1, 5 or 25) and a related scene name in `compare`. Use `section` only for an ordered initially horizontal row that bends in Z.
- Run the standard matrix. [Guide validation](../crates/engine-softbody-authoring/tests/host/physics_lab/bench/guides.rs) runs even without a recording. Then record and run the Chrome capture above. It opens every guided case, checks the driver's first significant motion against the declared direction, checks playback speed and the end event, and follows each comparison. This catches a reversed arrow or stale index in these fixtures. It cannot infer an applied force from motion. Review the actual experiment and setup text together.

### Original specimens

| Specimen | Boundary conditions | Independent expectation or behavior check |
|---|---|---|
| Steel strip | Grips prescribe extension and unloading | Half-yield force 2.5 kN, 0.625 mm set, 3.125 J work |
| Bare and film-backed glass | Grips open a joint across five brittle ties | First break around 1.5 mm. At 20 mm, bare reaction is zero and five surviving 5 kN/m film links carry 500 N in total |
| Roof support | Free apex between two pin-ended struts, vertical load then unload | Resolve the two axial forces vertically at 40 mm sag. Each support takes half the load. Residual sag ≤0.1 mm |
| Column below and above instability | Symmetric compression, then a transverse pulse at the free joint | With half-height h, half-length L and lateral springs kₛ, loss of stability occurs at h = Lk/(k + kₛ). Check held offset within 0.5 mm, release both ends and require residual bow and length error ≤0.1 mm |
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
