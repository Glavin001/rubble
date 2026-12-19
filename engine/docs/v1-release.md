# Rubble v1 · Release requirements

[Roadmap](../../ROADMAP.md) · [CPU evidence](v1-evidence.md) · [Scale targets](#scale-targets) · [Legend](#release-legend) · [Deferred features](#below-the-line) · [References](#what-we-use-as-a-reference) · [Review procedure](#how-to-decide-a-row)

## Merge and release decisions

| Decision | Required evidence |
|---|---|
| 🔀 Merge CPU work | No demonstrated regression against current main. Pass applicable checks, verify every changed default experience and classify all remaining limitations. Document pre-existing failures with matched runs. Protect existing GPU behavior. CPU capabilities may advance first. |
| 🚀 Release v1 | Document and implement the full scope above the cut. Qualify the three demonstrations at scale, with matching physics on WebGPU, Apple Metal and Linux CUDA. Verify quality and live performance together. |

## Proposed v1 minimums

| Capability | Release target |
|---|---|
| 🚗 Vehicle deformation | BeamNG quality or better |
| 🚙 Multi-vehicle collisions | 8 fully deformable vehicles in one pileup |
| 🏢 Building destruction | THE FINALS quality or better |
| 🏙️ Multi-building destruction | 2+ buildings, each 5+ storeys |
| 💥 Progressive collapse | Failure propagating across 3+ storeys |
| 🧱 Cross-building damage | One collapsing building physically damages another |
| 🚧 Combined destruction | Vehicle impact initiates structural collapse |
| ⚙️ Rigid-body scale | 10,000+ simultaneously active rigid bodies |
| ⚡ Performance | ≤8 ms peak GPU physics per simulated 1/60 s in Chrome WebGPU |

## Scale targets

| Required demonstration | Proposed minimum scene | What players should see |
|---|---|---|
| 🏙️ Buildings · B7–B8 | Two independently supported buildings of **at least five storeys each**. A failure progresses through **three or more storeys**. The collapse involves **10,000+ simultaneously active rigid bodies**. | A floor hangs, drops and overloads another. Debris from building A breaks part of B, opening or blocking a route. Supported areas remain usable. |
| 🚗 Vehicles · V8 | **Eight deformable Vehicle Kit midsize sedans** in one live chain collision. Every car participates with the same 2 kHz physics, self-contact and surface detail as the two-car test. | The first cars crumple and shed parts. A later hit changes an existing wreck. The contact, deformation and attachments still hold up to close inspection. |
| 🏗️ Crossover · X1 | One deformable car strikes an exposed support in a multi-storey building. Repeat against an intact, stronger support. | The vulnerable bay gives way and falling structure damages the car. The stronger bay holds under the same strike. |

The games set the quality bar. The proposed storey, building and car counts are Rubble test choices. Two buildings isolate damage transferred across a street. Three storeys expose repeated load transfer. Eight cars reuse our [existing derby workload](../tools/webgpu-profile/peak-gate.sh). The [project targets](../../AGENTS.md) already require 10,000+ active rigid bodies and **≤8 ms peak GPU physics per simulated 1/60 s**. Each demonstration runs separately at 1×. Combining all three at once is beyond v1.

Prioritize what changes the whole silhouette, the next impact or the player's next action. Break ties by frequency and how many scenes depend on the fix. The [review of 51 selected clips](demo-scenarios.md) suggests viewers follow the wind-up, a recognizable moving mass and its second impact. Use that observation to choose tests.

### Release legend

| Mark | Paste into Slack | How to use it |
|---|---|---|
| 🟢 | `:large_green_circle:` | All checks for this row pass in the shipping experience with linked evidence and a repeatable control. |
| 🟡 | `:large_yellow_circle:` | A narrower test, experimental rig or historical demo works. The last column names the gap. |
| 🔴 | `:red_circle:` | A named check fails. Resolve it or prove the failing input is outside the declared release range. Retain the failing test. |
| ⚪ | `:white_circle:` | No qualifying run for this combination. Existing pieces may work in isolation. |
| ⏸️ | `:double_vertical_bar:` | Below the cut. Reopen on the stated trigger. |

## Below the line

⏸️ **Deferred** until the trigger in the last column applies.

| Rank · ID | Deferred depth | Promote when |
|---|---|---|
| 20 · D1 | ⏸️ Arbitrary subcell crack paths, calibrated perforation speeds by steel grade and fracture-energy convergence across many resolutions | Promote a more general method if the bounded V7 cases require it. Local tearing of plain stock without a hand-placed path already blocks v1. |
| 21 · D2 | ⏸️ District-wide simultaneous destruction, 20–50 vehicle pileups or the full pileup and multiple collapsing towers combined | Expand when a level requires it. Multi-storey collapse, damage between buildings, the eight-car collision and vehicle-triggered collapse already block v1. |
| 22 · D3 | ⏸️ Per-grade steel rate curves, thread preload, weld nugget failure, individual glass shards and exact tyre carcass models | A simpler connection or material fails to predict which part releases, when it releases or where it lands. |
| 23 · D4 | ⏸️ Higher solver rates, exhaustive mesh refinement and broad sweeps across unusual mass ratios | A convergence check shows a visible change or an in-range invariant fails. Keep small independent checks and current failures in view. |
| 24 · D5 | ⏸️ Exact OEM crash replication, matching a specific film frame, instrument-grade occupant or structural safety predictions | A calibrated twin becomes a product goal and matching geometry, inputs and measured channels exist. |
| 25 · D6 | ⏸️ Volumetric dust, detailed smoke transport, microscopic spall, elaborate paint and lighting effects | Players still cannot read the impact after geometry, shadows, timing and ordinary debris cues pass. |

A failure inside a promised scene always moves above the line. Promote the smallest missing behavior that fixes it. For example, a bumper hanging from its last clip changes the next collision, so V3 stays above. Measuring the preload of every bolt can wait while the release order and load transfer hold. A known seam is useful for testing material retention. Keep the [predefined square punch](lab-rupture.md#wall-punch-and-second-strike) out of claims about spontaneous holes in uniform steel.

## What we use as a reference

**Rubble evidence** · 🔴 Failing check · 🟡 Partial proof · ⚪ Unverified · 🟢 Accepted. [Full legend](#release-legend)

| Player question | Physical reference | Game baseline | Where Rubble stands |
|---|---|---|---|
| Can two cars hit and separate? | Intact sheets resist crossing. Bent parts can hook mechanically. | BeamNG documents [node contact and anti-clip forces](https://documentation.beamng.com/modding/vehicle/sections/nodes/) and [collision triangles](https://documentation.beamng.com/modding/vehicle/sections/triangles/). | 🔴 The sampled sheet check passes. The offset withdrawal failed. Contact loss needs an independent prediction. See [V1](v1-evidence.md#v1). |
| Why is one end of the bumper still attached? | A mount can release while the panel remains intact. Look at the [NHTSA 7371 test setup](https://www.nhtsa.gov/sites/nhtsa.gov/files/smalloverlapobliquetestmatrix9-10-13.pdf) and [our paired observations](handoff/offset-7371-trials.md). Film alone cannot identify a failed clip. | BeamNG [breakable beams and groups](https://documentation.beamng.com/modding/vehicle/sections/beams/) support individual or linked failures. [Flexbodies](https://documentation.beamng.com/modding/vehicle/sections/flexbodies/) follow deformation and can switch materials on damage. | 🟡 V2–V4 have component evidence. The aim is to tell a released mount from a torn sheet, including on re-impact (V7). |
| Why did this floor hang, then drop? | [NIST column-removal experiments](https://www.nist.gov/publications/performance-steel-moment-connections-under-column-removal-scenario-i-experiments) measure how beams and connections carry load after support loss. | Embark describes partial attachment, leaning walls and new routes in [THE FINALS](https://www.reachthefinals.com/patchnotes/a-new-chapter). | 🟡 B1–B2 have examples and a numerical reference. The supported control and the new route still need a joint verdict. |
| Can I use the wreckage or set off another collapse? | A falling or propelled member carries momentum. Its next contact depends on what remains in its path. | THE FINALS describes [chain reactions](https://www.reachthefinals.com/patchnotes/a-new-chapter) and [blast waves](https://www.reachthefinals.com/patchnotes/12-00). | 🟡 B3–B6 need repeatable second impacts, playable debris and readable fractures on the shipping page. 🔴 X1 shows secondary vehicle damage with excessive contact losses. |

**G1 comparison.** Before tuning, pin representative gameplay clips and timestamps for each experience. Match vehicle class, impact direction and approximate speed, or building construction, damaged support and camera distance. List mismatches and mark obscured behavior unknown. Compare clean views at 1× and ¼×, then verify causes in Rubble's logs.

- **BeamNG** — Compare permanent crush, staged release, wheel displacement, separation and how a second hit changes the wreck. Inspect the first pair again inside V8.
- **THE FINALS** — Compare hanging floors, progressive failure, secondary damage and routes through the wreckage. Verify B7–B8 preserve those cues across storeys and buildings.

**Cue legend** · 🟢 Met · 🌟 Exceeded · 🔴 Missing · ⚪ Inconclusive.

Record each cue with paired timestamps and its physical check. Missing or inconclusive required cues keep G1 open. Select another comparable view when needed. Exact fold shapes, frame timing and competitor implementation details are outside this comparison. No matched quality verdict has been established yet.

### Contact decision for V1

Use **continuous collision detection and a complete collision surface**. In [Vehicle Lab](../crates/engine-webgpu/vehicle-lab.html), the “own-travel anti-clip boxes” setting widens the search for possible contacts. It does not resolve them. The separate continuous option is experimental. BeamNG's documented anti-clip forces influence which side of a triangle a node ends up on.

1. Check coverage through export and import, including exposed steel, seams, detached parts and collision-enabled nodes that own no faces. Record the intended contact representation for internal links and wheels. Adding a triangle count alone misses gaps.
2. Sweep node–face and edge–edge pairs over each step, including self-contact. Test time of impact against moving rigid obstacles. Stop inward relative motion at contact. Account for each impulse. Keep fracture forward-only. No extra cushion, crash damping, rewind or push-out after crossing.
3. Compare the live collision topology against the visible skin at first contact, maximum crush and withdrawal. A shallow numerical overlap, a side change through an intact face and a paint-only overlap are three different findings. A torn opening needs probes on both surviving sides.

## How to decide a row

**Test packs** · 🚗 V vehicles · 🏢 B buildings · 💥 X crossover · ⚙️ G GPU and timing

**Freeze the inputs before tuning.** Record the scene, asset digest, solver, timestep, expected outcome, units, tolerance, independent source and a held-out variation. The following scenes are the proposed minimum. Existing fixtures are starting points. Full automation of this pack is still open.

| Pack | Runs and controls | Save for inspection |
|---|---|---|
| 🚗 V · [Vehicle Kit midsize sedan](handoff/vehicle-kit.md) | Light and severe frontal wall, 50 km/h 15° offset into a stationary car, side strike, glancing post, roof load, repeat hit and a separate recoverable touching pair. Mirror the corner and hold out one angle. Use eight jittered runs per crash. | Both cars' speeds, live crossings by step and part, contact work, peak and residual crush, releases, wheel torque and gap before and after throttle. Report the worst run. Label kit experiments separately. |
| 🏢 B · [building takes](demo-scenarios.md) | Use the same bay for no hit, infill, support and displaced-hit controls. Add a hanging span, a toppling frame and a second impact. Start with `lab_house_threshold`, `wy_frame10_ball`, `sb_skybridge` and `topple_detonate`. | Support graph, first broken bond, connected and fallen mass, impact order, resting displacement and route clearance. Compare passage and damage separately against the [scorecard](measurements/destruction-scorecard.md). Record the exact solver used. |
| 💥 X · vehicle and building | Drive the kit midsize sedan into the vulnerable bay, then repeat with the stronger support. Document the supported load and expected capacity for each. | Match the vehicle and building contact logs. Show loss of support, which piece fell, when it struck and the resulting dent. |
| ⚙️ G · same scenes | Replay identical states at 1× and ¼× from a fixed wide view and a contact close-up. Check the final wreck in orbit. For timing, run live release builds in Chrome with self-collision enabled. | Save a clean view and a synchronized overlay. Record device, settings, active counts, worst step, p99, drawing cost and simulated time per wall second. Add missing scenes to the peak harness before sign-off. |

### Proving scale

**Scene IDs** · 🏢 B buildings · 🚗 V vehicles · 💥 X crossover · ⚙️ G GPU and timing

| Check | Evidence to save from the live scene | Disqualifying shortcut |
|---|---|---|
| B7 · vertical progression | For each of three successive storeys, report first support loss, motion and impact steps. Trace the connection or contact that carried the load to the next storey. | Independently triggering breaks on multiple floors. |
| B8 · cross-building spread | Record source fragment, contact step and receiving member failure. Keep B outside the initial strike. Repeat with the same inputs and B beyond reach. Report route probes before and after. | Firing separately at both buildings, or counting a decorative chip as structural failure. |
| B8 · active scale | During the interacting collapse, count distinct awake dynamic rigid bodies advanced by the solver per step. Log the peak, steps at ≥10,000, contact counts and active counts by building. Each compound counts once. | Adding up bodies across time, counting sleeping stock, bonded chunks in one body, particles or unrelated filler. |
| V8 · pileup | Log car IDs and impulses by step. All eight must belong to one connected impact sequence. Compare the first pair through the last step before a third car interacts. Inspect a later contact and its additional permanent damage. | Independent pairs, rigid stand-ins, distant parked vehicles or reduced contact quality. |

**Time the qualifying action.** Repeat live runs on a named device and release build. Use eight jittered runs for vehicle impacts. Include first contact, cascading failure, peak activity and settling. Keep loading separate and ensure warm-up never skips the first impact. Report the worst step over all runs, the step with the most active bodies and any missed budget separately. For each run, link count, quality and timing evidence by run ID. Instrumented replays help explain events. A timing run must still demonstrate the same workload and outcomes.

Start from [`derby8-gen`](../tools/webgpu-profile/peak-gate.sh) and the [city scenario builder](../crates/engine-world/src/city.rs). Verify actual settings and event coverage. The derby harness selects eight cars. The city’s `war` scenario fires independent shots. Both need additional evidence to qualify. Keep the [project's larger performance matrix](../../AGENTS.md) running as a regression check beyond these minimum demonstrations.

### Limits inherited from the [accuracy rules](../../.cursor/skills/deciding-tradeoffs/SKILL.md) and [project rules](../../AGENTS.md)

- Balance momentum including external impulses. No created energy. Report signed contact work separately from structural work on every crash. Use the [scenario work balance](destruction-validation.md#cpu-workflow). Preserve independent local limits.
- Check crush, set and rebound within 5% of the physical reference or the documented eight-run spread. Apply the wall equivalent only to matched symmetric head-on impacts.
- Paint-only ceilings with separated colliders are 7 cm during impact, 3 cm from 0.3 s and at most 0.2 s over 1 cm. Ratchet down after fixes. No intact crossing gets a paint allowance.
- Use the same 2 kHz vehicle physics and contact quality when timing. Report shipping and full surface-contact configurations separately. Include self-collision in both. A large sleeping scene cannot qualify the active-body case.

**Readability check.** Before showing the overlay, have a reviewer identify the hit side, what stayed attached and what caused the next motion. Compare each answer with the event log. A disagreement needs a timestamp and a second angle. Turn repeatable discrepancies into a regression at the lowest layer that can detect them. A good-looking replay cannot clear a failed measurement.

**Stopping rule.** When the row passes its controls, held-out case and visible check, stop tuning. If the next change cannot distinguish two causes, save the failed hypothesis and add the missing measurement. Use [the decision record](destruction-validation.md#leave-a-decision-others-can-reuse). A bounded experiment can finish while its release row remains open.
