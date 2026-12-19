# How we develop vehicle destruction

**Goal.** Build vehicles from parts whose deformation, failure and interaction we can predict. A convincing crash should follow from those parts working together. A convincing video alone cannot qualify a part.

Choose a player-visible outcome in the [v1 roadmap](../../ROADMAP.md). Trace it to the [capability checklist](physics-lab-checklist.md#minimum-scope-for-credible-vehicle-destruction) and [comparison with reality and BeamNG](physics-lab-checklist.md#comparison-with-reality-and-beamng). Use the [lab manual](physics-lab.md) to run or add a specimen. The [7371 trial history](handoff/offset-7371-trials.md) records vehicle experiments, including rejected changes. Follow [project constraints](../../AGENTS.md) when a historical plan differs.

## Where to work next

Use the [CPU test assignments](v1-acceptance.md) to choose a failing behavior or a missing measurement for each above-the-line row. Keep fixture design, reference implementation and production backend work separately reviewable.

| Stage | Current evidence on the Physics Lab branch | Finish this stage when |
|---|---|---|
| 1. Make a repeatable measurement | 🟢 CPU tests, guided replay and three views of one recording | Each new experiment explains the load, independent prediction, tolerance and observed response. A broken control fails automatically. |
| 2. Qualify individual mechanisms | 🟡 Useful ranges established. Two contact-work failures and general sheet rupture remain open | The specific mechanism passes controls throughout its declared range. Exclude unsupported loads from downstream claims. |
| 3. Combine mechanisms | 🟡 Bracket, closure, crush box and glazing fixtures exist. Next is a generated bumper corner | The exported assembly passes retention, staged release, load redistribution and a second strike, including an unseen direction. |
| 4. Integrate vehicle damage | 🟡 Experimental kit captures exist. No current whole-vehicle sign-off | A half-front rig and then an identified vehicle pass the applicable impact and withdrawal checks below. |
| 5. Verify the shipping implementation | ⚪ Individual backend tests exist. The full lab has no demonstrated production parity | Each promoted fixture passes the same bands and event order on required backends. Check strict parity where required and run normal settings too. Check rendered damage in Chrome. |
| 6. Prove quality at scale | ⚪ No qualifying full-scale run yet | The [eight-car pileup and vehicle-triggered collapse](../../ROADMAP.md#scale-targets) retain the relevant damage and contact checks at 1×. Repeat in Chrome WebGPU with self-collision on and ≤8 ms **peak** GPU physics per simulated 1/60 s. Report drawing separately. |

Stages apply per dependency. A passing clip can go into a bracket while glazing remains open. Port a proven mechanism early if that exposes a production constraint. Do not combine unverified parts and then try to deduce which constant was wrong from a whole crash.

## Borrow test ideas from other engines

Use open source tests to find missing controls. For example, [Jolt’s torque and elastic impact tests](https://github.com/jrouwe/JoltPhysics/blob/master/UnitTests/Physics/PhysicsTests.cpp#L500-L595) compare predicted motion across several ways of grouping fixed substeps. In Rubble, keep the physical step fixed, move the instant of contact within it and reverse the input order. Derive the answer from the masses, geometry and impact law. The [shared recoil tests](../crates/engine-softbody/src/skin_point/contact/moving.rs) include both a zero-impulse control and a separating contact where neither body reverses direction. Keep other engines’ outputs out of the expected values.

## From CPU proof to GPU parity

For accuracy work, start with one CPU experiment. As soon as its controls pass, run the same case on the production path before building more assemblies on it. For a GPU-only regression, start from the failing GPU state and compare the first differing step with the CPU reference.

1. **Share the experiment.** Keep one definition of geometry, masses, input history, timestep, observables and independent limits. The [shared `Sim` fixtures](../crates/engine-softbody-authoring/tests/invariants_common/mod.rs) show how [CPU](../crates/engine-softbody-authoring/tests/host/invariants_small.rs) and [GPU](../crates/engine-webgpu/tests/invariants_small_gpu.rs) run the same yield and unload experiment. Drive each solver with the inputs. Feeding CPU positions to a renderer tests replay.
2. **Check what needs porting.** An assembly of supported beams may only need a GPU test. Check the [upload guards](../crates/engine-softbody/src/explicit_shift.rs) before writing a kernel. At `c7bfffbb8`, the [advanced crush law and cells](../crates/engine-softbody/src/explicit_crush.rs) and [experimental unloading rule](../crates/engine-softbody/src/explicit_relax.rs) reject GPU upload. Keep that rejection until the mechanism works. Substituting ordinary plastic beams changes the experiment.
3. **Prove the backend ran.** Save adapter, settings and test output with `--nocapture`. Some GPU tests return early when no adapter is available and Cargo can still print `ok`. Record unavailable, ignored or filtered cases as unverified. In particular, the [continuous contact tests](../crates/engine-webgpu/tests/explicit_contact_gpu/continuous.rs) include an ignored velocity variant. A passing default variant covers only its own path.
4. **Compare the response.** Both solvers must pass the independent prediction. Compare first yield, break order, live faces, contact work, residual shape and recontact where applicable. Save the earliest mismatch as a small regression. Use [strict state comparisons](../crates/engine-webgpu/tests/explicit_beams_bitwise.rs) with `bit_exact` enabled where required, then check normal arithmetic and production settings separately. Follow the [backend verification steps](../../AGENTS.md) for kernel changes.
5. **Measure like for like.** Match the initial state, asset, contact options, simulated interval and number of substeps. Report CPU wall time, GPU execution, readback and drawing separately. Use equal end-to-end boundaries for a speedup claim. A CPU-only law has no GPU speedup yet. Only the [live Chrome runs](../../ROADMAP.md#proving-scale) qualify for release timing.

**First shared lab case to add** — Use the [clip and bolt fixture](../crates/engine-softbody-authoring/tests/host/physics_lab/bench/joints.rs) to compare clip release at 600 N, surviving bolt reaction at 800 N and bolt release at 1,200 N under the existing tolerances. This exercises an existing mechanism before introducing a new crush kernel. Keep [checklist 21](physics-lab-checklist.md#minimum-scope-for-credible-vehicle-destruction) open for the other fixtures.

## Choose one result worth changing

1. Prioritize a reproducible invariant violation, a missing load path or an authoring error that silently invalidates many parts. Next address a repeatable, visible failure in a common scenario. A closer match to one film frame ranks below both.
2. Write one sentence before running. **Under these inputs, this observable should fall in this interval because of this independent prediction.** Name the checklist ID, proposed owner, valid range, controls and what would disprove the hypothesis. A synthetic law tests implementation. A measured rating needs traceable material, geometry, rate and boundary conditions.
3. Set a time budget and a decision point. For a one-hour investigation, a useful default is 10 minutes to reproduce and predict, 30 to isolate and change one cause, 15 to rerun controls and 5 to record the decision. Respect shorter user limits and bound individual jobs. Parallelize independent fixtures or evidence gathering when authorized. Keep one owner for an integrated comparison.
4. Record revision, local changes, specimen or export digest, backend, timestep, switches, units, axes and time origin. Save new runs separately under `engine/out/`. Reuse a recording only when these match the question. Change one variable at a time.

**Stop the experiment** when the agreed checks and holdout pass. Commit the smallest verified change with its regression test. If an intervention improves one view but breaks a guard, reject it. If the next variation cannot distinguish competing causes, stop varying parameters. Write down the missing measurement and move to independent work. At the decision point, record negative results too. Reuse existing renders while the physical state and the question stay the same.

## From observation to test

| Observation | First discriminating check | Likely owner if it fails |
|---|---|---|
| A bumper corner or mirror survives a direct hit | Inspect the reimported part. Check mass, exposed collision coverage, surviving attachment graph and which nodes drive its paint. Pull the attachment alone. | Authoring or export if a surface, anchor or capacity is missing. Engine if a correctly configured isolated joint violates its predicted law. |
| Panels appear intertwined | Inspect the same step from two angles with live collision faces, fragment owners and painted surfaces. Check the crossing history and try withdrawal from touching. | Contact if intact surfaces cross. Generator if the surface has a hole. Binding if only the drawn mesh crosses. |
| A hood folds in the wrong place | Measure in cabin coordinates at supports, latch, shoulder and peak. Compare nodes, live faces and the skin at the same sample. Vary lighting on a frozen pose only. | Trace the earliest physical discrepancy upstream through attachments and members. A skin-only mismatch belongs to binding or rendering. |
| A part vanishes or flies free | Separate attachment failure, sheet failure, collision retirement and visual clipping. Check original material area, mass, separation and a second probe. | Topology or authoring if ownership fails. A missing draw triangle alone cannot prove rupture. |
| A struck car moves early | Align at first contact, check actual approach, overlap, mass and instrument location. Compare impulse, sill motion and actual mass-weighted centres for both vehicles. | Establish measurement validity first. Roof paint, rotating sensors and centre of mass follow different paths. |

### A bumper corner example

Use the [clip and bolt](physics-lab.md#first-principles) as the first control. Two equal springs under 400 N take 200 N each. A 300 N clip releases at 600 N total. The bolt must then carry 800 N alone, unload and release at 1,200 N on reload. The existing tolerance of 2.8 N comes from two load increments. Those values belong to this fixture. Derive the corner's thresholds from **its own** geometry, rated connections and load distribution.

- **Before loading**, reject broken references, missing contact on an exposed load-bearing surface, incorrect mass or disconnected paint owners. Document intentionally internal links, shared surfaces and separate wheel contact explicitly. A raw triangle count cannot prove coverage.
- **Below, around and above release**, check retained attachments by site, the first release load and order, increased reaction at surviving sites, crush work, and the absence of a hidden tether after complete release. Check the cover, lamp, reinforcement and cans separately. Losing a clip alone removes zero sheet area.
- **After unloading**, distinguish elastic recovery and settled permanent set. For a tear, require separated owners, zero bridging faces, contact on both lips and passage through the real opening. For a clean seam use the existing ≥99% material-space area criterion. Measure lost area separately for any other fracture mechanism.
- **Hold out** a mirrored corner and a direction unused during development. A prescribed grip can test a law. A free impact must demonstrate the collision response. Repeat through the actual exporter and importer. Do not adopt a corner if its required load range includes a failing diagnostic.

### Vehicle and visual acceptance

Use the [stock Vehicle Kit midsize sedan](integration-baselines.md) for standard benchmarks. Identify experimental builds and legacy controls separately. Cover frontal and offset strikes, side impact, a glancing post, roof load and repeated damage. Include ordinary and severe cases. For each applicable vehicle case use eight jittered runs and report the worst result. Enforce [energy and paint limits](../../.cursor/skills/deciding-tradeoffs/SKILL.md), no intact crossings, no artificial binding, momentum balance including external impulses, and no energy creation. Report signed contact work and the fraction removed from incident kinetic energy separately from beam work and released energy. The crash ceiling is 5%, target ≤2%. Retain stricter fixture limits.

For a survivable two-car case start the withdrawal test **still touching**. Verify both drivetrains supply torque, separation grows under their own power and each car is independently inspectable. A pre-existing rebound gap tests mobility only. If damage disables propulsion, demonstrate the broken load path and use a separate contact-release control. Never force cars apart to call this a pass.

Inspect the same physical states at normal speed, slow motion and selected steps. Watch fold onset and direction, asymmetric crush, permanent dents, fastener sequence, exposed internals, glass retention, detached parts and recontact. Look for stretched strips, disappearing area, hovering trim, black speckles and light leaking through intact surfaces. Attach a marked close-up, an alternate angle and a physical overlay for each disputed result. Record what the pictures cannot establish. **Human review can reveal an omitted test. It cannot override a failed one.**

## What the long investigation taught us

- The [7371 comparisons](handoff/offset-7371-trials.md) mixed a different vehicle, different sensor locations and a projected outline. At +94 ms the struck roof marker travelled about 52 cm in the film while the CG-labelled channel gave about 75 cm under the stated projection. The striker's longitudinal CG channel failed. Matching one trace could make another worse. Use film to find failure modes and measurements under matching conditions to set limits.
- The cover experiment released a grip while all 15 cover faces survived. That is evidence of fastener release. The [wall punch](lab-rupture.md#wall-punch-and-second-strike) opens on a predefined band. Use the [uniform panel comparison](lab-rupture.md#uniform-sheet) for load-selected tearing. Its hard launches currently intersect live faces before first break.
- The [elastic bars](lab-impact.md) looked good by retained energy alone while rebound was poor. Pair each conservation check with the response it should produce. Always include a negative control or an adjacent case that would expose a false pass.
- At 2 kHz check the stiffest mode for the chosen mass and discretization. A prescribed steel curve or a damped carriage can pass while a free short coupon is unstable. Document fixture mass and damping. Keep a narrow claim until the intended dynamics pass.

## Leave a decision others can reuse

Use this compact record in a commit, test note or handoff. Update the affected checklist row and its evidence link when status changes. Keep generated media and raw logs local.

```text
Claim and scope    ID, owner, revision, asset, configuration, valid range
Prediction         observable, units, independent source, tolerance and why
Controls           baseline, one change, holdout, disqualifying result
Evidence           command, actual values, worst case, failures, ignored cases
Backend coverage   CPU result, GPU result or blocker, first divergence, timing scope
Decision           adopt / reject / unresolved, what this proves and excludes
Next action        smallest discriminating test, or stop because criteria passed
```
