---
name: physics-lab-validation
description: Plan, implement or review Rubble destruction experiments and qualify a mechanism for reuse. Use for Physics Lab status, material and connection tests, assembly readiness, stopping criteria or recurring crash-film mismatches. For pure rendering artifacts use vehicle-render-debug.
---

# Qualify a mechanism for its next use

For release work, find the [v1 roadmap](../../../ROADMAP.md) row first. Name the
visible failure or player action at risk. Use its control to pick the smallest
experiment. Revisit deferred detail when it changes a promised outcome.

Use the [CPU assignments and row tests](../../../engine/docs/v1-acceptance.md) before delegating. Print `python3 -B engine/tools/acceptance/assignment.py ID` for the exact assignment. Freeze the reference inputs, resolution and held-out variation on the reviewer side. Verify the primary and companion observations from the same trace. A local `--check` only tests a record. Run `python3 -B engine/tools/acceptance/roadmap.py ID` from the root with one roadmap ID. Read every entry in the printed results.json. FAIL calls for reproducing a measured failure, MISSING for a test author and ERROR for checking the harness. Use cpu.py for the narrower component loop. Give an implementer the failing assertion, unchanged control, allowed layer and stop condition. Assign missing observations separately. `UNWIRED` and passing grader examples establish no solver result.

For V1, select **Bumpers** in `V1-5/index.html`. Distinguish the node gap, the sampled offset triangle intersections and the rendered skin. Run `python3 -B engine/tools/acceptance/withdrawal.py --paint` for the offset-vertex diagnostic. Inspect the preload even when the surface check passes. For creep, run the [pressure cycle](../../../engine/docs/v1-acceptance.md#sustained-pressure-and-release) first. Check both broad-phase filters at slow speeds, then the solver reaction and release. Compare withdrawal with and without `--pressure`. Keep the unchanged impact controls. Compare V1-7 against V1-5. V1-7 measures proximity on the live skin at the first sustained load window. Keep skin.f32 beside withdrawal.json for the independent sweep. An edge pair can touch while every vertex is distant. Never infer contact from a node gap alone.

To isolate a discrepancy in the first impact, run `python3 -B engine/tools/acceptance/roadmap.py V2`. Inspect the [four projections](../../../engine/docs/v1-acceptance.md#first-bumper-contact) in V2-6 through V2-9 before changing beam properties. Keep a free-flight control through the force kick. Compare every node with the plane prediction only at the first step with matching symmetry. Check both full and partial walls before promoting a change in contact order.

For the sedan energy budget, inspect `V1-3/work.json` and `V1-4/work.json` beside their per-step traces. A negative total can hide positive work. Compare the two ledger values, the first failed step, the largest constraint and the impact-zone contribution. A tilted clearance proof in V2-5 does not justify switching the global contact mode. Recheck both high-speed shots and the low-speed withdrawal.

For attachments, pair the rated force control in V3-4 with the exported corner in V3-7. Compare light pull, latch release, mirrored scrape and miss. Distinguish a detached fastener from a broken sheet edge. In V4-3 compare the uneven pull with full release. Check the actual paint bindings, normals and triangle owners after separation. V7-4 compares retired World faces with retained sectors on a separate component. Its resting lip strikes cannot qualify moving World contact.

For B1, compare the [floor bays](../../../engine/docs/v1-acceptance.md#floor-bays) in `B1-3/index.html`. Check **Last held** before **First break**. The tension sample uses the previous extension. Keep both depths, mirrored cuts and the infill control.

For B2, open `B2-3/index.html` after the roadmap run. Compare the ram’s trailing point, the full player sweep including loose blocks and the surviving path to the base or jambs. Use **No jambs** to check that ram passage alone cannot certify a usable route. Then open `B2-4/index.html` and switch heights at **First crossing** and **Late crossing**. Separate real blocked poses from conservative uncertainty. Never erase fallen material to clear a route.

Check for false passage through crushed blocks with `python3 -B engine/tools/acceptance/debris.py RUN/B2-4/walk.json`. Inspect the reported disconnected pair and time. A walkable path can coexist with deep overlap. This sampled SAT audit can expose failure but cannot prove continuous clearance.

For a centre crossing, look up the pair’s original bond and the first separation after failure. A fresh contact and a broken joint that stays pressed together can follow different constitutive laws. Use the [single-lintel recording](../../../engine/docs/v1-acceptance.md#compressed-joints-after-failure) only after the small joint test distinguishes them.

Use the [parallel work graph](../../../ROADMAP.md#parallel-work-and-dependencies) and [recording guide](../../../engine/docs/v1-acceptance.md#parallel-cpu-checks). Keep one fixture, independent reader and replay per assignment. One contributor integrates the test registry and board. Run `python3 -B engine/tools/acceptance/queue_cpu.py --html engine/out/work.html RUN_DIR ...` on disjoint row selections. Assign independent failures in rank order. Reproduce on one clean revision before release. V2-2 isolates axial response. V2-3 compares the generated sedan. Set the gap from the contact skin and tyre bottoms. Predict first load from gap and speed. Check retained impulse before interpreting rebound. V3-4 isolates backup load and V3-5 exercises actual kit mirrors. A detent release permits folding. Check both pin groups before claiming detachment. V3-6 separates clip release from a lost sheet face. Exclude aerodynamic pseudo-beams with segment_kind before checking connectivity. V5-2 compares power, coast and braking from one post-hit state. Check brake torque independently of the motor. B3-2 checks both receiving impulses. B4-4 compares the imported stock and predicted failure steps. B8-2 requires measured panel contact before the second building loses support. B7-2 ties each impact to the next loss of support. A miniature bay qualifies only that mechanism.

For new mechanisms, share one fixture, prediction, controls, assertions and optional 3D recording across simulator factories. Start with CPU. Keep GPU implementation separate unless requested. See the [paired example](../../../engine/docs/physics-lab.md#one-experiment-on-two-solvers). Show the actual forces or launch, first failure, control and measured response. Challenge the grader with a plausible wrong trace and rerun the unchanged approved checks against the candidate.

Start at the [operating guide](../../../engine/docs/destruction-validation.md) and [capability checklist](../../../engine/docs/physics-lab-checklist.md). Read the relevant fixture notes and actual test. Follow [project rules](../../../AGENTS.md) and [evidence requirements](../physics-evidence-first/SKILL.md) before changing physics.

For CPU implementation patches, pin the approved commit and allowed Rust files. [Review independently](../../../engine/docs/v1-acceptance.md#review-an-implementation-independently) using that commit's scope check. Review inline tests and telemetry within those files manually. For Mac replay evidence use the [hardware capture](../../../engine/docs/physics-lab.md#visual-specimen-bench) under the GPU lock and report the solver separately.

## Decide what would settle the question

For a composite, follow the [breakaway chain](../../../engine/docs/v1-acceptance.md#worked-example--a-dynamic-assembly-with-an-exact-answer). Solve the smallest interacting assembly through a change in load path. Predict the event from initial conditions, bound its sampling uncertainty and verify each recipient independently from recorded motion. Challenge the grader with an interior edit that preserves the final pose and global totals. Reserve bit comparisons for proven symmetries or strict replay. Run `python3 -B engine/tools/physics-lab/audit.py` to exercise the recorded counterexamples.

- Check [automated coverage](../../../ROADMAP.md#automated-coverage) before claiming a row has a test. Separate analytical predictions, chosen limits and visual review. For each independent failure mode, record the observable, one plausible wrong result and a lawful variation. Include boundaries on both sides of a threshold. See the [fastener example](../../../engine/docs/v1-acceptance.md#what-a-passing-test-proves). Update the table and run `python3 -B -m unittest discover -s engine/tools/acceptance` after changing coverage.
- Pick one checklist ID and downstream use. Record the claim, owner, load range, independent prediction with units, justified tolerance, disqualifying result and time budget **before** changing code. If a physical rating is missing, test a synthetic mechanism and label it.
- Reproduce the earliest discrepancy with the smallest fixture. Check exported ownership and actual live faces before changing contact. Compare nodes, bound surface and lighting on one pose before touching a solver. Treat film as a way to discover a question. Use the [7371 trial record](../../../engine/docs/handoff/offset-7371-trials.md) to avoid repeating rejected variations.
- Compare below threshold, near threshold and overload with one variable changed. Reserve an unseen direction, orientation or subdivision for confirmation. A pass must include the correct response as well as conservation. Check external inputs, impulse, signed contact work, stored energy, release and residual motion on the same interval.

For [V7](../../../engine/docs/lab-rupture.md#uniform-sheet), build the sheet before choosing the strike. Verify the unchanged mesh, material and restraints across moved hits. Check the first live intersection against first rupture and track rest area. Keep engineered seams and plug release as controls for later contact. They cannot qualify plain sheet tearing. Avoid calibrating material against a run with crossings.

For [powered withdrawal](../../../engine/docs/v1-acceptance.md#powered-withdrawal), compare coast and reverse from one loaded state. Check real wheel work and both mass centres. Keep signed work since the fork separate from preload losses. A positive longitudinal gap certifies this straight pair only. For angled cars use local surface checks.

In a new CPU interaction replay compare **Largest loss** with **First rigid zone**, then the first break. Read the signed work of that step and the cumulative ledger. A loss before any rigid zone rules out that fallback as its source. Step and cumulative work cover the whole world. In Engineering with Guide enabled, compare the outlined pair and its largest compression loss with the step total. Rebound, other pairs and rigid zones can change that total. Check the pre-step normal speed against the two preceding poses. Keep a failed axial clearance check distinct from measured strut/face intersections. See the [anchored cluster control](../../../engine/docs/lab-rupture.md#small-anchored-contact-clusters).

## Run the cheapest discriminating check

From the root, pick a relevant command. The exact matrix test runs without writing a recording. A full audit repeats it to save a replay and named logs in a fresh directory under `engine/out/`.

```sh
(cd engine && cargo test --locked --profile fast -p engine-softbody-authoring --test host physics_lab::bench::specimen_matrix -- --exact --nocapture)
python3 engine/tools/physics-lab/audit.py
python3 engine/tools/physics-lab/audit.py --limits
```

For a status review run the last command alone. It includes the standard suite. Read each status and failure, including ignored and filtered tests. The two extra diagnostics intentionally exercise the [heavier tip](../../../engine/docs/lab-rupture.md#unresolved-contact-mass-sensitivity) and [fast second strike](../../../engine/docs/lab-rupture.md#wall-punch-and-second-strike). A nonzero result requires investigation. Verify the actual failed assertion before calling it a known limit. Never suppress it to report a green run.

When adding a case, follow the [guide contract](../../../engine/docs/physics-lab.md#adding-a-guided-experiment). Distinguish force, imposed displacement, launch, hold, controlled unloading and an actual constraint release. Score permanent set only after settling. Track material-space area, mass, live contact and fragment ownership for a tear. Releasing hardware alone must preserve the sheet. State explicitly when geometry selects the possible crack path.

## Decide and hand off

- For accuracy work, [start on CPU and qualify one mechanism at a time on GPU](../../../engine/docs/destruction-validation.md#from-cpu-proof-to-gpu-parity). Share inputs and independent checks. Inspect upload guards before assuming a kernel is missing. Record the adapter and save test output with `--nocapture`. A no-adapter early return can appear as a pass. Report skipped coverage and the first divergence.
- [Choose the recording path](../../../engine/docs/physics-lab.md#choose-a-recording-path) by the solver being investigated. Identify solver and renderer separately. Compare timings only for matching workloads and measurement boundaries.
- Stop when the frozen scope passes including the holdout and lower-level regressions. Promote only the tested range. Apply [vehicle controls](../vehicle-crash-validation/SKILL.md) at integration. A CPU replay rendered by WebGPU establishes no GPU solver parity or frame budget.
- For release sign-off, [prove scale](../../../ROADMAP.md#proving-scale). Match the isolated control to its event in the full scene. Link damage, active workload and worst-step timing to the same live run. Check that a later vehicle or falling member caused the next failure. Leave the scale row open when only the smaller case passed.
- Reject a change that breaks another guard. If the next trial cannot distinguish causes, stop sweeping. Save the negative result, missing measurement and next independent test. Continue other authorized work.
- Use the [decision record](../../../engine/docs/destruction-validation.md#leave-a-decision-others-can-reuse). Update the dated checklist when evidence changes. If a release decision changes, update the roadmap evidence and recount the board by track. Commit reusable source and tests. Leave generated captures local.
