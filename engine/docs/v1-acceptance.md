# Destruction tests to assign before changing physics

Use the [CPU workflow](destruction-validation.md#cpu-workflow) for priorities, timeboxes, energy accounting and escalation. See the [current scorecard](../../ROADMAP.md#cpu-scorecard) before using a recorded result. Historical loss flags below cannot certify or reject the new stock. The component commands grade their named checks only. The roadmap runner adds required scene and work evidence.

Start with one [roadmap outcome](../../ROADMAP.md#above-the-line). **Send the implementer a failing test and its control.** If neither fails, first assign the missing experiment to a test author. A film can suggest what to test, for example a cover peeling off. Its shape at a particular millisecond cannot set a clip rating.

## Compare vehicle changes with production

Use production `main` even when the immediate PR base is another feature branch.
From the repository root, compare **committed** revisions.

```sh
git fetch origin main
python3 -B engine/tools/acceptance/production_wall.py --pr
python3 -B engine/tools/acceptance/production_wall.py --base origin/main --candidate HEAD
```

A base may not know a field that the candidate's Kit sedan uses. It would ignore it, and the same file would be two
cars. So the same-car comparison takes such fields (`NEW_FIELDS`) out for both revisions and says so. The candidate's
car as shipped then has a run of its own against the limits that need no base: wall depth, lens and default settings.

The PR check runs the half-wall, the two velocity openings below and eight legacy offset approaches (40% overlap,
100 km/h per car, 0–7 mm lateral perturbations, one second). Use `--wall-only`
to isolate the default change. The full command covers all 88 legacy approaches
and the longer withdrawal checks. The commands print the commit IDs,
build separate CPU binaries from Git archives and remove temporary recordings
on exit. For a baseline without a lockfile, Cargo reconciles its manifests
starting with the candidate lock. Missing data or an incompatible API fails the run.

### Check withdrawal after a velocity change

Run `python3 -B engine/tools/acceptance/production_wall.py --reverse-only`
on the same revisions before clearing a velocity regression. The short PR
job omits these long cases. A clearance change once passed both 143-step
openings while the Kit offset pair ended only 3.23 m apart.

- Use the stock Kit and the historical generated sedan with their respective
  launch helpers. Run 100 km/h head-on and 60 km/h at 0.9 m offset per car
  pair. Speeds are per vehicle.
- Before motor input, sample cumulative signed contact work for 1,200
  steps at 2 kHz. Compare launch energy, largest positive step, summed
  positive increments and net removal under the same rules as the opening.
- Apply full reverse to both cars for 2,000 more steps. Require over 6 m
  between mass centres, the existing `continuous_backs_apart` threshold.
  Deflection can separate a pair without motor work. Keep the separate
  powered-versus-coast and swept-surface tests.

### Compare velocity contact and painted damage

The two-car opening is an independent V8 assignment. The dependency graph gates
the full pileup. Start at the repository root with the CPU prerequisites.

```sh
git fetch origin main
python3 -B engine/tools/acceptance/production_wall.py --velocity-only
```

1. Record the printed revisions and shared stock kit identity. The harness uses
   committed sources. A HOLD returns 1. Retain the legacy car as a control.
2. Find the first differing **signed step work** in the output. This exact
   comparison is a locator only. Opposing impulses can cancel in a step.
   Compare the incoming state, active contacts and contact order through that
   step. If launch states differ, resolve that first.
3. For attribution, capture contact IDs, normals, relative speeds, impulses and
   rigid projection work on both builds. The summary and HTML contain no
   per-contact impulses. Use the [V8-25 ledger](#stock-vehicle-triage) to check
   the accounting. If a build lacks a required channel, instrument that interval
   before assigning cause. Freeze a smaller control with an independent impulse
   prediction and a counterexample. Stop triage there or escalate at the
   [CPU checkpoints](destruction-validation.md#cpu-workflow).
4. After a fix, repeat the same comparison and the original stock V8 scene.
   Preserve the main regression checks, independent work requirements and
   withdrawal checks. The opening alone cannot clear the full row.

For a replay, append `--review engine/out/contact-review` to the short command.
For painted video, use the pinned Node version, Chrome and ffmpeg in a fresh output path.

```sh
nvm use
python3 -B engine/tools/acceptance/production_wall.py --velocity-only --review engine/out/contact-review --paint
# A HOLD returns 1. Review the evidence even when the physics fails.
bash engine/tools/acceptance/film_contact.sh engine/out/contact-review
```

Use a fresh output path for a different A/B. Pass `--base` and `--candidate`
to pin commits. The same launcher, stock Kit export, 50 km/h per car, self
contact, 50 mm skin separation and 143 half-millisecond CPU steps apply to
both. The legacy generated sedan provides a second control. This is the
experimental velocity solver. Keep its contact work separate from the
default position response's mechanical energy below.

The test rejects mesh crossings at step ends and unresolved CCD. With equal
launch energy, compare the largest positive step, the sum of positive steps
and net removal independently. Any increase blocks. Matching production can
still reproduce a bug. Check the positive-work screen and independent energy balance separately.

Open `kit_midsize.html` or `sedan.html` for the two histories and body
measurements. The marker follows the same node on the left vehicle selected
for largest final displacement between builds. The plotted positive steps
are net across contacts in each step. Differences in damage can also follow
different contact order or energy loss. The movie alone cannot establish
that a specific positive step caused the difference.

With `--paint`, open `base/index.html` and `candidate/index.html` in hardware
Chrome for the Kit. Cycle the lower panel between paint with active triangle
edges, triangles alone and paint alone. The wireframe includes far-side faces.
It is an X-ray view. The comparison uses one renderer and one weighted Kit
skin for both runs. The packer checks topology, positions and failed beam IDs
against the per-step record. `matched.mp4` places base left and candidate
right at 1/100 speed with a two-second final hold. Keep generated files in
`engine/out/`.

### Default vehicle and position contact

There are three distinct questions.

1. **Did the same car change?** Each revision builds its own legacy generated
   sedan. Both import one stock kit from the candidate, including on revisions
   without the kit generator. Compare eight S11 approaches per car at 108 km/h
   and 50% overlap. Compare 126 samples per approach from −100 through +400 ms
   at 4 ms intervals. Positions, velocities, beam rest lengths, break flags,
   wheel speeds, inventory, obstacle and reported maxima must agree for an
   unchanged result. A difference holds the change for investigation. It can
   be a genuine improvement. These samples cannot exclude a substep crossing.

   Run the stock Kit twice on **each** revision, first with the imported
   defaults and then with the opposite wall setting. Compare both traces by
   setting. The new stock export asks for Vehicle Lab wall contact
   (`rubbleWallContact`) in crash scenarios with static obstacles. This
   combines the continuous static guard, weighted split and energy-budgeted
   shift. The candidate must use all three without a test override. Older
   importers ignore this metadata. Their guarded control must reproduce the
   new stock run and their unguarded run must reproduce its negative control.
   Only the default must pass the absolute wall limits. The control exposes
   what the guard prevents and cannot substitute for the stock result.
2. **Did the new default get worse?** Compare the production generated sedan
   with the proposed kit for each approach. Positive node penetration must
   never increase. Keep the signed contact window [−10, 1) mm even for matching
   traces. On approach zero also check the raw left lens (70 mm) and front
   cover stretch (1.6×). Run `kit_bumper` separately for the full drawing,
   duration and attachment rules. It checks all physical nodes at the end of
   each 0.5 ms step on all eight approaches, keeping frame rebase and wing
   updates at 4 ms. The painted check samples the first approach every 4 ms.
   A negative node depth means clearance. A passing node result can still
   have visible lens overlap. The edge runner's absent contact-work reading
   means unmeasured. A kit failure reproduced by importing the kit
   on main does not establish a pre-existing production defect.
3. **Did legacy crashes get worse within passing limits?** Compare peak paint
   penetration, penetration from 300 ms onward and duration above 10 mm by
   approach. Any increase holds the change. An unchanged or improved existing
   paint failure remains visible as `EXISTING`. Collision crossings, unresolved
   contacts, fixed-point overflows, net response energy gain and momentum errors
   retain the hard limits in `continuous_common`. Increased kinetic energy removal
   by the response is flagged for review too.

For each legacy crash, the probe also enables `DAT_ENERGY=1` on both revisions
with the default position response. Sum the change in kinetic, gravitational
and stored beam energy across contact passes (`contact_de`). Compare gain and
loss separately as fractions of starting kinetic energy. A different starting
energy or an increase in either direction holds the change. Existing misses of the `continuous_contact`
limits (0.1% gain, 1% loss) remain visible. In particular, investigate
`offset100-1` if CCD removes kinetic energy while contact adds mechanical
energy. Check which nodes without a live face join the contact solve and
their offsets to the painted surface. Keep `continuous_points` passing.
These totals can hide individual bad steps and exclude work outside the
contact pass. Keep the independent per-step work checks.

To reproduce the offset regression independently of later solver changes,
run the current probe with `--pr --base d5d1e62ab --candidate 91e196db4`.
On approach 1, compare the clearance test in `ccd_slide` (step 30) and
the upper left crash-box point `sh_a1_ul` of the second car (step 41).
In a diagnostic build, restoring both production choices reproduced the
production position and velocity hashes through all 2,000 steps. This
isolates the divergence on this approach. Older candidates also fail
the new default-setting check.

The older generated rig now declares `rubbleProjectedShell`. Its offset
triangles define the exterior for position CCD. Counting its internal braces
again as collision points changes the load path. Use conservative advancement
for this shell, including self-contact, and retain the rotating-edge check.
Unskinned points remain active on unmarked rigs including the Kit. An explicit
all-node request takes precedence. Check a mixed pair in `continuous_points`
before changing either rule. Matching production does not certify zero energy
creation, nor does it establish that an internal brace can arrest a collision
after the shell tears.

Treat any nonzero exit as a merge hold. Recheck the actual integration tree
after resolving conflicts with main. These CPU checks cover vehicle contact.
They leave buildings, other engine paths, GPU parity and browser performance
to their own checks.

## Stock vehicle and historical evidence

V1, V2, V8 and X1 use the [Vehicle Kit midsize sedan](integration-baselines.md#vehicle-kit-midsize-sedan).
The runner builds one clean stock export per invocation and shares it across workers.
Direct Rust probes may set `KIT_CORNER_RIG` to reuse a verified export. Keep experimental
corner builds and film-matching parameters separate. Earlier gen2 numbers below document
the procedural sedan. Never use its node names, timing or pass labels to qualify the kit.

- V1-3 and V1-4 measure separation after reverse. The stock offset pair fails. Establish the
  cause with wheel work and surviving geometry before concluding that it interlocked.
- V2-3 uses paired b10–b37 rail gauges. At 50 km/h the 25 mm gap closes during step four.
  Peak shortening reaches 269.86 mm against the wall and 280.64 / 308.01 mm in the pair.
  The second is outside 5%. The reflected preflight differs before contact. The 8 km/h
  recovery control resolves motion that the 2 km/h case cannot. V2-7 predicts 83.288252
  ± 0.039592 J from the loaded kit masses and observes 83.288254 J. V2-30 predicts
  0.764405 N·s for front fascia contact and zero for a miss. Both sides pass.
- V8-0 detects eight rest changes per unstruck follower by 12 ms. The full V8-18
  [chain audit](integration-baselines.md) tests the isolated prefix, retained impulses,
  connectivity, structural crossings, unresolved contacts and work. Run
  `python3 -B tools/acceptance/cpu.py V8 --only V8-18` from `engine/`.
  The kit has no face retirement through 18 ms. The earlier sheet and projection
  measurements below describe the older generator.
- X1-4 retains the original bracket thresholds. Inspect both outcomes even if
  neither releases. Test the isolated release mechanism separately.
  X1-9 isolates the first two contacts. Solve the coupled normal equations
  using free velocities and barycentric weights. Check the impulse at each
  bumper and pier node, including the fixed footing, to 0.0001 N·s. Reject
  a pinned cluster even if its total momentum balances. The experimental
  `DAT_EXACT=impact` path passes first contact alone and fails the full
  work and release checks. The acceptance runner always clears DAT overrides.

### Stock vehicle triage

From `engine/`, run `python3 -B tools/acceptance/cpu.py V8 --only V8-19 V8-20 V8-21 V8-22 V8-23 V8-24 V8-25`.
The first three checks need no export. Keep V8-18 for full scene verification.

| Control | Independent prediction and decision |
|---|---|
| V8-19, V8-20 | Two 2 kg rods return from 1.75 mm to 0.25 mm separation after a spring reverses their relative speed from +3 to −5 m/s. A 2 N·s normal impulse leaves −3 m/s and does zero centred work. Reverse the ordering and check weaker kicks. A swept crossing or a solid radius forbids this return. This tests the optional thin surface path. |
| V8-21 | A free pair at the boundary with no other shared moving node has a scalar solution. Divide closing speed by summed inverse effective mass. A stale impulse must neither launch a resting pair nor impede separation. Preserve both tangential velocities. |
| V8-22, V8-23 | Compare parallel bars of unequal area. Then compare airborne stock and a diagnostic redistribution of stiffness on the ground. The latter changes 1,122 springs and needs loaded stiffness and crash validation before consideration. |
| V8-24 | Require zero links taking permanent set during 300 ms parked and coasting at 50 km/h on level ground. The stock export yielded 17 and 18 respectively. |
| V8-25 | Check the first 143 steps of the stock pair against the independent impulse ledger. Reject any structural crossing, unresolved hit, or step above +0.0001 J. Net loss still needs an independent prediction. Recheck the isolation endpoint against V8-18 when the vehicle changes. |
| V8-26 | Repeat the V8-25 fixture with strict deformable contact. Pass the same work and geometry checks with zero rigid projections. |
| V8-27, V8-28 | Check the 48, 50, 48 N·s layered impact, then reject residual closing and impulses that push separating surfaces apart. |
| V8-29 | Compress chains with 8, 9 and 17 contacts alongside an independent spinning pair. Preserve both transverse modes and every cut impulse in either row order. |
| V8-30 | A remote pair with 1 mm of travel left must have no effect on an already loaded nine-contact chain. |
| V8-31 | Run the strict stock eight-car chain for 600 steps. Verify per-car isolation until the first follower impulse, all eight connected in time order, no rigid projection, crossings or unresolved contact, and the V8-25 gain bound throughout. |


## What a passing test proves

Use the [coverage table](v1-evidence.md#automated-coverage) to distinguish a checked rule, a real solver run and an independently checked recording. The [control inputs](../tools/acceptance/test_contracts.py) and [variations](../tools/acceptance/test_variations.py) exercise the rules. They cannot prove the solver produced those inputs or that an exporter included every affected part.

| Type of prediction | Example | Limits of the conclusion |
|---|---|---|
| Analytical | For two linear springs in parallel at steady extension, each reaction is the applied force times its fraction of the total stiffness. | Requires known stiffness, common travel, negligible acceleration and no other load path. A dynamic corner can have several paths. |
| Conservation | For an isolated pair, opposing contact impulses cancel. Compare momentum change with the integral of external force when gravity, restraints or a motor act. | Frozen bodies can conserve momentum. Independently verify launch, impact, direction and response. |
| Controlled comparison | Repeat a hit beyond reach or mirror the weak support. The receiving member should survive or the tilt should reverse. | Proves sensitivity to the intended cause. Absolute strength and failure time still need an independent reference. |
| Chosen acceptance limit | 99% seam area retention or 8 ms peak physics. | Exact pass rules for the declared fixture and units. These numbers express project requirements, not universal material properties. |
| Visual review | Inspect both sides of a fracture, bindings and shadows with synchronized views. | Collision coverage alone cannot establish visual quality. Record the reviewer and any unsettled artifact. |

Before assigning a solver fix, write down every independent way the result could be wrong. An impact that misses, an invisible restraint, a correct final pose after crossing and energy loss hidden by a later gain need **different checks**. For each applicable failure require a counterexample, a nearby valid case and a real measurement. Check the entire applicable interval. Missing samples, unknown resolution or an uncalibrated threshold leave the claim open. Document the smallest meaningful signal before scoring differences close to zero, such as withdrawal over coast or a second dent. A positive difference alone could be noise.

### Worked example · V3 clip and bolt

This [recorded fixture](../crates/engine-softbody-authoring/tests/host/physics_lab/bench/joints.rs) has two 100 kN/m axial springs. The clip releases at 300 N and the bolt at 1,200 N. Each observation below can fail independently.

| Stage | Independent observation | What a final detached pose would miss |
|---|---|---|
| 400 N hold | Both links intact, anchors fixed, 2 mm extension, 200 N each. | One mount carried everything from the beginning. |
| Rising load | Clip releases first near 600 N applied. | Both mounts released at the same time. |
| 800 N hold | Bolt alone carries 800 N at 8 mm. | The bolt is marked intact but carries almost no load. |
| Unload | Extension returns to zero with only the bolt intact. | The clip silently reconnects. |
| Reload | Bolt releases near 1,200 N. Both links stay broken, residual restraint ≤0.01 N and the free point travels beyond 12 mm. | Removing the graphic left a hidden physical restraint. |

Use the existing 1 N equilibrium band and ±2.8 N release window for this sampled ramp. The latter spans two increments of the steepest 1.4 N/step ramp. They describe this test's resolution. The [separate transfer test](../crates/engine-softbody-authoring/tests/host/physics_lab/transfer.rs) varies stiffness, capacity, orientation and link order. The [exported corner](../../ROADMAP.md#above-the-line) still needs the actual fastener graph, part trajectories and retained sheet area. Never apply the coupon's synthetic ratings to a vehicle.

### Worked example · a dynamic assembly with an exact answer

Run `python3 -B engine/tools/acceptance/roadmap.py V3`. Open the printed directory's `standard/index.html` and select **Chain · released → Clip break**. Step back once, then play through the release. Only the left mass received an initial push. After release it coasts horizontally while the surviving pair oscillates. **Chain · held** uses the same parts and a slower launch. The plotted gap measures spacing across the clip, even after it stops carrying load.

The [shared test](../crates/engine-softbody-authoring/tests/invariants_common/chain.rs) gives each of three freely falling masses 1 kg and each horizontal spring 2,000 N/m stiffness and 250 mm rest length. The first spring separates above 60 N. Uniform gravity cancels from relative motion. This idealized assembly tests dynamic load transfer. Actual vehicle clip ratings need independent evidence.

1. **Continuous mechanics.** The three modes are translation, opposite endpoint motion, and the middle mass moving against both ends. Their squared frequencies are 0, 2,000 and 6,000 per second squared. For left launch speed `u`, the first spring's stretch is `u/2 × [sin(at)/a + sin(bt)/b]` with `a = √2000` and `b = √6000`. At 0.5 m/s even the sum of peak amplitudes stays below 30 mm. At 3 m/s the first crossing is between 10.5 and 11 ms. At 2.5 m/s it falls between 13.5 and 14 ms. Both terms are increasing over those intervals.
2. **Exact sample rule.** For a symplectic Euler step of duration `h`, each mode satisfies `x[n+1] + x[n−1] = (2 − h²ω²)x[n]`. Replace each `sin(ωt)/ω` by `h sin(nθ)/sin(θ)`, where `cos(θ) = 1 − h²ω²/2`. The first sampled overload must release at step 22 or 28 respectively. Afterward the surviving pair has squared relative frequency 4,000 per second squared. Its centre and the released mass coast at the predicted velocities. Evaluate every sample from the launch parameters, including the transition. Using the observed break as the new initial condition would hide timing errors.
3. **Precision.** Over 160 steps the test budgets one f32 epsilon at 1 m per step, about 19 µm total. The velocity allowance is that budget times the fastest angular frequency rounded up, about 1.49 mm/s. Both endpoints' combined error must leave the threshold decision unambiguous. These are numerical budgets for this fixture. Exact comparisons cover link states, rest lengths and the binary symmetry under simultaneous doubling of masses, stiffnesses and clip rating. Repeat the speed sweep with both link orders on two horizontal axes.
4. **Independent reconstruction.** [Replay](../tools/acceptance/replay.py) reads positions and velocities, ignores the predicted curve and pass flags, and checks each mass's impulse and travel over every interval. The discrete energy is kinetic energy plus `k e[n−1] e[n]/2` per active spring, where `e` is stretch. Multiplying the recurrence by `x[n+1] − x[n−1]` gives this invariant. Subtract the released spring's term once. This bookkeeping says nothing about how an actual clip dissipates fracture energy.
5. **Try to fool it.** Move release by one step, break both springs, freeze one sample, break the light control or exchange the surviving velocities at a single interior sample. That swap preserves both kinetic energy and total momentum. Only a local check can tell which mass received which impulse.

For a larger scene, pick a short interval where the active parts and external inputs are known. Verify the isolated solution up to the first new interaction. At each handoff check identities, forces or impulses on **each** receiving part and the corresponding change in motion. Repeat with the interaction removed or moved. An exact result for an isolated interval ends there. Require separate evidence for later contacts, visible damage and performance.

## Generate a contributor brief

Substitute any of the 19 IDs. The first command prints the assignment. The second prints a synthetic record so a recorder author can see the exact structure. The third checks an actual local observation without promoting it.

```sh
python3 -B engine/tools/acceptance/assignment.py B3
python3 -B engine/tools/acceptance/assignment.py B3 --example
python3 -B engine/tools/acceptance/assignment.py B3 --check landing.json
```

The [primary rule](../tools/acceptance/contracts.py) grades the response. The [companion rule](../tools/acceptance/evidence.py) checks another consequence of the same experiment. The [counterexamples](../tools/acceptance/test_evidence.py) change the second measurement while leaving the first correct. These are minimum automated checks. Whole-scene acceptance also requires the controls, integration tests, repetitions and visual review in the roadmap.

**Who supplies the numbers matters.** The test author freezes geometry, IDs, launch, sampling interval, initial state, solver options and held-out variation. The trusted driver supplies resolution and expected values from that fixture. Never let the implementation choose its own error allowance, impact window, part inventory or eligible population. Measure resolution with a stationary/no-load control and the recorder precision. If the observed response is indistinguishable from the uncertainty, collect better evidence. Use a different fixture if necessary. Keep this decision outside the solver patch.

| ID | Required companion observation and reason |
|---|---|
| V1 | Compare every state word at the two forks. Bound both initial signed gaps by measurement resolution. Each powered advantage must exceed that resolution. |
| V2 | A lighter strike must produce measurable peak displacement and recover to the instrument floor. Heavy set must remain resolved on the wall and both vehicles. |
| V3 | Derive the hold extensions from load divided by total surviving stiffness. Check both release loads on the recorded ramp. |
| V4 | Compare required exposed part IDs with a nonempty mapping of physical and visible fragments on each original face. Project dense paint to the common partition first. |
| V5 | Reconstruct drive paths from live edges after severance. Check the surviving hub separately. |
| V6 | Match initial probe depths. Require the backed tip to approach and turn before its final return. A stationary probe could satisfy a final-side test. |
| V7 | Use an original material partition with fixed-point areas. Compare surviving area IDs on contact and paint even when their area totals match. |
| V8 | Compare every opening state from step zero until the third vehicle participates. Include every car and inspect intact crossings. |
| B1 | Reconstruct floor-to-base connectivity before and after the critical cut and on the adjacent bay. |
| B2 | Add a separate overload that removes all support from the designated sacrificial wall section while an adjacent route remains usable. |
| B3 | For each impact, project both momentum changes onto the contact normal, subtract external impulses including gravity and support, and compare with ±J and zero net exchange. Integrate over the same time window. |
| B4 | Compare stable part IDs, mass in integer mg, anchors, bonds and collision inventory across import. Ignore enumeration order. |
| B5 | Check route clearance before and after settlement and the incremental equilibrium reaction under a known service load. |
| B6 | Check the same contact IDs and steps with effects off, and zero chip events in that control. |
| B7 | Independently log direct cuts and landings. Only the initiating storey in this downward cascade may receive a direct cut. |
| B8 | Join the actual A fragment to a structural B member by impact step, identity and impulse. |
| X1 | Join both sides of each car–structure impulse by member and step. Equal and opposite entries must account for the slab strike once. |
| G1 | Require the fixture’s expected step range and state width even if both outputs agree exactly. |
| G2 | Bind each timed impact window to the run ID and steps of its qualifying workload. Cover the rest of the live run separately. |

Use the same append-only recording for both checks. Where a rule compares copies of one event, join by ID and use its canonical value. Where the observations are independent, apply the stated resolution. Do not universalize the reduced fixture geometry, ratings or error bands. The scene author must still verify physical provenance and applicability.

## Run the roadmap

For a single test, use the [short CPU example](destruction-validation.md#cpu-workflow).
A raw Cargo pass covers only the local assertions. The CPU command exits 2
for affected controls with no independent loss prediction, including the
historically failing fast rim and pane checks. The replay still runs. Check
both the control log and the row result. The standard lab builds from local
assertions, with coupled contact loss labelled unverified. Historical
diagnostics in continuous-contact design notes and archived films retain
their original labels. Regenerate old recordings before reading changed
fields such as gain_ok and work_status.

From the repository root, run all 19 rows or select the work you plan to delegate.

```sh
python3 -B engine/tools/acceptance/roadmap.py
python3 -B engine/tools/acceptance/roadmap.py V1 V7
python3 -B engine/tools/acceptance/roadmap.py B2
```

The [runner](../tools/acceptance/roadmap.py) creates a fresh directory in `engine/out/` with revision, commands, logs, available replays and `results.json`. It runs the selected Rust controls, the applicable limits and fresh replay checks. For each row it shows the comparison function, required inputs and the next missing experiment. The roadmap provides task descriptions. Its colors never decide test outcomes.

| Result | Exit | What to assign |
|---|---:|---|
| 🛠️ `ERROR` | 3 | Check execution, recording or selection first. A missing binary cannot diagnose the solver. |
| 🔴 `FAIL` | 1 | Inspect the named assertion, units and control. Reproduce before changing physics. |
| ⚪ `UNVERIFIED` | 2 | Supply a scenario-specific independent work prediction, evidence and falsifying control before retiring the corresponding entry in roadmap.NEEDS_ORACLE. Gain screens alone cannot clear it. |
| 🧩 `MISSING` | 2 | Assign a test author to supply the scene and extract measurements. A missing test gives no verdict about the physics. |
| 🟢 `PASS` | 0 | All required automated checks ran and passed for the selection. Review the live evidence and held-out variation before changing the board. |

The first applicable result in this table sets the exit code. The report retains every other result. The B1, B3, B4, B5, B6, B7, V3, V4 and V5 CPU scenes are wired. The other 10 drivers remain open. A component can demonstrate a release blocker even while the full experiment is missing. Only G2 lacks selected CPU controls.

**V1 example.** The head-on and offset kit sedans must finish over 6 m apart by centre after reversing. Each test runs alone with edge and self-contact enabled and compares the continuous work meter with the impulse ledger. These controls can pass on rebound. A [separate low-speed experiment](#powered-withdrawal) tests powered separation against coasting. Separately, the runner reads the [uniform sheet](lab-rupture.md#uniform-sheet) recording even when V7 fails. It checks each sampled state before the first broken link and reports a strict interior strut crossing with its step and face. A tangency does not count. This witness cannot exclude a crossing between samples. Use the identical four launches for the control. Never fix the crossing by tearing early.

**Adding a driver.** A reviewer owns the test and its counterexamples. Register the scene in `roadmap.SCENES` only when it covers the ranked outcome, controls and held-out cases. It takes a fresh output directory, runs the simulator, checks the full interval and identities, writes raw evidence and returns a dictionary with `primary` and `companion` for `evidence.grade`. Keep [replay.py](../tools/acceptance/replay.py) as the example for independent reconstruction. Use the same checks on both backends. A minimum rule alone cannot cover an entire row. Leave incomplete drivers as component checks. Add a regression that breaks each invariant and verify the report distinguishes invalid recordings from measured failures.

### Parallel CPU checks

Run `python3 -B engine/tools/acceptance/roadmap.py --jobs 3 V1 B1 V2 B2 V3 B3` for concurrent controls in one report. Omit the IDs for all rows. The default is one worker. Each process owns its log and recording. The parent grades the requested rows in order, using one standard recording and one uniform sheet for V1 and V7. An experiment can use multiple CPU cores internally, especially B2. Reduce the worker count on a busy machine. These runs measure correctness only.

Use the [dependency graph](../../ROADMAP.md#parallel-work-and-dependencies) and run one row per worker from the repository root, for example `python3 -B engine/tools/acceptance/roadmap.py B3`. The combined command `python3 -B engine/tools/acceptance/roadmap.py V1 B1 V2 B2 V3 B3` preserves each verdict, including missing scene tests. Open the indicated subdirectory’s `index.html` under the run directory. Each replay reads the same samples used to grade the run. Keep the neighboring JSON for review. A run with replays writes an `index.html` beside `results.json`. To browse multiple runs together, run `python3 -B engine/tools/acceptance/replays.py engine/out/review.html RUN_DIR_1 RUN_DIR_2` with a new output path. This links to the original evidence without copying it or treating different revisions as one acceptance run.

To turn completed runs into a work queue, use the printed output directories. Give each row to one worker and keep the rows in each run disjoint. This example uses two workers and writes a new local board.

```sh
python3 -B engine/tools/acceptance/roadmap.py V1 V2 V7
python3 -B engine/tools/acceptance/roadmap.py B1 B2 B3
python3 -B engine/tools/acceptance/queue_cpu.py --html engine/out/work.html FIRST_RUN SECOND_RUN
```

[Result legend](v1-evidence.md#result-legend) · ⏳ `UNRUN` · 🔁 `RERUN`

Replace `FIRST_RUN` and `SECOND_RUN` with the actual paths. The board links each recording to its revision and assignment. `UNRUN` means no supplied run covers the row. `RERUN` means the selected controls or passing scene no longer match the current registry. A passing downstream scene still needs its upstream evidence. The queue accepts mixed revisions for planning only. Reproduce results from a clean revision before making a release decision.

For a focused rerun, use `python3 -B engine/tools/acceptance/queue_cpu.py --baseline PRIOR_RUN --html engine/out/updated.html NEW_RUN`. Each supplied row replaces its entire previous result, including failures and missing checks. Other rows keep their original revision and replay. Fresh selections must still be disjoint.

#### Axial crush

**V2-2** compares two longitudinal rails with a wall, a mirrored sled and a stepped wall. Switch the near rail and watch first load switch sides. The [reader](../tools/acceptance/crush.py) checks the elastic energy ½kx² up to yield and constant yield force times extra shortening beyond it. Only stored spring energy is available for rebound. Account separately for contact at the light nose. Compare the 1 m rail at 3 m/s with the predicted 115 mm peak and 65 mm permanent shortening. This isolates axial response. Buckling and wheel or cabin movement require other measurements.

**V2-3** repeats the comparison on the stock kit. The following figures are the historical procedural run. Regrade with `python3 -B engine/tools/acceptance/sedan_crush.py --review PATH_TO_V2-3`. Track mean left and right 3D rail shortening from launch. Set each leading collision surface 25 mm from the centre plane. Using the foremost beam node left only 4.8 mm of clearance. At 50 km/h per car the wall and pair must first load on step four (2 ms). The wall reached 234.1 mm and the pair reached 122.7 and 119.0 mm. Both miss the existing 5% envelope. Over the original 400 ms, continuous contact removed 8.741 kJ against the wall and 27.017 kJ in the half-turn pair. Over 800 ms it removed 8.742 of 139.700 kJ against the wall and 29.610 of 279.400 kJ in the half-turn pair. A rigid face and a rotating copy of the sedan can differ in tangential constraint and contact geometry. Establish symmetry before assigning the cause to the rail model. The reflected half walls switched first response. The 2 km/h hit stayed below 1 mm resolution and the pair still carried impulse during 350–400 ms. Neither light recovery nor unloaded rebound can be inferred from these windows.

**Follow-up.** The 8 km/h single-car trial resolves the light response. The 800 ms run has no contact impulse in the final 50 ms and the cabin-connected components clear one another. Exclude detached pieces only from this specific clearance measurement. Both cars retain about 53% less rail shortening than the wall control. Their rebound is about 0.74 m/s against 3.03 m/s. The new reflected pair also misses the peak envelope. The discrepancy starts before tearing.

**V2-4 and V2-5** isolate one 0.5 ms step with initially unstressed beams. [The crest tests](../crates/engine-softbody-authoring/tests/bumper_crest.rs) compare 24 launches against normal impulse and effective mass. In the tilted miss, project the outer vertices on the normal proportional to (−0.18, 0, 1). The two skins stay ≥1.14 mm apart. The ordinary projected offset loses 11.5 J. The opt-in CPU guard requires a common separating axis for both thickness hulls throughout the linear drift and removes zero. Two closer tilted hits still transmit an impulse. This is a component result. With `DAT_CERTIFY_CLEARANCE=1` the head-on and offset sedan losses increase to 10.81% and 11.65%. Keep it off by default. Reproduce from `engine/` with `DAT_CERTIFY_CLEARANCE=1 cargo test --locked --profile fast -p engine-softbody-authoring --test continuous_backs_apart -- backs_apart_ --nocapture`.

#### First bumper contact

The table below is historical. The [stock predictions](#stock-vehicle-and-historical-evidence) use the assembled kit’s masses.

Run `python3 -B engine/tools/acceptance/roadmap.py V2` and compare the six [boundary controls](../crates/engine-softbody-authoring/tests/sedan_crush/boundary.rs) at 1.5–2.0 ms. Each replay follows the actual step with the offsets held fixed. A free-flight control supplies the velocity after the force kick. Only vertices whose free path reaches the symmetry plane need a correction. With zero restitution the nearest feasible normal speed is `min(vz, −z/h)`. Leave both tangential components unchanged. Use the change in kinetic energy of the arriving masses as the prediction. The allowance comes from two 4 m single-precision rounding errors over one step. The reflected cars must agree before contact. This prediction does not apply to the half-turn pair or the later crush.

| Control | Contact loss per sedan | Result against 38.9466 ± 0.0172 J |
|---|---:|---|
| V2-6 · One triangle | 38.9474 J | Pass |
| V2-7 · Same wall split along a diagonal | 38.9472 J | Pass, no sideways response |
| V2-8 · Reflected sedans | 38.9472 J | Pass, recessed point stays free |
| V2-9 · Split wall, earlier face first | 38.9472 J | Pass on the experimental path |
| V2-10 · Split wall, independent projection | 38.9472 J | Pass on the experimental path |
| V2-11 · Reflected sedans, independent projection | 38.9472 J | Pass on the experimental path |

On the CPU, simultaneous parallel arrivals with redundant collision candidates use independent projection when none of the moving points carried contact in the preceding step and every affected path has a separating plane. Previously the wall diagonal caused a sideways impulse and the reflected pair slowed a point 15.52 mm clear. They removed 39.5590 and 56.5931 J per car respectively. The full wall loss over 800 ms fell from 9.213 to 8.742 kJ. The reflected pair fell from 32.95 to 30.90 kJ over 400 ms. Both partial walls stayed at 9.26 and 25.94 kJ. The half-turn pair still loses 29.61 kJ. See V2-26 for the lighter strike.

**V2-10 through V2-13** test [independent normal impulses](../crates/engine-softbody/src/explicit_contact/ccd_support.rs). At a direct first impact the closing speed in excess of gap divided by timestep, divided by combined inverse mass, gives the impulse. Only a fixed triangle or directly opposed points qualify. Test both endpoints against one common separating axis per hit, including both the bare and offset surfaces. The projection is affine throughout the step. Check again if the motion bounds grow. The unequal-mass control requires exactly 12 N·s and 288 J of lost kinetic energy. Sliding and turning counterexamples must fall back without modifying the proposal.

Keep the extension to isolated points and reloads opt-in. Run the longer trial below with `DAT_SUPPORT_PROJECTION=1` in place of `DAT_FIXED_FACE_FIRST=1`. In the original opt-in comparison at 50 km/h per car, the half-turn pair lost the same 29.61 kJ of 279.40 kJ over 800 ms on both paths. The reflected pair lost 30.90 instead of 32.95 kJ over 400 ms. Full-wall loss was 9.24 kJ over 800 ms and the partial-wall losses rose from 9.26 and 25.94 to 10.14 and 29.59 kJ of 139.70 kJ over 400 ms. The first-step proof does not extend to later folds.

In a separate experiment the ordering delays an incident edge only when a vertex meets the fixed face earlier in the first sweep. Every pair is tested again. Keep it opt-in. At 50 km/h it lowered the longer full-wall loss from 9.21 to 8.12 kJ but increased the two partial-wall losses from 9.26 and 25.94 to 10.69 and 30.30 kJ. Reproduce the longer trial from `engine/` with a fresh output directory and `DAT_FIXED_FACE_FIRST=1 RUBBLE_LAB_OUT=$PWD/out/ordered-wall cargo test --locked --profile fast -p engine-softbody-authoring --test sedan_crush sedan_crush -- --exact --ignored --nocapture`. Keep the standard and experimental outputs separate.

#### Second bumper contact

**V2-14** applies eight 4 N·s kicks to a 1 kg corner touching a 3 kg corner. Both gain 1 m/s each time. The normal impulse is 3 N·s with zero relative velocity before and after each kick. The measured centred contact work must be zero. This checks repeated pressure in the independent projection experiment.

**V2-15 and V2-16** compare a split wall with a reflected pair under `DAT_SUPPORT_PROJECTION=1 DAT_SUPPORT_ROTATION=1`. The first two corners arrive on step four. When the bumper folds, recomputing vertex normals alone can move the surface by about 0.02 mm. A third point arrives on step five. Open the two replays at 2.0–2.5 ms. Read the travel of the initially offset point alongside the outward change caused by rotation.

Use the free kick to identify the arrivals. Verify drift, unchanged tangential velocities, zero impulse everywhere else, and closure at the nearer of the held and final surface limits. Reconstruct work per node as half the mass times (free minus solved normal speed) times (incoming plus solved normal speed). This is a consistency check using the recorded final geometry. The wall and mirror removed 39.165 J per car on step four and 65.349 J on step five. The rotating projection now also bounds the surface throughout the drift.

**V2-17 and V2-18** isolate [reloading at 3 ms](../crates/engine-softbody-authoring/tests/sedan_crush/equivalence.rs). Two bumper points move back as the surface rotates forward. Stopping them independently would add at least 0.240 J per car. The old group fallback caused a 13.895 m/s discrepancy. The experimental response now distributes the impulse through the live faces around each point. Check the unopposed and loaded velocities of every node under exact reflection, surface clearance and nonpositive work. At 3 and 3.5 ms the maximum speed differences are 0.000174 and 0.000329 m/s or less. Wall and pair remove 89.029 and then 69.740 J per car with zero group work.

At 4 ms a tangent approximation assigned positive work to a point that stayed on the plane. The finite rotation calculation uses the change in offset over both half-step velocities. It applies equal and opposite corrections along triangle edges so the net impulse and moment stay unchanged. The trial must still pass the original work and clearance checks. Peak velocity difference is now 0.000209 m/s or less. Both paths remove 140.082 J per car with no group work.

**V2-19** extends the identical check to 4.5 ms. Before the correction, the pair stopped `bf_g0` despite 25.068 mm free clearance. Group work was −712.307 J per car in the pair versus −59.191 J at the wall. An offset held at its old orientation predicted a hit as one surface turned away. Another vertex missed on held offsets by 14 µm but crossed the plane by 0.317 mm in free motion as its neighbours turned.

The opt-in CPU solve adds the approaching point to the same trial. When a held reaction would inject energy it can use the rotating surface only with a [separating plane over the drift](../crates/engine-softbody/src/explicit_contact/ccd_sweep.rs). Bound both normalizations of each moving fan over time intervals. A singular or inconclusive bound declines the trial. A test with both endpoints clear by 11 mm and 25 mm of midpoint penetration must reject. With rotation enabled, even a clear held sweep needs this certificate.

Open `V2-19/index.html` and compare `bf_g0` again. The maximum velocity difference on step nine is now 0.000151 m/s across both cars. Contact removed 45.048 J at the wall and 45.047 J per car in the pair. The regular reload tests reject any group fallback. This covers the beginning of impact. The full peak, permanent set and rebound checks remain open.

**V2-20** checks the [turning surface calculation](../crates/engine-softbody/src/explicit_contact/ccd_turning.rs) on a right triangle. A unit impulse along X applied 0.25 m above the plane requires a 0.25 N·m·s moment about Y. A rigid rotation at 8 rad/s adds 2 m/s at that point. This independently checks how velocity and impulse transfer between the surface and its supporting nodes.

**V2-21** turns a triangle with edges Y and (3, 0, z) from z = 4 to z = 9/4. Its normal's Z component moves from −3/5 to −4/5. At a 5/16 m offset the point stays on the same plane when the triangle origin rises 1/16 m. The test checks the finite displacement, zero normal work, unchanged force and moment and a pure translation control.

**V2-22 and V2-23** distinguish a withdrawing surface from one that crosses during the step. For a rotating triangular face, bound the second derivative of its projected offset. On an interval of width L the maximum deviation from the endpoint chord is bounded by M L² / 8 for second derivative bound M. Subdivide if the clearance is smaller. Exhaustion, degeneracy or an unproved candidate rejects the trial.

**V2-24 and V2-25** compare every node through 5.5 and 6.5 ms respectively. A neighbour can accelerate a point that looked clear in free motion. Include approaching points as unilateral constraints, with zero impulse while clear. On a turning face, a full-step average can include withdrawal after contact. If this would inject energy, evaluate the outgoing normal motion up to the interior contact and recertify the whole drift. V2-21 checks the half-step case analytically, including force and moment. At 6 ms the wall and reflected pair remove 128.316 J per car and at 6.5 ms they remove 85.534 and 85.533 J. No group fallback occurs. At 6.5 ms the worst velocity difference is 0.000415 m/s against a 0.001907 m/s allowance. Open `V2-25/index.html` to inspect the last agreeing step.

**V2-26** repeats the first-step calculation at 8 km/h. At constant speed the 25 mm approach takes 22½ steps. At step 23 the wall removes 1.144391 J against 1.143905 ± 0.002770 J. The first-step loss changed by only 0.000016 J. At 400 ms loss increased from 117.81 to 124.15 J of 3,576.31 J. This remains a later-contact discrepancy even with measurable recovery.

**V2-27** gives an independent answer for a grazing trajectory. The outward reach is q(t) = 1 / (8 √(1 + t²/4)) metres. Its tangent at t = 5/6 stays outside throughout the step and touches exactly once. Perturb its slope by ±1 mm per step. The minimum of clearance divided by time must change by the same signed amount. This checks the interior search separately from the swept clearance proof.

Keep both flags off by default. Before the coupled rotation change, on the longer V2-3 test, the reflected pair lost 28.67 kJ of 279.40 kJ over 400 ms. The full wall lost 10.12 kJ of 139.70 kJ over 800 ms, above the baseline 9.21 kJ. The two partial walls lost 9.65 and 22.41 kJ over 400 ms. The half-turn pair still lost 29.61 kJ over 800 ms and its peak rail shortening remained 45–46% below the wall.

**V2-28 and V2-29** isolate the next failure. Open `V2-28/index.html` at 7 ms. Contact removes 165.84 J at the wall and 327.55 J per car in the reflected pair, including 103.96 and 269.95 J in group fallback. The velocity difference reaches 14.265 m/s at `hd_o33`. Separately, the exported sedan has 19 outer fascia points. Only `bf_o03` lacks a live, nondegenerate receiving triangle. Its two neighbours share an edge that bypasses it. This is a coverage defect, not proof of the cause of the velocity difference. Splitting both adjacent triangles at that existing point moved the first divergence earlier to 5.5 ms, so the generator change was rejected. Preserve V2-25 when repairing coverage.

**V2-29-cover and V2-25-cover** repeat these checks with `RIG_COVER_EDGES=1` on the generated sedan. Split the two opposite faces of a shared edge at a nearby, mechanically linked bumper point. Preserve the original winding and break groups without changing mass or beams. Coverage passes for all 19 points. Compare `V2-25/index.html` with `V2-25-cover/index.html` at 5.5 ms. The new skin produces a 15.634 m/s difference at `bf_g1` against a 0.001907 m/s allowance. Both withdrawal tests separate, but head-on contact removes 116.15 of 1117.60 kJ (10.39%) and offset removes 36.59 of 402.34 kJ (9.09%, up from 7.15%). Both exceed the historical marker. Keep the split experimental. Inspect the first group fallback before changing beam strengths.

#### Cover release

**V3-4** imports a synthetic four-corner assembly. At 400 N the clip and backup share the load. After clip failure, the backup alone carries 800 N. Unload before the final pull and inspect the cover after the bolts let go. [Check both pulls](../tools/acceptance/attachments.py) for reaction balance, release order, unchanged sheet area and 120 ms of free flight. A torn face cannot substitute for a broken fastener. The synthetic export leaves production mounts open.

**V3-5** uses the stock midsize export with no mirror override. The [mirror reader](../tools/acceptance/kit_mounts.py) measures yaw relative to the door and checks every mount. The 50 km/h post at 1.30 m misses. At 1.12 m the detent releases and the housing folds back on its pins. The separate 350 mm outward pull tears out both pin groups in sequence. Verify both sides and all eight housing faces. A glancing post need not detach the housing. The PR comparison also runs `whole_car_mirror_scrape` against this export with 50 km/h posts at ±0.82 m and ±0.95 m, and posts at ±0.95 m at 80 km/h. At 50 km/h require at least one housing strike on each side; the housing folds back. At 80 km/h require that the struck housing tears off on both sides. When the front corner deflects the car clear of the post, verify that the mirror stays mounted. The opposite housing must stay intact throughout. The bumper and latch trials below still use experimental components.

**V3-6** pulls the exported kit bumper. Both corner pulls release direct clips at 10.5 and 19 ms with another path still carrying load. The separate broad pull releases all 20 links and keeps all 12 collision faces. A corner pull also breaks a sheet edge. At 15 ms a face retires, losing 5.53% of original contact area. This remains a tear issue. Exclude aerodynamic records from the load graph. Keep the test independent of impact speed calibration.

**V3-7** runs the [exported kit corner](../tools/acceptance/corner_mounts.py) through 14 trials. Open `V3-7/index.html`. Compare a 50 km/h post miss at 1.30 m with a scrape at 0.82 m on each side. One mirror detached and the other folded. For the hood, the 150 mm pull holds and the 750 mm pull releases the latch while both hinges remain. The broad cover pull loses no face. Track any sheet failure separately from clip release. The scene also requires V3-4 for exact force and extension, since kit ratings differ. This qualifies the opt-in kit on CPU. It does not certify the shipping sedan or general tear behavior.

#### Exported glazing

**V6-14** checks the earliest live curved surface, including motion, reversed winding, finite supports and retirement. Open `V6-10/curved.html` to compare the isolated patch and frame-only paths. At 3 ms the isolated probe sits 5.266 mm outside the trial windscreen at both sites. The frame alone lets it pass 1.287 mm beyond the inner surface. The trial checks impulse transfer against finite differences.

**V6-15 and V6-16** check a tilting, stretching carrier and a crossing with both endpoints clear alongside a near miss. The same replay includes both signs of 1 rad/s pitch. Across all four motion settings the trial probe finishes 3.67–6.95 mm outside. The frame-only control can reach 2.92 mm inside the glass. This covers one first impact on a single carrier. The stock test still grades the production geometry independently.

**V6-17** checks successive strikes during a single drift and across a step boundary. Resolve the second hit against the recoiling carrier and test reversed order, withdrawal and retirement. The optional stock windscreen trial in `V6-10/curved.html` also taps the opposite lane. V6-10 tests the complete binding separately.

**V6-18 and V6-19** check an intact pair of carrier faces. An offset strike at their common edge must transfer the expected force *and couple*. While the faces tilt and stretch, sample 17 points along the edge at 101 times and three signed offsets. Both charts must agree on position and load transfer. The experimental curved windscreen catches ten approaching probes and leaves ten withdrawing probes alone. A torn joint remains open.

**V6-20 and V6-21** exercise simultaneous elastic hits on a flat, free pane in the CPU probe adapter. Open `V6-20/index.html` and compare the two runs at Contact and End. For the three unit support masses, the two contact points have weights (3, 1, 4)/8 and (1, 3, 4)/8. Adding the unit probe masses gives diagonal inverse mass 45/32 and shared term 11/32. With both arriving at 1 m/s, each impulse must be 8/7 N·s. At 0.125 m/s on the right, the left impulse of 64/45 N·s opens the right contact without a second impulse. Check all five velocities and positions, both probe orders, three arrival times and net work. Use zero-radius point mode for the coincident plane. Finite-band contact can respond a second time near the end of the step.

Eight symmetric 1 kg probes hitting the 3 kg pane together at 1 m/s give a second independent answer. The pane moves at 16/11 m/s and the probes continue at 5/11 m/s, separating at 1 m/s. Check all eight impulses and all eleven masses. These experiments use the existing small normal solver with a limit of eight simultaneous independent probes. They do not cover sustained pressure, fracture or simultaneous hits on a stock windscreen.

**V6-22 through V6-26** test the complete weighted windscreen in the CPU elastic point tests. Run from `engine/` and open `V6-22/index.html` in the printed directory.

```sh
python3 -B tools/acceptance/cpu.py V6 --only V6-22 V6-23 V6-24 V6-25 V6-26
```

Bind every triangle of the intact export once. Move the shot to ±75 and ±240 mm without choosing supporting faces. A 5 g point starts 1 mm outside and moves at 5 m/s along the shot axis. The first tap must occur at 0.2 ms within 1 µs. The outward control must fly freely. The recorded sections use the draw path to locate both faces through 3 ms. The probe must stay outside and the pane must remain intact. Compare the imported contact against a binding built independently from the renderer. Disable just the laminate for the frame-only control (the historical `stock` key in the recording).

Predict each reaction by nudging each support by ±1 µm and measuring the change in the material point’s position along the normal. For unit normal reaction vectors rᵢ, the scalar elastic impulse is twice the closing speed divided by (1/m + Σ |rᵢ|²/mᵢ). Require each measured impulse and their sum to agree within 1 µN·s, moment within 1 µN·m·s and kinetic energy change within 1 µJ. These allowances cover f32 pose and velocity rounding in this low-speed test. At the outer two taps a model that returns only normal force to the nearest three frame nodes fails this check.

Three smaller tests isolate the turning offset’s moment, a double crossing and a finite face miss. For a plane with a unit rotating offset, the crossing equation is √(1+t²) = z + 0.4t. Use the earlier root at z = 0.99 and no hit at z = 0.90. Reverse winding too. The CPU reference traverses the draw mesh for isolated points starting clear of an intact pane. It supports up to eight simultaneous taps. It excludes competing colliders, sustained contact, fracture and runtime performance claims.

**V6-26** isolates recoil on a three-node plane with a 125 mm normal offset. All masses are 1 kg. The two contact points have weights (3,1,4)/8 and (1,3,4)/8. Including the probes gives diagonal inverse mass 45/32 and shared term 11/32. With both points closing at 1 m/s the impulses must each be 8/7 N·s. At 1/8 m/s on the second point, only the first pushes, with 64/45 N·s. Requiring the weak contact to rebound independently would pull on the pane.

For successive hits, a centroid strike at a quarter step transfers 1.5 N·s and gives every support 0.5 m/s of recoil. The 2 m/s second point reaches the moving pane at three quarters of the step, versus five eighths for a stationary pane. Weights (5,11,8)/24 give inverse mass 131/96 and impulse 288/131 N·s. Verify impulse, time, every node’s final velocity and position, and total energy. Reverse winding and point order. In this force-free drift, two steps at half speed must reproduce the trajectory. [Jolt’s elastic collision tests](https://github.com/jrouwe/JoltPhysics/blob/master/UnitTests/Physics/PhysicsTests.cpp) also vary step partitioning. The expected values here follow from the masses and geometry above.

**V6-22 paired control** starts two 5 g probes 0.5 and 2 mm outside the exported pane, at 75 and 100 mm on the same side of centre. Repeat on the opposite side and reverse body insertion order. Predict the second arrival by redrawing the recoiling pane and intersecting the incoming ray until the time changes by less than 10 ns. Subtract the projected recoil from the closing speed and apply the same ±1 µm differentiation and tolerances as for the single tap. Use each lever arm at its own hit time. Both probes must end outside. The second impulse prediction must differ from a stationary pane’s by over 5 µN·s, enough to distinguish the effect above two 1 µN·s error allowances. Compare with the measured single shot in `paired.json`. The delay shown in the replay is a model observation. The analytic timing control is V6-26.

**V6-10** builds a fresh stock midsize kit and samples two lanes on each front side window and the windscreen. Open `V6-10/index.html`. The [fixture](../crates/engine-softbody-authoring/tests/host/physics_lab/bench/rupture/kit_glazing.rs) retains the analytic impulse and withdrawal checks at the flat frame. That triangle is 44.09 mm behind the windscreen at ±75 mm. It cannot explain a rebound from 3.98 mm of curved glass. The side-window triangles lie within the panes.

The independent shot starts 1 mm outside the visible glass. For the windscreen, subtract an outward control to cancel gravity and remove the known difference in launch velocities. If Δv is the impact velocity change and Δx is the resulting departure from free flight at step end, impact time is h − Δx·Δv/|Δv|². Require 0.2 ms within 1 µs, agreement with the event time and impulse, contact within the material to 10 µm and positive clearance against the redrawn outer face every 0.5 ms through 3 ms. Both centre shots finish 5.27 mm outside. Clearing the binding alone leaves the point 1.29 mm beyond the inner face.

**V6-27 through V6-32** are the quick controls. Run from `engine/`.

```sh
python3 -B tools/acceptance/cpu.py V6 --only V6-27 V6-28 V6-29 V6-30 V6-31 V6-32
```

- Three 1 kg supports at weights (¼, ¼, ½) and a 1 kg point at 1 m/s give J = 2/(1 + 1/16 + 1/16 + 1/4) = 16/11 N·s. Check +5/11 m/s on the point and (−4, −4, −8)/11 m/s on the supports. Reverse body order, winding and pane order. Breaking the support removes the intact binding.
- Aim through both frame and pane at 0.1 and 0.3 ms. Whichever is closer must respond first. Hold the pane 0.2 mm above its nodes. Move the frame surface alone from 0.1 to 0.25 mm above those nodes. Only the latter intercepts the point before the pane. Test both explicit vertex offsets and offsets projected on the contact normal. A coplanar slide transfers nothing. Reject incomplete or degenerate material frames on load and check descriptor serialization.
- Following [Jolt’s speculative contact test](https://github.com/jrouwe/JoltPhysics/blob/master/UnitTests/Physics/PhysicsTests.cpp#L1038-L1083), start close enough to be a candidate with 0.6 mm of clearance. Turn off drag for constant relative velocity. Compare every position and velocity with free flight after 0.5 mm. Require the analytic strike 0.1 ms into the next step.

**V6-34 and V6-37 through V6-39** distinguish contact on the glass from a second response from the door triangles spanning its aperture. In V6-34, pair each of three panes with the 500 g point or spring tool, followed by a 5 g point or a high miss. All twelve intact trials pass. The revised left pane turns the free point at 10 ms. Its 16 ms normal clearance is 23.55 mm. The same point previously kept going inward along the launch axis, losing 2.72 J to contact. Compare the [matched door recordings](integration-baselines.md#additional-diagnostic-recordings).

For the aperture controls use three equal 1 kg supports, weights (¼, ¼, ½) and a 1 kg probe at 1 m/s. The elastic impulse must be 16/11 N·s. At the 1/64 strain threshold the pane still holds. Beyond it or with the tagged beam broken the opening must admit the point while adjacent steel still stops it. Repeat with reversed insertion order. Check one response at a step boundary and continuous travel across the shared diagonal. V6-10 also tests deliberate beam release at ±75 mm on the exported sides. This isolates load transfer and aperture ownership. V6-41 exercises impact-driven release on the exported kit.

**V6-40 through V6-42** isolate irreversible failure from rebound. Keep the intact clone and the struck clone independent. For each door and windscreen, run 5 kg normal strikes at 50 and 100 km/h and a 100 km/h strike along the vehicle axis. A separate 5 g point starts 200 mm away at 5 m/s. Follow all 181 poses. On the two axial door strikes, permanent strain passes 2% and falls back below it. The opening must stay clear. On retained glass check the normal gap after contact, even when both objects still move in the same direction. The windscreen remains a laminated surface. Crossing the crack threshold alone proves no visible crack geometry.

The independent [work audit](../tools/acceptance/pane_work.py) rejects missing or duplicate launches and checks every increment. Both grades use the same initial energy of the 5 kg striker. The door trials lose 19.59–31.30% through contact. The three windscreen trials passed the historical screen. Loss is unverified for all panes. V6-43 through V6-45 bound the recoil by both the kinetic and centred work limits. Compare a loaded pane with a free point, check rounding and use a matching miss to isolate the first impulse. Peak windscreen gain is 3.74 µJ against 100 µJ allowed. For the doors, inspect the first large frame contact before changing the glass threshold.

**Scope.** The CPU kit template reads the selected laminated flexbody from the GLB and matching RSKIN. JBeam-only folders lack these assets. The automatic response covers one carrier and independent free points with velocity CCD, surface impacts, unit restitution and no penalty pass. The simultaneous system supports eight loaded points. The intact binding retires on support failure. Ordinary frame contact stays active. Retained fragments, sustained contact, full crash loads and GPU contact still need separate evidence.

**V6-11 through V6-13** test a virtual point on a rotating triangle and the difference between a flat and bowed pane. Check the projected velocities, reaction moment and impulse energy. Open `V6-10/curvature.html` for the single-plane bound on the stock kit. The point calculation is an isolated reference. V6-10 checks the real probe.

#### Rail and support

**X1-0** passes the [measured rail impulse](../crates/engine-fracture/tests/rail_support.rs) once to the CPU stress solver. Open `X1-0/index.html` and compare weak and strong joints, a slow strike and a miss. The translating middle block has mass 16 kg and two shear springs of stiffness GA/L each. At 16 N·s the predicted peak stress is 632,456 Pa, above the 0.3 MPa limit and below 1.5 MPa. The weak support breaks at 158 µs. This verifies the response to an impulse and its transfer across the test interfaces. The fixed proxy drops 64 J from the nose and the support receives 8 J. Account for the 56 J difference in a two-way solve before accepting the event. A production test must also trace the subsequent falling slab and additional vehicle deformation.

**X1-1** resolves one frictionless elastic hit against the middle block's [translating face](../crates/engine-fracture/tests/rail_support/moving.rs). This limit applies to a centred hit with relaxed joints and impulsive loading. The block can gain velocity before the springs deflect. Distribute its 16 kg among the face vertices in the same proportions as the centre contact weights. Verify uniform translation, opposite rail momentum and reversed relative speed. For a 2 kg nose at 8 m/s, J = 2v/(1/2 + 1/16) = 28.444 N·s. The stress solver receives the measured impulse once. No face displacement is copied into it.

Open `X1-1/index.html`. The support gains 25.284 J. The first exchange balances within 4 µJ against a 100 µJ limit. Both joints release at 87 µs in the weak case. The strong case reaches 1.124 MPa and holds. At 2 m/s the weak joints stay below 0.3 MPa. The displaced nose crosses the support plane without transferring momentum. The balance covers the initial exchange only. It excludes subsequent beam work, off-centre rotation, sustained contact and later fracture feedback. The fixed proxy discrepancy in X1-0 remains a production concern.

**X1-2** isolates the return strike. Run `python3 -B tools/acceptance/roadmap.py X1` from `engine/` and open `X1-2/index.html`. The [test](../crates/engine-fracture/tests/rail_support/landing.rs) uses a rigid sphere against a 16 kg panel. The face masses (4, 4, 8 kg) match the barycentric fractions at the centre. Thus the three face nodes translate together on the first step. The springs start relaxed. The elastic normal impulse is J = 2mvM/(m + M) for incoming mass m, speed v and panel mass M. Check the panel momentum, the sphere velocity, the opposite impulse on chunk 14 and a silent second collider. Verify panel work against the sphere's lost kinetic energy and net contact work within 0.0001 J. Read the window again after release to catch double application.

The test separates the elastic collision law from the beam update. In a full-step kick followed by drift, u = J/M, h = 0.5 ms and yield travel d = 300 N / (200,000 N/m) = 1.5 mm. First permanent shortening is max(0, uh − d) within 1 µm. When the first drift stays elastic, each spring pushes two equal endpoint masses a with force Kuh on the next kick, giving total shortening 2uh − 2Kuh³/a. Check all three springs. These predictions apply to the discrete update and its two samples. They do not predict final settled damage.

| Trial | First impulse to panel | Permanent shortening at 0.5 ms | At 1 ms |
|---|---:|---:|---|
| 16 kg at 8 m/s | 128 N·s | 2.5 mm | No second hit |
| 16 kg at 2 m/s | 32 N·s | 0 | Delayed yield, 0.475 mm at each 4 kg node and 0.4875 mm at the 8 kg node |
| 8 kg at 6 m/s | 64 N·s | 0.5 mm | Sphere recedes at 2 m/s |
| 16 kg at 1 m/s | 16 N·s | 0 | Still elastic |
| Lateral miss | 0 | 0 | Still clear |

A separate near miss ends 0.5 mm from contact and must transfer no impulse. The replay uses a loose spherical member and three axial springs. X1 remains open until a real slab from the failed support lands on the vehicle, causes additional deformation and passes both impulse audits and the strong-support control.

**X1-3** uses the same 16 kg face and 16 kg smooth sphere with CPU `surface_impacts` enabled. Open `X1-3/index.html` after running `python3 -B tools/acceptance/cpu.py X1`. At 25 mm right of centre the triangle weights are (1,3,4)/8. The combined inverse mass is 1/16 + 10/(64 × 4) + 16/(64 × 8) = 17/128 kg⁻¹. At 4.25 m/s normal approach, the elastic impulse is 64 N·s. The panel corners move at 2, 6 and 4 m/s and the ball continues at 0.25 m/s. Mirroring swaps the bottom two speeds and reverses the angular impulse of 1.6 N·m·s. Aim the ball to strike the same point with −2, 0 and +2 m/s of transverse motion. No friction means no spin or change of transverse velocity.

An isolated hit in the interior of a translating face has a known arrival time. The centre reaches one radius from the plane at t = initial clearance / relative normal speed. Use that point to distribute the impulse. Give the corners only the remaining time h − t to move. The early strike at 0.125 ms therefore compresses the fastest corner 2.25 mm and leaves 0.75 mm permanent set. At 0.250 ms it just reaches yield, with zero set at step end. These are first-step limits. X1-2 retains the full-step discrete control. Edges, rotating or stretching faces and simultaneous strikes retain general CCD.

Check each corner and the backing nodes within 10 µm/s, drift within 0.1 µm and rest length within 1 µm. Check angular momentum within 10 µN·m·s, the shape moment about its window origin within 1 µN·m·s, impulse within 0.1 mN·s and both energy ledgers within 0.1 mJ. The conservative sweep alone gave 1.9917 m/s for a 2 m/s corner in a lateral strike, even though the centred case passed.

**Generated sedan cross-check.** From `engine/`, run `DAT_CHECK=1 cargo test --locked --profile fast -p engine-softbody-authoring --test continuous_contact_velocity velocity_ball_100 -- --exact --nocapture`. A 150 mm radius steel sphere hits the door at 100 km/h. Both 0.5 s CPU runs passed the existing structural crossing, momentum and paint guards. Maximum paint overlap was 59 and 56 mm and fell to zero by the 0.3 s check. Signed continuous work was −7.79 and −7.32 kJ against 42.82 kJ incident. This includes self-contact. The existing crash check does not limit that loss. Keep the energy discrepancy open and separate from the isolated elastic proof.



#### Paint after release

Run `python3 -B engine/tools/acceptance/roadmap.py V4` and open `V4-3/index.html`. In **Uneven pull**, three studs release while one holds. The light pull retains four and the strong pull releases all four. At the first tap the 510 µm paint offset exceeds the 500 µm physical gap by 10 µm. The [reader](../tools/acceptance/v4_panel.py) checks 1,000 linear intervals against a finite flat wall, reconstructs the render vertices and normals, and verifies coverage, stud histories and fragment ownership. Eight altered recordings must fail. The faster tap removes 28.51 mJ of 28.8 mJ of incoming tip energy. This exceeds the historical marker. It receives no V1 energy credit. The V4 result covers the flat CPU export only. Test the full sedan, including tears and glazing, before release.

#### Retained sheet component

In the V7 run, open `V7-4/index.html` and compare **First break**, **Face loss** and **Test lips**. The moving strip loses two World faces. [The separate CPU component](../crates/engine-softbody/src/torn_patch.rs) retains all 36 material sectors. On the released shape at rest, 5 g points launched at 5 m/s hit both lips and pass through the opening. Check the impulse against the inverse effective mass of a three-weight plate. This does not replace the heavier spring probe, moving contacts, the live collision mesh or the uniform-stock tests. Both hard stock shots still retain only 69 of 72 World faces.

#### Moving torn edges

**V7-6 through V7-8** use the [World probe test](../crates/engine-softbody-authoring/tests/host/physics_lab/bench/rupture/uniform/retained/moving.rs). Open `V7-8/index.html` to follow a spring-backed 5 g tip towards either moving lip and through the real opening. The two impacts occur at 49.8 ms and remove 61.88 and 62.00 mJ of the 6.25 J launch. The gap trial maintains 5 m/s. The intact sheet must match the ordinary World and simultaneous tips must be rejected. This opt-in path handles a single interior strike on a retained affine sector. It leaves repeated pressure, curved motion and simultaneous contacts open.

**V7-9 and V7-10** isolate the [second probe on the anchored sheet](../crates/engine-softbody-authoring/tests/host/physics_lab/bench/rupture/puncture/rim_probe.rs). The fast tip at ±110 mm hits intact faces, 37 mm beyond the opening. The moving sheet vertices must take between zero and the opposite of the tip impulse. The fixed supports take the remainder. Compare with the gentle control. On the fast run at steps 111 and 124, the moving wall changes momentum in the same direction as the probe. The later loss is 2.03 and 2.92 J against the historical 0.3125 J marker. Investigate how anchored contacts share load before changing torn geometry.

**V7-11** repeats both speeds and both sides with the CPU pressure solve enabled from launch. Require the same eight retired faces before the second strike, no competing impulse, correct reaction direction and the original work allowance. At 5 m/s the later losses fell to 0.06865 and 0.06724 J. This isolates the later reaction. Running the whole punch with `DAT_PRESSURE=1` still fails plug separation. At 90 ms the two loaded corners are ahead of the tip but a trailing corner is 9.65 mm behind it. The entire plug must lead by at least 10 mm. Keep V7-10 and the full clearance checks in force. The pressure path remains opt-in.

**V7-12 and V7-13** check a rotating surface and [probe the actual torn sheet](../crates/engine-softbody-authoring/tests/host/physics_lab/bench/rupture/uniform/retained.rs) after 180 steps. Fire twelve 5 g probes at surviving material. Repeat with the probes travelling away and with retained contact disabled on the same state. The disabled probes travel over 1 mm through the missing faces. With retained contact the worst residual penetration is under 9 nm. Check the reactions at mobile supports and kinetic energy independently. These are isolated secondary hits. The original rupture, sustained contact and visible skin still need their own checks.

**V7-14** runs the intact tool against both uniform coupons, then finds the opening from each torn surface. The measured spans were 13.06 and 13.17 mm. A 5 g point launched at 5 m/s from either side must match the unopposed trajectory at every step. The retained sectors are live in the CPU lab adapter. The stock tool struts stayed clear. A possible strut strike on a retained sector fails explicitly until a coupled solver exists.

**V7-15 and V7-16** separate the [rear corner strike and the first tear](lab-rupture.md#uniform-sheet). Solve the two normal impulses from the incoming motion and inverse masses. Independently compare extension against plastic travel plus elastic extension at each clamp. Passing identifies the load path. The launch energy and tear locality limits still apply.

**V7-17 through V7-21** keep the same uniform stock and change the punch response in an opt-in CPU trial. Check the isolated elastic impulse, unsupported configuration rejection, tensile onset and 0.6 m/s control before running the 15 m/s trial. At first impact the measured impulse is 0.147476673 N·s against 0.147476674 predicted. Both hard strikes initiate a tear about 30 mm from their respective targets, yet contact removes 6.55 J before step 53 against 5.625 J allowed. V7-22 through V7-24 verify two successive retained-sector strikes on both lanes, equal edge exchange and the two work bounds. Step 55 reverses the relative motion during the force kick and has no separating impulse compatible with both bounds. Keep the last supported pose separate from the rejected step.

#### Drive paths

**V5-2** binds the split cart's two motors to physical shaft beams with `ExplicitBeams::bind_drive_paths`. Compare a 10 N·s lateral tap with a 200 N·s strike at each hub. After the hit, fork from identical states into power, braking and coasting. The [reader](../tools/acceptance/hub_drive.py) reconstructs torque from wheel momentum and tyre reaction. A severed shaft stops motor torque. The local brake remains available. The pulse does not test curb geometry. Unbound cars keep their existing drive. GPU planning rejects the new CPU bindings explicitly.

**V5-3** rolls the four-wheel cart at 5 m/s past a fixed curb. The compliant outer pad starts 1 mm away. At 4 m/s lateral speed, both reflected strikes contact on step 1, losing the near shaft on step 17. The tap at 0.4 m/s contacts on step 3. The displaced curb misses. The [reader](../tools/acceptance/curb.py) independently reconstructs the spring and damper failure load, checks pad and hub geometry through the impact and verifies both tyres are loaded again before comparing the pedals at 132–156 ms. Contact removed 0.249 J of 27.68 J transverse energy in the tap and about 25.1 J of 2,768 J in either hard hit. This qualifies a split axle. Repeat on the generated vehicle before claiming crash mobility.

#### Materials and secondary damage

**B4-4** uses imported native stress scenes. The [reader](../tools/acceptance/facade.py) compares each section to its authored stock, then predicts motion under a common tensile ramp with an independent damped oscillator solution. At 1 µs per step the 2 mm glass fails on step 637, brick on 1259 and steel holds. Changing to 8 mm glass prevents its failure. A separate pressure pulse removes only the near support. Reflecting the pulse changes the failed support. Both survive the distant exposure. These tests isolate the material laws and loading.

**B8-2** releases a panel on level 3 or 4 of one of two independently supported five-level frames. At 35.53 ms the panel contacts the second frame. At 35.72 ms its receiving joints break. Offset the second frame 800 mm and both hold. The [reader](../tools/acceptance/spread.py) checks flight, contact, support loss and passage for a 100 mm square vertical probe. The light strike leaves both panels intact. This is model-scale clearance. Player passage and simultaneous activity of 10,000 rigid bodies remain open.

**B8-3 and B8-4** use [two five-level structures](../tools/acceptance/two_buildings.py) with wall centres 4.5 m apart. Compare levels 3 and 4. Only A receives the external pulse. It releases at 3.02 ms and transfers 19.54 N·s at 150.94 ms. B fails at 151.40 ms. At 400 ms a 0.6 × 0.6 × 1.8 m box can traverse 1.2 m with over 24 mm to spare. The floor above remains blocked. Moving B 5 m sideways or applying a light pulse keeps the route closed. Both trials peak at two active bodies among 40 chunks. The 10,000-body gate stays open.

Check **Midpoint contact loss** in the replay. It is 42.76 J on level 3 and 42.53 J on level 4. The post-kick ledger uses a different velocity sample. Correct for translation and spin before comparing with impulse work. The whole-scene residual falls from 12.95 to 5.77 to 2.84 J at 20, 10 and 5 µs.

#### Rest and renewed motion

**B5-4** drops a 128 kg block by removing its support. After landing it stays within 1 mm for 317 samples at 60 Hz, including a 900 N service load on the adjacent deck. The [reader](../tools/acceptance/aftermath.py) checks route clearance and deck reaction, then uses the sliding ram’s friction and initial separation to predict the contact interval. In frame 377 the block gains 108.86 N·s of horizontal momentum. Shift the ram one metre and the block stays still. Through seven seconds, including the first landing and sliding friction, contact dissipates 609.22 J in the hit and 616.23 J in the miss. This measures rest and motion with continuous integration. A production sleep flag needs separate evidence.

#### Fracture effects

Run `python3 -B engine/tools/acceptance/roadmap.py B6` and open `B6-0/index.html`. Compare both lanes, a tap and a miss. The toggle hides the recorded chip and dust. The [CPU emitter](../stress-oracle/crates/stress-ref/src/fracture_fx.rs) reads a completed contact frame and new fracture events. It adds no physical mass or impulses. Each shot also runs independently with effects disabled.

The 200 mm steel cube weighs 62.8 kg. The initial gap equals 0.50 ms of free travel. At 12 m/s both strikes first contacted the upper block at 0.505 ms, then the joint failed in shear at 0.590 ms. Contact dissipated 994.59 J and fracture spent 53.05 J out of 4,521.6 J. The 0.1 m/s tap made contact without breaking the joint and dissipated 0.095 J. The miss spent zero. Only the two fractures emitted tracers.

The [reader](../tools/acceptance/fracture_fx.py) checks the four on/off event histories. For the left strike it also decodes all 2,001 pairs of 108 state words per frame and compares the striker's change in momentum with the recorded impulse. It rejects an early burst, wrong owner, duplicate chip, muted emission, missing impulse, altered fracture work and reversed velocity. This CPU scene qualifies the visual event source. The production shader uses a different trigger. Cut surfaces, shadows, emitter parity and visibility in the large building scene remain open.

#### Landing

**B3-2** follows a connected 38.4 kg slab through first contact on two seats. Only support strength changes between the two receiving floors. The [reader](../tools/acceptance/landing.py) uses discrete free fall at 10 µs, then predicts weak support loss from intact floor deflection. Check both normal impulse balances with gravity and support reactions removed. Repeat the 200 mm drop at 125 mm. A single loaded seat, early break or missing slab mass fails. The solver’s end-velocity contact diagnostic and the midpoint work estimate disagree. Both are retained, and this experiment qualifies impulse transfer and release only.

#### Three floors

**B7-2** compares infill removal, middle pier loss and top pier loss in identical small bays. The three, one and zero surviving floors follow from one intervention per trial. The [reader](../tools/acceptance/storeys.py) verifies the support graph, the first millimetre of travel, the fall and each received impulse. It predicts the first free fall from gravity and checks the initial angular response to losing one pier against torque divided by inertia. The mirrored tilt is small (about 38 µrad). The experiment records every 60 Hz frame with 90,000 internal steps per second. Keep the CPU mechanism separate from visible building-scale lean, the two-building requirement and browser timing.

### Building controls with independent answers

Run `python3 -B engine/tools/acceptance/roadmap.py B1 B2 B4 B5 G1`. The same fixture and limits apply to every backend. The current runner uses stress-ref on CPU.

- **B1 and B4** use [closed-form benchmarks](../stress-oracle/crates/stress-ref/tests/analytic_benchmarks.rs) for end-loaded cantilevers at three resolutions, dynamic support loss, tension failure, fracture energy and shear. These isolate individual members before assembly.
- **B2** records all seven rigid boxes from the [transfer test](../stress-oracle/crates/stress-ref/tests/transfer.rs) after 60 ms. With 1 mm starting clearance, strike either lane at 0.1 or 12 m/s. The [independent sweep](../tools/acceptance/route.py) projects oriented boxes onto separating axes. The 100 mm square probe sweeps the wall depth. Missing tiles invalidate the recording. The passing strong hits leave a 50 mm axis margin in the struck lane and block the other. The six supported 200 mm cubes at 2,400 kg/m³ weigh 115.2 kg in total. Five remain supported after either strong shot (96 kg). The [full-height control](#full-height-wall) adds a player-sized sweep.
- **B5** compares sliding acceleration against g(sin θ − μ cos θ) and stopping distance against v²/(2μg). At 1 m/s, μ = 0.5 and g = 9.81 m/s² the continuous answer is 0.10194 m. [The bench](../stress-oracle/crates/stress-ref/tests/principles.rs) checks the actual last forward position against the semi-implicit Euler error bound and checks the preceding samples against the discrete solution. Repeating across density and substep size exposes accidental mass dependence. A resting pile and a second strike remain separate tests.
- **G1** checks that the seeded pressure panel actually fractures and replays identically twice for each CPU solve mode. Different backends still need paired histories.

### Full-height wall

**B2-10 and B2-11** isolate a failed joint under dead weight. Open `B2-10/index.html` to compare compression after the jig lays the tilted block flat. Vertical force alone cannot distinguish excessive settlement. Require the travel independently predicted by weight, bearing area and bulk stiffness, with one and two courses, then another block size. The second test releases the tilt freely and bounds stored energy by gravitational work over 100 ms. Neither result qualifies long-term stability of the breached wall.

Run `python3 -B engine/tools/acceptance/roadmap.py B2` and open `B2-3/index.html` in the printed directory. Compare **12 · L** and **24 · L** at End, then switch sides. Drag either view to orbit. First break means the first sampled break. **No jambs** shows why an upright wall or a ram past the rear plane can mislead.

The [CPU fixture](../stress-oracle/crates/stress-ref/tests/wall_lanes.rs) steps at 1 ms under gravity. It records both lanes every 5 ms through 400 ms. Thirty-six concrete blocks form a 2.4 m square wall, 200 mm thick. Each weighs 0.4 × 0.4 × 0.2 × 2,400 = 76.8 kg. The base and outer jambs are fixtures. An intact path through surviving bonds to either fixture counts as support. The local steel ram weighs 1,000 kg and starts 1 mm away. Only the launch changes between left and right.

| Input | Distinction at 400 ms |
|---|---|
| 0.1 m/s on each side | Ram stops, both lanes blocked, all bonds intact. |
| 12 m/s on each side | Partial support loss with the adjacent lane blocked. The observed ram tips and still blocks the struck lane. Its exact final pose is diagnostic. |
| 24 m/s on each side | Four times the kinetic energy of the 12 m/s hit. Require rear clearance, a clear struck lane, a blocked neighbour and some supported wall remaining. |
| Wide overload at 12 m/s | Different tool, 2.32 × 0.4 × 2 m of steel. Require full passage, both lanes clear and zero supported wall mass. |
| 12 m/s without jambs | Diagnostic control for the support path. The ram clears the rear plane but still occupies the player volume. |

The [box query](../stress-oracle/crates/stress-ref/src/box_sweep.rs) intersects contact time intervals for a translating 0.6 × 0.6 × 1.8 m box with fixed orientation against each frozen obstacle. Its centre travels 0.8 m normal to the wall, feet 20 mm above the floor. Independently, the [reader](../tools/acceptance/lanes.py) tests the entire 0.6 × 1.4 × 1.8 m swept volume against every oriented block and the ram. Both methods must identify the same blockers. Touch counts as blocked. The reader reconstructs support from the initial grid and broken bond IDs. The details panel reports contact and bond dissipation separately, including ground contact.

**B2-4** moves the query box through the struck lane at 2 m/s during 400–800 ms and again during 2,600–3,000 ms. Use **First crossing** and **Late crossing**. The red blocks intersect the player at the displayed instant. The player never pushes debris aside. Rust bounds each moving obstacle over the 1 ms interval using relative translation and a corner displacement bound for the shortest rotation arc. Python independently tests the relative swept volume and the actual player pose. Any uncertified interval keeps the route open for investigation. A blocked pose proves obstruction. The late window alone cannot prove rest.

The original 2.4 m wall passes both directions and windows. Raising course height from 400 to 440 mm with the same ram puts the upper row above the tool’s 2.2 m top. The loose blocks enter the player volume at 462 ms on the left and 461 ms on the right. Both later attempts are obstructed too. Keep the held-out passage requirement failing. A real obstruction is a valid simulation outcome and a failed playable route. Do not remove rubble, weaken contact or change the shot to clear the test. Test a separate step-over or debris-clearing action only if that becomes a play requirement. The speeds distinguish this fixture’s outcomes and do not calibrate concrete strength.

**Peak overlap** jumps to the most overlapped pair of independent loose components sampled since 400 ms. Scrub to follow the same two block IDs in 3D, including before their bonds failed. The axis gap is a lower bound on distance. Overlap includes surface compression and alone cannot establish a crossing. **Centre inside** isolates the deepest centre intrusion, which can involve another pair or time. In the 2.64 m tied right strike, the centre of block 13 is 94.43 mm inside block 19 at 1,550 ms, despite both player crossings clearing. The [reader](../tools/acceptance/debris.py) rebuilds unsupported components from surviving bonds. For each pair in different components, it checks all separating axes and transforms each centre into the other box's coordinate system. All three absolute coordinates must be strictly below their corresponding half extents for a centre intrusion. This deliberately catches gross interpenetration independently of surface compression. It cannot certify a continuous sweep between samples.

The separate tied lintel clears both strikes on the 2.64 m wall. At 2.76 m the left attempt encounters block 33 at 2,940 ms. The reader includes the loose pieces. **B2-5** isolates the collision of two surviving 200 mm concrete cubes. At 12 m/s each the exposed surface can dissipate at most 0.04 m² × 20 kJ/m² = 800 J in crushing. Subtract this once from total incident energy and divide by the mass of one cube before taking the square root. The predicted rebound speed is 10.12 m/s. [The opt-in CPU test](../stress-oracle/crates/stress-ref/tests/crushed_contact.rs) checks this and a 2 m/s elastic control. The ordinary solver can let the blocks pass through after the crush stroke. This remains a separate blocker from route design.

#### Compressed joints after failure

**B2-12** checks a lower bound on stored energy at the loaded bearing on both sides of the full-height wall every millisecond from 81 to 100 ms. The earlier surface method misses the bound by up to 1,909 and 3,553 J when measuring the affected joint alone. The [finite-volume experiment](measurements/destruction-scorecard.md#b2--the-first-crossing-with-finite-volume-bearing) passes all 40 samples. The early energy test cannot establish walkability or settlement at 3 s.

**B2-13 and B2-14** check the torque from a triangular pressure patch and the energy bound under rigid motion. Integrating the load at the patch centroid gives a 33.378 N·m moment that a force at the origin would miss. Both [first crossing trials](measurements/destruction-scorecard.md#b2--rocking-and-late-motion) keep 20 mm clearance for 400 intervals. Corner overlap reaches 12.72 mm. Repeat crossing after settlement remains open.

**B2-6** isolates the [press](../stress-oracle/crates/stress-ref/tests/crushed_contact.rs) with experimental finite surface crush. Open `B2-6/index.html`. A 200 mm square face at 45 MPa must carry 1.8 MN. At 7.5 MPa it must carry 300 kN. The joint spends 800 J on fracture once. The supported closure falls from 1.632 to 1.385 mm on unloading and returns to 1.632 mm on reload. The diagram magnifies vertical travel 50×. This test isolates uninterrupted bearing after failure. It cannot establish what happens after the blocks part or change contact patches.

In the original 2.76 m tied left run, limiting fresh surface crush cleared both player windows. At 637 ms the overlap of blocks 15 and 33 fell from 207.76 to 1.69 mm. A previously bonded pair still failed. The joint between 22 and 28 was already broken at 10 ms. Their boxes remained in contact as the overlap grew to 213.70 mm at 2,300 ms, when the centre of 22 lay 90.26 mm inside 28. The default run’s deepest centre was 69.04 mm inside another block. Keep the method experimental. Isolate the transition from a failing joint to continuing contact under compression and verify that accumulated crush cannot restart or grow without limit.

After sustained bearing was added to `finite_surface_crush`, the tied 2.76 m wall cleared both passage windows on both lanes. From 400 to 3,000 ms neither run had a centre intrusion at any of 837 samples. Peak sampled loose overlap in that window fell from 207.76 to 10.54 mm on the left. On the right it reached 7.57 mm. Contact dissipated 292.54 and 292.25 kJ respectively. These are rigid wall strikes.

The player clearing the opening can still mask a joint error. At 3 s the intersection volume divided by the original 0.08 m² bearing area gave 4.89 mm of equivalent compression between blocks 21 and 27 on the left and 4.80 mm between 20 and 26 on the right. Both exceed the 1.33 mm permanent travel. Keep the method experimental and check the additional elastic compression against the supported weight before promotion.

**B2-9** isolates what happens when previously crushed corners rock flat. The [recoil test](../stress-oracle/crates/stress-ref/src/world_crush_rebound.rs) predicts a sinusoidal compression with angular frequency √(k/μ) for reduced mass μ. With 200 mm blocks the experimental `finite_volume_crush` reaches 1.667 and 2.000 mm at the two speeds. The surface-only response reaches 3.428 and 4.330 mm over the same window. Check the held-out 160 mm blocks, half-step convergence and the work bias from endpoint sampling. This establishes recoil after a prescribed crush history. Switch the pressure selector to compare the spatial method against the same predictions. Both methods still need full wall validation.

To repeat just this long diagnostic from `engine/`, use a fresh directory for each method. The recorder only saves the run. The [lintel reader](../tools/acceptance/lintel.py) reuses both player sweeps and the loose debris check from the full matrix. It exits nonzero on failure. The [debris reader](../tools/acceptance/debris.py) lists every overlapping pair. Use `STRESS_METHODS=spatial_bearing` to repeat the experimental comparison. Run the regular B2 row for the complete controls.

```sh
export RUBBLE_LAB_OUT="$(mktemp -d)"
STRESS_METHODS=finite_surface_crush CARGO_PROFILE_TEST_DEBUG=0 CARGO_INCREMENTAL=0 \
  cargo test --release --locked --manifest-path stress-oracle/Cargo.toml -p stress-ref --test wall_lanes \
  loaded_lintel_ -- --ignored --test-threads=2 --nocapture
python3 -B tools/acceptance/lintel.py "$RUBBLE_LAB_OUT/lintel.json" \
  "$RUBBLE_LAB_OUT/lintel-right.json" --replay "$RUBBLE_LAB_OUT/review"
```

Open `review/index.html` even when the grader returns 1. For one lane, pass only its trace. To repeat the [spatial pressure trial](measurements/destruction-scorecard.md#b2--spatial-pressure-in-the-276-m-breach), set `STRESS_METHODS=spatial_bearing` in the recording command. **First crossing** and **Late crossing** inspect the first player contact, or the end of the first full-route obstruction if the moving player clears. The JSON lists inclusive millisecond intervals by body and block ID. Body 1 is the ram.

**B2-15 and B2-16** isolate an alternative pressure law in tests. Equal volume rates must yield the same pressure force and moment. The 100 ms tilted release checks the energy balance. The [three-second results](measurements/destruction-scorecard.md) reject that alternative for settlement. Keep the distributed pressure control and its original late-speed limit.

**B2-17** checks the distributed rolling resistance on a fully seated rectangular bearing. For a uniform dashpot with total coefficient c, a turn about the short axis at rate ω gives torque −cωL²/12. Turning about the long axis substitutes W for L. Require the same pressure force, the predicted torque and the corresponding energy loss for both directions, combined roll and pitch and a rotated footprint. This checks instantaneous resistance. With uniform pressure the three-second settlement test still fails.

**B2-18 to B2-20** check the moving edge of a wedge, 100 ms of tilted release and the static moment of the uniform pressure law. With zero angular velocity and a fully seated block tilted by ±0.002 rad, the predicted torque is ±0.39624 N·m in the direction of tilt. B2-20 is a diagnostic of this law's instability. A replacement needs a restoring moment, verified with the same two tilts and the level control. Increasing damping cannot change a static moment. Keep the three-second settlement check.

**B2-21 to B2-32** cover the experimental [spatial bearing](measurements/destruction-scorecard.md#b2--spatial-pressure-on-a-broken-joint) on box pairs. Keep the baseline tests above.

| Control | Independent prediction | What would fail |
|---|---|---|
| B2-21 | Integrate the tilted prism and differentiate its energy at fixed height. | Torque helps the tilt, has the wrong magnitude or persists on the level control. |
| B2-22 | Difference the stored energy under three translations and three rotations. Swap owners and move the entire rig. | A wrong force or moment, dependence on the frame or energy gained at handover. |
| B2-23 | Apply one or two weights to a seated joint. Travel beyond the stroke is weight divided by stiffness. | The correct force at the wrong depth, motion at rest or failure at the second course height. |
| B2-24 | Release the tilted block under gravity for 3 s. Reconstruct kinetic and compression energy at each 10 µs step. | Energy exceeds gravity work, the joint never carries load, or a point can still move faster than 0.1% of the reference speed in the last 400 ms. Check drift below 1 mm, force and final elastic travel within 0.1%. |
| B2-25 | Use the two full-height strikes from B2-12. Integrate edge-weighted closure over the inner overlap rebuilt from the poses. | Even one deficit at the specific bearing, or never exercising bulk compression on either side. |
| B2-26 | Start inside the spent stroke, moving apart, stationary or closing at 2 m/s. Repeat in a translating frame. | Premature contact work, stale force after separation or a wrong first impulse on reload. |
| B2-27, B2-28 | Seat a local edge with partial coverage or pure rocking. | Waiting for mean closure while a corner is already loaded. |
| B2-29 to B2-31 | Separate, close and mirror a half-width patch with contact partway through the step. | Damping on a receding tip or integrated outside the loaded time interval. |
| B2-32 | Measure every released bearing over 100 ms on both 2.76 m walls, including new contact after release. | Any missing geometric lower bound, missing late load or absent recontact. The fixed lane and 3 s settlement checks remain separate. |

Open `B2-24/index.html` for the [recorded section](../tools/physics-lab/rocking.html). For a single reproduction run from `engine/`, the following command creates a fresh directory and builds the page from the same trace.

```sh
python3 -B tools/acceptance/cpu.py B2 --only B2-24
```

#### Loose debris

**B2-7 and B2-8** check [stacking and tipping](../stress-oracle/crates/stress-ref/tests/debris_rest.rs) with finite surface crush. After a 0.1 mm drop the two loose 200 mm cubes must settle with contact forces of one and two weights (188.352 and 376.704 N). Check force and velocity throughout two low-frequency periods. For a single overhanging block, open `B2-8/index.html` and switch the support edge. Moving the centre 75 mm inside must leave it seated. At 50 mm outside, divide the weight moment by the inertia about the edge. At 36 ms, the mirrored runs both measured 26.58 rad/s² against 26.47 rad/s². This local prediction applies while the block still pivots on the edge.

### Support transfer

Run `python3 -B engine/tools/acceptance/cpu.py B1` from the repository root. Open the printed **Inspect** link. **First break** shows two milliseconds around the transfer. **End** shows all 300 ms. The replay uses the CPU test’s own force and displacement samples in `B1-2/release.json`. The amber arrow depicts the prescribed support force. The diagram shows a vertical section at true displacement scale.

The [hanger test](../stress-oracle/crates/stress-ref/tests/support_release.rs) reverses the compressive benchmark. Gravity preloads two equal springs. Removing the lower prop transfers half the weight to a brittle upper joint. A slow ramp should approach 19.62 N. For sudden loss, the predicted intact peak is `W × (1 + 0.5 × exp(−πζ/√(1−ζ²)))`, about 28.83 N at 2% damping. Peak error must stay within 1% of the weight.

- A 24.525 N joint must hold during the 100 ms ramp and fail on sudden loss. A 34.335 N joint must survive sudden loss.
- The sudden runs must agree before overload. The weak joint must unload when the strong control first exceeds the weaker capacity. The final fragment IDs, free-fall distance and speed must corroborate separation. The surviving joints must settle at the static extension and weight.
- This synthetic connection tests transfer, fracture and subsequent motion together. It does not establish the strength of a construction material or prove the neighboring bay survives. Use the paired bays below to test that additional requirement.

### Floor bays

Run `python3 -B engine/tools/acceptance/roadmap.py B1`. Open `B1-3/index.html` beside the printed results. **Last held** shows the sag and load before fracture. **First break** shows the lost joint, then **End** shows free fall at true scale. Switch the affected side and the floor weight. All four controls use one [CPU assembly](../stress-oracle/crates/stress-ref/tests/floor_bays.rs) per size. The frame holds two floors and the central infill between fixed props and a common fixed header. Only the selected block is removed. Gravity and joint forces determine the rest.

The [independent calculation](../tools/acceptance/bays.py) uses a synthetic undamped joint with stiffness `k = EA/L`, modulus 1 GPa and length 0.1 m. The 0.4 m wide floors weigh 32 or 48 kg at depths 0.4 or 0.6 m. The prop and hanger each carry half the weight W. A sudden transfer after 10 ms would reach 1.5 W. A hanger rated for 1.25 W should fail only after load transfer begins.

At step size h = 20 µs, let `cos θ = 1 − h²k/(2m)`. After n unsupported increments on the hanger, downward extension is `W/k × (1 − cos((n + ½)θ)/(2 cos(θ/2)))`. The first over-capacity extension occurs at n = 15. The next force evaluation releases the joint at 10.32 ms. Thereafter use gravity alone with the velocity at release. Both depths have the same k/m. The expected drop from the initial prestressed position at 200 ms is 176.643 mm.

Check every recorded force to 1 µN, speed to 10⁻¹⁰ m/s and extension to 10⁻¹² m for this double-precision axial reference. The latter is under 0.1% of the first 1.962 nm increment. Reconstruct the fixed blocks and active edges at each sample. Sample every step around the cut and every millisecond elsewhere. Six altered recordings must fail even with final poses preserved. All four comparisons go to `observations.json`. This checks transfer in the small CPU model. Real building layouts and the live scale requirement remain separate.

### Impact zone rotation

Two [CPU controls](../crates/engine-softbody/src/explicit_contact/ccd_rotation_tests.rs) isolate the rigid projection used when several contact constraints remain. Uniform translation and spin require zero internal impulse. The first test checks the rotated position against a double-precision quaternion at 0.5 ms and the velocity against the incoming rigid velocity. It includes a small plate, a tilted rod and coincident points. For a line, only the two transverse spin components are observable. The second test adds inward motion to four unequal-mass points. They must lose exactly the axial energy, 300/4096 J within 1 µJ, while preserving the transverse velocities. A rotation above the solver’s one-radian step bound is counted separately. The sedan reader rejects skipped rotations even when no unresolved inter-group pairs remain.

**V1-10 through V1-13** test the [independent impulse fallback](../crates/engine-softbody/src/explicit_contact/ccd_normal_zone_tests.rs). For equal-mass spinning rods the reduced contact mass is 1 kg. Stopping only their 4 m/s approach removes 8 J and preserves slide, spin and stretch. The previous rigid response removed 26 J of kinetic energy and added 10 J of centred work. The CPU now checks both work measures, both momenta, the supporting plane throughout linear travel, and newly redirected paths before accepting the isolated response. The end-to-end test sends this case straight to the fallback by setting the ordinary round count to zero. Repeated nodes within one feature, anchored endpoints, groups larger than two rows and failed certificates retain the existing fallback. Check the full sedan separately.

**V1-14 and V1-15** couple two contacts on three intersecting struts. With 2 kg per strut and incoming normal speeds 6, 0 and −3 m/s, momentum gives 1 m/s in common. The two compressive impulses must be 10 and 8 N·s. The contacts remove 42 J. The independent 14 J of sideways stretch must survive. Repeat with reversed listing and three axes, then separate the struts with their previous impulses cached. Check the four possible loaded/unloaded combinations and reject singular systems. The [Box2D two-contact solver](https://github.com/erincatto/box2d/blob/v2.4.1/src/dynamics/b2_contact_solver.cpp) and [Jolt's approaching and separating controls](https://github.com/jrouwe/JoltPhysics/blob/master/UnitTests/Physics/PhysicsTests.cpp) are useful coverage references. The answers here come from momentum and unilateral contact.

**V1-16 through V1-18** test [two perpendicular contacts](../crates/engine-softbody/tests/tray_contact.rs). A 19 kg load hits a 3 kg triangular tray at its centre at 4 m/s. The tray tip simultaneously hits a fixed wall. Only the 1 kg tip loses the shared 26 m/s of slide. The loss is ½ × (57/22) × 4² + ½ × 1 × 26² = 358.72727 J. With zero slide only 20.72727 J is lost. Open `V1-16/default.html` for the standard run and `V1-17/index.html` for a single solver round with `Dat::verify_final_sweep(true)`. The latter checks the swept trajectory even after the final solve. It stays experimental because it raised contact loss on the offset sedan from 28.78 to 32.26 kJ. A reversed tray must engage a previously stationary catcher (52 J loss) and miss a catcher 2 mm farther away (48 J).

#### Distinguish a force kick from a contact impulse

Run from `engine/` with the default 0.5 ms step.

```sh
cargo test --locked --profile fast -p engine-softbody --test tray_contact -- --nocapture
cargo test --locked --profile fast -p engine-softbody --lib explicit_contact::ccd
```

- **Spring and plane.** A 128 kN/m spring stretched by 250 mm applies 32 kN to a 2 kg tip. The 16 N·s impulse reverses its sideways speed from −4 to +4 m/s. At 3 m/s into a stationary frictionless plane the normal impulse is 6 N·s and the work is −9 J. On departure both are zero. Check both tangential directions, the free velocity update, final drift, independent ledger and absence of rigid projection.
- **Stationary supports.** Zero inverse mass contributes no mobility. The support still receives its share of impulse and torque. A fixed corner cannot transmit motion between otherwise independent contacts. A moving prescribed support requires a different work law. Test the normal fallback directly with the ordinary row sweeps bypassed. At world level zero rounds disables CCD, so use one round there.
- **Last round.** With the experimental final-sweep switch off, repeat the tray test at 0, 13 and 26 m/s. A loaded contact can require zero extra impulse on relisting. Retain the settled inelastic solution at a stationary support only after checking a common separating plane throughout each row's drift and testing the full candidate list for new hits. The general unanchored final sweep remains experimental.
- **Independent motion.** A stalled remote chain cannot erase the transverse strain of two disconnected rods. The ordinary isolation path excludes members linked to other listed contacts, even if those have stopped closing. A newly redirected hit must veto the proposal before any reaction, velocity or warm start is published.

#### Localize work before changing the solver

Use a fresh stock Kit export as described in [integration baselines](integration-baselines.md). From `engine/` run

```sh
cargo test --locked --profile fast -p engine-softbody-authoring --no-default-features --test sedan_crush -- --exact pileup::chain::before_followers --ignored --nocapture
```

**🔴 Ordinary contact · 🟢 Strict opening pair · 🔴 Full pileup**. Run the opening comparisons with the same stock export. Run the longer chain separately.

```sh
python3 -B tools/acceptance/cpu.py V8 --only V8-25 V8-26 V8-27 V8-28 V8-29 V8-30
python3 -B tools/acceptance/cpu.py V8 --only V8-31
```

V8-25 preserves the historical response. `rigid_count` counts actual attempts to assign a common rigid motion, including repeats within one step. `count` also includes deformable normal projections. V8-26 sets `Dat::require_deformable` and stops before the first rigid attempt, even on a relist. Its panic distinguishes the first broad candidate from a failing row in the last velocity pass. A retained iterate can differ from a rejected dense solve. Check both before attributing the cause. Discard that test world. Setting the zone budget to zero would also disable useful normal solves and allow the run to continue with an unresolved contact. Neither passing the small tests nor avoiding a rigid projection proves the energy balance of the full scene.

Before the strict refinement V8-26 stopped at step 7 (44 residual pairs). V8-25 still reaches +4.800 J at step 33. The first request and the worst net gain answer different questions. When investigating a relist, count newly closing pairs separately from newly listed candidates. Keep all prior constraints available for any redirected hit.

In strict velocity mode a stalled group starts its dense solve from the free velocities. An incoming dependent normal can displace a looser constraint, and previously rejected normals get reconsidered when the basis shrinks. Settlement still applies to every row. Check the corner with three normals, rotating face, parallel edges and new closing pair controls with
`cargo test --locked --profile fast -p engine-softbody --lib explicit_contact::ccd`.

V8-26 now completes 143 steps. The stock Kit reached +0.00000115 J peak and −22.716 kJ net. V8-31 compares the two lead vehicles' signed ledger entries, state and impulse against the isolated pair. Self-contact on followers can change the scene total before transfer. Independently reconcile **all** cars with the whole-scene meter. Inspect the generated replay even if participation fails. A displayed frame can span multiple 0.5 ms measurements. Never assume the first follower arrives on the same step in both modes.

To check moving offset surfaces without rigid projection, run the historical generated sedan from `engine/`.

```sh
cargo test --locked --profile fast -p engine-softbody-authoring --no-default-features --test sedan_crush -- --exact pileup::chain::legacy_deformable_opening --nocapture
```

**🟢 Active regression** · All 143 steps run with no positive work step. Before the fix step 66 gained 12.79 J. A contact with 27.862 N·s was parting at 1.640 m/s before the force kick, 52.16 mm apart against 59.09 mm of authored thickness. The solver stopped it dead. Centred work is ½ × impulse × (speed before the kick + speed after the solve), so stopping it added ½ × 27.862 × 1.640 = 22.85 J, which other rows partly hid.

**Return law.** Strict contact lets a pair that was parting return to the gap it held one step ago and no closer. Speeds before and after are then equal and opposite, so its work is zero whatever the impulse. A second return is impossible because the next step starts out closing. If a corner swung in front of a face within the last step, use the closest points of the previous configuration. The full sweep still has to exclude any crossing. Run the closed-form controls for faces, edges, one body and two with `cargo test --locked --profile fast -p engine-softbody --lib material_return`.

Read `positive_row` for the largest positive contribution in measured velocity row passes. It includes node IDs, weights, normal, gap and speeds before the force kick, in free motion and after the solve. Reconstruct the contribution as ½ × impulse × (pre + post + prior), with prior accounting for earlier passes. The first two velocity samples distinguish a force reversal from an incoming impact. A 2 kg point going from +2 to −3 m/s during the kick and then to zero by a 6 N·s impulse contributes +6 J despite losing 9 J of kinetic energy during contact. This meter control tests attribution only. An individual positive term can occur in a passive coupled solve. Grade the whole step against the independent ledger.

**🟢 Mechanical controls** · Run the CCD library checks above. In the fixed offset test a 2 kg probe slides on z = 1/8 + 3x/4. The surface normal (−0.6, 0, 0.8) gives speeds −3.2 and −7.2 m/s before and after the kick. Arresting normal motion requires 14.4 N·s. Centred work is −23.04 J. Using the bare Z plane produced +6 J. This proof covers stationary supports with fixed offsets. Rotating vehicle panels still need a coupled work check.

Strict mode checks finite face and edge crossings within the drift, including two crossings with clear endpoints. Check the analytic rim miss and tangency controls. An unloaded edge can be cleared by a separating axis whose projection stays above the gap for the entire step. The opposing impulse test isolates rounding of products before summation. On the last strict round, if the dense solution fails settlement, re-evaluate the same multipliers from free motion with wider products at the original fixed-point scale. Require the original residual bounds and a fresh sweep. Applying this refinement to every intermediate round shortened the eight-car run to 568 steps and was rejected.

**🟢 Strict high-speed opening** · From `engine/` use the [stock export](integration-baselines.md) with no experimental overrides. Keep the 143-step window and both cars at 100 km/h each.

```sh
cargo test --locked --profile fast -p engine-softbody-authoring --no-default-features --test sedan_crush -- --exact pileup::chain::deformable_high_speed_opening --nocapture
```

This active regression completed **143 of 143** steps with no rigid projection, ground position correction, detected mesh crossing, unresolved hit or measured positive work step. Signed contact work was −143.13 kJ. ⚪ The permitted loss still needs an independent prediction. The window ends before powered withdrawal.

**Why step 127 failed at `c5b2e931d`** · Car 1 face (378, 380, 384) against car 0 node 39 started at 0.495859 mm and ended at 0.481185 mm. The test required 0.485941 mm. A ground correction lifted node 378 by 0.4205 mm outside the velocity solve. Its weight −0.07337 times the normal's vertical component 0.47431 projects to −0.01463 mm, accounting for nearly the entire change. The velocity residual alone accounted for about 0.00003 mm.

Strict velocity contact now checks eligible road samples while motion is still proposed, then checks moving neighbors again. The plane test starts 6 kg of sheet 1 mm above ground. At 0.5 ms the limiting speed is −2 m/s. From a free −6 m/s the reaction is +24 N·s and the kinetic change is −96 J. With pre-step velocity −4 m/s the centred contact work is −72 J. Keep these meters separate. Tire tread has its own law. A point already below the plane is outside the prevention proof.

After the velocity solve settles, strict mode allows one additional bounded block of geometric refits. If wide accumulation alone misses settlement at the budget boundary, one projected coordinate sweep can refine the same nonnegative impulses. Recheck every row and the continuous sweep before accepting. Run `cargo test --locked --profile fast -p engine-softbody --lib -- strict_plane_reaction impact_can_press projected_refinement skew_edge_balanced_impact` for the small controls.

**🟢 Skew-edge control** · Nearly parallel edges can alternate between two estimates of the closest point. On extended rounds, bisect the change in material coordinates and normal when refitting the same edge contact. Keep distinct opposite-end contacts separate. Only the Jacobian estimate changes. Each solve still starts from free velocities and must certify the full sweep. In the four-mass test, free drift leaves a 0.4 mm gap. Reaching 0.5 mm requires a 0.1 m/s change per endpoint in opposite directions. Without the refit the loaded points reached 0.500 mm while the closest points reached only 0.440 mm. The regression bounds all four vertical endpoint differences independently.

V8-25 prints one JSON record per step. Read `unsettled` for the individual inelastic row failures before fallback. A negative residual means excess closing. A positive residual indicates excess push. Rows may recur across passes. Inspect `projection.largest_gain.nodes` for shared body and node IDs. Sharing a node is a lead, not proof of causation. The two signed projection sums expose cancellation.

For a projection entering at velocity u and leaving at v, independently check its work as ΔK − ½ Σ m(v−u)·(free−start). Use the actual entry velocity after earlier impulses. The second term accounts for the integrator's force kick. A decrease in kinetic energy alone does not guarantee passive contact. The production comparison prints row work, zone work and the remainder at the peak. Its independent total, positive steps, loss and withdrawal checks remain authoritative for regressions.

Read `projection.latest_exits` alongside `largest_gain`. Each node is counted once, at its last recorded rigid exit. Its contribution since the free kick is ½ m (exit−free)·(exit+start). A later non-rigid contact can still change it. These groups can grow, split or combine across relists. Never sum their cumulative work with the individual projection increments.

For a quick independent control, run this from `engine/`.

```sh
cargo test --locked --profile fast -p engine-softbody --lib normal_zone::tests::loaded
```

Four touching rods represent reinforcements and covers of mass 16, 2, 2 and 16 kg. Their respective normal speeds are 3, 1, −1 and −3 m/s. With zero restitution, the three loaded interfaces share the centre-of-mass speed of zero. Each impulse equals the entering momentum on one side of its cut, giving 48, 50 and 48 N·s. Only 146 J of normal motion should disappear. Check both sides of each cut, transverse strain, signed work, clearance, stale impulse estimates, row order and release. This verifies coupled mobile contact with no travel left before the contact bound. The direct solve uses the existing dense CPU budget for coupled, already loaded mobile groups. The later residual projection still has an eight-row limit. Coupled contacts with travel remaining and changing normals still need separate tests.

V8-29 starts each 2 kg rod at rest along the normal. A force kick gives adjacent rods 2 m/s of relative closing. At cut i of n rods, the incoming momentum on one side gives 2i(n−i) N·s. The normal kinetic loss is n(n²−1)/3 J. The centred work is zero because the normal velocity vanishes before the kick and after the solve. Only the remote spinning pair contributes −8 J of work. V8-30 replaces it with two 2 kg rods closing at 4 m/s. Their 1 mm of travel in 0.5 ms permits 2 m/s relative motion under the discrete gap law. The 2 N·s impulse takes each from 2 to 1 m/s, removing 6 J. This checks the discrete drift law, without claiming the exact continuous impact trajectory.

#### Redirected contacts

**V1-19 and V1-20** repeat the [three-body experiment](../crates/engine-softbody/tests/tray_relist.rs) from rest with two different mass distributions. The 3 kg striker at −12 m/s starts with 216 J. Once both neighbours engage, all three 3 kg bodies move at −4 m/s, retaining 72 J. At 4 mm extra clearance only two bodies engage, retaining 108 J. Check the signed gaps, individual velocities, momentum and work in both cases. The old response crossed by 1 mm while reporting zero unresolved contacts. When an impulse changes relative travel, the CPU now checks whether the original search still covers it. A newly reachable hit can load an earlier contact again even when the number of pairs stays constant. Both contacts must survive in the same solve. Open `V1-19/index.html` to compare the two measured outcomes. The tests cover all six body orderings. Repeat with one and eight rounds and add −2, 0, 4 or 6 m/s to all bodies. The lab-frame energy changes, but the losses must stay at 144 and 108 J respectively. The `-envelope` repeats use `DAT_RELIST_ENVELOPE=1` to bound redirected travel. These are additional measurements. Passing them never cancels a default failure.

**V1-21 through V1-25** cover simultaneous normal contact. Four rods with masses 2, 4, 4 and 2 kg approach at 12, 4, −4 and −12 m/s. Their net normal momentum is zero. Removing 352 J must leave 43 J of transverse motion. On the 9 kg plate, two points deliver 4 and 5 N·s. The plate moves at −1 m/s and releases the third point at its unchanged −0.5 m/s. The loss is 21 J. These tests also exercise reactivation, singular constraints and the eight-row limit on this projection. If the swept support proof fails or a group exceeds the limit, the existing impact solver receives the whole group with its input unchanged.

**V1-26** checks that two independent eight-contact groups can solve in the same step. Each has nine perpendicular rods of 2 kg each moving at 8, 6, …, −8 m/s. Summing normal kinetic energy gives 240 J per chain. Every rod also has 1 J of transverse motion that must survive. The final connecting contact arrives last in the list so the solver must merge groups correctly. The measured loss is 480 J for the two chains.

**V1-27** puts a 1 kg tip 10 mm from the centroid of a three-node panel. In one step it can miss by 1 mm, move parallel, withdraw or cross. Require exact free flight and zero contact work for every miss. For a 40 m/s strike, reduced mass is 0.75 kg. Preventing passage requires at least 15 N·s and bringing both sides to the same speed takes 30 N·s. Check the equal shares, momentum and kinetic energy independently in both modes, windings and moving frames. The distinction between a nearby candidate and a real hit also appears in [Jolt’s contact tests](https://github.com/jrouwe/JoltPhysics/blob/master/UnitTests/Physics/PhysicsTests.cpp#L1038-L1163).

### Opening pair

**V8-0** runs two generated sedans at 50 km/h each and repeats with three moving followers on either side. Run `python3 -B tools/acceptance/cpu.py V8` from `engine/`. Open `V8-0/index.html` and compare **First contact** and **End**. The longitudinal bars bound each car using all its nodes and their full surface offsets. The top view shows the measured beam network. The check uses all three dimensions.

The first 50 mm gap closes in 1.8 ms, in step four at 2 kHz. Require a retained impulse in that step and none earlier. For the first 24 steps every unrelated pair must have disjoint longitudinal extents over each drift and no retained pair impulse. Require each follower to advance 167 mm within 1 mm and to have no yielded beams at the end. Check that both leaders yield. Compare every node, beam, car origin, retired triangle mask, peak retained pair impulse and total contact work exactly with the isolated run at every step. Reject sampled mesh crossings, and unresolved contacts. Report work separately.

The [300 ms continuation](integration-baselines.md) compares the opening pair through the last isolated sample and captures all eight participants. Run `python3 -B tools/acceptance/chain_baseline.py PATH_TO_RECORDING` to reconstruct the first positive impulse on each pair, check causal order and audit cumulative work at every step. The baseline fails at 174 ms. V8 still needs a later strike increasing permanent damage in the full chain, offset crossing checks and a trapping check.

**V8-1** isolates the next impact with three cars. Open `V8-1/index.html` after running the roadmap even if the grade is red. Use **Rear impact**, **Front crossing** and **Rear crossing**. Switch leader and initial gap. Compare the same sedan with and without the rear strike. Both views face right. Only the bottom view includes the follower.

A 100 km/h follower closes on either leader. Run the isolated head-on pair and the free follower separately. Require equality of all three trajectories up to the first retained rear impulse. Its step must coincide with the first strict intersection of the two unimpeded offset meshes. Overlap of the longitudinal extents alone can occur earlier. Increasing the initial gap from 100 to 150 mm at a closing speed of 50 km/h should delay contact by 3.6 ms within one sample. The two mirrored runs give 8 and 11.5 ms.

Check incremental momentum against both free runs on that first step. Require the follower to slow, the struck car to gain forward momentum and the three changes to sum to zero within f32 epsilon times the sum of momentum magnitudes and within 0.1% of the follower’s change. After the strike the two trajectories have different external forces. Require existing front set before the rear impact, then at least 1 mm extra summed permanent change in surviving rear beam lengths at 18 ms relative to the head-on pair. This resolves a change well above rounding. It is not a calibration target for bumper travel.

The Rust test also screens gain and structural crossings. The CPU runner separately fails on any sampled offset crossing at either the front or rear interface. Red rings mark strict intersections, with edge, face and point in `follow.json`. These locate the surface discrepancy. They cannot establish interlocking, duration between samples or how far one whole panel has moved through another.

For each reported crossing, `xyz_m` holds the segment endpoints then the three triangle corners in metres. The runner rechecks those binary coordinates with rational arithmetic. It intersects the plane then solves for the two triangle coordinates. Both must be positive with sum strictly below one and the segment must straddle the plane. This catches false positives including hits outside the finite face. It cannot detect a pair omitted by the mesh search.

**Why the rear strike fails.** Compare `held_hits` with `hits` at the first failure. Both use the same final structural nodes and live faces. The former adds the previous sampled displacement from each node to its collision surface. The latter uses the actual updated displacement. In both 100 mm trials at 8.5 ms this changes zero crossings to six. The first failures at 150 mm also start clear with previous offsets. Later both variants can cross. This isolates the first discrepancy to the skin update at the recorded precision. It does not prove the cause of later crossings. The previous offsets are only a diagnostic and never affect forces or acceptance.

### Moving surface contact

**V8-14 and V8-15** use the same pair of generated sedans at 50 km/h each.
They enable moving surfaces, feature entry, normal edge impulses and material
offsets on release. Both require a positive retained impulse first at step 4,
a real face retirement, less than 1 µm of jump on surviving outer faces at
the same nodal pose, zero structural and offset intersections at the sampled
steps, zero unresolved contacts, work meters agreeing within 0.01 J, step
gain ≤0.0001 J. Net loss remains unverified. At 9 ms the
check passes. By 18 ms the contact loss reaches 5.90%. Keep both tests.

**V8-16** checks a stalled group of two 2 kg rods closing at 4 m/s. The tighter 0.5 mm travel allowance over 0.5 ms admits 1 m/s closing, so only that row carries 3 N·s and the relative motion loses 7.5 J. Preserve transverse velocity, reverse row order and reject a reversed kick that would add local work.

**V8-17** repeats V8-15 with higher precision accumulation and a direct solve for stalled contact groups in the last round. The fallback still requires a final sweep. In 18 ms net loss falls to 4.28%, with no positive step, but the first eight directed cuts occur at 9.5 ms. The 272 directed cuts summed across frames include repeated crossings. Neither variant passes all gates. Both remain experimental.

Run `python3 -B tools/acceptance/cpu.py V8 --only V8-14 V8-15 V8-16 V8-17` from `engine/`. In V8-17 choose **First cut**. The inset shows the signed endpoint distances in mm. The independent check verifies the marker location, plane distances and fraction along the edge.
Open `V8-15/index.html` beside `bound.jsonl`. The independent audit
re-enumerates live edge cuts at every recorded pose and evaluates each
rigid group's work twice, before and after its projection, from absolute
velocities. Subtract those readings, even for nodes projected more than
once. Compare signed contact subtotals with the step delta to 0.01 J.
The unchanged 0.0001 J gain gate applies to the full step. The diagnostic
curve excludes normal-only fallback from the rigid contribution.

For the separate [diagnostic replay](integration-baselines.md), the edge
experiment applies normal load at the material points found by bracketing
the crossing. Two lines of action can differ at the start of the step.
The free nodes supply a compensating couple with no change in each body’s
resultant force. The perpendicular-rod control shifts the second rod 2 m in
X. A unit Z impulse then requires a +2 N·m·s moment about Y. Equal and
opposite Z impulses at ±1 m on the X rod supply it. Test unequal masses
and translation too. This construction does not certify a degenerate
patch, or exclude a crossing and return within one step.

For the [recorded chain](integration-baselines.md), compare the first 2 ms
with the opt-in finite-feature trial. Run the following from `engine/`.

```sh
cargo test --locked --profile fast -p engine-softbody --lib turning::moving::tests
cargo test --locked --profile fast -p engine-softbody-authoring --test sedan_crush pileup::chain::first_skin_contact
cargo test --locked --profile fast -p engine-softbody-authoring --test sedan_crush pileup::chain::skin_compression -- --ignored --nocapture
```

The trial brackets entry into the triangle or segment during the drift.
The generated pair still first exchanges impulse on step four. The 20
initial offset cuts fall to zero. At 2.5 ms four cuts are back. Over
36 steps there are 150 directed cuts and peak gain is 4.29 J. The
compression check stays red. Bracketing sign changes can miss tangency
or multiple roots. Check sliding friction and the whole drift before
changing the default.

For a separate work comparison, use the same command with
`pileup::chain::before_followers` and `pileup::chain::isolated_work`.
These stock runs stop at 71.5 ms, before the first follower. The second
keeps a group out of the rigid fallback only if all its rows settle and
all opposing corner pairs retain a separating plane over the linear
drift. A change in any of the four endpoints invalidates the certificate.
The perpendicular rod test preserves transverse strain and the analytical
338 J total loss with a remote axial chain in both orderings.
For the older procedural sedan at 66 ms, loss fell from 20.77 to 20.14 kJ of 279.40 kJ incident.
Peak positive work dropped from 0.797 to 0.749 J. Both runs fail both
work limits. Certifying rows individually lost 28.82 kJ and was discarded.

Run `python3 -B tools/acceptance/roadmap.py V8` from `engine/`. Compare **V8-1** (standard), **V8-2** (moving surfaces) and **V8-13** (moving surfaces with refined normal loads). Each applies its own response to all three worlds, including the isolated controls. **Rear impact** locates the first retained impulse. **Front crossing** and **Rear crossing** select the first sampled intersection at each end. **Peak gain** jumps to the largest increase in cumulative contact work across the three cars. It can precede the rear hit.

The experiment gives previously loaded pairs the first chance to carry pressure on the turning surface. Fresh impacts still go through ordinary CCD first. After the solve and each relist it checks the proposed drift again. When the same finite features switch sides, the impulse also loads the vertices that rotate the surface normal. The step start stays fixed. This is an endpoint check. Grazing, changing features, two crossings within a drift and conflicting simultaneous contacts still need a swept solution.

Keep the [opening and rear-impact rules](#opening-pair). As in V1, cumulative continuous work must agree with the ledger to within 0.01 J at every sample and a step adding more than 0.0001 J fails. The moving row contribution is included in the step total. A local work check cannot certify the whole coupled step.

| Generated sedan CPU trial, 18 ms at 2 kHz | Standard | Moving | Moving + refined |
|---|---:|---:|---:|
| First rear impulse, 100 / 150 mm | 8 / 11.5 ms | 8 / 11.5 ms | 8 / 11.5 ms |
| Samples with rear intersections, 100 mm, leaders 1 / 2 | 19 / 19 | 3 / 1 | 1 / 2 |
| Samples with rear intersections, 150 mm, leaders 1 / 2 | 1 / 2 | 0 / 0 | 0 / 0 |
| Rear edge–face intersections over 148 samples | 408 | 25 | 39 |
| Front edge–face intersections over 148 samples | 4,630 | 3,152 | 5,583 |
| Samples with front intersections | 132 | 132 | 132 |
| Net contact loss per trial, 838.2 kJ incident | 5.52–6.24 kJ | 5.28–5.56 kJ | 6.32–9.78 kJ |
| Largest positive step | 0.11749 J | 23.79367 J | 9.61828 J |

All three responses fail. Keep both experiments disabled by default. Front intersections start at 2 ms, before any rear impulse. A persistent pair counts once per sampled step. Counts describe this window only.

**Mechanical controls.** Run `cargo test --locked --profile fast -p engine-softbody --lib turning::moving::tests`. The [three controls](../crates/engine-softbody/src/explicit_contact/ccd_moving_tests.rs) exercise the extra rows in isolation.

* V8-3 sets the initial clearance from a known impulse. A point 0.25 m above a turning triangle loads a free plate at its centroid. With unit masses and impulse J = 0.25 N·s the moment requires opposite changes of J/4 in the transverse velocities. Each receiving vertex gets J/3 along the normal. Check the resulting drift, velocities and work, reversed winding, withdrawal, a short approach and an incompatible incoming velocity.
* V8-4 checks both signs of the gap, both segment extents, parallel edges and a point beyond a triangle.
* V8-5 gives two perpendicular edges two 1 kg end masses each. Their relative speed is 1 m/s and the gap permits 0.5 m/s over the step. Reduced mass is 1 kg, so the minimum closing impulse is 0.5 N·s. Each endpoint changes speed by 0.25 m/s. The four masses lose 0.375 J. Reverse an edge or translate the other beyond its reach to test ordering and a miss.

**Shared edge control.** Run `cargo test --locked --profile fast -p engine-softbody --lib ccd::normal_zone::tests`. V8-6 and V8-7 exercise the experimental fallback with zero ordinary row rounds to isolate its behavior. The sedan trials retain their ordinary rounds.

A 2 kg point meets the common diagonal of two triangles. The edge has two 1 kg endpoints. Each side approaches at 2 m/s. The edge also reverses its in-plane extension speed from −4 to +4 m/s over the force kick, so the average in-plane velocity is zero. The normal impulse is 4 N·s. A rigid projection loses 24 J of kinetic energy but erases the extension, adding 8 J of centred work. The correct frictionless response preserves extension and removes 8 J by both measures.

When two records have identical signed weights along the normal at each loaded node, identical closing demand and identical effective mass, their combined impulse is determined. The experiment divides it equally, then checks both finite faces. A different loaded node, a change in weight or a corner that cannot clear rules out this shortcut. The test reverses record order and repeats without stretch. This isolates one mechanism that can produce positive work. It does not attribute the sedan peak to duplicate records.

**Independent groups.** V8-8 adds a nine-contact chain at a distance from two spinning, extending rods. The ten rods in the chain each have mass 2 kg and speeds of ±1, ±3, ±5, ±7 and ±9 m/s towards the centre. They lose 330 J. The isolated pair loses 8 J and must keep its spin and free extension. A failure of the direct solver in the chain previously forced the pair into rigid motion too. This lost 356 J of kinetic energy while recording −320 J of centred work. The experimental response gives −338 J for both, including with reversed pair order.

V8-9 tests when separation into groups would be wrong. Two symmetric hits propel the two middle rods towards one another at 6 m/s, enough to close 3 mm in one step. With 1.953125 mm travel available the combined proposal must be rejected before any velocity, drift or impulse history changes. At 3.90625 mm they remain independent. Run both controls with `cargo test --locked --profile fast -p engine-softbody --lib normal_zone::tests::independent`. The four experimental sedan recordings were byte-identical after this change. The coupled vehicle failure remains open.

**Work on a contact group.** V8-10 checks the difference between two readings of centred contact work. For a node of mass m with incoming velocity u and free velocity f after the force kick, the reading at velocity v is ½m(v − f)·(u + v). Take a 2 kg node from 1 to 5 m/s by force, then to 3 m/s and finally to rest by contact. The readings are 0, −8 and −5 J. The second contact changes the reading by +3 J even as kinetic energy falls by 9 J. V8-8 separately verifies that the real fallback records just the 20 nodes of the chain and −330 J.

The follower replays record incoming, free, entry and exit velocities for each rigid projection before road response. The Rust trace uses the factored difference. The Python check independently subtracts the two absolute readings. **Peak gain** jumps to the worst step. The selector orders projections by signed change. A later group can contain some of the same nodes. Only the whole-step work across all three cars determines the grade.

For example, at 17 ms in V8-2 (leader 1, 100 mm), select #8. The 68 front nodes go from −101.50909 to +0.00025 J. At the rear, #3 already enters at +69.8238 J and leaves at +70.7180 J. The 16 projections change the reading by +179.30981 J in total, while the whole step adds +23.79367 J. Group readings exclude other nodes carrying the reaction. These are diagnostic values only. They do not establish which contact created the gain.

### Pressed contact

**V8-11** starts ten 2 kg rods with zero axial speed. A force step gives them free speeds of 9, 7, …, −9 m/s. The frictionless compressive solution stops all ten. Summing the free momentum on the first i rods gives the impulse across cut i as 2i(10−i) N·s. Check both sides of each cut in both row orders. Axial kinetic energy falls by 330 J. The 90 J in transverse motion must survive. Centred contact work is zero because both initial and resolved axial velocities are zero. Run `cargo test --locked --profile fast -p engine-softbody --lib pressed` from `engine/`. The separate two-pair control rejects a local +8 J gain even when a distant −8 J cancels it.

**V8-12** isolates two generated sedans approaching at 50 km/h each. Run `cargo test --locked --profile fast -p engine-softbody-authoring --test sedan_crush pileup::follower::first_compression -- --exact --nocapture`. Check all 15 steps through 7.5 ms, the last sample before the closest follower arrives. At 4 ms a 30-node rigid projection in the moving-surface trial left +0.07554 J for the step. With refined loads the step removes 374.69 J with no rigid projection. Both cars develop permanent set. The test covers initial compression, structural crossings and work. The full trial separately checks offset geometry.

**V8-13** enables `Dat::refine_pressed_contacts(true)` alongside moving surfaces. For a connected group with a closed normal constraint and excess residual, retry the existing direct normal solve from free velocities. Check the rounded result for settlement and reject gains in kinetic energy or centred work in each changed group. Recheck swept motion on the last round. This local test cannot bound the sum of all later corrections. Using the direct solve broadly (`DAT_EXACT=1`) produced 308 rear intersections and a 211.46 J peak gain in the exploratory run. Even the selective version increases both front and rear counts over V8-2. Keep the first front crossing and later work gain as separate failures.

### Sedan contact work

Run `python3 -B engine/tools/acceptance/roadmap.py V1`. The [two CPU controls](../crates/engine-softbody-authoring/tests/continuous_backs_apart.rs) use the stock kit, continuous velocity response, surface, edge and self-contact. Compare signed continuous work from launch through 0.6 s against both cars’ initial kinetic energy. Evaluate the subsequent 1 s of powered reverse separately. The timestep is 0.5 ms. The independent ledger must agree to 0.01 J. Positive work above the lab meter allowance of 0.0001 J fails the gain screen. Loss needs a separate prediction.

🔴 Historical check failed · 🟢 Withdrawal reached 6 m · ⚪ Contact loss needs a physical prediction.

| Speed per car and lateral offset | Initial energy | Continuous work before reverse | Historical loss flags | Centre distance after reverse vs 6 m |
|---|---:|---:|---:|---:|
| 100 km/h head-on | 1,124.04 kJ | −245.55 kJ | 🔴 21.84% | 🟢 9.35 m |
| 60 km/h, 0.9 m | 404.65 kJ | −60.09 kJ | 🔴 14.85% | 🔴 3.28 m |

Open `V1-3/index.html` or `V1-4/index.html` to orbit the two recorded collision meshes. Compare **Largest gain**, **Largest loss** and **First rigid zone**. At 21 ms in the offset run, individual constraints remove 54.64 J while rigid zones add 112.05 J. In the head-on case at 12.5 ms the zones remove 26.99 kJ. Resolve both directions of error. White markers locate the biggest losing row and do not attribute the zone contribution.

The meter includes self-contact. [The step reader](../tools/acceptance/impact_work.py) checks all 1,200 pre-drive samples against the ledger. It rejects a gain above 0.0001 J even when later losses hide it. Read `V1-3/work.json` and `V1-4/work.json` beside the traces. The largest head-on drop is 27.56 kJ at 12.5 ms. The offset run adds 57.41 J in one step at 21 ms. Check the largest losing constraint with `J × (pre + post + prior) / 2`, including velocity changes from earlier passes. The largest row alone cannot explain the step. Constraint and impact-zone subtotals use different floating point reductions from the work ledger. Use them for attribution only. Never charge these losses to beam deformation.

### Powered withdrawal

The stock approach currently fails the 5 mm/s settling condition at 16.6 mm/s. The measurements below document the previous procedural design.

Run `python3 -B engine/tools/acceptance/roadmap.py V1` from the checkout root. Open `V1-5/index.html` in the printed output directory. Play both trials together at quarter speed, drag to orbit or select either car. The viewer uses recorded node positions and physical faces at 20 ms intervals. The [CPU control](../crates/engine-softbody-authoring/tests/continuous_backs_apart/withdrawal.rs) checks all 0.5 ms steps. The [independent observer](../tools/acceptance/withdrawal.py) recomputes travel from masses and positions, checks the gap against the displayed geometry and integrates loaded reverse wheel torque from the full spin history.

Start two generated sedans 50 mm apart from rest, nose to nose, at 8% throttle for 1.25 s. The last 100 ms require a positive inter-car impulse every step and less than 5 mm/s longitudinal speed for each centre. This bounds axial drift to 0.5 mm during that interval. Require an initial node gap within 1 mm (twice the solver's minimum gap). Clone the whole world once. Compare full reverse with zero throttle for 0.5 s. Both outward travels and the gap must beat coast by more than 1 mm. Require positive reverse work at loaded wheels on both cars. The coast branch has the same residual throttle smoothing.

| Trial | A outward | B outward | Final gap | Contact work since fork |
|---|---:|---:|---:|---:|
| Full reverse | 446.51 mm | 446.26 mm | 885.58 mm | 🔴 +1.841 mJ |
| Coast | 6.22 mm | 6.25 mm | 6.34 mm | 🔴 +11.016 mJ |

The motion check passes. The fork gap was 0.609 mm. A longitudinal separating plane exists between **all** nodes at both ends of every step, which also separates their linear swept triangles. That proof applies only to this square-on control. Offsets need a [separate surface test](#bumper-surfaces). Self-crossings and a damaged offset pair remain open. The forks share a cloned state and matching initial replay poses. A complete state-word comparison for the release scene remains open.

The roadmap checks each branch against the lab's +0.1 mJ work limit independently of the −50.356 J preload. Investigate the small positive balance before accepting. Keep the withdrawal window distinct from the high-speed crash energy budgets.

### Bumper surfaces

Open **Bumpers** in `V1-5/index.html`. Select **Contact** and **End**. The red outlines come from testing segments of each triangle against the other triangle’s strict interior, in both directions. Toggle **Offset surface** to compare the underlying nodes with the same exterior faces at their authored offsets. At contact the 0.609 mm node gap coexists with 30 intersecting exterior face pairs. At 500 ms, full reverse has cleared the sampled crossings and coast has 38 pairs. The [reader](../tools/acceptance/withdrawal.py) recomputes the pairs from the recorded points. It ignores prior counts. This test samples every 20 ms and excludes grazing, coplanar contact and internal faces. A positive count witnesses a problem on this contact proxy. Zero gives no guarantee about intervening steps or the dense rendered mesh.

**Diagnostic.** Run `python3 -B engine/tools/acceptance/withdrawal.py --paint`. This uses the existing offset-vertex contact mode instead of projecting offsets onto each contact normal. The result is deliberately separate from the default grade. In the measured run, no recorded exterior face pair crossed, and neither withdrawal branch gained contact energy. The setup still fails because preload speed reached 14.97 mm/s against 5 mm/s and the underlying node gap was 35.32 mm. Preserve the original control. Distinguish node spacing from distance between the actual contacting surfaces before using an alternative configuration. Measure the active faces and loads at each step, including any change in offset direction as the panel turns.

**Solver check.** Run `cargo test --locked --profile fast -p engine-softbody --lib pressure` from `engine/`. For an independent point against a fixed plane, a 1.953125 N load for 0.5 ms needs exactly 1/1024 N·s of reaction to stay at rest. Both zero and twice that reaction used to fit the stopping tolerances. The CPU solver now solves these independent fixture rows analytically. It also verifies release, dissimilar masses and a shared fixed support. Sharing a moving node requires the coupled solver. Extending the same initialization to free impacts raised head-on contact loss from 10.60% to 11.48% in a trial, so the default impact path limits that change to fixed supports.

### Loaded bumpers

Open **V1-7** in the V1 run. This CPU control uses the generated sedans with continuous velocity contact, self-contact, offset vertices and sustained pressure. It keeps the same start and 8% approach command as V1-5. It forks at the **first** 200 consecutive 0.5 ms steps with both centre speeds under 5 mm/s along the road and positive inter-car impulse. Failure to settle within 3 s fails the trial. The original 1.25 s projected-offset test still runs separately with its original node limits.

The [reader](../tools/acceptance/bumper_sweep.py) checks all live triangles between cars from the recorded world vertices. Each pair needs a separating projection in the same direction at both endpoints. Every cross-pair of vertex projections varies linearly, so strict separation at both ends holds throughout that interval. A missing proof fails even if no crossing is visible. This covers linear sweeps between successive samples of the offset mesh. It does not certify intra-car folds, the renderer, or nonlinear motion between steps.

At the fork an exterior vertex or edge must come within 1 mm of the opposite skin. Two skew edges came within 0.4691 mm with the nodes 35.31 mm apart. The first settled window ended at 1,319.5 ms. Over the following half-second the two cars drove outward 448.20 and 448.17 mm against 9.97 and 9.98 mm coasting. Signed contact work since the fork was −1.322 and −0.609 mJ respectively. Even summing only positive increments gave 0.0614 and 0.0727 mJ against 0.1 mJ per branch. The gold lines mark the pair of edges that established proximity. Toggle the offsets to see the structural nodes underneath.

This verifies a low-speed configuration. V1 remains open for the original control, high-speed contact losses, self-crossings and complete fork state comparison.

### Sustained pressure and release

Open **Edges · squeeze and release** in the [lab replay](physics-lab.md#visual-specimen-bench). Run `cargo test --locked --profile fast -p engine-softbody-authoring --test host slow_pressure_and_release -- --nocapture` from `engine/` for three orientations. Both 3 kg wings are free. The applied 2 N on each leading edge must be balanced by contact, then vanish on release. The subsequent outward pulse integrates to 1.2 N·s per wing. At 2 kHz the kick precedes drift, giving a final gap of 0.5 + 2 × 0.4 × 111 × 0.5 = 44.9 mm. Replay independently integrates the prescribed pulse and checks all six positions at each of 301 samples. A 1 µm drift budget is 0.2% of the starting gap. The 5 mN reaction budget allows rounding in differencing three 1 kg node momenta at 0.5 ms. During the pull, check travel to 0.01 mm and outgoing momentum to 0.0001 N·s per wing.

Set `Dat.velocity` and `Dat.pressure` together for this CPU mode. It retains slow candidates through the numerical gap, tests residual velocity against rounding and permits a bounded coupled pressure solve on free supports. The three-mass unit test also checks stale impulses in either row order. Pressure is opt-in. Applying its gap filter to ordinary impacts made the punch stop about 0.1 mm early. Run `python3 -B tools/acceptance/withdrawal.py --pressure` with and without `--paint` to examine the sedan. Projected offsets still crossed at preload. With offset vertices the samples were clear but preload speed exceeded the 5 mm/s limit. Neither run qualifies the sedan.

## Integration controls

Use the [gallery](integration-baselines.md) for the matching CPU recordings.
Keep the short controls separate from their full-scene verdicts.

| Scene | Run from `engine/` | Independent prediction |
|---|---|---|
| B8 · both walls faced | `python3 -B tools/acceptance/cpu.py B8 --only B8-11 B8-12 B8-13 B8-14` | Preserve an uncut column and check detached units against free fall. Equal opposite hits must retain both donors. Only the heavy strike may free B’s blocks. At each deck require impact, release, 1 mm travel and the next impact on strictly increasing steps. Check the 0.1% energy budget even if event order fails. |
| B8 · brittle release | `python3 -B tools/acceptance/cpu.py B8 --only B8-15 B8-16 B8-17 B8-18` | Verify tensile separation without a position jump, then repeat the light and heavy controls with both walls faced. Use the same order and energy checks at 20 and 10 µs. |
| V6 · release under recoil | `python3 -B tools/acceptance/cpu.py V6 --only V6-40 V6-41 V6-42` | Release once on the first broken support or permanent length change over 2% for a tempered unit. Require no phantom hit in the opening and outward separation from retained glass. Grade work independently. |
| V6-34 · loaded windscreen | `python3 -B tools/acceptance/cpu.py V6 --only V6-35 V6-36` | A tip and an equal free point have the same instantaneous inverse mass before spring feedback. Reverse insertion order and miss. For a +1 to −3 m/s spring kick and inverse mass sum 11/8 per kg, zero centred work requires 16/11 N·s and leaves 0.25 mm clearance. |
| X1-4 · support and return | `python3 -B tools/acceptance/cpu.py X1 --only X1-5 X1-6 X1-7 X1-8` | Reconstruct tension and compression from bracket extension, axial speed and prior properties. Check overload and the surviving bracket. Independently test accumulated tiny impulses and angular momentum for an unequal rod under translation. |
| B8-5 to B8-7 · rebound | `python3 -B tools/acceptance/cpu.py B8 --only B8-8 B8-9 B8-10` | Free asymmetric debris preserves rotational energy and angular momentum. Compare the pressure threshold section on mirrored wedges and a flat patch. On cubes of side L, at threshold depth t the square has width a = L − 2t. Above threshold the contact area at overlap h is a² + 4a(h − t). Check both sides of the threshold. |

## Assign work now

**Delegate one named assertion at a time.** The reviewer should be able to reproduce it from the pinned revision, explain the predicted answer without running Rubble, and reject an intentionally wrong recording that still looks plausible. Give the implementer a passing control and a failing input. Keep a separate variation for review. A public parameter sweep is useful coverage but cannot double as the reserved variation.

| Evidence available | Assignment | Finish line |
|---|---|---|
| Real failing CPU measurement and passing control | Implementation in the allowed layer | Same assertion passes on the original and reserved input. The control and surrounding checks still pass. |
| Grading rules with synthetic examples or passing components only | Test author builds a small instrumented scene | Reviewer can reproduce the measurement, justify its expected range and reject a false positive from the real recording. |
| Several interacting causes, unknown thresholds or dependencies | Reviewer narrows the question first | One controlled change identifies the first incorrect transfer, event or observation. |

From the repository root with the [development prerequisites](../../CONTRIBUTING.md), run

```sh
python3 -B engine/tools/acceptance/cpu.py V6 V7
python3 -B engine/tools/acceptance/cpu.py V3 B2
python3 -B -m unittest discover -s engine/tools/acceptance
```

The [CPU runner](../tools/acceptance/cpu.py) accepts any IDs below. It checks that each selected Rust test actually ran, includes the applicable range diagnostics automatically and prints a fresh directory for logs and available replays. Exit 0 covers only those component controls. Exit 1 means a failure, including a build error or empty selection. Exit 2 means missing controls. A failure takes precedence. The last command tests the graders with invented data. It makes no physics claim.

The standard suite protects the supported range. The roadmap runner includes the known failing inputs. CI separately challenges every measurement rule with valid variations and faults. The site build checks observations on the actual CPU replay before copying the page.

### V7 · load-selected tearing comes first

Run `python3 -B engine/tools/acceptance/cpu.py V7`. Inspect **V7-sheet** before changing a material law. Its [four free impacts](lab-rupture.md#uniform-sheet) use one immutable sheet. Preserve zero sampled intersections. Use **Largest loss** and **First rigid zone** to distinguish excessive early contact loss from fallback before interpreting fracture. The 1 kg punch carries 0.18 J or 112.5 J. Assess each launch against its own work prediction. The positional check is a fixture coverage goal. Never tune the sheet to make the first link fail at a chosen location.

V7 also runs **V7-range** on the designed plug. Reconcile each impact separately and keep the recontact assertions. Neither a passing second probe nor a passing uniform coupon alone certifies tearing on an exported panel.

### Glazing and post-release contact

Both tasks use the [real contact solver](../crates/engine-softbody-authoring/tests/host/physics_lab/bench/rupture.rs). Each 0.5 kg probe arrives at 5 m/s, carrying ½mv² = 6.25 J. Preserve the +0.0001 J gain screen. Reconstruct impulse and work independently for each strike, accounting for target energy. Retain every separate work, geometry, energy and momentum assertion. **Never enlarge the energy denominator with unrelated motion.**

| Assignment | Reproduce and isolate | Stop when |
|---|---|---|
| V6 · glass | Run `cpu.py V6`. The [mounted fragment](lab-rupture.md#mounted-glazing-and-a-second-strike) passes 32 launches. Open V6-9 or V6-second for 5 or 10 g follow-up shots. Compare bare and backed contact in both centre lanes against an outer miss. Check the work of each projectile independently. | V6-41 passes nine exported pane trials. Fix V6-42 energy, then show localized visible damage with the same collision coverage. |
| V7 · second strike | Run `cpu.py V7`. Inspect the signed work trace. Count work from step 80 through 180. With the punch alone it was 0 J. At x = −110 mm and +110 mm the totals were −2.03421 and −2.92191 J. Historical markers occurred at steps 111 and 124. These are diagnostic locations, never fitting targets. | Both rim probes still hit, both later intervals pass, the combined work balance closes and the 0.6 m/s controls still pass. Keep plug separation, retained faces, passage and momentum checks. |

These investigations can run in parallel. One person should own any shared contact change and rerun **both** rows. The punch-only comparison implicates the added interactions. The meter includes the whole world. A pair-level ledger is needed before blaming a specific contact. The [wall coupon](lab-rupture.md#wall-punch-and-second-strike) has a resolved band. Its result does not establish arbitrary crack initiation in steel.

### Other independent assignments

* **Vehicle authoring** can wire V3 and V4 to one exported corner. Reuse the tested connections. Reject an invisible backup tether and a steel member with no live faces. Do not change global contact to solve an export failure.
* **Building fixtures** can extend B1 to a building and B2 through settling. Preserve the support and clearance measurements before changing fracture. Reuse the bay for B3 and then B7 and B8.
* **Recording** can add the missing measurement for one row without touching the solver. Extend the loaded V1 pair with a survivable offset strike and a complete fork comparison. Use the [existing scenario pack](v1-release.md#how-to-decide-a-row). V8 follows V1 and V2. X1 needs qualified controls from both tracks.
* **Backend integration** comes after an accepted CPU behavior. Preserve the fixture, scorer, controls, timestep and recording. A missing operation stays unsupported until the backend implements it. G1 and G2 are independent release gates.

## Scope of each executable check

The [functions](../tools/acceptance/contracts.py) grade **necessary observations**. The [small examples and counterexamples](../tools/acceptance/test_contracts.py) specify their argument shapes. Use SI units and integer solver steps unless marked. The examples supply no material constants. The third column defines the next bounded experiment. Wider scene requirements stay in the roadmap. Geometry, loading schedule, IDs and measurement windows belong to the test harness.

🟡 means a selected component control passes. 🔴 means a reproducible CPU failure. ⚪ means the CPU runner has no selected control. These colors describe test readiness only.

| ID | Existing starting point | Controlled comparison and rejection rule |
|---|---|---|
| V1 | 🔴 Excess sedan crash loss and positive withdrawal work. Loaded reverse beats coast. | Extend the [square-on control](#powered-withdrawal) to a survivable damaged pair. Both outward travels and the gap must exceed coast, both drivetrains supply work, and no intact surface swaps sides. Reject already separated starts, resets and external pulls. |
| V2 | 🔴 [Sedan peak mismatch](#axial-crush) | Use identical cars at equal opposite speeds and the same speed per car into a rigid wall. For resolved nonzero peak, set and rebound, each car must agree within 5%. Mirror an offset strike and require the loaded rail to switch. Keep near-zero references out of this relative test. |
| V3 | 🟡 Dynamic chain, unequal mounts, reflected bracket and fitting release | Grade the equal-spring control above at the 400 N and 800 N holds and after release. The direct cover–body edge is the clip. The cover–backup–body path must remain through peel. Only the last stage disconnects. Keep rest area constant. |
| V4 | 🟡 Export rejection, fragment binding and fold tracking | For 1,000 intervals from impact, measure maximum paint-only intrusion in mm against separated colliders. Enforce 70 mm peak, 30 mm from step 600, at most 400 intervals above 10 mm. Any intact crossing or unbound face fails separately. Continue checking later frames at release. |
| V5 | 🟡 [CPU curb strike](#drive-paths) | Drive a split axle after a tap and after severing only path 0. Subtract coast from hub drive torque. Path 0 transmits none. Path 1 must still drive and brake. Verify severance from connectivity. A freely spinning wheel is insufficient evidence. |
| V6 | 🟡 Mounted glass and second strike | Compare signed final positions of all five probe nodes with the original pane. Bare permits passage, backed returns the probe. Grade both contact ledgers. |
| V7 | 🔴 Uniform impact and re-strike | Require the [plain sheet controls](lab-rupture.md#uniform-sheet) in addition to the seam checks. Derive lost area from the original triangles, derive fragments from live links, and require ≥99% area, no bridges and left, gap and right probes ending on the expected sides. Balance impulse and work for each later strike. |
| V8 | ⚪ Pileup | Start with cars 0 and 1. Compare their strict state history to the isolated pair before any third contact. Positive impulses must connect all eight IDs. A later hit from a different car must add measurable set to an already damaged car. |
| B1 | 🟡 Dynamic support loss | Compare intact, infill-only and critical support cuts. Keep floor masses identical. Downward travel must exceed the undamaged control envelope before the affected floor loses support. Track the neighboring supported bay independently. |
| B2 | 🔴 [Taller wall blocks the player](#full-height-wall) | For a weak shot and two displaced strong shots, measure projectile trailing clearance, left and right player sweep clearance and remaining supported wall mass. Only the struck lane opens. Full collapse fails this local breach test. |
| B3 | 🟡 [CPU two-seat landing](#landing) | Follow the same falling mass into two receiving floors of different capacity. Both take impulse, only the weaker breaks on or after arrival. A synchronized two-site run must deliver positive impulses to two distinct seats. |
| B4 | 🟡 Brittle, ductile and reinforced members | On a fixture with independently ordered capacities, raise one common load until glazing then infill fail. The frame holds. Move a local blast from connection 0 to 1 and beyond reach. Only the exposed seat should fail. |
| B5 | 🟡 Static equilibrium and friction | From settlement through the last step before impact record every position at 60 Hz (≥301 samples). End at the first wake on impact. For this bench use 1 mm maximum displacement from the first sample, a proposed drift guard. No new break or wake until the strike. Then require wake, impulse and motion along the strike. |
| B6 | 🟢 [CPU fracture effects](#fracture-effects) | Effects on and off must produce identical strict state words through fracture. Trace each chip burst to an earlier or simultaneous contact ID within the recording. Use local step indices starting at zero. Keep inspection of lighting and cut faces separate. |
| B7 | 🟡 [CPU three-floor bay](#three-floors) | For a downward cascade record support loss, motion and impact in order for ≥3 consecutive storeys, each transfer carrying positive impulse. Compare surviving storeys after infill, partial and critical cuts. Mirroring the weakened side reverses lean. |
| B8 | 🟡 Debris range and displaced hit | Strike only A. Identify an A fragment hitting a B member that subsequently fails. Repeat beyond reach. Require changed route clearance and ≥10,000 distinct awake dynamic IDs in the same active step across two buildings of ≥5 storeys. Exclude particles and unrelated bodies. Record disjoint active IDs every step from the strike through the independently observed end of propagation, including steps with empty lists. |
| X1 | 🟡 First impulse | Match the car's contact to the lost support, the supported slab to the piece that lands, and an additional local dent to that second impulse. A stronger support must survive. |
| G1 | 🟡 CPU repeatability only | Compare every state word at each recorded step for a changing strict-mode fixture. Missing hardware, missing samples and empty histories cannot establish parity. Check normal arithmetic separately with the project's measured spread. |
| G2 | ⚪ Live timing | Check repeated, unique 60-step windows covering impact. Require each 1/60 s physics step ≤8 GPU ms, positive draw measurements separately and ≤1,000 ms elapsed per second. Fence both ends of the one-queue interval so elapsed time includes all serial physics work. Repeat across the entire qualifying run with workload and self-contact verified in Chrome. |

## How to add one test

1. **Freeze the experiment in a test-only change.** State the single player-visible failure, the mechanism, its valid range, units and source, a negative control, a second variation and the stop condition. Prefer an exact solution. For example, two parallel springs see the same travel and the smaller strength divided by stiffness releases first. The [mount test](../crates/engine-softbody-authoring/tests/host/physics_lab/transfer.rs) also predicts the surviving reaction and subsequent free motion. For a nonlinear assembly, change one cause, mirror the setup and measure event order, conserved quantities and bounded outcomes. Avoid exact fold locations and debris counts.
2. **Keep the test independent.** A maintainer owns the scene, grader, tolerances and held-out variations. Derive the prediction from inputs before running the solver. Use the [building transfer tests](../stress-oracle/crates/stress-ref/tests/transfer.rs) for a reach control. Reject at least one plausible wrong result while keeping the original pass flags. Show that a lawful perturbation still passes. For quantities near zero, document an absolute error floor from resolution or control noise before scoring. If two explanations fit the data, add a distinguishing control.
3. **Write one experiment for all backends.** Follow the [portable lab example](physics-lab.md#one-experiment-on-two-solvers). Accept a simulator factory. Supply inputs once. Observe positions, velocities, active links and other required fields after stepping. Assertions and visualization use those same observations. Extend the observation interface when necessary. A GPU adapter may perform readback and synchronization. It may never insert CPU outputs or select different targets.
4. **Record what a person needs.** Show the question, applied direction and magnitude, hold or release, measured response, independent expectation and first failing step when available. Keep the start, both sides of each break, peak and end. Use real 3D positions and IDs for every view. Show a control at the same time. Save failed runs before asserting. Store artifacts in `engine/out/`.
5. **Connect and verify.** Add the exact test to [cpu.py](../tools/acceptance/cpu.py). Attach the row grader directly to observations from the solver or a trusted extractor such as [replay.py](../tools/acceptance/replay.py). For offline diagnosis use `python3 -B engine/tools/acceptance/contracts.py ID trace.json` with the named arguments from that function. A hand-written trace can exercise the checker but cannot pass review. Run the controls and `python3 engine/tools/physics-lab/audit.py --limits`. Report other known failures separately without allowing new failures.
6. **Review against the unchanged tests.** Re-run the candidate with the approved harness and a reserved variation. Check solver settings, raw trace and work ledger. Reject test-specific solver paths, motion overrides, deleted coverage, quiet fallback, looser limits and tests that never ran. If a limit itself is wrong, submit its derivation for separate review. Retire the task once the agreed observations, controls, variation and regressions pass. Record the exact scope. Only the [release pack](v1-release.md#proving-scale) can close a roadmap row.

## Review an implementation independently

Agree on exact source paths before handing off. Pin the full commit containing the approved tests and reproduce the failure there. Have a reviewer use a clean candidate checkout with the approved commit available locally. Supply `BASE` from the assignment. Run the [scope check](../tools/acceptance/review.py) **from that trusted commit** before executing any candidate code.

```sh
# From the repository root in bash or zsh. Substitute the assigned paths.
set -o pipefail
git show "${BASE:?set BASE to the approved 40-character commit}:engine/tools/acceptance/review.py" |
  python3 -I - "$BASE" engine/crates/engine-softbody/src/explicit_contact/ccd.rs
```

Stop on any error. The check requires a nonempty change restricted to the named Rust files. Changes to a fixture, separate test file, grader, dependency or CI workflow require a separate review. Read `git diff "$BASE" HEAD` for edits to inline tests, fabricated telemetry, special cases and altered settings **inside** allowed files. The scope check cannot detect those. Use a clean, isolated build environment for untrusted code.

Rerun the assigned CPU command, the reserved variant and the audit. Compare named tests and observations against the baseline. Each CPU run saves the revision, selected rows, local change list and exact commands. Review the raw measurements even on green. For example, a lower contact loss does not count if the probe missed the rim. Confirm the unchanged launch, contact reaction, active faces and no-probe control. Use [hardware replay](physics-lab.md#visual-specimen-bench) to inspect the same run.

## What to give an implementer

> Fix **[ID and failing assertion]** on the CPU reference. Run **[command]** and preserve **[control and invariants]**. Change only **[mechanism or authoring layer]**. Return the first divergent step, physical explanation, before and after values with units, replay and regression results. Keep the approved fixture, recorder and limits unchanged. If the observation is unavailable, report the missing measurement and stop tuning. Leave GPU work to a separate assignment.

A passing program can establish only the exercised claim. No finite suite establishes photographic realism or prevents someone editing its own verifier. Independent review of the test changes and trusted reruns are part of delegation. The repository does not enforce reviewer permissions or provide secret holdouts.
