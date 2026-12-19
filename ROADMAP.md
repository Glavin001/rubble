# Rubble v1 · Destruction at scale

**Release decision · Open** · Each live demonstration must meet its quality, scale and performance targets in the same run.

[CPU scorecard](#cpu-scorecard) · [V1 minimums](#proposed-v1-minimums) · [Scale targets](#scale-targets) · [Failing tests](#failing-tests) · [Automated coverage](#automated-coverage) · [Ranked work](#above-the-line) · [Deferred work](#below-the-line) · [Reference comparisons](#what-we-use-as-a-reference) · [Test scenes](#how-to-decide-a-row) · [Evidence](#evidence-ledger-and-maintenance)

**Reference vehicle** · Stock [Vehicle Kit midsize sedan](engine/docs/handoff/vehicle-kit.md) (`kit_midsize`). The legacy procedural sedan, hand-authored sedan and NHTSA variants have separate evidence. CPU physics is the current gate. GPU parity and timing follow later.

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

The games set the quality bar. The proposed storey, building and car counts are Rubble test choices. Two buildings isolate damage transferred across a street. Three storeys expose repeated load transfer. Eight cars reuse our [existing derby workload](engine/tools/webgpu-profile/peak-gate.sh). The [project targets](AGENTS.md) already require 10,000+ active rigid bodies and **≤8 ms peak GPU physics per simulated 1/60 s**. Each demonstration runs separately at 1×. Combining all three at once is beyond v1.

**Integration baseline** · Keep the large scenes as regression controls. In parallel, isolate the vehicle corner (V1–V4) and the building bay (B1–B2). After a local fix, replay the same full scene and check that the expected event changed. Track timing from the first run so a scale limit surfaces early.

[CPU recordings and reproduction](engine/docs/integration-baselines.md) · All eight kit sedans participate. Some steps show positive contact work. Net dissipation still needs an independent prediction. The canopy stays attached in both trials. The street strike drops three decks in the second building. With both walls faced, 271 bodies move simultaneously. The finer brittle-release step still fails the energy check.

## CPU scorecard

**Start here tomorrow · P0 regression triage for V8.** From the repository root fetch production with `git fetch origin main`, then run `python3 -B engine/tools/acceptance/production_wall.py --velocity-only`. Record both SHAs and the shared kit inventory. This short opening isolates a merge blocker that also affects the pileup. Compare the first divergent impulse before attempting a full chain or changing any coefficients. Last comparison against `d5d1e62ab` on the **experimental velocity response** through step 143 showed worst positive work **4.00 → 4.80 J** and positive sum **19.12 → 20.69 J** despite less net removal. A regression screen failed. This alone establishes neither runaway energy nor the default response. Stop the investigation at a reproducible first divergence with a mechanical prediction and control, or escalate at the [workflow checkpoints](engine/docs/destruction-validation.md#cpu-workflow). Clear the blocker only after the production comparison and original scene pass.

**Delivered on stock** · Through-cut headlamps and folding, breakaway mirrors are enabled on `kit_midsize` (481 nodes, 388 faces). V3-5 checks both sides against a post at 50 km/h. Mount ratings remain provisional. **Stale** · The [469-node films and measurements](engine/docs/integration-baselines.md) predate these defaults. Refresh the export and dependent recordings before crediting any whole-car result. Keep legacy, NHTSA and opt-in runs separate.

Each ID selects the specification, evidence and next proof in [automated coverage](#automated-coverage). Run `python3 -B engine/tools/acceptance/roadmap.py ID` and inspect `results.json` plus the linked recording. The table summarizes last evidence, including historical failures pending rerun. **Default** describes availability in the intended scene. “Fixture” means only the named control demonstrates it. “Open” includes missing authoring. **U** means contact dissipation lacks an independent prediction, so the row cannot pass even if its gain screen passes. Update these rows with the applicable revision when evidence changes. Release counts remain separate.

| ID · priority | Behavior and independent check | CPU evidence | Assembly or scale | Default | Remaining blocker and next proof |
|---|---|---|---|---|---|
| V1 · P0 | Intact sweep, torque vs coast | Edge controls, press fails | Offset withdrawal failed · U | Partial | Separate binding from drivetrain damage, repeat both withdrawals |
| B1 · P0 | Support reactions, remove infill vs load path | Bay passes | Building open | Fixture | Test adjacent bay survival in export |
| V2 · P1 | Tip stop, symmetric wall vs pair | Rails pass | Pair mismatch · U | Partial | Recheck peak, set and rebound with matched launches |
| B2 · P0 | Stop vs breach, sweep player volume | Short wall passes | Tall wall blocks | Fixture | Isolate loose block crossings, repeat both lanes |
| V3 · P1 | Rated pull, mirror hit vs miss | Clip and post pass | Corner passes | Mirrors on | Verify staged releases and holdout scrape on complete car |
| B3 · P0 | Two-seat landing, impulse and storage | Landing passes | Tower open | Fixture | Reconcile reactions in building |
| B7 · P1 | Support loss before fall on three floors | Storeys pass | Full height open | Fixture | Repeat in five-storey structure with intact neighbor |
| B8 · P0 | Causal fragment transfer and awake IDs | Split passes | Street 271, finer step fails | Open | Meet masonry energy check and 10,000 active together |
| V8 · P0 | Isolated prefix, connected impulses | Velocity regression | Eight participated · U | Trial velocity | Resolve opening, repeat damage and withdrawal on stock |
| V4 · P1 | Skin owner, separation and depth | Panel passes | Full car open | Cutouts on | Check bound lamps, glass and torn surfaces after release |
| V5 · P1 | Broken shaft vs surviving torque | Split axle passes · U | Kit open | Fixture | Verify curb work and stock axle bindings |
| B4 · P1 | Section strength and fracture work | Facade passes | Assembled wall open | Fixture | Repeat localized loads on export |
| V6 · P1 | Bare passage vs retained rebound | Pane controls · U | Damage open | Partial | Bound coupled work and inspect cracks on stock |
| B5 · P1 | Rest under gravity then renewed impact | Walkway passes | Debris field open | Fixture | Verify route and wake in rubble |
| V7 · P1 | Uniform sheet, retained area and lip probes | Off-lane break · U | Panel open | Fixture | Resolve first break, repeat moved and held-out launches |
| B6 · P2 | Fresh faces, chip timing and state equality | Effects control passes | Play view open | Fixture | Verify both breach views and shadows |
| X1 · P0 | Weak vs strong supports, return impulse | Both held · U | Multi-storey open | Open | Reconcile fixed supports, demonstrate roof hit only after release |
| G1 · later | Same physical contract on three GPU targets | Individual controls | Full parity deferred | Open | Verify actual adapters on qualified scenes |
| G2 · later | Peak Chrome step and drawing headroom | CPU cannot qualify | Live timing deferred | Open | Repeat each full-scale action at 1× |

## Release board

Prioritize what changes the whole silhouette, the next impact or the player's next action. Break ties by frequency and how many scenes depend on the fix. The [review of 51 selected clips](engine/docs/demo-scenarios.md) suggests viewers follow the wind-up, a recognizable moving mass and its second impact. Use that observation to choose tests.

| Track | 🟢 Accepted | 🟡 Partial | 🔴 Failing check | ⚪ Unverified | Next decision |
|---|---:|---:|---:|---:|---|
| Vehicles | 0 | 3 | 4 | 1 | Does the eight-car pileup preserve two-car fidelity? |
| Buildings | 0 | 6 | 2 | 0 | Does cross-building damage hold at full scale? |
| Crossover | 0 | 0 | 1 | 0 | Can a car trigger support loss and take the next hit? |
| Shared release checks | 0 | 0 | 0 | 2 | Does the same behavior run at speed in Chrome? |

**0 of 19 accepted end to end.** Nine have partial evidence, seven have a failing check and three lack a qualifying verdict, including V6 pending a new oracle. These counts track release proofs. They say little about engineering effort remaining. [Passing milestones](#evidence-ledger-and-maintenance) give the narrower picture.

| Mark | Paste into Slack | How to use it |
|---|---|---|
| 🟢 | `:white_check_mark:` | All checks for this row pass in the shipping experience with linked evidence and a repeatable control. |
| 🟡 | `:large_yellow_circle:` | A narrower test, experimental rig or historical demo works. The last column names the gap. |
| 🔴 | `:red_circle:` | A named check fails. Resolve it or prove the failing input is outside the declared release range. Retain the failing test. |
| ⚪ | `:white_circle:` | No qualifying run for this combination. Existing pieces may work in isolation. |
| ⏸️ | `:double_vertical_bar:` | Below the cut. Reopen on the stated trigger. |

## Failing tests

These are last measured outcomes, including pre-mirror runs. Carry unresolved failures forward until independently regraded. Percentages alone confer no verdict.

Run `python3 -B engine/tools/acceptance/roadmap.py` from the repository root, or append row IDs. This [roadmap test](engine/docs/v1-acceptance.md#run-the-roadmap) runs fresh controls and reports missing experiments separately. The standard suite can be green while this command exits nonzero. Run the [integration audits](engine/docs/integration-baselines.md#reproduce) separately for the reduced B8 cascade, X1 failure and V8 continuation.

| Current result | Assignment |
|---|---|
| 🔴 FAIL · V1 | Stock [withdrawal](engine/docs/integration-baselines.md) fails after the 60 km/h offset crash. The head-on 100 km/h pair backs apart. Contact loss reaches 14.85% and 21.84% respectively in the earlier export. The press from rest also fails its settling check. |
| 🔴 FAIL · V2 | Stock [axial crush](engine/docs/v1-acceptance.md#axial-crush) at 50 km/h reaches 270 mm at the wall and 281 / 308 mm in the pair. Rebound, residual set and reflected launch need work. Both split-wall impulse controls and the loaded fascia probe pass. |
| 🔴 FAIL · B8 | [Masonry street](engine/docs/integration-baselines.md) reaches 271 active bodies with both walls faced. With immediate brittle release the 20 µs trial passes. At 10 µs the sequence passes but contact loses 578.74 J against 548.8 J allowed. The light control holds. The isolated 10,000-piece split passes. |
| 🔴 FAIL · B2 | [The taller wall](engine/docs/v1-acceptance.md#full-height-wall) blocks a late crossing at 2.94 s. In six of eight runs a loose block’s centre enters a second block, even on clear routes. Preserve the blocked control and test [broken joints under continued compression](engine/docs/v1-acceptance.md#compressed-joints-after-failure). |
| 🔴 FAIL · X1 | The [kit strike](engine/docs/integration-baselines.md) loads the brackets to 11.04 kN. Even the 16.47 kN control holds. No return strike. X1-9 shows the fixed supports take too much of the first impulse. In the recorded run contact adds up to 0.0099 J in a step. |
| 🔴 FAIL · V8 | The [stock pileup](engine/docs/integration-baselines.md) matches its isolated opening. Six untouched followers already change rest lengths. [V8-24 and V8-25](engine/docs/v1-acceptance.md#stock-vehicle-triage) isolate suspension loading and contact work. Step gain peaks at +3.416 J at 54.5 ms. Loss reached the historical 5% marker at 137.5 ms. |
| 🔴 FAIL · V7 | Preserve torn material and collision coverage on initially uniform sheets. An [isolated moving probe](engine/docs/v1-acceptance.md#moving-torn-edges) hits both lips in separate trials. The lab retains all sheet area. The moving punch hits retained material twice. Check step 55 and the off-lane tear. Loss needs an oracle. |
| ⚪ UNVERIFIED · V6 | [Stock glazing](engine/docs/v1-acceptance.md#exported-glazing) passes nine second-strike trials. All six side strikes lose 19.59–31.30% through contact. The old percentage verdicts are retired. Rerun the gain check and verify work independently. |
| 🟢 CPU PASS · V3 | [Front corner](engine/docs/v1-acceptance.md#cover-release) passes the exported kit pulls, scrape, latch and mirrored miss controls. Transfer to the shipping car remains open. |
| 🟢 CPU PASS · V4 | [Two-panel export](engine/docs/v1-acceptance.md#paint-after-release) preserves the paint through a partial and a complete release. Glazing, tears and the full sedan remain open. |
| 🟡 CONTROL · V5 | [Split axle](engine/docs/v1-acceptance.md#drive-paths) breaks only the struck drive path on a hard curb hit. The kit midsize sedan still needs verified bindings. |
| 🟢 CPU PASS · B1 | [Floor support](engine/docs/v1-acceptance.md#floor-bays) passes both sizes and mirrored removals. The live building check remains open. |
| 🟢 CPU PASS · B3 | [Landing](engine/docs/v1-acceptance.md#landing) passes two heights, both seats and the strong-floor control. Full building evidence remains open. |
| 🟢 CPU PASS · B5 | [Rest and renewed motion](engine/docs/v1-acceptance.md#rest-and-renewed-motion) pass a shifted ram control and a service load. Real-time sleeping remains open. |
| 🟢 CPU PASS · B7 | [Three floors](engine/docs/v1-acceptance.md#three-floors) pass single-cut propagation and mirrored lean in a small bay. Full-scale collapse remains open. |
| 🟢 CPU PASS · B4 | [Material response](engine/docs/v1-acceptance.md#materials-and-secondary-damage) matches the predicted failure order. Pressure damage follows the source. An assembled building remains open. |
| 🟢 CPU PASS · B6 | [Fracture effects](engine/docs/v1-acceptance.md#fracture-effects) follow both shear failures. The tap and miss emit nothing. Verify cut faces, shadows and the production emitter separately. |
| ⚪ MISSING · G1, G2 | Assign the missing scene or measurement in the table below before assigning a solver fix. Partial evidence stays on the release board. |

## Automated coverage

See [current failures](#failing-tests). **19 rows have executable measurement rules. 18 have selected CPU tests. Thirteen have a registered component or scene grader in the Replay column. [Diagnostic recordings](engine/docs/integration-baselines.md) for V8, B8 and X1 show the gaps before full scene grading. B1, B3, B4, B5, B6, B7, V3 and V4 have passing scene evidence. V5 has a passing axle control and an unverified work balance. B8 fails with bonded masonry. Zero have a complete automated release decision.** A row can have strong component evidence and still need a test for the player-visible outcome.

| ID | CPU tests | Replay | Valid / rejected | Next proof needed before accepting the row |
|---|---:|---|---:|---|
| V1 | 28 | Edges | 2 / 6 | The default CPU solver retains [redirected contacts](engine/docs/v1-acceptance.md#redirected-contacts) in the three-body test. The [loaded bumper test](engine/docs/v1-acceptance.md#loaded-bumpers) passes on the offset skin with pressure. Prevent [bumper crossings](engine/docs/v1-acceptance.md#bumper-surfaces) and resolve contact work in withdrawal and coast. Check each intact surface throughout the impact, including self-contact. |
| V2 | 31 | Wall | 2 / 5 | V2-30 checks the kit fascia against a hit and miss. The following rotating-surface regressions use legacy geometry. Extend [reload beyond 6.5 ms](engine/docs/v1-acceptance.md#second-bumper-contact) through peak crush, permanent set and rebound. Repeat the measured light recovery and reflected controls. |
| V3 | 8 | Corner Mounts | 2 / 8 | [Kit mirrors](engine/docs/v1-acceptance.md#cover-release) fold and detach under separate controls. Repeat the opt-in corner, loaded scrape and latch controls in the production assembly. |
| V4 | 4 | V4 Panel | 2 / 9 | Repeat the [two-panel check](engine/docs/v1-acceptance.md#paint-after-release) on the damaged sedan, including glass and torn surfaces. |
| V5 | 4 | Curb | 2 / 7 | Repeat the [curb strike](engine/docs/v1-acceptance.md#drive-paths) with verified drive paths and damaged suspension on the kit midsize sedan. |
| V6 | 46 + range + phases + second | Glazing | 2 / 8 | V6-33 keeps point contact with another spring present. In the V6-34 replay, compare the spring tip and point at 16 ms, then check the 90 ms gap. Run V6-40 through V6-42 for [two strikes](engine/docs/lab-rupture.md#mounted-glazing-and-a-second-strike) and the independent work check. V6-37 to V6-39 check the opening, exact step boundary and shared diagonal. Check localized cracks, retained material and clear openings. Preserve [intact tap timing and recoil](engine/docs/v1-acceptance.md#exported-glazing) under reversed insertion and obstacle order. |
| V7 | 25 + range + sheet | Seam | 2 / 9 | [Move the strike across unchanged stock](engine/docs/lab-rupture.md#uniform-sheet). Check contact before failure, local tearing and retained material. Repeat on the exported part. The plug isolates recontact only. |
| V8 | 26 | — | 2 / 7 | [Opening](engine/docs/v1-acceptance.md#opening-pair), rear strikes, impulse and geometry controls. The older nonzero-offset cases remain regression diagnostics. [V8-18](engine/docs/integration-baselines.md) audits the stock 300 ms chain, isolated prefix and work every step. Fix early yielding, work, subsequent damage and withdrawal. |
| B1 | 4 | Bays | 2 / 6 | [CPU bays pass](engine/docs/v1-acceptance.md#floor-bays). Repeat with the exported building and verify the same load paths at scale. |
| B2 | 33 | — | 2 / 6 | The [spatial pressure trial](engine/docs/measurements/destruction-scorecard.md#b2--spatial-pressure-in-the-276-m-breach) stops deep debris intrusion at sampled frames. B2-27 through B2-32 verify local seating and recontact. With this trial the moving player clears both 800 ms traces, but the tipped ram occupies the full-lane envelope through 486 ms. Keep the [moving player](engine/docs/v1-acceptance.md#full-height-wall) clear through the held-out breach and prove settlement. Keep the adjacent lane blocked and detached blocks from passing through one another. |
| B3 | 3 | Landing | 2 / 6 | Repeat the two-seat landing inside a building and reconcile energy accounting in the live solver. |
| B4 | 5 | Facade | 2 / 8 | Repeat the imported section and local pressure checks on the assembled facade. |
| B5 | 5 | Aftermath | 2 / 7 | Repeat [the block and walkway test](engine/docs/v1-acceptance.md#rest-and-renewed-motion) in the building with production sleep enabled. |
| B6 | 3 | Fracture Fx | 2 / 7 | Verify [chip timing and state parity](engine/docs/v1-acceptance.md#fracture-effects) on the production path. Inspect cut faces and shadows on both sides. |
| B7 | 3 | Storeys | 2 / 7 | Repeat the three-level cascade at building scale. Verify lean at play distance, survival and complete collapse. |
| B8 | 19 | — | 2 / 12 | Scale the [coupled cascade and player route](engine/docs/integration-baselines.md) from 271 active bodies to 10,000 simultaneously active bodies during collapse. |
| X1 | 10 | — | 2 / 6 | X1-4 checks for canopy return and records the support reaction. X1-2 checks a centred return strike. X1-3 checks mirrored dents, impact time and angular momentum in isolated CPU surface impacts. Extend the [centred elastic hit](engine/docs/v1-acceptance.md#rail-and-support) to the production coupling. Trace the car, support, falling slab and additional dent through both impulse ledgers. Repeat with the stronger support. |
| G1 | 1 | — | 2 / 6 | Match complete strict histories and normal-mode behavior across qualified backends. Inspect the same impacts at both scales. |
| G2 | 0 | — | 2 / 8 | Link live Chrome timing to the qualifying load and settings throughout each demonstration, including its worst step. |

**CPU tests** shows the number of named component controls selected by [cpu.py](engine/tools/acceptance/cpu.py). V1 repeats both tray relisting tests with the experimental motion envelope. V2 repeats the fascia coverage and folding tests with [experimental edge splits](engine/docs/v1-acceptance.md#second-bumper-contact). These repeats can reject a candidate even when its isolated test passes. A range run adds a known failing load case. The phases run repeats the heavier glazing probe across eight rotations and launch times. The terminal runs isolate the experimental brittle impulse and elastic contact law at 5 g and 10 g. The sheet run adds four impacts on unweakened stock. Zero means the runner has no selected control for the row. **Replay** names an independent measurement in [replay.py](engine/tools/acceptance/replay.py) or a registered [scene](engine/tools/acceptance/roadmap.py). A dash leaves that registration open. Some controls have their own replay, including [B2](engine/docs/v1-acceptance.md#full-height-wall). **Valid / rejected** counts the named primary examples and counterexamples for the [grader](engine/tools/acceptance/contracts.py). CI checks the counts and replay names against the test inventory. These examples carry no release credit.

Run `python3 -B -m unittest discover -s engine/tools/acceptance` to challenge the graders. The [fastener example](engine/docs/v1-acceptance.md#what-a-passing-test-proves) shows why one behavior needs several tests.

**Acceptance requires all applicable checks together.** Use the [ranked criteria](#above-the-line), [scene controls and limits](#how-to-decide-a-row) and [independent review](engine/docs/v1-acceptance.md#review-an-implementation-independently). Link the actual run and the held-out variation. An absent measurement, unexplained deviation or outstanding visual check keeps the row open. A missing test calls for a test author first.

## Above the line

### Parallel work and dependencies

Use rank to choose the next available task. Arrows show which evidence to combine before **integration sign-off**. Start a downstream fixture with frozen inputs as soon as the inputs exist. For example, a known failure in car separation leaves the rail, clip and floor tests independent. A passing rail test alone cannot qualify a pileup.

```mermaid
flowchart TD
  V1["1 · V1 Contact"] --> V8["9 · V8 Eight cars"]
  V2["3 · V2 Crush"] --> V8
  V3["5 · V3 Attachments"] --> V4["10 · V4 Surface fidelity"]
  V6["13 · V6 Glazing"] --> V4
  V7["15 · V7 Sheet rupture"] --> V4
  V4 --> V8
  V5["11 · V5 Wheels and drive"] --> V8
  B1["2 · B1 Support loss"] --> B7["7 · B7 Three storeys"]
  B3["6 · B3 Landing"] --> B7
  B7 --> B8["8 · B8 Two buildings"]
  B2["4 · B2 Breach"] --> B8
  B4["12 · B4 Materials"] --> B8
  B5["14 · B5 Rest and wake"] --> B8
  B2 --> B6["16 · B6 Visible fracture"]
  B1 & B3 & V1 & V2 --> X1["17 · X1 Car and building"]
  B6 & B8 & X1 & V8 --> G1["18 · G1 Same quality at scale"]
  G1 --> G2["19 · G2 Live Chrome peak"]
```

Print independent groups in rank order with `python3 -B engine/tools/acceptance/dependencies.py`. Each generated brief names its inputs and downstream users. A group is ready for integration once its own inputs are ready.

**Plan the next batch** with `python3 -B engine/tools/acceptance/queue_cpu.py --html engine/out/work.html RUN_DIR ...`. Use [disjoint run directories](engine/docs/v1-acceptance.md#parallel-cpu-checks). The board links measured failures, missing experiments, upstream dependencies and contributor briefs. Hover or focus a graph node to trace its dependencies and select it to jump to the evidence. Run independent controls with `python3 -B engine/tools/acceptance/roadmap.py --jobs 3` for a single report.

**First six assignments** can run concurrently. Give each contributor one fixture and its independent reader. V1 owns the intact contact and energy ledger, V2 the rail energy balance, V3 staged load transfer, B1 support paths, B2 swept clearance and B3 two-sided impulse. One integrator reviews the controls, registers them and reruns the affected rows together. Share the raw traces, time base, units and stable part IDs with the next team. Keep fixture-specific expectations out of solver code.

Start with the [CPU commands and replays](engine/docs/v1-acceptance.md#parallel-cpu-checks). For a failed integration, preserve the trace and isolate the first broken invariant. Do not block other branches on a film comparison. Record G1 inputs from the first run. G2 requires live production timing and remains a separate phase.

**Generate a brief** with `python3 -B engine/tools/acceptance/assignment.py V3`. Each row requires a second comparison to catch a misleading primary result. [Companion rules and examples](engine/docs/v1-acceptance.md#generate-a-contributor-brief) are tracked separately from the primary counts above.

**Assign a CPU task** using the [v1 acceptance guide](engine/docs/v1-acceptance.md). Run `python3 -B engine/tools/acceptance/roadmap.py V3` with the relevant row ID. The guide distinguishes reproducible failures, passing controls and measurements still to build.

All 19 outcomes are required. Read down the ranks to choose work, or follow V for vehicles, B for buildings, X for their interaction and G for release checks. Use the [scene pack](#how-to-decide-a-row) for controls and repeat counts.

| Rank · ID | What a player notices | Rubble evidence and gap | What turns it green |
|---|---|---|---|
| 1 · V1 | **Cars can pull apart.** A bumper passing through a door or panels swapping sides mid-fold spoils the entire crash. | 🔴 The [kit head-on pair](engine/docs/integration-baselines.md) pulls clear. Offset withdrawal fails. Check the cause before assigning it to trapping or drive damage. | Test self-contact, car pairs and rigid obstacles at every physics step. Zero crossings of intact surfaces or artificial trapping. Start a survivable withdrawal still touching, drive both clear under wheel power and orbit each wreck. |
| 2 · B1 | **Support loss changes the building.** Floating storeys and instant total collapse both destroy credibility. | 🟡 [CPU bays](engine/docs/v1-acceptance.md#floor-bays) release the loaded floor after sag and keep the neighboring bay supported. [Reference and GPU runs](engine/docs/measurements/destruction-scorecard.md) distinguish load paths. The historical load-path model matched 8/8 support-loss classes, with errors in fallen mass and timing. | An intact bay holds. Infill loss leaves the supported floor standing. Losing the critical connection produces measurable sag or lean before release. The neighboring supported bay stays up. Check support paths, fallen mass and event order. |
| 3 · V2 | **Crush starts at the hit and stays there.** A rubber nose or a hood that folds while the rails stay pristine ruins the silhouette. | 🔴 [Dent, crush-box and twist controls](engine/docs/lab-sections.md) pass on CPU. [Twin rails](engine/docs/v1-acceptance.md#axial-crush) pass the elastic and plastic controls. The car pair misses the wall envelope. | Light load recovers, heavier load leaves local set. Measure bumper, rail, wheel and cabin motion separately through peak and release. Match the symmetric wall control for crush, set and rebound. An offset hit loads the near side first. |
| 4 · B2 | **A hit opens a believable hole.** A stopped projectile, a breach and a collapsing wall are different outcomes. | 🔴 The [older threshold model](engine/docs/measurements/destruction-scorecard.md) got passage right 15/16 times, both passage and damage only 4/16. The load-path model got both 12/16. In the [CPU wall replay](engine/docs/v1-acceptance.md#full-height-wall), 24 m/s opens only the struck lane at 400 ms. Tying the lintel clears both lanes in separate strikes on the 2.64 m wall. Loose debris still blocks a 2.76 m trial. | Predict stop versus through **and** held versus holed versus collapsed for weak and strong hits. Move the hit to a second bay. Damage follows it. Sweep a player-sized probe through the visible opening and verify the adjacent wall still blocks it. |
| 5 · V3 | **Attachments change the wreck.** A cover peels off one end, a hood pivots on hinges, a mirror folds or breaks under a scrape. | 🟡 [Clip, backing and latch fixtures](engine/docs/lab-assemblies.md) work. [Kit cover](engine/docs/v1-acceptance.md#cover-release) clips peel in stages. A local sheet tear still loses a collision face. [Kit trials](engine/docs/handoff/vehicle-kit.md) and [bumper experiments](engine/docs/handoff/offset-7371-trials.md) cover selected assemblies. | Export a corner with cover, reinforcement, lamp and mounts. Retain on a tap, release the loaded clips first on a peel, transfer load to backups, then detach under overload. Check mirror and latch separately. Fastener release alone loses zero sheet area. |
| 6 · B3 | **A slab carries weight into its next hit.** Instant confetti and a whole tower bouncing as one brick both miss the payoff. | 🟡 [Skybridge and tower takes](engine/docs/demo-scenarios.md) show hanging and leaning. The tower landed in one long piece. [The two-seat CPU test](engine/docs/v1-acceptance.md#landing) measures the impulse on each side. | Track one connected span through fall, contact and a new break on landing. A weak floor below fails where struck, a stronger control holds. Two simultaneous impacts at separate sites must both register. Account for mass and impulse. |
| 7 · B7 | **Collapse progresses storey by storey.** A hanging floor can pull the next one down. A building can lean and fall as its supports fail. | 🟡 [Frame, tower and apartment takes](engine/docs/demo-scenarios.md) show partial collapse and toppling. The [small bay](engine/docs/v1-acceptance.md#three-floors) passes the load sequence. One apartment outcome changed with timestep. | At 60 Hz, compare infill loss, partial support loss and loss of critical supports on the same building. Show localized survival, progressive failure across ≥3 storeys and complete collapse in the respective runs. Mirror the weakened side and verify the lean follows the support loss. |
| 8 · B8 | **One building damages another.** A falling section crosses the street, breaks into the next building and changes a route. | 🔴 The [street strike](engine/docs/integration-baselines.md) triggers three deck failures in B. Reinforcement prevents the cascade. The 79-body run passes the rebound check only at 10 µs. The two-sided 271-body trial fails release order and loss at 20 µs. | Strike only A. Trace one of its falling sections into B, then a new structural failure in B. Move B outside the fall path and it must hold. Verify usable routes, unaffected supports and the [active-body count](#proving-scale). |
| 9 · V8 | **A pileup preserves individual damage.** A car already crumpled by the first impact takes a second hit from another direction. | 🔴 The [kit chain](engine/docs/integration-baselines.md) matches its isolated opening. All eight participate by 261.5 ms. No sampled crossings. Contact removes 7.23% by 300 ms and adds energy on 25 steps above tolerance. | All eight cars exchange physical contact in one connected sequence. Compare the opening pair with their isolated control until the next car arrives. Trace later permanent damage to a new contact. Check every vehicle for intact crossings and artificial binding. |
| 10 · V4 | **The surface follows the structure.** A shiny rigid grille ahead of the crushed nose reads as a miss even if the beams are correct. | 🟡 [Checked panel export](engine/docs/lab-sections.md#checked-detachable-panel-export) rejects 18 invalid mutations. Coverage of all generated assemblies and production skin remains open. | Fail export for a required collider with zero faces, uncovered exposed members or wrong fragment binding. Overlay live faces, part IDs and paint on the same frames. No floating trim, stretched bridges, flicker or disappearing intact panels. Enforce the paint limits below. |
| 11 · V5 | **The stance and steering tell the story.** A wheel inside a door or a car still steering through a broken link gives the game away. | 🟡 [Wheel and suspension controls](engine/docs/physics-lab-checklist.md) cover rolling, tread and shocks. [CPU shaft breaks](engine/docs/v1-acceptance.md#drive-paths) disable the affected motor. Damaged corners need integration. | Compare a curb tap with an offset wheel strike. Track hub travel, tyre contact, ground clearance and surviving torque paths. A disabled corner must have a recorded mechanical cause. Verify remaining drive and braking on a recoverable hit. |
| 12 · B4 | **Material and connections matter.** Glass, infill and reinforced framing should leave different silhouettes under the same hit. | 🟡 [Fracture assets and bond tests](engine/crates/engine-fracture/tests/host/) and [blast and support reactions](engine/docs/destruction-reactions.md) exist. [Imported CPU sections](engine/docs/v1-acceptance.md#materials-and-secondary-damage) match predicted failure steps. | Check mass, bonds, anchors and collision after import. A calibrated hit breaks glazing before infill and leaves the frame. A local blast near a connection changes support there. Move the source and repeat. A distant control stays intact. |
| 13 · V6 | **Glass cracks locally and behaves differently by construction.** An intact-looking pane must still obstruct a second hit. | ⚪ V6-34 passes all 12 intact trials. At 100 km/h, V6-41 opens both side panes after 3.5–4 ms and keeps the windscreen in contact. V6-42 previously failed energy checks. Loss is unverified. The stock CPU kit passes all six V6-10 elastic point taps and V6-22 paired recoil. [Mounted glass](engine/docs/lab-rupture.md#mounted-glazing-and-a-second-strike) passes both probe masses. An independent point gets through the bare opening and rebounds from the retained fragment. | Compare retained windscreen and releasing side pane under matched strikes. Verify local whitening, clear undamaged regions and a second probe blocked or admitted by the surviving geometry. |
| 14 · B5 | **Rubble comes to rest and stays usable.** Sliding foundations, jittering floors or invisible walls spoil the aftermath. | 🟡 [Recorded collapses](engine/docs/demo-scenarios.md) reach the ground. A [small CPU scene](engine/docs/v1-acceptance.md#rest-and-renewed-motion) verifies rest, renewed motion, clearance and load. Repeat across the full collapse. | After settling, track supported fragments for 5 s. No unforced wake-ups, new breaks or visible drift. Sweep the route, stand a load on a surviving slab and hit a resting fragment again. It must wake and collide. |
| 15 · V7 | **The load selects where ordinary panels tear.** A dent can persist without tearing. A local overload can open a tear and leave hittable edges. | 🔴 [Uniform stock](engine/docs/lab-rupture.md#uniform-sheet) retains 100% of the material in the CPU lab. Both hard shots initiate 115 mm from the strike against a 100 mm limit. In V7-19 the elastic trial moves the first break to 30 mm from the strike. Recheck V7-21 through the next contact with a work prediction. | Keep stock independent of the hit. Require light, overload, moved and withheld strikes. Retain ≥99% of rest and collision area, no bridges or crossings, both lips hittable and actual openings passable. Repeat on an exported panel with unchanged physics across visual densities. A seam, plug or clip release cannot substitute. |
| 16 · B6 | **Fracture is legible from play distance.** Fresh interior surfaces, shadows and a short burst of chips reveal depth and contact. | 🟡 [Lab takes](engine/docs/demo-scenarios.md) have impact effects. The historical destruction page had flatter shading and fewer cues. | In Chrome, inspect the breach from both sides. No see-through cut faces or detached shadows. Chips and dust start at recorded impacts. With effects off the same debris, surviving supports and route remain, with identical physics. |
| 17 · X1 | **Vehicles can trigger structural failure.** A damaged support gives way and a falling floor strikes the car. | 🔴 The [kit canopy](engine/docs/integration-baselines.md) stays up in both runs. Check the support impulse path. Rigid multi-storey integration remains open. | Choose a vulnerable bay with a documented load path. Record car crush, loss of support, collapse above and a second dent from falling material. Repeat with a stronger support. No scripted breaks, tunnelling or double-counted impulse. |
| 18 · G1 | **Quality holds at scale.** Players can follow the same deformation and breakage in a crowd or across a street. | ⚪ [CPU checks](engine/docs/physics-lab-checklist.md) and [GPU fracture replay](engine/tools/destruction-matrix/run.sh) cover parts of the problem. | Apply the same physical limits, strict parity where required and [reference review](#what-we-use-as-a-reference) to isolated and large scenes. Check normal Chrome settings and inspect each disputed impact in slow motion. |
| 19 · G2 | **Every collision plays in real time.** A pause at peak destruction hides the most important moment. | ⚪ The [Chrome gate](engine/tools/webgpu-profile/peak-gate.sh) has derby rows. It lacks a qualifying multi-building collapse. | For every [release scene](#scale-targets), sustain 1× with ≤8 ms peak GPU physics per simulated 1/60 s across repeated runs. Verify the required load during impact and report drawing separately. |

---

**✂️ V1 CUT LINE · Everything above must pass.**

G1 and G2 apply to every scene, starting with its first recording. Their position reflects final sign-off order. A fast demo that omits damage and a detailed slow-motion replay each leave release open.

## Below the line

| Rank · ID | Deferred depth | Promote when |
|---|---|---|
| 20 · D1 | ⏸️ Arbitrary subcell crack paths, calibrated perforation speeds by steel grade and fracture-energy convergence across many resolutions | Promote a more general method if the bounded V7 cases require it. Local tearing of plain stock without a hand-placed path already blocks v1. |
| 21 · D2 | ⏸️ District-wide simultaneous destruction, 20–50 vehicle pileups or the full pileup and multiple collapsing towers combined | Expand when a level requires it. Multi-storey collapse, damage between buildings, the eight-car collision and vehicle-triggered collapse already block v1. |
| 22 · D3 | ⏸️ Per-grade steel rate curves, thread preload, weld nugget failure, individual glass shards and exact tyre carcass models | A simpler connection or material fails to predict which part releases, when it releases or where it lands. |
| 23 · D4 | ⏸️ Higher solver rates, exhaustive mesh refinement and broad sweeps across unusual mass ratios | A convergence check shows a visible change or an in-range invariant fails. Keep small independent checks and current failures in view. |
| 24 · D5 | ⏸️ Exact OEM crash replication, matching a specific film frame, instrument-grade occupant or structural safety predictions | A calibrated twin becomes a product goal and matching geometry, inputs and measured channels exist. |
| 25 · D6 | ⏸️ Volumetric dust, detailed smoke transport, microscopic spall, elaborate paint and lighting effects | Players still cannot read the impact after geometry, shadows, timing and ordinary debris cues pass. |

A failure inside a promised scene always moves above the line. Promote the smallest missing behavior that fixes it. For example, a bumper hanging from its last clip changes the next collision, so V3 stays above. Measuring the preload of every bolt can wait while the release order and load transfer hold. A known seam is useful for testing material retention. Keep the [predefined square punch](engine/docs/lab-rupture.md#wall-punch-and-second-strike) out of claims about spontaneous holes in uniform steel.

## What we use as a reference

| Player question | Physical reference | Game baseline | Where Rubble stands |
|---|---|---|---|
| Can two cars hit and separate? | Intact sheets resist crossing. Bent parts can hook mechanically. | BeamNG documents [node contact and anti-clip forces](https://documentation.beamng.com/modding/vehicle/sections/nodes/) and [collision triangles](https://documentation.beamng.com/modding/vehicle/sections/triangles/). | 🔴 The sampled sheet check passes. Sedan contact work exceeds budget and powered withdrawal from contact remains unverified. |
| Why is one end of the bumper still attached? | A mount can release while the panel remains intact. Look at the [NHTSA 7371 test setup](https://www.nhtsa.gov/sites/nhtsa.gov/files/smalloverlapobliquetestmatrix9-10-13.pdf) and [our paired observations](engine/docs/handoff/offset-7371-trials.md). Film alone cannot identify a failed clip. | BeamNG [breakable beams and groups](https://documentation.beamng.com/modding/vehicle/sections/beams/) support individual or linked failures. [Flexbodies](https://documentation.beamng.com/modding/vehicle/sections/flexbodies/) follow deformation and can switch materials on damage. | 🟡 V2–V4 have component evidence. The aim is to tell a released mount from a torn sheet, including on re-impact (V7). |
| Why did this floor hang, then drop? | [NIST column-removal experiments](https://www.nist.gov/publications/performance-steel-moment-connections-under-column-removal-scenario-i-experiments) measure how beams and connections carry load after support loss. | Embark describes partial attachment, leaning walls and new routes in [THE FINALS](https://www.reachthefinals.com/patchnotes/a-new-chapter). | 🟡 B1–B2 have examples and a numerical reference. The supported control and the new route still need a joint verdict. |
| Can I use the wreckage or set off another collapse? | A falling or propelled member carries momentum. Its next contact depends on what remains in its path. | THE FINALS describes [chain reactions](https://www.reachthefinals.com/patchnotes/a-new-chapter) and [blast waves](https://www.reachthefinals.com/patchnotes/12-00). | 🟡 B3–B6 need repeatable second impacts, playable debris and readable fractures on the shipping page. 🔴 X1 shows secondary vehicle damage with excessive contact losses. |

**G1 comparison.** Before tuning, pin representative gameplay clips and timestamps for each experience. Match vehicle class, impact direction and approximate speed, or building construction, damaged support and camera distance. List mismatches and mark obscured behavior unknown. Compare clean views at 1× and ¼×, then verify causes in Rubble's logs.

- **BeamNG** — Compare permanent crush, staged release, wheel displacement, separation and how a second hit changes the wreck. Inspect the first pair again inside V8.
- **THE FINALS** — Compare hanging floors, progressive failure, secondary damage and routes through the wreckage. Verify B7–B8 preserve those cues across storeys and buildings.

For each applicable cue record **met, exceeded, missing or inconclusive** with paired timestamps and the corresponding physical check. Missing or inconclusive required cues keep G1 open. Select another comparable view when needed. Exact fold shapes, frame timing and competitor implementation details are outside this comparison. No matched quality verdict has been established yet.

### Contact decision for V1

Use **continuous collision detection and a complete collision surface**. In [Vehicle Lab](engine/crates/engine-webgpu/vehicle-lab.html), the “own-travel anti-clip boxes” setting widens the search for possible contacts. It does not resolve them. The separate continuous option is experimental. BeamNG's documented anti-clip forces influence which side of a triangle a node ends up on.

1. Check coverage through export and import, including exposed steel, seams, detached parts and collision-enabled nodes that own no faces. Record the intended contact representation for internal links and wheels. Adding a triangle count alone misses gaps.
2. Sweep node–face and edge–edge pairs over each step, including self-contact. Test time of impact against moving rigid obstacles. Stop inward relative motion at contact. Account for each impulse. Keep fracture forward-only. No extra cushion, crash damping, rewind or push-out after crossing.
3. Compare the live collision topology against the visible skin at first contact, maximum crush and withdrawal. A shallow numerical overlap, a side change through an intact face and a paint-only overlap are three different findings. A torn opening needs probes on both surviving sides.

## How to decide a row

**Freeze the inputs before tuning.** Record the scene, asset digest, solver, timestep, expected outcome, units, tolerance, independent source and a held-out variation. The following scenes are the proposed minimum. Existing fixtures are starting points. Full automation of this pack is still open.

| Pack | Runs and controls | Save for inspection |
|---|---|---|
| V · [Vehicle Kit midsize sedan](engine/docs/handoff/vehicle-kit.md) | Light and severe frontal wall, 50 km/h 15° offset into a stationary car, side strike, glancing post, roof load, repeat hit and a separate recoverable touching pair. Mirror the corner and hold out one angle. Use eight jittered runs per crash. | Both cars' speeds, live crossings by step and part, contact work, peak and residual crush, releases, wheel torque and gap before and after throttle. Report the worst run. Label kit experiments separately. |
| B · [building takes](engine/docs/demo-scenarios.md) | Use the same bay for no hit, infill, support and displaced-hit controls. Add a hanging span, a toppling frame and a second impact. Start with `lab_house_threshold`, `wy_frame10_ball`, `sb_skybridge` and `topple_detonate`. | Support graph, first broken bond, connected and fallen mass, impact order, resting displacement and route clearance. Compare passage and damage separately against the [scorecard](engine/docs/measurements/destruction-scorecard.md). Record the exact solver used. |
| X · vehicle and building | Drive the kit midsize sedan into the vulnerable bay, then repeat with the stronger support. Document the supported load and expected capacity for each. | Match the vehicle and building contact logs. Show loss of support, which piece fell, when it struck and the resulting dent. |
| G · same scenes | Replay identical states at 1× and ¼× from a fixed wide view and a contact close-up. Check the final wreck in orbit. For timing, run live release builds in Chrome with self-collision enabled. | Save a clean view and a synchronized overlay. Record device, settings, active counts, worst step, p99, drawing cost and simulated time per wall second. Add missing scenes to the peak harness before sign-off. |

### Proving scale

| Check | Evidence to save from the live scene | Disqualifying shortcut |
|---|---|---|
| B7 · vertical progression | For each of three successive storeys, report first support loss, motion and impact steps. Trace the connection or contact that carried the load to the next storey. | Independently triggering breaks on multiple floors. |
| B8 · cross-building spread | Record source fragment, contact step and receiving member failure. Keep B outside the initial strike. Repeat with the same inputs and B beyond reach. Report route probes before and after. | Firing separately at both buildings, or counting a decorative chip as structural failure. |
| B8 · active scale | During the interacting collapse, count distinct awake dynamic rigid bodies advanced by the solver per step. Log the peak, steps at ≥10,000, contact counts and active counts by building. Each compound counts once. | Adding up bodies across time, counting sleeping stock, bonded chunks in one body, particles or unrelated filler. |
| V8 · pileup | Log car IDs and impulses by step. All eight must belong to one connected impact sequence. Compare the first pair through the last step before a third car interacts. Inspect a later contact and its additional permanent damage. | Independent pairs, rigid stand-ins, distant parked vehicles or reduced contact quality. |

**Time the qualifying action.** Repeat live runs on a named device and release build. Use eight jittered runs for vehicle impacts. Include first contact, cascading failure, peak activity and settling. Keep loading separate and ensure warm-up never skips the first impact. Report the worst step over all runs, the step with the most active bodies and any missed budget separately. For each run, link count, quality and timing evidence by run ID. Instrumented replays help explain events. A timing run must still demonstrate the same workload and outcomes.

Start from [`derby8-gen`](engine/tools/webgpu-profile/peak-gate.sh) and the [city scenario builder](engine/crates/engine-world/src/city.rs). Verify actual settings and event coverage. The derby harness selects eight cars. The city’s `war` scenario fires independent shots. Both need additional evidence to qualify. Keep the [project's larger performance matrix](AGENTS.md) running as a regression check beyond these minimum demonstrations.

### Limits inherited from the [accuracy rules](.cursor/skills/deciding-tradeoffs/SKILL.md) and [project rules](AGENTS.md)

- Balance momentum including external impulses. No created energy. Report signed contact work separately from structural work on every crash. Use the [scenario work balance](engine/docs/destruction-validation.md#cpu-workflow). Preserve independent local limits.
- Check crush, set and rebound within 5% of the physical reference or the documented eight-run spread. Apply the wall equivalent only to matched symmetric head-on impacts.
- Paint-only ceilings with separated colliders are 7 cm during impact, 3 cm from 0.3 s and at most 0.2 s over 1 cm. Ratchet down after fixes. No intact crossing gets a paint allowance.
- Use the same 2 kHz vehicle physics and contact quality when timing. Report shipping and full surface-contact configurations separately. Include self-collision in both. A large sleeping scene cannot qualify the active-body case.

**Readability check.** Before showing the overlay, have a reviewer identify the hit side, what stayed attached and what caused the next motion. Compare each answer with the event log. A disagreement needs a timestamp and a second angle. Turn repeatable discrepancies into a regression at the lowest layer that can detect them. A good-looking replay cannot clear a failed measurement.

**Stopping rule.** When the row passes its controls, held-out case and visible check, stop tuning. If the next change cannot distinguish two causes, save the failed hypothesis and add the missing measurement. Use [the decision record](engine/docs/destruction-validation.md#leave-a-decision-others-can-reuse). A bounded experiment can finish while its release row remains open.

## Evidence ledger and maintenance

**2026-12-17 · local CPU and tooling** · Fracture and take checker at `1eef5ed20`, structural suites at `52a85ac0d`, Physics Lab and [row controls](engine/docs/v1-acceptance.md) at `ffbf6a72f`.

| Verified slice | Result | Limit of the claim |
|---|---|---|
| [Fracture host tests](engine/crates/engine-fracture/tests/host/) | 🟢 44 passed with real Git LFS assets | Import, geometry, bonds and fixture checks |
| [Structural reference](engine/stress-oracle/crates/stress-ref/tests/) | 🟢 45 passed across analytic benchmarks, conservation, principles, failure laws, skybridge, topple and transfer | CPU reference behavior |
| [Take checker](engine/crates/engine-webgpu/takes/check.test.mjs) | 🟢 6 passed | Recording checks using test data |
| [Physics Lab audit](engine/tools/physics-lab/audit.py) | 🟢 211 standard tests passed, 5 ignored. Replay repeated 60 experiments with 558 checks | CPU fixtures. Count the replay once |
| [Range diagnostics](engine/docs/lab-rupture.md) | 🔴 Original glazing −0.48005 J. See the updated result below. Left and right later intervals −2.03421 J and −2.92191 J against the historical −0.3125 J marker | Punch alone measured 0 J over that interval. Identify the contributing contact pairs |

**2026-12-18 · CPU updates.** Glazing work at 10 g is now −0.10865 J with the scoped elastic response. The other 58 standard recordings match the earlier run. The [recoil](engine/docs/v1-acceptance.md#compressed-joints-after-failure) and [two-building](engine/docs/v1-acceptance.md#materials-and-secondary-damage) controls pass at component scale.

Reproduce from the repository root with the [development prerequisites](CONTRIBUTING.md), hydrated fracture assets and the pinned Node version. The final command currently exits nonzero for rim recontact and the separate [uniform sheet diagnostic](engine/docs/lab-rupture.md#uniform-sheet).

```sh
nvm use
node --test engine/crates/engine-webgpu/takes/check.test.mjs
(cd engine && cargo test --locked --profile fast -p engine-fracture --test host)
(cd engine && cargo test --manifest-path stress-oracle/Cargo.toml -p stress-ref --test skybridge --test topple --test failure_laws --test conservation --test principles --test analytic_benchmarks --test transfer)
python3 engine/tools/physics-lab/audit.py --limits
```

**Update in the same PR as the evidence.** Keep row IDs stable. Change the mark, link the test or dated result, record the revision and remaining gap, then recount the board. Reopen a row when its relevant asset, solver or control changes. Keep generated captures local. For full lab detail use [the 21 capability checks](engine/docs/physics-lab-checklist.md).

| Roadmap | Lab IDs |
|---|---|
| V1, V5 · contact and mobility | 14–16, 18 |
| V2 · deformation and recovery | 01–07, 16 |
| V3 · connections | 03, 08–10 |
| V4, V6, V7 · surfaces and fragments | 11, 13, 17, 19–20 |
| V8 · vehicle checks applied at scale | 01–11, 13–20 |
| G1 · production equivalence | 21 |
| D1 · general fracture | 12 |
