# Vehicle destruction capability checklist

**Pre-mirror CPU evidence · 2026-12-19** · [Current defaults and open work predictions](../../ROADMAP.md#cpu-scorecard) · [Replay and repeat the trials](integration-baselines.md)

| Outcome | Evidence | Blocker |
|---|---|---|
| Pair at 50 km/h each | Reproduces the opening of the pileup | Positive step work and 13.70% contact loss |
| Eight cars | All eight exchange impulses, three identical histories | Positive step work and 7.23% loss |
| Pier and canopy | Both strengths receive load | Neither releases, so the return strike is missing |

Use the [v1 roadmap](../../ROADMAP.md) to rank work across vehicles and buildings.
The marks here describe individual physics checks. A passing mechanism can still
have an open release row until the exported, rendered assembly passes in Chrome.

**CPU review • 2026-12-18 • strut CCD.** Start with the [operating guide](destruction-validation.md) and [comparison table](#comparison-with-reality-and-beamng). The standard fixtures support limited assembly work. Three diagnostics fail, including unscored sheet impact. Neither production parity nor a complete vehicle is certified.

The [roadmap test](v1-acceptance.md#run-the-roadmap) also checks actual sedan collisions and an intact sheet before it tears. The release checks include failures outside the standard fixture audit.

## Evidence and reproduction

Use the [current CPU workflow](destruction-validation.md#cpu-workflow) and [scorecard](../../ROADMAP.md#cpu-scorecard) for grading. The figures below are historical. The range audit exits 1 for failed checks and 2 if only unverified impact loss remains. A passing component does not qualify the whole interaction.

From the checkout root, run [the audit](../tools/physics-lab/audit.py) with Python 3 and the regular Rust toolchain. It saves the revision, working tree status, logs, replay and JSON under a fresh `engine/out/lab-audit-*/` directory. Keep these generated files out of Git.

```sh
python3 engine/tools/physics-lab/audit.py
# Also run all range diagnostics. A failing diagnostic returns nonzero.
python3 engine/tools/physics-lab/audit.py --limits
```

For just the standard selection, [check.sh](../tools/physics-lab/check.sh) writes no replays. The earlier audit repeated one matrix test to [record](physics-lab.md#visual-specimen-bench) **60 experiments with 558 passing checks**. These are nested assertions. Do not add them or the repeat to the test totals. Recompute counts and update this snapshot when a claim changes.

The [independent replay checks](../tools/acceptance/replay.py) remeasure edge contact, [sustained pressure and release](v1-acceptance.md#sustained-pressure-and-release), dent recovery, load sharing, glazing and seam integrity from positions and topology. They also test altered copies with the original pass flags. The [unequal mount test](../crates/engine-softbody-authoring/tests/host/physics_lab/transfer.rs) follows the load through both releases and a free flight. The [three-mass chain](v1-acceptance.md#worked-example--a-dynamic-assembly-with-an-exact-answer) adds an exact change in load path and separate impulse and energy checks.

**Historical standard run · 211 test executions passed, zero failed, five ignored**. The three impact tests each run under two response modes. The three range diagnostics are separate from the standard selection. Ignored tests include two generated hood pulls, two CSV exports and a sedan chord diagnostic. Other suites are outside this selection. No GPU run or current production asset certification is implied.

| CPU selection | Passed | Failed | Ignored |
|---|---:|---:|---:|
| [Small invariants](../crates/engine-softbody-authoring/tests/host/invariants_small.rs), [lab](../crates/engine-softbody-authoring/tests/host/physics_lab.rs), damper release and [authoring lint](../crates/engine-softbody-authoring/tests/host/vehicle_lint.rs) | 78 | 0 | 0 |
| [Engine mechanisms](../crates/engine-softbody/tests/host/), including JBeam, suspension and friction | 56 | 0 | 0 |
| [Contact unit tests](../crates/engine-softbody/src/explicit_contact/) including sweeps and impulse controls | 21 | 0 | 0 |
| [Continuous points](../crates/engine-softbody/tests/continuous_points.rs), [rupture](../crates/engine-softbody/tests/hood_rupture.rs), [tension](../crates/engine-softbody/tests/jbeam_tension.rs), [tab groups](../crates/engine-softbody/tests/release_tab_group.rs) | 27 | 0 | 2 |
| [Crush law](../crates/engine-softbody-lab/tests/beam_yield_law.rs) and [section response](../crates/engine-softbody-lab/tests/section_beam_law.rs) | 16 | 0 | 3 |
| [Elastic bars](../crates/engine-softbody-authoring/tests/contact_known_solutions.rs), including axial rods, default then velocity response | 6 | 0 | 0 |

**Elastic impact.** In the baseline recorded at `13135bba2`, three impact executions failed. Both response modes now pass the original checks and additional independent predictions. At 5 m/s per bar the braced pair arrives with 550 J. Both modes now report zero unresolved events. [Impact details, predictions and accounting](lab-impact.md).

| Braced pair | Integrator energy retained | Rebound / arrival | Signed continuous work |
|---|---:|---:|---:|
| Earlier default | 99.81% | 40.36% | −37.26 J |
| Earlier velocity | 19.49% | 15.49% | −442.50 J |
| Current default and velocity | 99.72% | 91.2% | magnitude <0.001 J |

The axial rods return within 3% of the ideal prediction. The braced lattice differs by 8.8% from ideal and about 2.2% from its independent discrete prediction. Keep those comparisons separate.

**Limits outside the standard run.** The [10 g glazing probe](lab-rupture.md#contact-mass-and-clearance) now passes with the scoped glass response. The [fast second rim strike](lab-rupture.md#wall-punch-and-second-strike) records −2.034 J on the left and −2.922 J on the right in its later interval against a historical −0.3125 J marker. Exact-vertex grazing and immovable corners also need work. A [short steel coupon](lab-materials.md) is unsuitable for free motion at this timestep. Its measured flow check uses prescribed travel. The separate [free recovery check](physics-lab.md#free-recovery-and-permanent-set) includes a damped carriage. Neither a synthetic rating nor a passing test on a single joint validates a production material.

## Minimum scope for credible vehicle destruction

🟢 means a current CPU test supports the **specific use** in that row. 🟡 means the narrower behavior passed but the stated extension is open. 🔴 means a measured failure. ⚪ means insufficient evidence in this audit, including opt-in tests. Read priority per dependency. P0 blocks the named claim. P1 is needed before claiming broader vehicle coverage. A passing proxy establishes implementation behavior for its inputs. Physical material and joint ratings still require independent data.

| ID | Capability and owner | Last evidence at this scope | What unlocks the next use |
|---|---|---|---|
| 01 P0 | Elasticity, damping, wave propagation · engine | 🟢 Frequency, decay, pulse speed and modal decay match the discrete model | Compose springs and dampers within the tested stability range. Recheck the aggregate stiffness to mass ratio after assembly |
| 02 P0 | Yield, permanent set, springback and work · engine | 🟢 Strip, reload, subdivision, free two-mass motion and eight automatic recovery cases pass | Use for controlled axial tests. Preserve yield force and work on subdivision |
| 03 P0 | One-way supports, tension ties, stops, preload · engine | 🟢 Push-only, slack take-up, extension limit, asymmetric rates and damper release pass | Use for seals, tethers and bearing stops. Verify zero hidden restraint after release |
| 04 P0 | Member crush and densification · engine + authoring | 🟢 [Crush box](lab-sections.md) passes axial and tilted strokes, subdivision, 180 J loop and reload | [Advanced cells](../crates/engine-softbody/src/explicit_crush.rs) still reject GPU upload |
| 05 P0 | Bending, shear, torsion and instability · engine + authoring | 🟢 [Supported truss, panel shear and tube twist](lab-sections.md) meet independent calculations. Column instability bracketed | Check local shell buckling against measured sections |
| 06 P0 | Local dent and permanent fold · authoring + engine | 🟢 [Free punch](lab-sections.md#contact-driven-localized-fold) localizes permanent set in the struck valley. Light, offset and reverse cases pass | Qualify dent profiles in a continuous sheet against measurements |
| 07 P0 | Material-specific response · authoring | 🟡 [Axial materials](lab-materials.md) include measured steel flow, nominal aluminium and synthetic plastic, foam and rubber. Geometry and stability controls pass | Obtain dynamic curves and fracture work. Verify a stable free representation |
| 08 P0 | Independent connections and load redistribution · engine | 🟢 [Four-site bracket](lab-assemblies.md) releases tabs, redistributes load to two backups, unloads and releases completely. Reflected and split variants pass | Check physical ratings in a generated corner |
| 09 P0 | Fastener direction and sheet pull-through · authoring + engine | 🟡 [Directional coupons](lab-assemblies.md) distinguish sheet and hardware failure in tension, shear, peel and mixed loading. Splitting preserves capacity | Calibrate specific weld, adhesive, bolt, clip and rivet laws |
| 10 P0 | Pins, latches, rails, breakable couplers · engine + authoring | 🟢 [Free closure](lab-assemblies.md) transfers load through latch, seal and stop. The latch stays released on return. Hinges fail sequentially | Integrate a distributed door skin, inner structure and glass |
| 11 P0 | Local tear and collision-face ownership · engine + authoring | 🔴 [Uniform sheet](lab-rupture.md#uniform-sheet) retains 100% of material area through replacement sectors. Both overloads first break 115 mm from the strike, outside the 100 mm coverage limit. [Authored seam](lab-rupture.md) retains 99.33% of original area, blocks both lip probes and admits the centre probe. Fitting release retains all faces. The [square punch](lab-rupture.md#wall-punch-and-second-strike) retains 99.52% of the original sheet and collision area | Verify contact and local rupture on unweakened stock and an exported panel |
| 12 P1 | Fracture energy and resolution · engine + authoring | ⚪ No qualification for arbitrary tear paths | Pull a notched strip at two resolutions and orientations. Check work per new crack length, intact load paths, unloading and a second tear against independent reference data |
| 13 P0 | Brittle and laminated glazing · engine + authoring | 🟡 [Mounted glazing](lab-rupture.md) releases six ties, retains the backed pane and passes 32 launches plus 12 independent second strikes. The [imported CPU windscreen](v1-acceptance.md#exported-glazing) stops elastic point taps at the visible glass. Paired probes measure recoil on both sides. [Loaded kit glazing](integration-baselines.md) releases the side panes and retains the windscreen. Historical percentage failures are retired. [V6 work](v1-evidence.md#v6) is unverified | Test deformation, local damage and visible cracks on exported panes |
| 14 P0 | Static and sliding friction · engine | 🟢 Incline, stick/slide threshold, stopping distance, resting reaction and frictionless oblique impulse pass | Check spin and tangential impulse together in a frictional impact |
| 15 P0 | Continuous contact and self-contact · engine | 🟡 [Face, grazing, edge and self-contact](lab-rupture.md) include near misses, eight launch phases and separation. Same-body contact uses disconnected pieces. The [intact sheet](lab-rupture.md#uniform-sheet) passes both lanes and rotated phase controls. The [redirected tray](v1-acceptance.md#redirected-contacts) passes hit and miss checks in four inertial frames and six orderings. Sedan withdrawal fails in the offset case. [Contact work](v1-evidence.md#v1) needs an independent prediction | Check connected folds and singular corner loads before promoting to vehicle withdrawal |
| 16 P0 | Energy, impulse and rebound in impact · engine | 🟢 [Elastic impacts](lab-impact.md) pass both responses, equal and unequal rods, rotated axes, two resolutions, fixed and tangential controls. ⚪ [Two sedan collisions](v1-acceptance.md#sedan-contact-work) need an independent work prediction | Verify coupled rows and production contact with independent predictions |
| 17 P0 | Detached bodies and subsequent damage · engine + authoring | 🟡 [Detached face](lab-rupture.md) supports a subsequent strike in flight with mass and momentum checks. ⚪ Work on the [5 m/s follow-up strike](lab-rupture.md#wall-punch-and-second-strike) needs an independent prediction | Isolate later work, then check landing, secondary damage and released fracture energy |
| 18 P1 | Wheel, tyre, suspension and powertrain · engine + authoring | 🟡 Pressure, tread, rolling, shocks and anti-roll controls pass | Curb strike and suspension pull. Check upright travel, pressure loss, broken steering, drive torque through surviving links and mount failure. Verify engine block cannot cross a live firewall |
| 19 P0 | Manufacturing intent through export · authoring | 🟢 [Checked panel export](lab-sections.md#checked-detachable-panel-export) verifies mass properties, collision faces, attachments and binding. Eighteen invalid mutations rejected | Apply the strict contract to appropriate kit parts. Shared seams and wheels need separate rules |
| 20 P0 | Visible damage follows physics · renderer + authoring | 🟡 [CPU skin](lab-sections.md#checked-detachable-panel-export) follows two separating panels. Rotation and opposite folds preserve offsets | Verify production flexbody, inner surfaces, glass and lamps in Chrome |
| 21 P0 | Production equivalence · engine | ⚪ [GPU small tests](../crates/engine-webgpu/tests/invariants_small_gpu.rs) exist. This audit ran CPU only | Replay each promoted case on the production backend. Same independent bands and failure order, strict parity where required. Include a production-settings control alongside exact-length tests |

## Compound sequence and stopping rules

1. **Investigate the measured P0s first.** At the rim, isolate the later interval against an otherwise identical launch without a second probe. For glazing, hold total mass and launch energy fixed and vary the tip share. Record the first divergent contact, work and release order. Keep the original readings and lower-load controls. Require an independent work prediction.
2. **Compose the passing range.** Use the [bumper corner example](destruction-validation.md#a-bumper-corner-example) to combine the bracket, crush, fitting and skin checks. A narrow range can progress independently of an unrelated failure.
3. **Promote to impacts.** Try a half-front structure, then an oblique pair. Record cabin intrusion, force history, both centres of mass, peak and settled crush, separation and powered withdrawal. Follow the [vehicle acceptance rules](destruction-validation.md#vehicle-and-visual-acceptance).
4. **Stop or narrow the claim.** Require all controls, the holdout and unchanged lower-level guards for that use. When evidence runs out, [record the decision](destruction-validation.md#leave-a-decision-others-can-reuse) and move to an independent question.

## Comparison with reality and BeamNG

Use the IDs above for the specific test, owner and next action. **BeamNG is a real-time capability baseline.** Public JBeam inputs establish what can be authored. They do not establish the internal algorithm, measured accuracy, performance on our hardware or the reason for a design choice. ⚪ here means the cited evidence cannot answer the question. No side-by-side BeamNG run was performed for this review.

| IDs | What real destruction should show or conserve | Documented BeamNG baseline | Rubble evidence and gap |
|---|---|---|---|
| 01–03, 07 | Load travels through members. Unloading recovers the elastic part and leaves permanent set after yield. Geometry, material and rate matter. | [Beams] provide spring, damping, deformation and break parameters. [Supports] allow one-sided response. | 🟢 CPU laws and recovery fixtures. 🟡 Steel flow checked at selected rates. Other stock includes nominal and synthetic laws. A prescribed curve cannot certify free dynamics. |
| 04–06 | Crush progresses through weak sections. A local strike leaves a local fold. Cabin supports should resist collapse longer than sacrificial members. | [Beams] and [torsion bars] allow differentiated structure and resistance to twist. | 🟢 CPU box, column, punch and twist controls. 🟡 Measured shell buckling and full vehicle load paths remain open. Advanced crush cells are CPU-only. |
| 08–10 | Individual clips, welds or bolts release. Surviving sites take load. Latches can release while hinges still hold. | [Break groups][Beams] can couple links or let a link follow a group. [Rails] constrain motion. Independent sites can use separate links or groups. | 🟢 Progressive fixture release and load transfer. 🟡 Production joints still need mixed-mode data and correct site authoring. A grouped break does not certify a bolt law. |
| 11–12, 17 | Torn material remains on fragments. A later object can hit the lips or detached piece. Crack direction depends on the load and stock. | [Triangles] can retire when bounding beams or related groups break. ⚪ Arbitrary, energy-calibrated crack growth is not established by that documentation. | 🟢 Seam and plug on authored paths. 🔴 Fast rim recontact fails the work check. 🔴 Uniform impacts expose lost material and crossings. Resolution-independent tearing remains open. |
| 13 | Brittle pieces can leave the frame. A laminate can retain broken pieces and take a second load. | [Beams] model failure and [flexbodies] can change appearance after deformation. ⚪ No measured laminate law established here. | 🟡 Retained and bare fragment controls pass with a 5 g tip. 🔴 Backed 10 g diagnostic fails. Optical cracking alone cannot establish mechanical retention. |
| 14–16 | Surfaces resist crossing, slide or stick, and can part. Check impulse, rebound and work together. | [Nodes] carry friction settings and contact [triangles]. ⚪ The public contact description does not establish continuous edge sweeps or our energy bounds. | 🟢 Elastic rods and selected edge controls. 🟡 Connected folds, corners and coupled dynamic contacts need further evidence. |
| 18 | Tyres deflect, wheels transmit force and damage can disable steering or propulsion. | [Pressure wheels] describe deformable wheel and tyre construction. | 🟡 Component controls exist. Demonstrate loaded damage and withdrawal from touching under power before claiming separation. |
| 19–20 | Visible panels move with their supports. Gaps expose real interiors and detached trim follows its own piece. | [Flexbodies] map visual geometry to physical nodes and support damage material changes. | 🟢 Checked independent panel export. 🟡 Extend to shared seams and kit parts. Confirm in frozen-pose Chrome comparisons. |
| 21 | Reference the same physical event across configurations and measure uncertainty. | A working real-time simulator establishes feasibility for its own content and settings. | ⚪ This CPU run provides no GPU timing or vehicle parity. Verify the same laws and failure sequence, then measure Chrome peak cost. |

[Beams]: https://documentation.beamng.com/modding/vehicle/sections/beams/
[Supports]: https://documentation.beamng.com/modding/vehicle/sections/beams/support/
[Nodes]: https://documentation.beamng.com/modding/vehicle/sections/nodes/
[Triangles]: https://documentation.beamng.com/modding/vehicle/sections/triangles/
[Torsion bars]: https://documentation.beamng.com/modding/vehicle/sections/torsionbars/
[Rails]: https://documentation.beamng.com/modding/vehicle/sections/rails/
[Pressure wheels]: https://documentation.beamng.com/modding/vehicle/sections/wheels/
[Flexbodies]: https://documentation.beamng.com/modding/vehicle/sections/flexbodies/

## Which evidence answers which question?

| Evidence available | Appropriate use and limits |
|---|---|
| [Analytical fixtures](physics-lab.md#first-principles), [assembly calculations](lab-assemblies.md), [independent lattice solution](lab-impact.md) | Predict forces, work, release order and rebound. A synthetic threshold tests the response to that input. |
| [DOE steel report, tables 3–4](https://www1.eere.energy.gov/manufacturing/resources/steel/pdfs/report_trp_0038.pdf#page=26), [Hydro 6082](https://www.hydro.com/globalassets/08-about-hydro/hydro-worldwide/germany/extrusion-germany/alloy-data-sheets/hydro-en-aw-6082.pdf#page=1), [curve assumptions](lab-materials.md) | Distinguish measurements, specification minima and estimated curve shapes. Steel holdouts come from the same study. Obtain separate fracture work, joint and laminate data before assigning real ratings. |
| [BeamNG authoring census](beamng-authoring-census.md), [structure study](beamng-structure-study.md), [JBeam semantics](jbeam-semantics-spec.md) | Compare sampled vehicle construction and public features. A sampled shell with few breakable beams is an authoring observation. Avoid inferring an engine restriction or copying assets. |
| [NHTSA 7371 test matrix](https://www.nhtsa.gov/sites/nhtsa.gov/files/smalloverlapobliquetestmatrix9-10-13.pdf), [instrument retrieval and validation](../tools/vehicle-kit/impact/detail/offset_instruments.py), [both cars and trial results](handoff/offset-7371-trials.md) | Two 2010 Yaris cars, nominal 15°, 50% overlap, 70 mph striker. Compare timing, asymmetry, attachment release and cabin motion. A kit midsize has different geometry and mass. Check sensor validity, camera, axes and contact clock. |
| [NHTSA 7520 derived data](crash-reference/nhtsa/7520.json), [Camry frontal comparison](crash-reference/camry-frontal-comparison.md), [oblique](crash-reference/camry-oblique-comparison.md), [side](crash-reference/camry-side-comparison.md) | Check scenario, mass, impact speed, barrier and sensor location before using a numerical band. Distinguish historical exports from current results. |
| [Paired impact tools](../tools/vehicle-kit/impact/README.md), [vehicle contact workflow](../../.cursor/skills/vehicle-contact-debug/SKILL.md), [render controls](../../.cursor/skills/vehicle-render-debug/SKILL.md) | Reproduce a discrepancy with the exact rig and settings. Preserve independent film, simulation and collision traces. Keep external inputs optional and local. CI must work without local captures or `inspiration/`. |
