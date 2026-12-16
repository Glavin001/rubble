# Vehicle destruction capability checklist

**CPU foundation review, 2026-12-16.** The standard suite passes for the specified cases. Use the validated load ranges to build small assemblies. The coarser glazing probe still fails the contact-work limit. Keep that configuration out of qualified uses. Production parity (21) and vehicle acceptance follow this milestone.

## Evidence and reproduction

From the checkout root run `bash engine/tools/physics-lab/check.sh`. This [CPU runner](../tools/physics-lab/check.sh) selects small tests in the fast profile, continues through failing suites, returns failure if any suite fails and writes no replays. See [recording instructions](physics-lab.md#visual-specimen-bench) for the 53 visual experiments. The viewer's 494 checks are nested inside a matrix test.

On the CPU foundation branch **196 test executions passed, zero failed, five ignored**. The three impact tests each run under two response modes. The optional 10 g diagnostic is separate from this command. Ignored tests include two generated hood pulls, two CSV exports and a sedan chord diagnostic. Other suites are outside this selection. No GPU run or current production asset certification is implied.

| CPU selection | Passed | Failed | Ignored |
|---|---:|---:|---:|
| [Small invariants](../crates/engine-softbody-authoring/tests/host/invariants_small.rs), [lab](../crates/engine-softbody-authoring/tests/host/physics_lab.rs), damper release and [authoring lint](../crates/engine-softbody-authoring/tests/host/vehicle_lint.rs) | 74 | 0 | 0 |
| [Engine mechanisms](../crates/engine-softbody/tests/host/), including JBeam, suspension and friction | 56 | 0 | 0 |
| [Contact unit tests](../crates/engine-softbody/src/explicit_contact/) including sweeps and impulse controls | 18 | 0 | 0 |
| [Continuous points](../crates/engine-softbody/tests/continuous_points.rs), [rupture](../crates/engine-softbody/tests/hood_rupture.rs), [tension](../crates/engine-softbody/tests/jbeam_tension.rs), [tab groups](../crates/engine-softbody/tests/release_tab_group.rs) | 26 | 0 | 2 |
| [Crush law](../crates/engine-softbody-lab/tests/beam_yield_law.rs) and [section response](../crates/engine-softbody-lab/tests/section_beam_law.rs) | 16 | 0 | 3 |
| [Elastic bars](../crates/engine-softbody-authoring/tests/contact_known_solutions.rs), including axial rods, default then velocity response | 6 | 0 | 0 |

**Elastic impact.** In the baseline recorded at `13135bba2`, three impact executions failed. Both response modes now pass the original checks and additional independent predictions. At 5 m/s per bar the braced pair arrives with 550 J. Both modes now report zero unresolved events. [Impact details, predictions and accounting](lab-impact.md).

| Braced pair | Integrator energy retained | Rebound / arrival | Signed continuous work |
|---|---:|---:|---:|
| Earlier default | 99.81% | 40.36% | −37.26 J |
| Earlier velocity | 19.49% | 15.49% | −442.50 J |
| Current default and velocity | 99.72% | 91.2% | magnitude <0.001 J |

The axial rods return within 3% of the ideal prediction. The braced lattice differs by 8.8% from ideal and about 2.2% from its independent discrete prediction. Keep those comparisons separate.

**Limits outside the standard run.** The [10 g glazing probe](lab-rupture.md#unresolved-contact-mass-sensitivity) loses 7.68% against a 5% ceiling. Exact-vertex grazing and immovable corners also need work. A [short steel coupon](lab-materials.md) is unsuitable for free motion at this timestep. Its measured flow check uses prescribed travel. The separate [free recovery check](physics-lab.md#free-recovery-and-permanent-set) includes a damped carriage. Neither a synthetic rating nor a passing test on a single joint validates a production material.

## Minimum scope for credible vehicle destruction

🟢 means a current CPU test supports the **specific use** in that row. 🟡 means the narrower behavior passed but the stated extension is open. 🔴 means a measured failure. ⚪ means insufficient evidence in this audit, including opt-in tests. Read priority per dependency. P0 blocks the named claim. P1 is needed before claiming broader vehicle coverage. A passing proxy establishes implementation behavior for its inputs. Physical material and joint ratings still require independent data.

| ID | Capability and owner | Evidence today | What unlocks the next use |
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
| 11 P0 | Local tear and collision-face ownership · engine + authoring | 🟢 [Authored seam](lab-rupture.md) retains 99.33% of original area, blocks both lip probes and admits the centre probe. Fitting release retains all faces | Use a physical fracture-energy law for arbitrary paths |
| 12 P1 | Fracture energy and resolution · engine + authoring | ⚪ No qualification for arbitrary tear paths | Pull a notched strip at two resolutions and orientations. Check work per new crack length, intact load paths, unloading and a second tear against independent reference data |
| 13 P0 | Brittle and laminated glazing · engine + authoring | 🟡 [Mounted glazing](lab-rupture.md) releases six ties, retains the backed pane and supports return contact at 5 g across eight phases. 🔴 10 g backed diagnostic exceeds contact budget | Resolve contact-mass sensitivity before expanding that range. Measure real laminates |
| 14 P0 | Static and sliding friction · engine | 🟢 Incline, stick/slide threshold, stopping distance, resting reaction and frictionless oblique impulse pass | Check spin and tangential impulse together in a frictional impact |
| 15 P0 | Continuous contact and self-contact · engine | 🟡 [Face, grazing, edge and self-contact](lab-rupture.md) include near misses, eight launch phases and separation. Same-body contact uses disconnected pieces | Check connected folds and singular corner loads before promoting to vehicle withdrawal |
| 16 P0 | Energy, impulse and rebound in impact · engine | 🟢 [Elastic impacts](lab-impact.md) pass both responses, equal and unequal rods, rotated axes, two resolutions, fixed and tangential controls | Verify coupled rows and production contact with the same budgets |
| 17 P0 | Detached bodies and subsequent damage · engine + authoring | 🟡 [Detached face](lab-rupture.md) supports a subsequent strike in flight with mass and momentum checks | Add landing, secondary damage and released fracture energy |
| 18 P1 | Wheel, tyre, suspension and powertrain · engine + authoring | 🟡 Pressure, tread, rolling, shocks and anti-roll controls pass | Curb strike and suspension pull. Check upright travel, pressure loss, broken steering, drive torque through surviving links and mount failure. Verify engine block cannot cross a live firewall |
| 19 P0 | Manufacturing intent through export · authoring | 🟢 [Checked panel export](lab-sections.md#checked-detachable-panel-export) verifies mass properties, collision faces, attachments and binding. Eighteen invalid mutations rejected | Apply the strict contract to appropriate kit parts. Shared seams and wheels need separate rules |
| 20 P0 | Visible damage follows physics · renderer + authoring | 🟡 [CPU skin](lab-sections.md#checked-detachable-panel-export) follows two separating panels. Rotation and opposite folds preserve offsets | Verify production flexbody, inner surfaces, glass and lamps in Chrome |
| 21 P0 | Production equivalence · engine | ⚪ [GPU small tests](../crates/engine-webgpu/tests/invariants_small_gpu.rs) exist. This audit ran CPU only | Replay each promoted case on the production backend. Same independent bands and failure order, strict parity where required. Include a production-settings control alongside exact-length tests |

## Compound sequence and stopping rules

1. **Demonstrated on CPU.** Four-site bracket, supported crush box, hinged closure, local punch, mounted fragment and independently skinned panels. Each exercises a subset of the load paths above.
2. **Next assembly.** Combine the proven mechanisms in a bumper corner with lamp, cover, clips, reinforcement and crash cans. Predict low-load retention, partial release and full separation before running it. Test mirrored geometry and an unseen load direction.
3. **Promote to impacts.** Run free impact into a half-front structure, then an oblique pair. Track both centres of mass separately from roof markers. Measure contact impulse, peak and permanent crush, cabin intrusion, force history, separation and powered withdrawal. Account for legitimate drivetrain failure separately from collision locking.
4. **Whole vehicle acceptance.** Use one identified kit export, ordinary and severe frontal, offset, side, glancing post, roof and repeated-hit cases. Eight jittered runs per applicable case. Preserve zero intact crossings, momentum, no energy creation and contact removal ≤5% of incident kinetic energy with a ≤2% target. Respect existing paint-distance limits. Keep the separate Chrome WebGPU performance goal of 8 ms peak physics per simulated 1/60 s with self-collision enabled.

**Proposed promotion rule.** For each dependency freeze boundary conditions, valid range, reference, tolerance and failure mode before solving. Use below-threshold, near-threshold and overloaded controls plus an unseen geometry or load direction. Derive tolerances from numerical resolution or measured spread. Require all applicable controls, no skipped dependency and the unchanged lower-level suite. Stop once these pass. If a physical target is missing, report mechanism-only coverage and move to another independent case. Never pick material constants by matching a film frame.

## Baseline and reality

BeamNG documents [spring, break and deformation rules](https://documentation.beamng.com/modding/vehicle/sections/beams/), [node settings](https://documentation.beamng.com/modding/vehicle/sections/nodes/), [triangle contact](https://documentation.beamng.com/modding/vehicle/sections/triangles/), [torsion](https://documentation.beamng.com/modding/vehicle/sections/torsionbars/), [pressure wheels](https://documentation.beamng.com/modding/vehicle/sections/wheels/) and [flexbody damage groups](https://documentation.beamng.com/modding/vehicle/sections/flexbodies/). Use them as a capability baseline. A break group can represent hardware without establishing a measured mixed-load fastener law. Energy-controlled tearing and edge-crossing tests are additional Rubble goals.

[NHTSA’s test matrix](https://www.nhtsa.gov/sites/nhtsa.gov/files/smalloverlapobliquetestmatrix9-10-13.pdf) identifies test 7371 as two 2010 Yaris vehicles at 15°, 50% overlap and 70 mph striker speed. Use the film for hypotheses about asymmetric folding, separation sequence and cabin motion. The generated midsize needs its own geometry, mass and material references for numerical acceptance.
