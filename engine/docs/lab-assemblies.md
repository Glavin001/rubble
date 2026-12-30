# Assembly tests

The [assembly bench](../crates/engine-softbody-authoring/tests/host/physics_lab/bench/assemblies.rs) uses Rubble's 2 kHz CPU reference solver, exact lengths, 1 kg nodes, weightless conditions and synthetic joint ratings. It tests load paths. It has no contact, vehicle exporter, GPU solver or production flexbody. The [viewer](physics-lab.md#visual-specimen-bench) records actual beam failures.

Run from `engine/` with cached dependencies. Omit `RUBBLE_LAB_OUT` to skip replays.

```sh
cargo test --offline --locked --profile fast -p engine-softbody-authoring --test host physics_lab::bench::assemblies
RUBBLE_LAB_OUT="$PWD/out/physics-lab" cargo test --offline --locked --profile fast -p engine-softbody-authoring --test host physics_lab::bench::specimen_matrix -- --nocapture
```

## Four-site bracket · checklist 08

Pull a free lug along its symmetry axis. Each site has a fastener and a sheet tab in series, joined at a free bearing. Each half is a 100 kN/m spring with 200 N s/m internal damping. Neither the failure order nor the forces at individual sites are prescribed. A pair of 250 N tabs competes with a pair of 950 N fasteners. The other half of each path is rated 2 kN. Reflected geometry and three coincident links per half are tested independently and together. Splitting divides spring, damper and strength by three.

At equilibrium each site carries tension T and extends by 2T/K. With a 120 mm lateral offset and a 200 mm unloaded path, the total axial load predicted at release of n remaining sites is

```text
F = n T sqrt(1 - (0.12 / (0.20 + 2 T/K))²)
```

| Test | Prediction | Reference run |
|---|---|---|
| Hold 400 N | 100 N axial per site | Within 0.001 N |
| First release | 810.77 N | 810.68 N, tabs |
| Hold 1,000 N | 500 N per backup | Within 0.001 N |
| Unload | Return, tabs remain broken | Within 0.001 mm |
| Reload until detached | 1,589.38 N | 1,588.92 N, fasteners |
| Stop pulling, coast for 50 ms | Zero support and constant free assembly momentum | Within 0.1 N and 0.0001 N s |

The smoothest ramp's exact shape is less important than its maximum slope. Even the steepest ramp changes the load by at most 1.55 N per step. The ±4 N release band allows two samples plus a small dynamic lag. Static checks after 200 ms of hold allow 1 N and 0.05 mm (0.025% of unloaded length).

A free two-link chain can fold sideways when slack. The initial unbraced fixture had a 3.45 mm return error. A cross brace between the two bearings **within each pair** removes this mechanism and carries zero load at the predicted equilibria. A brace **between pairs** would tether the detached assembly. Before simulation the expected separation boundary must match every crossing link. A negative test introduces an unintended brace.

## Directional joint coupons · checklist 09

Three diagonal paths span grips separated by 60 mm along the lap and 80 mm normal to it. The grip motion tests opening, in-plane shear, a 2:1 peel gradient and mixed loading. The initial bearing velocity is half the constant grip velocity. Equal extensions then give zero resultant on the freely integrated bearing until one half breaks. These coupons use undamped links.

For a unit pull direction d, initial span vector s, extension at failure δ = 2 min(sheet, hardware)/K, p = s·d and local travel u, the independent targets are

```text
L(u) = sqrt(0.1² + 2 p u + u²)
reaction along d = K/2 (L(u) - 0.1) (p + u) / L(u)
release travel = sqrt(p² + δ (0.2 + δ)) - p
```

The graph sums the pull reaction of intact paths only. The test checks every pre-break step at each site to 0.1 N (2 µm equivalent series extension). Release must be within 0.021 mm of predicted grip stroke, one 0.020 mm increment plus 1 µm for rounding. The four viewer cases measured at most 0.002 N and 0.020 mm error. The 36 additional controls vary direction including a held-out 5:12 angle, reflection, link splitting and changing either half alone from 1,500 N to 240 N. The 1,500 N pair must remain intact at full travel.

This proves geometric force projection and independent sheet-versus-hardware failure for a diagonal strut model. Real hole bearing, crack propagation and direction-dependent bolt, clip, rivet, adhesive and weld ratings need separate joint data. Coincident link splitting tests capacity allocation, not arbitrary mesh refinement.

## Closure · checklist 10

A triangular leaf has two pins on a vertical axis and 1 kg at its free tip, 400 mm from that axis. The two links to the pins, latch, compression seal and compression stop act together. The compression stop has 2 mm clearance. The tip is free throughout. A second test reverses the opening direction.

* At 440 N inward, 3 mm compression predicts 300 N at the latch, 60 N at the seal and 80 N at the stop. At 350 N outward only the latch holds. Reactions match to 0.002 N within the 1 N static allowance. Latch release occurred at 499.83 N against 500 ± 1 N, about three increments on the final ramp.
* Apply 50 N outward for 20 ms and then 10 N inward. The small-angle estimate is 5 mm at release + 10 mm opening under load + 50 mm to decelerate from 1 m/s. Computed peak opening was 65.60 mm. Radius error stayed under 0.027 mm. On return the seal and stop should store 0.65 J plus 10 N times the return compression x. Solving `10,000 x² + 40,000 (x − 0.002)² = 0.65 + 10 x` in SI predicts 105.25 N peak seal reaction. Measured 105.59 N. The 5% bands allow the small-angle approximation (9.4° swing), residual speed from the ramp and sampling at 0.5 ms.
* The latch remains broken when the seal reengages. A broken beam stores its last stress. To detect false relatching, measure the striker reaction after subtracting both live supports. The residual stayed below 0.001 N. The viewer suppresses open compression supports and records each transition. Red rings denote actual failures.
* A 600 N radial pull exceeds the 250 N hinge capacity even with equal sharing. The 1,200 N hinge holds alone until a 1,600 N pull along its own axis. The tip then coasts for 20 ms with less than 0.0001 m/s velocity drift.

This establishes a force-driven closure sequence with a single lumped mass. It does not validate detailed pins, a distributed door skin, glazing or dynamic contact after release.
