# Physics Lab section checks

Run from `engine/` with `cargo test --locked --offline --profile fast -p engine-softbody-authoring --test host physics_lab::bench -- --nocapture`. The [section experiments](../crates/engine-softbody-authoring/tests/host/physics_lab/bench/sections.rs) run in the [visual bench](physics-lab.md) and `section_controls` repeats the same checks at additional settings without recording frames.

These are independent statics and constitutive checks on idealized specimens. All use the exact-length CPU reference and 0.5 ms steps. The input properties describe test laws. Assigning a real material grade requires coupon data. The prescribed tests give no stability guarantee for free nodes at these stiffnesses.

## Simply supported bending

A 1 m parallel-chord Warren truss has depth H = 160 mm, axial rigidity EA = 100 kN per member, a left pin and a vertical hanger at right. The initially unloaded hanger allows horizontal motion to first order. Subtract half its vertical settlement from the midpoint deflection. Apply a central load P over 2 s, hold for 0.4 s and unload over 2 s. Each free joint has 1 kg and each member has a Kelvin–Voigt relaxation time c/k = 0.15 ms. The load axis stays in the plane.

For n equal bays with diagonal length s, the unit-load method gives

```
sag / P = [L³ (1 + 1/(2n²)) / 24 + n s³ / 2] / (EA H²)
```

Each support carries P/2. Each diagonal carries magnitude Ps/(2H) and each horizontal member carries Px/(2H), where x measures its midpoint from the closer support. Summing squared unit-load forces times member length divided by EA gives the two terms above. This retains web shear and finite chord spacing.

Check the worst sag and reaction errors over the middle 0.2 s of the hold. Also check residual sag over the last 0.1 s of unloading relative to the predicted loaded sag. The 2% tolerance allows small-displacement linearization (deflection under 2% of depth), transient vibration and force resolution. The four-bay 40 N run gave 0.0405% sag error, 0.164% reaction error and 0.112% final-window sag. Eight bays at 40 N and a rotated 65 N case passed.

## Shear and torsion

Prescribe uniform shear on a sheet and uniform twist on a closed square tube. A wall of width b = 120 mm and gauge t spans a length L = 240 mm. A bay of length h has two crossed diagonals of length s. At small engineering shear γ their extensions are ±γbh/s. Equate their combined energy to Gtbhγ²/2. Each spring has k = Gt s²/(2bh) and first yield at force τᵧts/2. Use ideal plastic caps.

* Sheet end force is Gtbγ.
* Closed tube torque is 2Gb²tγ from shear flow times twice the enclosed area. With twist θ = 2Lγ/b this gives torsion constant J = tb³.

Drive to twice yield strain τᵧ/G then return to the predicted permanent set of one yield strain. Net work should equal yield reaction times yield travel. Sum the work at **all** imposed stations. Allow 1% at half yield, first yield, full load, unload and net work. The largest sampling increment is 1% of yield strain. Peak shear is under 0.006 and finite-rotation terms and plastic increments contribute small differences to the linearized result.

| Recorded case | G | τᵧ | Gauge | Reaction at twice yield / predicted | Work / predicted |
|---|---:|---:|---:|---:|---:|
| Steel-like panel | 80 GPa | 120 MPa | 1 mm | 14,436.6 / 14,400 N | 5.197 / 5.184 J |
| Aluminium-like tube | 26 GPa | 75 MPa | 1.6 mm | 3,464.4 / 3,456 N·m | 39.975 / 39.877 J |

Both reached first yield at the predicted sample. Controls change cell count, sign, sampling rate and interchange materials. This verifies a rate-independent section under imposed strain. Free warping, shell buckling and dynamic fracture require separate tests.

## Crush box backed by a stronger support

Four coupled axial chords form a 120 × 80 mm [CPU crush cell](beam-yield-law.md). The weak section and support are each 200 mm long. The grips drive only the front and hold the rear fixed. Each junction has 1 kg and moves freely. The support has stiffness 400 kN/m, damping 80 N·s/m and yield force 4 kN per path. The weak section has 100 kN/m, zero damping and a capacity that drops linearly from 1,200 N to 600 N over 30 mm of plastic set, then stays constant.

The series stiffness is 80 N/mm per path. Stroke equals plastic set plus mean force divided by this stiffness. Tilt adds opposite 1.25 mm strokes to the two sides, hence ±100 N about the mean and a 24 N·m moment. Remove tilt during unloading. Controls reverse tilt and split each elastic support into two series members with twice k and c. Quasistatic targets remain unchanged. Additional 1 kg junctions change transient inertia.

| Mean stroke | Mean force per chord | Permanent set |
|---:|---:|---:|
| 11.25 mm | 900 N | 0 mm |
| 26.25 mm | 900 N | 15 mm |
| 67.5 mm | 600 N | 60 mm |
| 60 mm | 0 N | 60 mm |

Repeat the last two steps. Each stage uses 250 ms travel and 200 ms hold. Compare both end forces, moment and set throughout the last 50 ms. Allow 1% of plateau force, 1% of applied moment and the corresponding elastic displacement of 0.075 mm. These budgets cover inertia, support damping and finite step resolution. Require no breaks and no support yield.

The first loop should consume 4 × (900 × 0.03 + 600 × 0.03) = **180 J** plus small support losses. Allow 1% in peak force and work. The reload traverses 9 J of recoverable axial energy. Allow 1% loss and at most 0.01 J integration residue below zero. Platen work uses the trapezoidal sum of all four reactions against their own strokes.

Both recorded runs peaked at 4,799 N against 4,800 N and took 180.02 J then less than 0.008 J on reload. The worst settled force error was 0.065 N. Both supports stayed elastic. The fixture isolates axial and bending modes under a prescribed platen. It has no contact, transverse bracing or simulated wall folds. Advanced crush cells still require a GPU implementation.
