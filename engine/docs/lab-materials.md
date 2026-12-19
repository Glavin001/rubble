# Axial materials lab

The [coupon generator](../crates/engine-softbody-authoring/src/authoring/material/axial.rs) takes geometry, density and a stress-strain curve in SI units. The [experiments](../crates/engine-softbody-authoring/tests/host/physics_lab/bench/materials.rs) run Rubble's existing beam law on the CPU. Changing the specimen leaves the vehicle grades and solver untouched. See [recording instructions](physics-lab.md#visual-specimen-bench) for the five viewer cases.

Run the independent controls from `engine/` with cached dependencies.

```sh
cargo test --offline --locked --profile fast -p engine-softbody-authoring --test host physics_lab::bench::materials -- --nocapture
```

## What the grade generates

For a 200 × 20 × 2 mm strip of length L, area A and density ρ, the two nodes share mass ρAL equally. A monotone engineering stress curve through the origin is supplied as strain/stress points with decreasing positive tangent moduli. Each drop ΔE in tangent at strain ε gives one parallel elastic-perfectly-plastic branch with stiffness ΔE A/L and yield force ΔE A ε. The final tangent drops to zero. Initial stiffness sums to EA/L. Redundant knots and rising tangents are rejected. The model represents monotone loading to the last knot. Extrapolation, post-necking response and cyclic material characterization remain open.

The tests double thickness and length independently and turn the axis from +X to −Z. They verify area, mass and stiffness to 10 parts per million, elastic stress to 0.1%, onset within a strain increment plus 0.2 microstrain for rounding, and force against the expected maximum. The yield algorithm retains half the elastic overshoot on a yielding step. Peak stress may exceed the last knot by at most E Δε/2 plus 0.1% for rounding. The lab rejects rates whose allowance would exceed 5%. It measures force at the grips because the stored beam stress can include the trial force before yielding.

## DP600-HR steel

[DOE project TRP 0038, Tables 3 and 4](https://www1.eere.energy.gov/manufacturing/resources/steel/pdfs/report_trp_0038.pdf#page=26) reports tensile tests at several strain rates. For each rate use the reported yield, ultimate stress, uniform elongation and strain-hardening exponent n. Assume 210 GPa elastic modulus and 7,850 kg/m³ density. Approximate the first knee by yield divided by modulus. Place two intermediate points at engineering strains 0.05 and 0.10 from the Hollomon power law normalized to the ultimate point. Convert between true and engineering stress assuming volume conservation before necking.

```text
σ_eng(e) = UTS (1+UE)/(1+e) [ln(1+e)/ln(1+UE)]^n
```

The tests hold out the report's flow stresses at three true strains and work to 10% extension. They compare within 5% to allow for sparse curve approximation and finite increments. These are checks against different quantities from the same tensile study. The exponent itself was fit to that study's curves, so this does not independently validate a different batch, temperature or strain rate.

| Rate | True stress at 0.05 | At 0.10 | At 0.15 | Work to 10% |
|---|---:|---:|---:|---:|
| 0.005/s, measured → computed | 557 → 567.70 MPa | 658 → 658.06 | 718 → 708.71 | 51 → 51.21 MJ/m³ |
| 0.1/s, measured → computed | 569 → 575.07 MPa | 669 → 666.40 | 725 → 721.42 | 52 → 52.63 MJ/m³ |

The work is the trapezoidal integral of engineering stress over engineering strain and includes recoverable energy. It is distinct from plastic dissipation. The slower test runs without recording. Each rate uses its own grade inputs. A varying-rate crash needs a constitutive law and more validation.

## Other controls and limits

* **Aluminium** uses [Hydro 6082-T6 extrusion data, pages 1–2](https://www.hydro.com/globalassets/08-about-hydro/hydro-worldwide/germany/extrusion-germany/alloy-data-sheets/hydro-en-aw-6082.pdf) for modulus, density, minimum proof and tensile stress up to 5 mm thickness. Treating proof as first yield and placing the peak at 6% are modeling assumptions. The peak strain is synthetic. This checks the nominal inputs only.
* **Fascia plastic, foam and rubber** use synthetic controls. The plastic yields and hardens. The foam compresses 35% and retains 30% permanent set after unloading. The rubber recovers all 5% compression. Real polymer rate sensitivity, foam densification and rubber hyperelasticity need separate data and laws.
* **Free motion** has a stricter requirement. Two isolated ends of equal mass m/2 have angular frequency 2√(K/m), so symplectic Euler requires Δt < √(m/K). The 200 mm steel strip needs less than 38.67 µs. The generator rejects free motion at 500 µs instead of softening steel or inflating mass. Prescribed tests move both grips and evaluate the beam law without integrating unstable free nodes. The synthetic rubber passes a separate free two-mass trajectory test over 200 steps to 0.1% of oscillation amplitude.
* **Production** still needs a stable reduced representation, higher-rate tests and GPU verification. At 10/s the steel half-step overshoot bound alone reaches 525 MPa. The passing low-rate checks cannot qualify that regime. The monotone test stops at peak stress and makes no claim about tensile fracture or physical failure energy.
