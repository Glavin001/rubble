# Physics lab • From a material to a working assembly

**First milestone.** Predict the stiffness, yield, permanent set and work of a strip,
then predict which member shortens and which fastener releases in a small assembly.
A change passes when the mechanical predictions hold over every prescribed load case
and the existing small analytical tests remain green. Stop there for this milestone.

Run from `engine/` with the regular CPU test harness. No vehicle files or recordings required.

```sh
cargo test --locked --profile fast -p engine-softbody-authoring --test host -- \
  invariants_small:: physics_lab:: --nocapture --test-threads=1
```

The [existing analytical cases](vehicle-test-strategy.md) test individual mechanisms.
The [assembly cases](../crates/engine-softbody-authoring/tests/host/physics_lab.rs)
include import and the explicit CPU solver. Predictions below are independent of
the measured output. Margins are fixture accuracy requirements, not uncertainty
estimates for a real car.

| Case | Independent prediction | Pass condition |
|---|---|---|
| Strip, clamped ends | 500 × 20 × 1 mm, E = 200 GPa, yield = 250 MPa. EA/L = 8 MN/m. Yield at 5 kN and 0.625 mm. | Half-load within 0.1%, first set within one displacement step, plateau within 1%. |
| Same section, different subdivisions | At twice yield travel, ideal plastic set = 0.625 mm and loop work = 5,000 N × 0.000625 m = 3.125 J. | Each of one strip, 25/75 split and four equal strips meets both targets within 1%. |
| Crush zone in series with a stronger member | Springs of 100 and 400 kN/m in series give 80 kN/m. At 1 kN the pair recovers 12.5 mm. Closing by 42.5 mm leaves 30 mm of set. | Within 0.1 mm of set, zero set in stronger member, grip reactions within 1 N over final 25 ms at each hold. Repeat in reverse order. |
| Parallel fasteners on a guided slider | Two equal springs share 400 N. The 300 N clip breaks at 600 N total. The surviving bolt takes 800 N, unloads, then breaks at 1,200 N. | Break loads within two maximum ramp increments (2.8 N). Held travel within 0.01 mm. After release, axial restoring force below 0.01 N. |

The strip prescribes displacement and exercises the actual force pass. It cannot
establish timestep stability. Its slight hardening and finite sampling explain why
the ideal plastic work target has a margin. The two JBeam assemblies advance a
free slider at 2 kHz. Only the grips or applied forces are prescribed. The runs
contain no scripted release, simulation rewind, car-specific constants or camera targets.

**Export precision.** The compact Skeleton truck writer groups material lines by
rounding coefficients to two significant digits. In this example that turns
1,250 + 3,750 N into 1,300 + 3,800 N. Use `Skeleton::to_truck_precise_beams()`
to retain the computed beam values. Both export modes are tested. This option
does not change vehicle defaults, coordinate precision or the kit JBeam exporter.

## Path to vehicle acceptance

1. Reuse these fixtures for backend checks. Compare each backend with the same
   analytical targets and apply the repository's separate parity requirements.
2. Pull the generated bumper, lamp, fender and mirror through the existing
   [component controls](../tools/vehicle-kit/front-trial.sh). Use both sides,
   low-load controls, surviving attachment counts and independent release events.
   Record the actual export fingerprint and identify optional assemblies.
3. Carry one integrated default midsize export into the [crash suite](crash-reference.md).
   Check the front versus cabin load paths, permanent crush, contact work and
   actual withdrawal from touching. Confirm in Chrome WebGPU with self-collision
   and eight jittered runs per applicable case. Keep independent holdouts.
4. Verify that visible surfaces follow physical ownership after separation. Use film
   to find missing checks. Never tune to a silhouette or count missing evidence as a pass.

Passing this first milestone says nothing yet about GPU parity, real joint
calibration, buckling, contact between cars or runtime cost. In particular the
separate [elastic bar rebound test](../crates/engine-softbody-authoring/tests/contact_known_solutions.rs)
remains a documented open problem. Keep it visible in engine acceptance.
