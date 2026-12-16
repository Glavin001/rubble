# Rupture and recontact specimens

[Source](../crates/engine-softbody-authoring/tests/host/physics_lab/bench/rupture.rs) · [Lab](physics-lab.md) · [Checklist](physics-lab-checklist.md)

Run from `engine/`. Open `out/lab-rupture/index.html` and orbit toward the edge of the coupon to see the probe cross the plane.

```sh
RUBBLE_LAB_OUT=out/lab-rupture cargo test --locked --offline --profile fast -p engine-softbody-authoring --test host physics_lab::bench:: -- --nocapture
```

## A tear must change the next collision

The CPU reference runs a free strip and an independent spring probe from launch through withdrawal at 2,000 steps/s. Surface, edge, self and continuous contact are on. These specimens select velocity response, a 0.5 mm interbody band matching the continuous minimum gap, exact beam lengths and still air without drag. The recorder copies solver coordinates. It never prescribes the break, rebound or retirement of a face.

The three 200 mm cells share eight 1 kg nodes. In the two tear cases the halves start at ±5 m/s. The 10 kN/m links have 100 N proof load and an expansion limit of 0.32 m with rupture enabled. Three links span the middle, including a longer diagonal. At least two different release times are required. Only the two triangles spanning the failed links may retire. This uses the [tensile coupon mechanism](../crates/engine-softbody/tests/hood_rupture.rs) with zero beam damping.

| Probe path | Tear complete | First impulse | Smallest live face gap along Z | Exit at 70 ms | Contact work |
|---|---:|---:|---:|---|---:|
| Intact middle | — | 29 ms | 0.494 mm | 46.3 mm clear | −0.129 J |
| Torn middle | 19.5 ms | None | — | All five nodes behind | 0 J |
| Adjacent detached face | 19.5 ms | 29 ms | 0.499 mm | 40.7 mm clear | −0.128 J |

### Why the gates matter

- The 0.5 kg probe has a 10 g tip, four spring legs and a braced square base. The legs store and release energy during contact. A freely hinged two-node probe could buckle sideways and made withdrawal sensitive to the launch point. The truss carries lateral load without a guide or a scripted reverse velocity.
- At 5 m/s the 145 mm launch gap closes in 29 ms. The collision window includes one step for the gap and one for launch phase. Check every probe node against every live face at each step endpoint by independently projecting onto XY. Reject a signed Z crossing and any loss of projected winding. Closest approach must be within one step of travel plus the 0.5 mm gap. Require final global clearance over 10 mm, four free-flight steps. A clear passage instead requires ballistic tip travel within 0.01 mm and no blocked nodes.
- Reversing the probe's centre-of-mass motion requires at least 2.5 N s of normal impulse. An elastic reversal at unchanged speed transfers 5 N s. The struck fragment must gain transverse angular momentum, while the untouched half receives less than 0.0001 N s of net normal impulse. Sum all node momenta and angular momenta around the moving system mass centre. Subtract uniform gravity's impulse for the completed kicks, since the first step starts with zero force. Bound drift at 0.0001 N s and 0.001 N m s, below 0.01% of incident momentum and 0.5% of its moment over a 100 mm arm, respectively. Require unchanged mass every step.
- The probe alone arrives with 6.25 J. Charge the 5% contact limit against that, even when the tensile launch adds 100 J. Compare the continuous impulse work with the ledger independently, count the ordinary pass and self-contact, and reject net mechanical gain over 0.001 J. Beam loss is about 33 J in both tear cases. It includes plastic work, released elastic storage and integration error. This is a mechanism check, not a material fracture-energy calibration.
- The additional test repeats all three paths at +0.73 and −1.3 radians about Z with quarter- and three-quarter-step launch shifts. Tensile speeds are 4.5 and 5.5 m/s respectively.

The default position response failed the tighter momentum check on the detached face in exploratory testing (0.00049 N s and 0.00198 N m s drift). The velocity path passes. This is CPU evidence for a prescribed tear path and a subsequent collision in flight. Landing, arbitrary crack paths, resolution-independent toughness, production rendering and GPU equivalence remain separate checks.
