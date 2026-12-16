# Rupture and recontact specimens

[Source](../crates/engine-softbody-authoring/tests/host/physics_lab/bench/rupture.rs) · [Lab](physics-lab.md) · [Checklist](physics-lab-checklist.md)

Run from `engine/`. Open `out/lab-rupture/index.html` and orbit toward the edge of the coupon to see the probe cross the plane.

```sh
RUBBLE_LAB_OUT=out/lab-rupture cargo test --locked --offline --profile fast -p engine-softbody-authoring --test host physics_lab::bench:: -- --nocapture
```

## A tear must change the next collision

The CPU reference runs a free strip and an independent spring probe from launch through withdrawal at 2,000 steps/s. Surface, edge, self and continuous contact are on. These specimens select velocity response, a 0.5 mm interbody band matching the continuous minimum gap, exact beam lengths and still air without drag. The recorder copies solver coordinates. It never prescribes the break, rebound or retirement of a face.

The three 200 mm cells share eight 1 kg nodes. In the two tear cases the halves start at ±5 m/s. The 10 kN/m links have 100 N proof load and an expansion limit of 0.32 m with rupture enabled. Three links span the middle, including a longer diagonal. At least two different release times are required. Only the two triangles spanning the failed links may retire. This uses the [tensile coupon mechanism](../crates/engine-softbody/tests/hood_rupture.rs) with zero beam damping.

| Probe path | Tear complete | First impulse | Smallest live face gap along Z | Exit at 90 ms | Contact work |
|---|---:|---:|---:|---|---:|
| Intact middle | — | 29 ms | 0.482 mm | 146.8 mm clear | −0.068 J |
| Torn middle | 19.5 ms | None | — | All five nodes behind | 0 J |
| Adjacent detached face | 19.5 ms | 29 ms | 0.499 mm | 115.5 mm clear | −0.066 J |

### Why the gates matter

- The 0.5 kg probe has a 5 g tip, four spring legs and a braced square base. The legs store and release energy during contact. A freely hinged two-node probe could buckle sideways and made withdrawal sensitive to the launch point. The truss carries lateral load without a guide or a scripted reverse velocity.
- At 5 m/s the 145 mm launch gap closes in 29 ms. The collision window includes one step for the gap and one for launch phase. Check every probe node against every live face at each step endpoint by independently projecting onto XY. Reject a signed Z crossing and any loss of projected winding. Closest approach must be within one step of travel plus the 0.5 mm gap. Require final global clearance over 10 mm, four free-flight steps. A clear passage instead requires ballistic tip travel within 0.01 mm and no blocked nodes.
- Reversing the probe's centre-of-mass motion requires at least 2.5 N s of normal impulse. An elastic reversal at unchanged speed transfers 5 N s. The struck fragment must gain transverse angular momentum, while the untouched half receives less than 0.0001 N s of net normal impulse. Sum all node momenta and angular momenta around the moving system mass centre. Subtract uniform gravity's impulse for the completed kicks, since the first step starts with zero force. Bound drift at 0.0001 N s and 0.001 N m s, below 0.01% of incident momentum and 0.5% of its moment over a 100 mm arm, respectively. Require unchanged mass every step.
- The probe alone arrives with 6.25 J. Charge the 5% contact limit against that, even when the tensile launch adds 100 J. Compare the continuous impulse work with the ledger independently, count the ordinary pass and self-contact, and reject net mechanical gain over 0.001 J. Beam loss is about 33 J in both tear cases. It includes plastic work, released elastic storage and integration error. This is a mechanism check, not a material fracture-energy calibration.
- The additional test repeats all three paths at +0.73 and −1.3 radians about Z with quarter- and three-quarter-step launch shifts. Tensile speeds are 4.5 and 5.5 m/s respectively.

With an earlier 10 g tip, the default position response failed the tighter momentum check on the detached face in exploratory testing (0.00049 N s and 0.00198 N m s drift). The velocity path passes. This is CPU evidence for a prescribed tear path and a subsequent collision in flight. Landing, arbitrary crack paths, resolution-independent toughness, production rendering and GPU equivalence remain separate checks.

## Mounted glazing and a second strike

A 0.3 kg triangular fragment connects to a fixed frame by six brittle links. After failure those links must release all six surrounding faces, leaving the central triangle collidable. Three additional 5 kN/m film ties in the second specimen retain the fragment. The nominal probe hits at 10 ms. Both specimens run for 90 ms.

- A 300 N tie at 200 kN/m first fails at 1.5 mm extension. A centred normal displacement of a rigid triangle with 261.5 mm radial links gives approximately 28.05 mm at first failure by Pythagoras. Allow 6 mm, one step at the speed a single 0.1 kg node would reach if it took all 6.25 J. Check every tie against its actual extension every step. After onset the fragment can rotate and unload individual ties, invalidating the symmetric formula for the last failure.
- Both nominal specimens release at 22 ms, at 29.34 mm bare and 29.26 mm backed. Frame displacement stays below 1 μm. Bare glass travels 400 mm and the probe tip finishes 117 mm beyond the frame. Film limits travel to 81 mm and reaches 125 N per most loaded tie, below its 250 N limit. A 120 mm tie would reach 250 N at 170 mm length, about 120.4 mm normal travel in symmetric motion. The fragment must clear the probe by over 3 mm, return to within 1 mm with fresh CCD contact and send the probe back out. All eight paired rotations and step phases pass for each construction.
- Total contact work is −0.066 J bare and −0.237 J backed, including the return collision. These runs test release and retention of a predefined fragment. They do not solve free crack paths, the whole interlayer surface, glass optical effects or calibration to a specific laminate.

### Unresolved contact-mass sensitivity

Both fixtures use a 0.5 kg spring probe with 10 kN/m small-deflection axial stiffness. With inelastic stops at speeds v and 2v the leading contact-energy scale is (1 + 4) × tip mass / total mass. A 1% tip mass is the resolution target for a 5% loss budget. This sizing estimate cannot guarantee the result. The measured work still gates each run.

Changing only the mass distribution to 10 g at the tip and 490 g at the base leaves mass and incident energy unchanged. The backed specimen loses **0.480 J (7.68%)**, exceeding the same 0.3125 J limit. This is a reproducible open failure of the coarser contact representation. Run the following diagnostic to see the failure with all normal assertions intact.

```sh
RUBBLE_LAB_PROBE_TIP_G=10 cargo test --locked --offline --profile fast -p engine-softbody-authoring --test host physics_lab::bench::specimen_matrix -- --nocapture
```

A preliminary one-node pane with two immovable corners per triangle also exhibited excessive contact loss during rigid impact-zone formation. Its support was directly inside the collision stencil. The mounted specimens instead isolate a finite moving fragment with separate perimeter supports. The simpler stencil remains an engine investigation.
