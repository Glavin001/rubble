# Two-car offset trials against NHTSA 7371

Keep the vehicle changes experimental. The front cover can tear, local clips
can release and a lamp can hang from the cover after losing its body mounts.
The struck car still moves too early and retains too much front structure.
The appearance of its hood follows the physical error.

The [recording procedure](../../../.cursor/skills/vehicle-contact-debug/SKILL.md#screen-a-new-two-car-assembly-against-the-same-7371-cameras)
uses the [front assembly export](../../../.cursor/skills/vehicle-crash-validation/SKILL.md#front-cover-intervention-order-for-the-paired-offset-test).
The local study has nine entries. Use the rig digest to distinguish future builds.

| Entry | Intervention | Decision |
|---|---|---|
| Original | Prior paired capture rig | Keep as control |
| Hinges | Local hood hinge restraint | Better striker span alone cannot justify adoption |
| Reinforcement | Local front attachment radius | Reject as default. Higher wall limit counts |
| Cover | Local retention and sheet rupture | Independent physical damage is possible |
| Combined | Hood and cover trials together | Both covers retain all their primary clip groups |
| Ligament | Single strip force bound | Reject as default. Failed the 100 mm outer pulls |
| Patch | Width bound from the span of the attachment | Passes 18 pull controls. Both cars release a clip group |
| Grille | Patch plus centre upper grille contact | Use for the full comparison and withdrawal below |
| Seams | Grille plus the same plastic travel bound at lamp ties | Two extra striker ties release. Limited target improvement |

### Paired Chrome WebGPU results

Grille rig `dcf17c2cd806`, 1456.8 kg each, self-contact, continuous contact,
surface, wall and edge rules on. The 115 km/h striker approached at
112.22 km/h with about 53.6% projected cover overlap. The real cars were
1345 kg each, with 112.7 km/h approach and nominal 50% overlap. Both are
15° offset into a stationary car. Use as a screen across different designs.

| Reading, A striker / B target | Film or test record | Original | Grille |
|---|---:|---:|---:|
| Projected hood span left at +94 ms | 51 / 28% | 41 / 73% | 52 / 78% |
| Roof marker travel along track at +94 ms | 215 / 52 cm | 218 / 74 cm | 220 / 72 cm |
| Maximum bar setback at inspection | 554 / 648 mm | 339 / 377 mm | 369 / 364 mm |

The revised live hood faces retain 53 / 72% at this key. Check the physical
load path first. A projected shoulder slice can also shorten by rotation or
occlusion. The real six measurement stations and the simulated eleven live
bar landmarks differ. The first 300 ms peak on Grille was 712 / 578 mm.
Measure again at 5.5 s. The earlier peak cannot stand in for permanent damage.

With pose-selected throttle after braking, the 50 and 115 km/h runs both
passed powered travel and sampled collision checks on Grille. At 50 the gap
went from 2.56 to 19.93 m under power. At 115 it went from 2.67 to 16.83 m.
Both already separated before throttle. Each had 331 sampled poses and
11,000 continuous steps with zero residual crossings in the monitored set.
Neither check excludes painted intersections. The full drives logged 2.56
and 21.19 kJ removed by continuous impulse work respectively.

| First 300 ms, signed kJ for both cars | Ordinary pair | Continuous incl. self | Displacement potential | Rest change release | Fracture release | Other |
|---|---:|---:|---:|---:|---:|---:|
| Grille 50 | −38.70 | −2.51 | +37.93 | 43.37 | 0.01 | −28.31 |
| Grille 115 | −43.30 | −21.33 | +39.08 | 248.47 | 0.58 | −100.72 |

Energy change equals signed work plus potential change minus both releases
plus other terms. Displacement includes ground lift and other position terms.
Other terms include unseparated damping, tires, numerical effects and external
work. Neither the contact-only sum nor material release is a dissipation
verdict. Compare Seams (`659f0275f041`) on the same clock. Signed contact work
was −42.45 and −65.58 kJ. Three lamp sites across both cars released at 50,
versus zero for Grille. Avoid tuning the ties to one frame.

### Remaining gates

1. Measure latch receiver and rail travel together before changing hood hardware.
   Correcting downward bearing alone made middle-hood lift worse. Recheck the
   small hood patch pull. It retains 38% against the existing 50% gate after
   correcting the CPU multi-site rupture rule.
2. Attribute displacement by contact pass and compare the early cabin impulse
   against matched vehicle masses and geometry. Preserve both powered checks
   and wall controls. Do not move the wall convergence limit.
3. Separate sheet edges from follower braces and surviving mounts. The
   target cover in P027 has a free end. Grille still retains all five clip
   groups on B. Neither its eight broken internal links nor a broken lamp
   bolt reproduces that condition. Obtain component data before changing
   proof strengths.
