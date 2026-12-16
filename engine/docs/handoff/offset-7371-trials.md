# Two-car offset trials against NHTSA 7371

Keep the vehicle changes experimental. The front cover can tear, local clips
can release and a lamp can hang from the cover after losing its body mounts.
The struck car’s sills advance too far early on and its hood stays too long.
The appearance of its hood follows the physical error.

The [recording procedure](../../../.cursor/skills/vehicle-contact-debug/SKILL.md#screen-a-new-two-car-assembly-against-the-same-7371-cameras)
uses the [front assembly export](../../../.cursor/skills/vehicle-crash-validation/SKILL.md#front-cover-intervention-order-for-the-paired-offset-test).
The first nine entries provide the following controls. Use the rig digest to distinguish future builds.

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

### Later controls and findings

Compare the same 15° approach in Chrome with the same contact settings.
The 50 launch is a control. Only the high-speed launch is close to the film.
The intervals below start one solver sample before the first opposed kick
and end 300 ms later. Continuous includes self-contact. The part impulse
table in the trial viewer uses world axes and disjoint rows. Its latch
entry is direct contact on the hood centre node, not the force through the
four latch beams.

| Kit variant | Launch km/h | Ordinary kJ | Continuous kJ | B hood visible / live at +94 ms |
|---|---:|---:|---:|---|
| Edges 91866c8cd | 115 | −40.29 | −20.92 | 78 / 73% |
| Same, target x 0.16 m | 115 | −32.64 | −30.94 | 79 / 75% |
| Same, target x 0.38 m | 115 | −35.98 | −23.98 | 86 / 80% |
| LocalRail 888079fb6 | 115 | −38.85 | −25.99 | 81 / 79% |
| Orphan 76437f194 | 115 | −36.91 | −23.36 | 79 / 74% |
| Orphan 76437f194 | 50 | −36.73 | −6.33 | control only |

- **Hood.** The layer-weighted rupture rule fixed the small patch pull,
  retaining about 80% with the large pull at 100%. The active shoulder
  in the film retains 28% of its initial projected span on B and 51% on A.
  The repeat discrepancy on B survives 50.2, 53.6 and 62.5% measured
  overlap. Edges A retains 57%. Do not infer crush depth from the outline.
  In cabin coordinates B’s latch node lost only 147 mm of forward reach
  against 365 mm at its shoulder. A lost 551 and 683 mm respectively.
- **Motion.** Use the original binary channels and metadata listed in
  [offset_instruments.py](../../tools/vehicle-kit/impact/detail/offset_instruments.py).
  At +94 ms B’s roof disk travels about 52 cm on film. Its CG-labelled
  instrument gives 75 cm and its two front sills give 74 and 76 cm under
  fixed initial projection. The real A longitudinal CG channel failed.
  At +64 ms the historical LocalRail B hinge feet give 41 cm against 27 cm at the test sills.
  This starts before the late rebound. The instrument axes rotate and
  kit sensor locations are approximate. Compare the same mounting point.
- **Springback.** LocalRail’s struck steel landmark moves back 540 / 606 mm
  at +94 ms and retains 346 / 488 mm at +300 ms. The elastic reconstruction
  in [offset_rebound.py](../../tools/vehicle-kit/impact/detail/offset_rebound.py)
  matches total recorded storage to within 7 J on this capture. Aft body
  and cradle unload more than the steel mounts. That does not identify the
  path of each joule. Keep the power and settled geometry checks separate.
- **Release.** Orphan adds 18 failure dependencies to 14 cover braces
  whose supporting face can disappear. The 115 launch releases outer
  clip 2 on each car, while 50 keeps all cover clips. The target retains
  its inner connections. Counting broken braces overstates actual tears.
  The optional rim drawing follows the two lips when the path around a
  crack tip remains. Compare only with identical 2 kHz load hashes.
- **Wheels.** The bent-hub experiment aligns camber with the measured hub
  more closely. Straight-line drift increased. Keep it experimental.
  The independent half-wall wheel envelope still exceeds the limit with
  a raycast tyre. A paint adjustment cannot fix the missing wall reaction.

Remaining gates include the high-speed target hood fold, residual steel
profile and cover peel, the early sill pulse and the independent upright
tyre check. Match geometry and weight distribution before using the
reference for material calibration. Do not weaken a joint to match a frame.

### Hinge, rim and cover controls

From engine/ use `FRONT_TRIAL=brace`, `rim` or `both-covers` with
`bash tools/vehicle-kit/front-trial.sh "$out"`. Brace adds a fourth pin
support and revised seating. Rim closes three gaps in the physical hood
rim using the existing skin budget. BothCovers applies the front site
rating policy to the rear as well. All three are experimental. The
chained checks stop at a failed wall control. To diagnose an existing
export independently, set candidate to its absolute path and short to
its Chrome trial. Use site=front for Rim or site=1 for BothCovers.

```bash
KIT_CORNER_RIG="$candidate" FE_COVER_TAB=patch FE_COVER_SITE="$site" \
  cargo test --profile fast -p engine-softbody-authoring --test kit_bumper_sites -- --ignored --nocapture
"$PY" -I tools/vehicle-kit/pull_check.py "$candidate" --paired --out "$candidate-pulls"
"$PY" -I tools/vehicle-kit/impact/detail/offset_loads.py "$candidate" "$short" --trial --require-pivots --require-rim
```

Rim passes all 34 front pulls. The struck striker edge starts at 247 mm.
At +300 ms it extends to 341 mm with Brace and stays at 247 mm with Rim.
At half overlap the corresponding lengths are 327 and 239 mm. The
target shoulder discrepancy persists. At +94 ms in the nominal run the
roof-aligned span remaining is 32% on film and 78% on the live mesh.
The centre tape retains 89% and 86% respectively. Check the neighbouring
sections on the 15 visible keys. A ray across the visible hood is a
projection and can cross different material as the hood rotates.

Chrome WebGPU, midsize, both vehicles, self-contact and continuous contact,
first 300 ms. Signed contact work in kJ includes self-contact.

| Trial | Ordinary | Continuous |
|---|---:|---:|
| Rim | −38.68 | −21.40 |
| HalfRim | −44.34 | −21.11 |
| BothCovers | −41.32 | −23.08 |

At 5.5 s on Rim, attached reinforcement points span 69 to 382 mm on A
and 80 to 397 mm on B. NHTSA 7371 records −70 to 554 and −55 to 648 mm.
The spread is substantially narrower even allowing for a translation
of the reference frame. Station positions and vehicle designs differ.
Both Rim withdrawals (50 and 115 launch) pass the sampled checks. The
cars already have clearance when throttle starts. The separate half-wall
control still fails the tyre and lens clearance checks.

Selecting both ends for the site check on a front-only export catches
rear directional capacities of 34 to 50 kN per site. BothCovers restores
one 6 kN rating per site and passes the same 34 front pulls. Neither
trial releases a rear site. On A, large rear movement relative to the
cabin accompanies only 1.4 to 4.0 mm additional separation locally.
Check test equipment before attributing the rear cover displacement
to fastener failure. On B all seven right front site groups survive and
the lamp remains covered at +134 ms. The real cover has swung clear.

## Internal supports across the tear

Run the Rim control against `FRONT_TRIAL=full-cut` (Cut) or
`FRONT_TRIAL=receiver` (Direct). Both are separate trials. Direct moves
the hood striker and its seat, which also affects the links chosen for
the engine and bumper. Keep the same generator settings on replay.

On the struck car in the 53.5% overlap test the cover splits at +16.5 ms.
Rim retains 13 virtual braces between surviving patches. Cut releases
all 13 in that step. The independent face check agrees at all 36
car snapshots in each recording. The 50% overlap control has no such
bridge on either rig. The two Cut withdrawals (50 and 115 km/h launch)
pass all 331 samples each. A withdrawal pass does not imply an accurate
crush profile.

| Chrome midsize, 115 launch, first 300 ms | Ordinary kJ | Continuous kJ | B visible / live span at +94 ms |
|---|---:|---:|---:|
| Cut | −44.10 | −18.77 | 80% / 74% |
| HalfCut | −44.34 | −21.11 | 82% / 78% |
| Direct | −40.02 | −29.69 | 79% / 73% |

Signed work includes both cars and self-contact. The corresponding film
section retains 28%. All three exports (Rim, Cut and Direct) pass the
same 34 component pulls. The right cover remains under B's headlamp
at +134 ms on Cut. Internal release alone does not explain the peel.
Use the [brace comparison procedure](../../../.cursor/skills/vehicle-contact-debug/SKILL.md#check-for-virtual-supports-across-a-torn-front-cover).

### Separate clip opening, tie rotation and visible peeling

Hold the lamp in view with `offset_peel.py RIG RUN STUDY/brace/fast --trial
--html peel.html` and open `peel.html?ms=134`. Use the marker-relative
paint edge as well as the fixed paint fraction. At +134 ms the film
moves 114 px (108–120 over the search variations), Rim 6 px and Cut
11 px. On Cut the lower link to the right lamp changes its vector by up to
181 mm in lamp coordinates but only gains 5.8 mm in length through +170 ms.
The lamp housing fit has 9.7 mm maximum RMS residual. This long diagonal
cannot measure a small tab opening directly.

Two rejected diagnostic copies of Cut checked whether this alone explained
the discrepancy. Removing just the lamp-to-cover ties gives 18 px. Adding
a second lamp direction per grip with shared strength gives 15 px.
Both retain paint below the lamp, and both fail component controls.
Their signed ordinary / continuous work on both cars with self-contact
through +300 ms is −44.00 / −21.15 and −46.34 / −27.61 kJ respectively.
Do not infer a calibrated joint strength from either screen.

For the local seat at the outer corner, record both sides including the
unloaded tail. The distance in metres starts at index zero in `gapM`.
These are two distinct material points even where they have no direct beam.
The 14 mm initial separation is below the hardware minimum. A small pull
can rotate a mount and open these points by several centimetres without
losing a link. Check both the local and opposite grips before changing
the release mechanism.

```bash
KIT_PULL_GAPS=bpf3r:b13r,bpf3l:b13l "$PY" -I tools/vehicle-kit/pull_check.py \
  "$candidate" --paired --out "$candidate-seat-pulls"
```

### Fit the finished hood corners

Use `FRONT_TRIAL=lip` with a NumPy-enabled `PY`. This adds the
finished outer panel section to FullCut and checks both ends of the
export against its GLB. The old shoulder protrudes 67 mm and sits
26 mm low. The four corrected stations land within 0.03 mm.
Repeat `offset_corner.py RIG RECORDING --require-fit` on each trial.

| Chrome midsize, 115 launch, through +300 ms | Ordinary kJ | Continuous kJ | A visible at +94 | B visible / live at +94 |
|---|---:|---:|---:|---:|
| Lip, 53.5% | −44.56 | −23.29 | 46% | 77% / 76% |
| HalfLip, 50% | −47.59 | −20.15 | 52% | 80% / 84% |

Work includes both cars and self-contact. All 34 component pulls pass.
On Lip the loaded outer station on B reaches 1 Ns at +35 ms, 22 ms
earlier than Cut. Central setback falls from 163 to 115 mm by +94 ms.
The drawing and contact fit improved while the fold discrepancy persists.
C004 shows B's other flank. Read T on the film as target (our B) and
B as bullet (our A). Never match the two cameras by screen order.

### Compare the same part of the cabin

The historical midsize `sillM` tracks the lower hinge pillar. Refresh
the budget with `offset_loads.py` before comparing forward sills. The
viewer preserves the historical series in pink and leaves the true sill
reading blank on older midsize runs. The fitted compact has a separate
forward sill station. Exact instrument mounting locations are unknown.

On Lip at +64 ms the target hinge feet travel 406 mm, its forward sills
368 mm and the virtual roof-mounted point at initial CG 225 mm. The
test sill mean is 273 mm. Compare the sensors individually. On the same
run the front roof-to-sill chord grows by 93 mm on average. A changing
roof angle can move the projected point even with no local shortening.
Use `offset_cabin.py` for direct distance changes and a check that
removes one roof anchor at a time.

### Hood bearing direction after panel fitting

Run `FRONT_TRIAL=seals` beside Lip. This experiment reselects push-only
hood supports after final panel fitting, including the mirror of each link.
It checks the seat direction again on the finished export. The original
21 links become 22. The change redistributes local stiffness, so treat this
as a whole authoring trial. The experiment remains off by default.

With two Chrome recordings on the same launch, run
`offset_seals.py LIP_RIG LIP_RUN SEATED_RIG SEATED_RUN DIRECTORY`.
The viewer projects the hood and body ends into C004. The two traces
sum positive and negative vertical spring forces separately at 2 kHz.
These exclude damping, other constraints and collisions. On target B,
through +94 ms the estimated downward impulse falls from 76 to 0 N·s,
while upward rises from 78 to 237 N·s. This isolates a reversed reaction.
It does not explain the missing target fold.

| Midsize at 115 launch | Ordinary kJ | Continuous kJ | A visible at +94 | B visible / live at +94 |
|---|---:|---:|---:|---:|
| Seated, 53.5% | −40.86 | −22.46 | 49% | 76% / 79% |
| HalfSeated, 50% | −42.04 | −23.45 | 62% | 81% / 79% |

Work through +300 ms includes both cars and self-contact. Both hood
hardware and 34 paired component pulls pass. B still retains 86% of
the section at +42 ms at 53.5% overlap, up from 78% with Lip. The
reference estimate is 28%. See also the earlier CPU control at 6e5024b95.

The Seated export also fails the independent S11 run 3 Edge check.
At 500 ms the raw front cover edge 17917–17495 reaches 1.668 times
its initial length. This scan precedes visual tear processing. The
Edge control returned no contact work reading. Keep this as a failed
control even if the released surface later hides the offending triangle.

### Check the actual plastic grip on each side of a lamp

The fitted parts carry four sampled contacts from a box. These are
estimates. Do not call them measured fastener locations. Run
`python3 -I tools/vehicle-kit/lamp_seats.py RIG --out seats.json`
on the audited independent-tab export. The outer limit is two patch
radii (300 mm). Use `--local` to reject any endpoint more than one
radius (150 mm) away. A valid reduction can fail this tighter check.

`FRONT_TRIAL=seam` is an experimental alternative to Lip. It samples
actual lamp and cover triangles at their interface using a 30 mm maximum
gap and preserves four independent sites per side, separated by at least
120 mm. Treat these distances as authoring assumptions. Source sampling
cannot guarantee a nearby physical grip. On the first trial, six of
eight sites put both spring ends within 150 mm, up from two. But the
right lower grip still ends 223 mm away. Both 2 m cover yokes release
far-side links, and the 0.5 m left lamp pull fails to release any.
Do not adopt it or reduce the material ratings to force a release.

A separate diagnostic used a shared-capacity torsion spring on each lower
grip. All 34 pulls passed. At +134 ms the right cover edge moved just 14
pixels (−10 to 14 across probes), with all seven restraints intact.
Chrome 115 launch, both midsize cars with self-contact through +300 ms,
signed work −45.00 kJ ordinary and −27.72 kJ continuous. This experiment
does not justify adding angular constraints to the production assembly.

### Check release on the finished cover

`FRONT_TRIAL=micro` adds a shared packed support for sub-resolution
front cover edges to the Lip trial. In S11 run 3 at 250 Hz, the maximum
stretch of the released surface fell from 1.607 to 1.558. The new export
also passed at 60 and 2000 Hz (1.559 and 1.574). These are observations
of one CPU physics cadence. The Edge runner has no contact work reading.
Only the .rskin file changed. The two 115 km/h Chrome captures have
identical recorded node data and work series through +300 ms (ordinary
−44.56 kJ and continuous including self −23.29 kJ). Their file hashes
differ because the recording includes the asset digest. The adjustment
cannot resolve the struck hood. S01 run 5 still failed on the outer hood
with 1.606 at 192 ms and 1.498 kJ removed by continuous contact.

### Separate the exposed edge from the motion of the hood

C010 shows A obscuring B's shoulder by +42 ms. In C009 compare the
smaller quartered marker nearest the windshield to the roof disk along
the projected roof stripe. The two markers on the hood also give a
second reading, independent of its outline.

| B at +94 ms | Film | Road | Rim | Brace |
|---|---:|---:|---:|---:|
| Projected roof-to-rear-disk gap closed | 22.9% | −2.0% | −2.3% | −0.9% |

The film and Brace ranges overlap at +20 and +42. At +94 the film
range is 19.9–25.9% and Brace −4.5–2.9%. Spacing between the two hood
disks at +94 still measures 89.0% versus 94.4%. This points to a
difference in where the marked area travels. It does not establish
a hinge break or an amount of permanent crush. Lens distortion, height
and sticker location remain outside the pixel and yaw sensitivity check.
Run offset_disk_view.py on the paired folder to see the registered
images, toggle the shoulder slice and download the measurements.

### Resolve the hood support spacing before adjusting steel

Use `FRONT_TRIAL=pitch` to add FE_HOOD_PITCH_FIT to Micro. The gap
between the foremost two centre samples spans 426 mm. Near the fold
the original offset changes by 25 mm over a 13 mm paint edge. Use a
smooth lower bound on the longitudinal binding width over the gap.
The lateral and orientation kernels are unchanged. A hard minimum
over half a pitch made an inner edge worse (1.712) and was rejected.

All 16 S01 and S11 replays pass the raw stretch check. Peak inner and
outer hood stretch are 1.442 and 1.447. The exported drawing weights
match the rebind test byte for byte. Only .rskin changes versus Micro.
Both Chrome runs have identical recorded trajectories (115 launch,
ordinary −44.56 kJ, continuous including self −23.29 kJ over +300 ms).
This is a drawing correction and cannot fix an incorrect cabin pulse.

Use `offset_disk_view.py PAIRED REVIEW --trial "Label=SHORT"` with a
verified 115 launch paired movie folder. Repeat --trial for each sparse
recording. The same four keys are mandatory. Each trial supplies its
own marker observations, tape endpoints and film hashes. The movie
only seeds the roof search. A missing disk fails the build. The JSON
review flags disjoint yaw and location ranges for individual keys.
These are image discrepancies. Use a pair of matched vehicle
configurations before drawing conclusions about material behaviour.

At +94 ms the initial proportions explain a small part of the marker
difference. With Brace's initial proportions the film would read 19.7%
rather than 22.9%. A separate correction for roof scale gives 21.9%.
Neither calculation reveals the concealed metal cowl.

### Separate component controls from the two-car outcome

`FRONT_TRIAL=pitch` passed all 48 ordinary and 48 guarded CPU controls,
the raw matrix, the three release cadences and the loaded corner. Use it
as a binding control. It does not establish real-world crash agreement.

`FRONT_TRIAL=grips` generates and checks four independent lamp bonds per
side. The 34 paired pulls and 48 ordinary controls pass. S11 run 7 Edge
still reaches 1.630 on a 9.49 mm bumper edge (30221–30222 at 476 ms).
This exceeds the limit even though the arm reach check now passes.
At +134 ms the target paint edge moves 6 px (2–10), versus 114 px on
film. All seven right attachment groups retain links.

`FRONT_TRIAL=tripod` adds three distinct front hub stations to Seated.
These are estimated hardpoints. On the generated export all twelve
links per side reach the intended stations. S01 Edge run 0 fails the
energy control (0.001054736 vs 0.001). Keep the setting experimental.
The fully generated vehicle refits spring rates outside the knuckles.
Do not substitute a hand-edited fixture for the generated comparison.

| Trial at 115 km/h launch | Ordinary kJ | Continuous kJ | B marker gap closed +94 ms | B visible / live shoulder +94 ms |
|---|---:|---:|---:|---:|
| Pitch | −44.56 | −23.29 | −2.5% | 77 / 76% |
| Grips | −40.35 | −23.93 | -2.3% | 77 / 74% |
| Tripod | −36.34 | −24.80 | 5.4% | 72 / 76% |
| Tripod at half overlap | −48.15 | −17.67 | 5.7% | 78 / 78% |

Signed work covers both cars through +300 ms, including self-contact.
The Edge control provides no separate contact work measurement.

### Separate hinge travel from the drawing

Run the sparse marker comparison with matching `--rig` labels. At +94 ms
on Tripod, B's receiver pair moves 113 mm aft in the roof frame. Pin
motion adds 18 mm and the centre panel takes away 5 mm. The resulting
physical station moves 126 mm aft and 191 mm up. Its projection misses
the detected paint disk by 0.4 px on the 1152 px image. The projected
gap closes by 5.4% against 22.9% on film. Physical deformation contributes
8.46 percentage points, rigid motion and projection −3.26 and the
remaining discrepancy +0.21. This is one station on one simulated hood.

Two rejected sensitivity checks used Chrome WebGPU and two midsize cars
with self-contact at the same 115 km/h launch. Signed ordinary and
continuous work through +300 ms includes self-contact in the latter.

* Assigning the existing 40 kN rating to the peak initial resultant at
  each Tripod hinge yields 128 mm aft and 220 mm up, 5.6% in projection.
  Work −39.83 / −22.62 kJ. The optical discrepancy remains.
* Keeping the first pair of Lip cover seams intact by disabling rupture
  at their expansion limit gives only 8 px of target edge motion at
  +134 ms (film 114). Seven right attachment groups survive. Work
  −43.97 / −19.28 kJ. Preserving these seams alone cannot explain the
  missing peel. Do not ship either change.

### Separating a steel rim crossing from an undeformed tread

The [upright tyre sweep](../../../.cursor/skills/vehicle-crash-validation/SKILL.md#bent-hubs-and-upright-tyres)
uses a separate CPU S11 half wall at 108 km/h with Edge contact,
self-contact and the series bar enabled. This tests the raycast wheel
against a static box. It does not explain the two-car hood discrepancy.
The suspension ray points down and a vertical wall can escape it.

Peak signed depths in mm across eight placements, sampled at every
0.5 ms step. Negative means clearance at the sampled support. Energy
is the range removed by the selected wheel constraint per run. The
Edge solver does not report total contact work here.

| Midsize export digest | Upright stop | Rim | Uncompressed tread | Wheel loss (kJ) |
|---|---|---:|---:|---:|
| Lip `d291fa73` | Ordinary | −42.5 | 91.7 | Off |
| Lip | Metal only | −42.5 | 91.7 | 0 |
| Lip | Air and metal | −58.1 | 77.2 | 0 |
| Lip | Rigid tread | −136.2 | <0.001 | 3.25–4.25 |
| PinSite `a963f5bf` | Ordinary | 79.1 | 212.1 | Off |
| PinSite | Metal only | <0.001 | 136.3 | 1.21–2.18 |
| PinSite | Air and metal | <0.001 | 136.3 | 0.30–1.01 |
| PinSite | Rigid tread | −136.2 | <0.001 | 9.39–10.93 |

PinSite puts steel through the wall in all eight ordinary runs.
`RUBBLE_RIM_WALL=1` uses the authored 200 mm radius and 200 mm width
and leaves the rubber travel free. Lip never reaches that limit.
`RUBBLE_TYRE_WALL=1` assumes a rigid 336.2 mm outer radius and stops
earlier. Keep both as independent CPU controls. The visible wheel
still needs a loaded tyre shape and a measured force–deflection law.
The two-shoulder face test can miss thin posts, box edges and turning
support outside a finite face.

Add `RUBBLE_PRESSURE_WALL=1` to the metal-only control for a CPU
experiment on a single broad upright face. An ideal sealed annular
chamber starts at the authored 32 psi gauge. Pressure acts on the
flattened area with its moment about the axle. The isothermal gas
stored 0.63–0.81 kJ in Lip and 2.52–2.69 kJ in PinSite and unloaded
fully. The trapezoidal integral of pressure force along the hub paths
was −1.62 to −0.53 J and −3.84 to −2.32 J respectively. This is
sampling and integration error, separate from metal contact loss.
A 500 J free-wheel control rebounded with 499.80 J at 2 kHz.

Neither trial models rubber stiffness or a deformed tread drawing.
The separate 70 mm uncompressed tyre check still fails with air on
both exports. Keep that check independent of the passing metal sweep.

For a production port, carry the rim dimensions alongside the raycast
wheel (drive record 6 has spare z and w components) and retain the two
initial hub positions. Solve on the velocity proposal after centred
damping and before the next beam force evaluation on every schedule.
Verify shared-node ordering, energy, rebasing and CPU/GPU agreement
before enabling a default. A drawing-only correction cannot supply a
missing wall reaction.

### Tab opening versus apparent edge travel

The opt-in Retainer build (`FRONT_TRIAL=retainer`, 47b9ae9277e6) shares
each outer lamp grip's stiffness and proof and ultimate ratings across
two arms. It keeps one plastic travel per grip. The paired pulls, the
48 ordinary and 48 guarded CPU controls and the loaded corner pass.
In the right 100 mm pull, the original triangle witness at grip 3
opens 19.9 mm versus 63.7 mm on Lip. Both anchors still fail the more
local one-radius screen on some grips.

At the 115 launch in Chrome, Retainer has A visible / live 42 / 41%
and B 75 / 77% at +94 ms. The right cover edge relative to the lamp
moves −4 px at +134 ms. Seven right attachment groups retain links.
Ordinary and continuous work through +300 ms is −43.34 and −19.24 kJ
including self-contact in the second. Keep as a component control.

[Compare the CPU tab experiments](../../../.cursor/skills/vehicle-crash-validation/SKILL.md#is-a-lamp-tab-releasing-or-did-its-supporting-panel-disconnect)
using Grips (e6d050238235). All four 115 launches retain self-contact.
Work in kJ for both cars through 300 ms from each run's own first kick.
The position column is the ordinary ledger's first-order potential
estimate, separate from kinetic work and the experimental tab budget.

| CPU | Links | Ordinary pair | Ordinary self | Continuous | Position |
|---|---|---:|---:|---:|---:|
| Standard | Axial | −37.29 | −19.01 | −27.83 | +15.71 |
| Standard | Tabs | −42.77 | −19.32 | −27.06 | +22.54 |
| Velocity only | Axial | 0 | 0 | −46.71 | 0 |
| Velocity only | Tabs | 0 | 0 | −47.95 | 0 |

The two tab runs release both left lamp grips on A and the left grip 5
on B. B right stays attached. At B left grip 5 the standard run reports
+804.06 J of kinetic work plus material costs. Force integrated along
actual point travel plus material costs gives only +1.42 J. The remaining
+802.64 J includes +1413.05 J from the contact shift term and −610.42 J
from other differences between velocity and displacement. With velocity
only, the kinetic residual is −4.94 J. Release moves from +165 to +11 ms.
This changes the entire contact response. It cannot isolate how much
of the timing change comes from that one adjustment. Do not promote
either configuration on that result alone.

The tab fixture keeps connection ownership, passive followers and the
collision topology of the original links. Each end uses a rest-space
weighted point, fixed through deformation. Opening and slip share one
stroke. Negative weights reveal extrapolation. A disconnected support
cloud ends the experiment for that site and releases the original group.
This is a separate failure mode from consuming the plastic stroke.

### Is the floor transmitting load across the cabin?

`FRONT_TRIAL=floor` (25a7ca0ee075) replaces two mirrored pan stations
with existing tunnel weld locations on Retainer. It changes four body
positions and retains the original node count. The rear pair is now
at ±136.5, 231, −1552 mm and the forward pair at ±129.8, 281.1,
−1095.4 mm in left, up, forward coordinates. Four of four members now
have a path near actual welds, up from zero. All nine tunnel welds
are within reach. Twelve of 38 sill spots remain in reach. Two of
four centroid paths pass. The strict section audit remains open.

The 48 ordinary and 48 guarded CPU controls, loaded corner and 34 pulls
pass. At +64 ms the change of the distance between the middle floor
stations on A/B drops from +227/+198 mm to −11/−22 mm. The forward
sill pair changes from +113/+86 mm to −18/−22 mm. B's mean forward sill
travel at +64/+94 ms goes from 364/804 mm to 326/774 mm. The test
sills give 273/751 mm. The remaining early difference matters.

The forward supports can still travel farther apart than the available
sheet path of 392.7 mm, including 353.2 mm of unfolded steel and two
short offsets. The diagnostic strip (1dbd6107bf96) uses one tributary
width of 24.53 mm, 2.188 mm thick, with 133.1 mm slack and 16.42 kN yield.
It adds no mass or damping. It assumes an intact joint. At 50% projected
overlap peak excess falls from 71/64 mm to 6.1/5.5 mm. At 53.5% it falls
from 39/66 mm to 4.8/5.4 mm. Peak elastic energy immediately before
the material update at +52 ms is 274/153 J at 50%. The corresponding
trial spring forces approach 132/99 kN. Check timestep sensitivity and
joint release before promotion. Reconstructed elastic energy passes the
10 J residual screen on Strip. The unmodified 50% Floor control misses
that screen on A by 1.85 J. Keep the original limit.

### Separate material, attachment and placement effects

Two generated midsize cars, 115 km/h launch, tyres on ground, Chrome
WebGPU at 2 kHz with self-contact and continuous contact. Signed work in
kJ for both vehicles through +300 ms from each run's first opposing
impulse. Continuous includes self-contact. The final columns show
projected visible / live hood span left at +94 ms. The hand-traced
film sections retain 51% and 28%. The 58% runs change lateral placement
to check the hood markers. They are sensitivity runs only.

| Trial | Cover overlap | Ordinary | Continuous | A % | B % |
|---|---:|---:|---:|---:|---:|
| Floor | 53.5% | −44.41 | −21.97 | 50 / 54 | 75 / 72 |
| Floor | 50% | −35.74 | −26.60 | 49 / 51 | 81 / 79 |
| Strip | 53.5% | −44.37 | −21.49 | 49 / 53 | 76 / 73 |
| Strip | 50% | −37.32 | −26.58 | 52 / 54 | 78 / 78 |
| Cover tension | 53.5% | −39.71 | −22.33 | 44 / 46 | 75 / 72 |
| Cover tension | 50% | −36.41 | −25.09 | 56 / 54 | 78 / 76 |
| Cover tension + hood lip | 50% | −41.26 | −26.91 | 64 / 65 | 77 / 77 |
| Floor + three tensile hood edges | 50% | −38.68 | −24.19 | 40 / 39 | 82 / 79 |
| Floor + fender triangle | 50% | −41.62 | −26.35 | 62 / 64 | 75 / 76 |
| Floor | 58% | −39.46 | −28.60 | 48 / 55 | 76 / 73 |
| Floor + three tensile hood edges | 58% | −32.50 | −25.46 | 48 / 55 | 78 / 76 |

`FRONT_TRIAL=tension` (2ec004d31681) preserves the 419 N compression
rating and uses the full polymer strip in tension (2233 N) on 84 links.
It passes the import test but fails six large peel pulls. At +134 ms
the cover moves 11 px relative to the fender disk versus 8 on Floor
and 112 in C004. Seven right attachment groups still have links.
The arch clip releases at +248 ms. Even the independent fender pickup
experiment (c026dba2231a), with three directions to the linked fender
nodes 1, 7 and 9 and a shared capacity per grip, leaves a 7 px paint
edge shift relative to the lamp. All 34 pulls pass but the factory
body-site guard fails. Do not weaken that guard to accept this export.

The fitted compact (55e2f05b07d6) has a 558 mm hood in plan compared to
971–972 mm on the midsize. It lacks separate lamps, fenders and a
rupturing hood. Its initial loading also differs. At 50% overlap the
compact rolls in at 112.67 km/h and B retains 68/75% at +94 ms. At 57%
it approaches at 112.68 km/h and retains 51/51%. Ordinary/continuous
work is −34.45/−16.23 and −63.34/−11.91 kJ respectively. The same two
points on B span 43% and 33% in the overhead image at that instant.
Contact geometry, occlusion and the choice of section all matter. The
metal rim proxies drop up to 107 and 88 mm below the flat road. Neither
case passes physical validation.

### Compact controls for early transfer and panel release

Use the same 15° launch, rolling contact height, 50% cover overlap,
2 kHz Chrome WebGPU and self-contact. Both cars weigh 1,258.5 kg in the
simulation. Compare B's mean sill travel along the track in mm at three
instants. The two work columns give signed kJ across the pair up to
+300 ms. Continuous includes self-contact. Both hood columns show
visible span / span between the outermost surviving triangles at +94 ms
as a percentage of the initial projected section.

| Trial | B +42 | B +64 | B +94 | Ordinary | Continuous | A % | B % |
|---|---:|---:|---:|---:|---:|---:|---:|
| Test film and integrated sill instruments | 69 | 273 | 751 | — | — | 51 | 28 |
| Fitted | 89 | 335 | 813 | −34.45 | −16.23 | 48 / 75 | 68 / 75 |
| Sheet rupture | 88 | 339 | 814 | −35.67 | −17.48 | 48 / 13 | 62 / 93 |
| Rupture + shared clip rating | 85 | 332 | 751 | −64.54 | −12.30 | 79 / 81 | 95 / 93 |
| Rupture + local hood hardware | 89 | 350 | 826 | −26.40 | −14.30 | 42 / 60 | 85 / 82 |
| Rupture + independent fenders | 86 | 305 | 730 | −85.24 | −15.71 | 76 / 18 | 83 / 90 |
| Rupture + independent fenders and lamps | 95 | 334 | 828 | −37.98 | −15.02 | 31 / 17 | 74 / 56 |

The last row uses 2916e919decd. All four left lamp sites release by
+20 ms on A and +17.5 ms on B. Neither cover loses a main mount by
+134 ms. With independent fenders, the ordinary body-only carrier
search overlooks the reinforcement module and infers two body bolts.
Use offset_capabilities.py --fitted-cover to expose this wrong path.
The ordinary six-part geometry and rupture checks alone miss it.

Sill positions are approximate. Do not read the film disk as the CG.
At +94 ms the film disk on B moves 523 mm while the integrated sill
instruments give 751 mm. A match at one instant still leaves early
transfer, angular motion, tears and the depth of crush to check.
In the sheet-only trial, gaps leave just 61% filled inside the 93%
bracket on B. Use the union of live intervals to measure these gaps.
A projected gap by itself says nothing about how many cracks formed.
The runs above remain diagnostics, including the visible wheel-floor
error. Keep the separate CPU rim-contact check and signed work ledger.

### Local cover grips and the first 42 ms

The fitted compact control a4fb71412b34 uses local upper mounts, a
single hinge pickup at each end of the hood, the local latch, terminal
brace release, and independently rated side grips. Reproduce with the
[paired diagnostic commands](../../../.cursor/skills/vehicle-crash-validation/SKILL.md#trace-a-fitted-7371-mismatch-from-film-to-force).
Chrome WebGPU, self-contact, 2 kHz, 50.01% cover overlap, 1,258.49 kg
each, 112.48 km/h measured approach. A simple addition of payload cannot
match the published B longitudinal CG within the car. See offset_profile.py.
The compact and the test are different assemblies.

| Control | A / B visible at +42 ms | A / B visible at +94 ms | Ordinary / continuous kJ through +300 ms |
|---|---|---|---|
| Film | 69 / 28% | 51 / 28% | — |
| Local grips and hinges | 37 / 45% | 55 / 43% | −22.55 / −14.36 |
| Same, 64 mm lateral shift to 53.95% overlap | 52 / 54% | 52 / 68% | −22.04 / −19.14 |
| Shared engine bracket proof | — | 31 / 51% | −32.50 / −16.96 |
| Local front and rear flanges | 52 / 49% | 65 / 63% | −21.95 / −29.20 |

At +20 ms B retains 83% of the projected hood against 60% in film.
The first internal hood break on A occurs at +34.5 ms. At +42 ms A's
full projected skin spans 54% and the fixed physical section retains 53%.
Blue paint hides ten of twelve missing pixels. All 45 shared rays through
live faces put B above A, with median depth separation of 136 mm.
Neither the silhouette nor the depth comparison proves penetration.
B's forward sill motion leads by 20 mm at +42 ms, but the mounted proxy
leads by just 7 mm. The sill starts behind and catches up around +25 ms.

The B right grip releases at +13.5 ms and its separation grows by 301 mm
by +134 ms. Both cars lose five of nine main clip groups. Neither hood
loses its latch or hinges. B does not split into separate hood pieces.
At the 50 km/h launch the B grip releases at +63.5 ms yet its gap grows
by only 3 mm at +134 ms. Signed work at this lower speed is −10.56 /
−1.19 kJ. Neither release time proves a particular fastener broke in film.

Through +300 ms at the faster launch the pair loses 310.73 kJ of
mechanical energy. Net work by beams including centred correction plus
the change in stored energy accounts for −219.75 kJ. The 200.12 kJ of
material release includes 2.84 kJ at fracture and must not be counted
again. Queued non-pair work is −13.22 kJ. Body-to-road work is −15.60 kJ
and wheel impulses contribute −25.25 kJ. The rest is the two signed
contact columns above and rounding. Displacement work is a separate
diagnostic. The measured nodes hash stayed identical with tracing on.
The left lower bumper sample on each car alone contributes −5.58 /
−8.15 kJ as it scrapes the ground. Peak depth reaches 61 / 53 mm.
This is an unresolved ground-contact error.

Each car passes powered travel in the pose-selected withdrawal and the
331 sampled poses show no monitored inter-car crossing. The gap grows
from 4.23 to 17.65 m at the lower speed and 11.68 to 20.44 m at the
higher speed. Both separate before power is applied. At 5.5 s the
faster pair retains maximum reinforcement setback of 361 / 345 mm.
Compare the survey range (maxima 554 / 648 mm) cautiously given different
stations. None of the variants in this table meets physical acceptance.

### Separate a floor crossing from a folding error

A fresh 2 kHz height trace of the same compact control revealed that
both lower front cover samples initially crossed the floor *before*
continuous response. From that first crossing to each low point, the
moving constraints then added 87 / 75 mm of downward displacement while
other motion opposed it by 28 / 22 mm. Measuring only the velocity kick
missed part of this displacement. Use the pre-response heights in
offset_sink.py. A support reacting after a crossing cannot prevent it.

The experimental CPU guard checks only clear starts. A road impulse
alters the trajectory seen by the other car and can put the same corner
back in contact. Repeating the individual projections alone exhausted
20 rounds on 88 steps and 84 rounds on 90 steps. The joint solve applies
the road reaction at the rotating impact zone's mean contact arm, then
rechecks moving panels. Metal rim support is a separate control.

CPU reference, 115 launch, 1,367 steps including approach, both cars,
continuous response and self-contact. Compare only within this table.
Clearance in mm, signed whole-step work in kJ. Continuous includes the
road response where enabled. Never subtract local impulse work from it.

| Body and rim controls | Body minimum A / B | Rim minimum A / B | Ordinary | Continuous |
|---|---|---|---:|---:|
| Both off | −32.34 / −39.09 | 28.25 / −43.03 | −27.97 | −16.27 |
| Both on | 0 / 0 | 65.49 / −0.000030 | −32.69 | −17.63 |

Both recorded zero unresolved continuous contacts and zero monitored
crossings. The combined run's road impulses changed kinetic energy by
−5.64 kJ locally. The summed change of mechanical energy across the
continuous pass alone was +183.75 kJ including stored energy. Total
mechanical change was −341.89 kJ. Node kinetic accounting closed to
0.041 J. These checks do not establish absence of local numerical work,
realistic road friction or parity with Chrome physics.

Adding 86.51 kg on the rear floor of each car in a separate CPU trial
matches total test mass only. B's travel of all mass fell by 61 mm at
+134 ms but rose by 133 mm at +300 ms. B lost ten internal hood links in
the lighter control and none with the extra mass. Keep both. Camera
perspective can also exaggerate motion. A floor seam sensitivity estimate
in offset_parallax.py reduces the apparent compact WebGPU B roof lead at
+134 ms from 348 to 115 mm. Sill and mounted sensor proxies lead by
73 and 22 mm. Neither a roof mark nor a fixed cargo load gives a measured
mass centre or the crash pulse.

### Rejected cover and rail changes

Same compact WebGPU control as the local grip trial. The return fold
delayed B's right grip release from +13.5 to +21.5 ms but B's lower
cover reached 76 mm below the road. Signed ordinary and continuous work
was −32.83 / −14.28 kJ. The rail diagonal trial retained 51 / 51% of
visible hood width at +94 ms. B's struck rail reopened by 21.5° instead
of 33.7° because it folded less initially. A's steel corner retained 202
instead of 243 mm setback at +300 ms. Estimated B diagonal rest length
went from 825 to 708 to 758 mm, consistent with reverse yielding.
The generator also refitted 44 existing springs and dampers. Signed
ordinary and continuous work was −23.83 / −13.61 kJ. Keep both opt-in.

### Isolate an edge crossing before blaming the hood shape

CPU reference, same fitted control a4fb71412b34, coupled road and rim,
surface and self-contact, 2 kHz, 1,367 steps including approach. A and B
in our plots mean striker and target throughout, independent of the
letters on the test cars. The two additional sweeps attempt residual
normal impulses before the rigid fallback. The separate reversal check
looks for edges that start inside their gap, move apart then cross.
Neither is enabled by default.

| 115 launch | Peak monitored crossings | Steps with rigid zones | Signed ordinary / continuous kJ |
|---|---:|---:|---:|
| Coupled | 0 | 353 | −32.69 / −17.63 |
| Reversal check | 0 | 353 | −32.69 / −17.63 |
| Two sweeps | 3 | 323 | −28.89 / −23.35 |
| Two sweeps and check | 0 | 300 | −28.72 / −23.30 |

The three witnesses share one A hood and B lamp edge event at +162 ms.
The reversal check alone leaves all saved coupled poses identical.
With both controls at 50 the test passed with −9.36 / −1.14 kJ. At
115 the combined change takes +94 ms B travel from 810 to 813 mm and
total signed ordinary and continuous work from −31.02 to −42.09 kJ.
The projected physical sections retain 44 / 48% against traced 51 / 28%.
Reject the extra sweeps for production. This is not a general CCD proof.
The supplemental edge test brackets opposite signed endpoint volumes.
It does not certify tangencies, parallel motion or multiple roots.

Across the WebGPU 50.01% and 53.95% overlap surveys, B sits above A
in every sampled shared footprint through +42 ms. At +20 ms a side
view can put B's projected tip lower while the surface is above A.
Camera evidence alone cannot identify a reversal of the physical order.
Check the packed paint separately. At +18.5 ms the opposing candidate
edges are still 5.23 mm apart and the packed outer surfaces already
intersect. A pointwise check on hd3l misses the shape error between
hd3l and hd6l. Use offset_lip.py and offset_stack.py before changing
the approach heights or retuning the latch.

### Resolve the early transfer and the first visible hood crossing

Same fitted compact and approach as the local grip control. The two rear
flange groups on each side of the pair of crash boxes previously shared
ties across the depth. The local routing removes twelve wrong-end assignments
without changing the 478 nodes, 3,524 endpoint pairs or 295 stops. This
is an opt-in experiment. The new routing alone worsens target B at +94.

| Control | A / B visible at +42 ms | A / B visible at +94 ms | Ordinary / continuous kJ through +300 ms |
|---|---|---|---|
| Film | 69 / 28% | 51 / 28% | — |
| Local grips and hinges | 37 / 45% | 55 / 43% | −22.55 / −14.36 |
| Local rear flanges | 30 / 54% | 51 / 55% | −26.65 / −11.81 |
| Shoulder only | 51 / 46% | 79 / 51% | −22.18 / −17.94 |
| Both ends of the lip | 37 / 57% | 44 / 55% | −18.50 / −15.42 |
| Same motion with local leading skin | 28 / 55% | 44 / 48% | −18.50 / −15.42 |

The outer shoulder chord on the left missed by up to 84.4 mm, reduced to
15.9 mm by fitting both ends. From +10 through +20 ms the whole outer
hood still pierced the other hood at 16 of 21 half-millisecond samples.
Keep the offsets in their original rotating frames and use the nearest
collision face to translate the front half. This leaves two affected
samples, one outside all three 60 mm probes. The strict check stays red.
The two decoded Chrome recordings differ only in rigDigest. At +20 ms
the tighter binding can reveal facets. At +94 ms inspect the sharp side
outline as well as the overhead span. Keep this trial out of defaults.

B at the sill in the local grip control averages 0.68 m/s versus 0.88 in
test from +10 to +20 ms, then 5.57 versus 4.23 from +35 to +42. The second
proxy gives 0.37 versus 0.86 and 5.10 versus 4.22. Both proxies for the
local grip, rear flange and full lip trials lead over each checked interval
from +20 to +42 ms even with ±1 ms reference shifts. These are track
velocities over windows. Sensor points are approximate. Do not infer a
material law from this. Check the load reaching the sill during those
22 ms before drawing conclusions from the +94 ms disk.

### Grip coverage, hood opening and the engine receiver

Keep Pin (a4fb71412b34) as the comparison control. None of the following
trials supersedes it. The fitted subcompact has 478 nodes and 3,524 beams
per car. The Chrome WebGPU pair used self-contact, rolling tyres, 2 kHz,
50% projected overlap and a 115 km/h launch. Approach was 112.48 km/h
except Wrap at 112.36 km/h. The film is 112.7 km/h. Geometry, payload
and instrument locations differ. Percentages refer to a visible strip in
the overhead view, ordered A striker then B target. They cannot measure
material shortening or prove that two panels crossed.

| Trial | +42 ms | +94 ms | +134 ms | Ordinary / continuous signed work through +300 ms (kJ) |
|---|---|---|---|---|
| Film | 69 / 28 | 51 / 28 | 57 / 32 | — |
| Pin | 37 / 45 | 55 / 43 | 49 / 45 | −22.55 / −14.36 |
| Wrap (1e3a92c9abda) | 42 / 54 | 59 / 49 | 62 / 77 | −18.73 / −26.54 |
| Face (bb3bd72d2de3) | 28 / 55 | 44 / 48 | 44 / 65 | −18.50 / −15.42 |
| Open (Face with hood rim drawing) | 28 / 55 | 46 / 48 | 44 / 65 | −18.50 / −15.42 |
| Footprint (bf9f82a47513) | 46 / 43 | 48 / 57 | 62 / 60 | −42.18 / −16.33 |
| Single (78052a4f62b1) | 37 / 48 | 32 / 48 | 38 / 49 | −39.54 / −20.72 |

**Wrap** moves one mirrored pair of surface samples to the painted
return and restores the lower and central grille on existing loaded
edges. The first attempt joined one wing through a point. Check both
grips and shared edges on the imported surface before fracture. The
accepted topology in this experiment has 15 cover faces, up from 12.
The 95th percentile distance of outer paint vertices to cover contact
drops from 467 to 149 mm on the right and 330 to 150 mm on the left.
This still leaves substantial uncovered paint. B's right grip lets go
at +12.5 ms. Its separation grows 496 mm by +134 ms against 301 mm for
Pin. All 15 faces remain on both cars throughout. That is a release
at a fitting. No internal polymer rupture was recorded. B reopens too
far and the work loss grows, so keep this change experimental.

**Open** runs the same physical rig as Face. Both offset.nodes.json and
film/loads.json.gz matched byte for byte. The first failed hood edges
are at +24.5 ms on A and +31.5 ms on B. At +94 ms the overhead image
shows a split from the exposed blue hood edge. The side view largely
hides the split. The film cannot establish that exact fracture. A shared
triangle graph may still span an opening at a failed boundary. Only use
the two supported adjacent faces while their edges survive. Check the
image and the physical events separately. Projected outlines can include
vertices whose triangles were clipped. Samples near a break can also
use the render frame's beam state with a substep's sampled positions.

**Footprint** ranks receiver nodes by proximity to each engine mount as
well as directional support. **Single** changes only the seventh mount's
receiver selection. Compare both against Pin. The farthest link endpoint
at this site lies 606 mm from its source receiver in Pin, 409 mm in
Footprint and 438 mm in Single. All retain 74 engine links. Static sag
was 0.414, 0.410 and 0.405 mm respectively.

| Trial | B mount 7 to carrier +20 to +42 ms (N s) | B sill speed error +35 to +42 ms (m/s) | B mounted proxy error (m/s) |
|---|---|---|---|
| Pin | 1,233 | +1.344 | +0.888 |
| Footprint | 578 | +1.143 | +0.361 |
| Single | 698 | +0.910 | +0.055 |

These are signed track-axis impulses and speed errors relative to the
test. The sum of all engine link impulses is independently checked per
step. Individual shares are reconstructed. Mount 7 contributes to the
lead. It does not explain the whole trajectory. At +94 ms Single's
visible A strip is 32% while the live section spans 56%. B still spans
50% on live faces. The larger contact losses in both mount trials and
the rim passing below the road remain open. Check the wheel and ground
work and the timing of the initial front rail load before changing any
more stiffness. Use the parked control, ordinary impacts and powered
withdrawal again before any change of defaults.
