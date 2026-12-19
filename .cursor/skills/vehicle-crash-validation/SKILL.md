---
name: vehicle-crash-validation
description: Evaluate crash realism and prioritize Rubble Vehicle Kit fixes against physical measurements and reference footage. Use for crumple zones, cabin strength, folding, fastener release, tearing, part ownership, front assembly trials, freezing fidelity before optimization and deciding whether a defect belongs to authoring, simulation or the visible flexbody.
---

# Establish what failed and where

Start with the [CPU workflow](../../../engine/docs/destruction-validation.md#cpu-workflow)
and [current scorecard](../../../ROADMAP.md#cpu-scorecard). Freeze the failure,
player consequence and severity, inputs, independent prediction and bound,
control, command and stop condition. Apply the 15/30/60/120 minute checkpoints.
Rerun the integrated default against main. Separate gain screens from physical
work balance. Missing loss predictions block sign-off. GPU port and timing follow later.

Use the kit twin guidance for fitting and layout variation. This workflow starts with a generated design or export. Read the relevant [front assembly notes](../../../engine/docs/handoff/vehicle-kit.md#one-export-for-the-front-assembly-trial), [physical constraints](../deciding-tradeoffs/SKILL.md) and [physics evidence workflow](../physics-evidence-first/SKILL.md) before changing the model.

For a new fidelity goal, choose a [scope and stopping condition](../../../engine/docs/destruction-validation.md#choose-one-result-worth-changing) first. Use [physics-lab-validation](../physics-lab-validation/SKILL.md) for the smallest independent test. Before repeating a paired capture, check the [7371 trial record](../../../engine/docs/handoff/offset-7371-trials.md). A roof marker is a projected landmark. Powered travel from an existing gap only proves mobility.

## Compare the same stock crash across commits

Use [the velocity contact replay](../../../engine/docs/v1-acceptance.md#compare-velocity-contact-and-painted-damage)
for the first pair of V8. Run `production_wall.py --velocity-only --review DIR --paint`
then `bash engine/tools/acceptance/film_contact.sh DIR` even on an energy HOLD.
Verify both revision IDs, the peak step and the last pose. The lower panel uses
the same camera and draw as the paint above. Rear-facing edges show through.
Use step-end mesh checks to establish crossings. Compare positive work separately
from net loss. If the states diverge before the peak, the film cannot isolate
that peak as the cause. The default position response has a different ledger.

## Isolate a physical mechanism first

Run `bash engine/tools/physics-lab/check.sh` from the root. Use the [CPU checklist](../../../engine/docs/physics-lab-checklist.md) to find the smallest experiment and [record it](../../../engine/docs/physics-lab.md#visual-specimen-bench) before changing a vehicle. Keep the reference prediction independent of the generated result.

- For a stubborn plain truck mount, inspect the reimported gate and strength. A gate above the break force can prevent release. Check local plain beam counts at both ends after the other fasteners fail. See [panel export controls](../../../engine/docs/lab-sections.md#checked-detachable-panel-export).
- For rebound compare the [integrator energy and signed impulse work](../../../engine/docs/lab-impact.md) separately. The raw ledger samples staggered states. Use the axial rods for the continuum prediction and the independent lattice for the braced prism.
- For a torn skin, probe intact, open and detached surfaces in the same run family. Keep [contact-mass sensitivity](../../../engine/docs/lab-rupture.md#contact-mass-and-clearance) visible. Passing these CPU controls leaves GPU and vehicle tests outstanding.

## Establish the exact vehicle

From `engine/`, keep each variant under a fresh `out/` directory. Record Git revision and local changes, generator switches, rig path, contact settings, backend and actual lab URL. Select the matching route.

- **Stock kit** — `python3 -I tools/vehicle-kit/audit.py out/stock --build kit_midsize` builds a normal audited export at `out/stock`.
- **Fitted small sedan** — follow the [7371 fitted export](../../../engine/tools/vehicle-kit/impact/detail/offset_profile.py) with `FE_FITTED_CONTACT=1`. Prefix the strict export with `FE_NODE_USE=1 FE_MEMBERS_DEBUG=1 FE_CHORD_DEBUG=1 FE_SAG_NODES=lump_steering` to diagnose a weak section (Y1) or rack sag (P16). Compare the member candidates kept with the actual nodes taken before the group budget ran out. Check missing rail and sill chords against the weak station before touching strength. Check individual rack displacements for twist even if the centre barely moves. Intermediate skin passes report uncovered area. Judge the final C1/C9 result, other rules and audit after the fit converges.
- **Experimental front assembly** — `bash tools/vehicle-kit/front-trial.sh out/front` builds `out/front/rig` and runs pull, release and CPU crash controls. With a second argument pointing to an existing audited trial, it reuses that export. Inspect `pull.json`, `paint.json`, `controls/index.html`, `guarded/index.html` and `corner.json` as available. A failed stage can leave useful logs. A trial changes no web defaults.
- **Existing capture** — start with its actual export. The browser's served-file digest includes visual data. The CPU control's `physicsSha256` covers physical files. Compare like digests. For read-only worktrees, inspect existing reports or copy the needed inputs under local `out/` before running a tool that writes beside them.

Before a two-car offset capture, run the lab placement on the exported rig without a GPU.

```bash
KIT_CORNER_RIG="$PWD/out/front/rig" cargo test --profile fast -p engine-world \
  --test kit_spawn_clearance -- --ignored --nocapture
```

This checks the initial placement, both 50 and 115 km/h striker launches and the 165° target. A fitted engine bay can pass local lint yet fail the production 2 mm self-clearance after rotation. Check the exported face coordinates and reserve enough space at authoring for both independent grid rounding and single-precision placement. Keep the contact threshold fixed. This check covers spawn only.

## Freeze fidelity before optimizing

Follow the [eight-scene baseline recipe](../../../engine/tools/vehicle-kit/impact/README.md#freeze-the-front-assembly-baseline).
Reuse completed trials and recordings without running another simulation. From `engine/`, set `PY` to a NumPy-enabled Python and put ffprobe on PATH.

```bash
"$PY" -I tools/vehicle-kit/impact/detail/front_baseline.py \
  out/front/rig out/front out/baseline out/front/continuous out/front/clips
```

Use the directory containing both CPU summaries as the second argument. The last argument can be several disjoint recording folders. Confirm `BASELINE.md` and `results.json` agree with the reported change. Keep the original trial logs for pull, bumper and mount tests. Packaging checks the two crash matrices and the Chrome recordings only. It does not establish material calibration, an energy balance for the browser or a real-time result.

## Find the first layer with a measurable error

| Question | Check | Interpretation |
| --- | --- | --- |
| What was designed? | `python3 -I tools/vehicle-kit/audit.py out/front/rig --part fender_l` | Source material, gauge, attachment sites, host and reduction reason. The audit rewrites its own reports. Use the source name here and the exact host name in collision tools. |
| What survived conversion? | [Audit flags and explicit separation checks](../../../engine/docs/vehicle-kit.md#inspect-a-generated-assembly) | Count nodes, triangles, yield and finite failure paths, releases and residual ties. A shared host may be intentional. Distinguish a compression stop from a tensile tie. A mesh label alone does not create physics. |
| What carried load? | Pull one site, unload, then stress the full assembly. Trace rest lengths, forces, surviving links, detached mass and subsequent interaction. | Separate plastic folding, fastener release, material rupture and optical triggers. Check subdivision has not multiplied joint capacity. Avoid choosing a failure load from a desired spectacle. |
| What moved? | [Matched GPU contact inspection](../vehicle-contact-debug/SKILL.md) and CPU controls on the same export | Check the actual contact passes, node paths, retained collision area and energy removed. Identify the first divergent step. Prove engine faults on a small mechanical fixture. |
| What appeared to move? | Compare the structural profile with the bound mesh and [frozen shader controls](../vehicle-render-debug/SKILL.md). | Whole-section motion already wrong at the nodes points upstream of rendering. A spike confined to trim suggests owner, binding offset or topology. A change on an identical pose with just shading switched isolates visibility. |

For an existing front review with node traces, inspect the hood in a frame following the cabin and the lamps with their own material and mount history.

```bash
rig=out/front/rig
trace=out/front/continuous/frontal56.nodes.json
python3 -I tools/vehicle-lab/kit-hood-view.py out/front/fold.html --cabin \
  --case Trial "$rig" "$trace" --frames 0,4,6,8,10,12,16,21,48
python3 -I tools/vehicle-kit/lamp_strain.py "$rig" "$trace" --json > out/front/lamps.json
```

Add another `--case LABEL RIG TRACE` for a baseline. Compare world axes too. Inspect roof landmark fit error before relying on a cabin transform. Record where the fold starts, its direction, peak height, permanent set and relation to cowl, hinge and latch. Check the [failure assumptions](../../../engine/docs/hood-calibration.md) before assigning rupture thresholds from yield or an elongation specification.

## Isolate a front attachment or contact regression

To distinguish a folding hood from a moving support, compare the heights of
`hd5l` with `b11l` (left edge), `hd1c` with `b7c` (latch) and the middle
`hd8c` in the cabin frame. Run `python3 -I tools/vehicle-kit/hood_hardware.py
RIG --out OUT` from `engine/` to test the hinge and latch without an impact.
The pull tests attachment travel, not the force history in the two-car crash.
Build `kit_pull` as below. This check expects `FE_LOCAL_HOOD_LATCH=1`,
`FE_HOOD_LOCAL_FOLD=1` and `FE_HOOD_LATCH_TRAVEL=1` at export.

For the paired CPU `rail_setback` control, add `KIT_HOOD_LOADS=1` to print
`hood_cabin_lift_mm` and `hood_cabin_setback_mm` for both cars. Look for
negative `hood_stop_world_up_ns` values. These integrate the signed vertical
load of each hood compression stop from first kick, in world coordinates.
Pair this with receiver motion and an isolated geometry change. A downward
force can follow a fold as well as contribute to it. These loads exclude
latch, hinge and contact impulses and cannot replace the energy ledger.

On the road midsize, `hood_rim_length_mm` follows the chord from `hd5l` to
`hds1l` even when the overhead scan switches edges. Compare it to its own
initial length. A long chord across a triangle with only two linked edges
can stretch without a direct failure site. A short chord can reflect folding.
To test direct support, add `FE_HOOD_RIM=1` to the stock midsize fender trial
with `FE_HOOD_FRACTURE=1 FE_HOOD_PATCHES=1 FE_HOOD_TRIBUTARY=layers`.
This redistributes existing outer sheet capacity across all rim edges.
Repeat both overlap settings, mirrored pull, paint release and pivot checks.
An improved chord alone does not validate projected hood shortening.

For the road midsize, use `KIT_HINGE_AUDIT=1` on **both** paired
`rail_setback` runs below. This fixture initializes rolling wheel speed.
For short `offset.nodes.json` traces with a verified 2 kHz `film/trial.json`
bundle, set `KIT_PAIR_FILM=1` too. Continue to match the original export
to the trace, especially when the frame layout changes node masses.
The `hinge_lr` readings follow each rear pin and the nearest cowl point every
0.5 ms. `KIT_HINGE_STRICT=1` also fails if a pin crosses the original three
anchors’ plane while the receiver stays on its initial side and the hardware
is intact. With four anchors, inspect `alternate_planes` too. A crossing
of another plane triggers strict review if the omitted link simultaneously
extends past its initial tensile yield stroke (yield force divided by spring
rate). A transient crossing alone can reflect normal flexibility. The stroke
is a geometric check, independent of plastic history and damper force.
Check peak gap too. A pin can drift substantially without crossing.
Export and repeat `hood_hardware.py` with `FE_HOOD_HINGE_BRACE=1` to test a
fourth support sharing the original budget. Confirm using a fresh WebGPU
recording. These checks cannot establish a real hinge's failure force.

For the optional upper grille strip, export with `FE_COVER_SITE=front
FE_GRILLE_CONTACT=1` and check `KIT_CORNER_RIG="$PWD/RIG" cargo test --profile fast
-p engine-softbody-authoring --test kit_cover grille_meets -- --ignored`.
Set `FE_GRILLE_CONTACT=1` on the paired `rail_setback` test too when the trial
adds these three triangles to a baseline without them. The probe checks the
central opening, not clearance near the lamps or whether the hood folds upwards.

New front trials use `FE_COVER_SITE=front`. To recheck an export made with this policy, from `engine/` run

```bash
KIT_CORNER_RIG="$PWD/out/front/rig" cargo test --profile fast -p engine-softbody-authoring \
  --test kit_bumper_sites -- --ignored --nocapture
cargo build --profile fast -p engine-softbody-lab --example kit_pull
python3 -I tools/vehicle-kit/pull_check.py out/front/rig --front-sites --out out/front/bumper-pulls
```

The first check bounds the exported link fans by their site ratings. The second pulls at four stations and checks retention, locality and progressive release at distinct **direct** sites. Lamp bonds and several links at one site do not establish progression. Grab-target stroke is not clip travel. The effective site ratings are model assumptions pending measured load data.

For a cover with local sheet tearing, use `--front-peel` in place of `--front-sites`.
It keeps all twelve single-point pulls and adds two grips on each side sharing the same spring budget.
One point can rip free before the next clip feels load. The distributed pull must release distinct direct clips at different steps on each side, retain the opposite side and pass the unloaded and short-stroke controls.
A successful peel proves the mechanism can release under load. Check the crash replay separately for actual release times.

After adding hidden collision panels, compare `front_check.py --wall-contact --runs 8` on both exports even when every assertion passes. Inspect raw per-run DAT kinetic removal, mechanical change and CCD work alongside the cabin gauges. A loaded beam can press repeatedly against a contact. These counters overlap and cannot be summed as dissipated energy. To locate the cause, isolate one new panel at a time in disposable copies, verify that only the intended triangle rows changed, then repeat on the actual regenerated export. A whole inertia box can act as an artificial sheet across empty space.

Check the raw `S*-continuous.jsonl` after rebuilding `crash_ref`. Within each run, `all.dat_wall_limit` counts final wall responses that exhausted the budget for checking moving contacts again. The difference `all.ccd_unresolved - all.dat_wall_limit` counts the remaining moving pairs reported by CCD. Never subtract independent maxima. A zero penetration gauge can coexist with an unchecked wall response. Treat any new unresolved count as a reason to investigate before promotion.

For axis-aligned internal plates, `"$PY" -I tools/vehicle-kit/lump_fit.py out/front/rig --out out/front/engine` compares the engine drawing with its own face depths at rest using NumPy and Pillow. Use `--part lump_subframe --mesh lump_subframe_front` for the front subframe. Check `depth.png` and `depth.json`. Empty rays, missing panels and depth errors on shared rays are separate findings. Other components may fill the space and mass-frame nodes can still collide.

### Check the bumper reinforcement, cover, grille and louvres

The standard crash controls can pass while the drawing exceeds the V9 stretch limit. Keep this supplementary check separate from the two-car powered withdrawal test. From `engine/`, select an exported front trial with `FE_COVER_FIT=1` and `FE_LINER_RETURN=1` at generation time. Replaying an existing export does not change its bindings.

```bash
KIT_CORNER_RIG="$PWD/out/front/rig" RUBBLE_STATIC_GUARD=1 RUBBLE_WEIGHTED_SPLIT=1 \
  RUBBLE_BUDGETED_SHIFT=1 DAT_ENERGY=1 FE_LINER_RETURN=1 \
  cargo test --profile fast -p engine-softbody-authoring --test kit_bumper -- --ignored --nocapture
```

`loaded_return_seams` checks duplicate points on the tray. `cover_stretch_matrix` evaluates eight S01 continuous-contact runs followed by eight **S11 overrides** at 108 km/h, half wall, CPU Edge. It tests every edge of the reinforcement, cover, grille and louvres at least 0.1 mm long against its rest length every 4 ms through 500 ms. Edge has no continuous impulse ledger. The first stretch above 1.6× fails the check. Read the test result before ranking peaks. A partial log can miss the worst variation.

For a layered hood, add `FE_HOOD_TRIBUTARY=layers` to include both hood sheets in that matrix. With the same environment and `KIT_CORNER_RIG`, replace the test selection with `--test kit_bumper midsize_visual -- --nocapture` for the whole drawing on S11 run 0. This measures raw vertices before visual tear cuts. A clean node-depth readout can coexist with a lamp projecting past the inboard end of its housing. Check the nearest support's distance to the lens and whether that support owns a face. For suspected wheel penetration use `--test kit_wheel_contact -- --ignored --nocapture`. It compares the cylindrical tyre envelope around the live axle midpoint and the mass-weighted hub used for the suspension ray. An upright wall can miss the downward ray. The cylinder approximates tread shape and samples one support point per frame, so a passing result cannot rule out other contact at a wall edge.

Repeat the tyre check with `RUBBLE_TYRE_WALL=1` as a CPU-only test of the upright box face response. Inspect the whole drawing again on the same export. The wheel can clear the wall while a lamp or radiator still crosses it. The separate `Drive.tyre_wall.removed_j` ledger measures only wheel contact. Edge still lacks a total, and this test says nothing about moving vehicles or the GPU.

For the layered hood's centre lip, test `FE_HOOD_LIP_FIT=1` with
`FE_HOOD_FIT=1`, `FE_HOOD_FRACTURE=1` and `FE_HOOD_TRIBUTARY=layers`.
To try the wider position field without another generation, start from
a baseline layered export with local fit enabled and lip fit off.

```bash
KIT_CORNER_RIG="$PWD/out/front/rig" KIT_HOOD_OUTPUT="$PWD/out/front/lip" \
  cargo test --profile fast -p engine-softbody-authoring --lib rebind_layered_hood -- --ignored
```

The output folder must be new. The replay verifies the original position
weights and offsets and keeps the original normals on the same gradient
basis. It only replaces the two hood fields and copies the remaining
manifest files. Recheck the stretch matrix and full half-wall with
`KIT_CORNER_RIG` pointing to the result. Reduced stretch can coincide
with a larger transient wall excursion. Keep both measurements.

Before recording, compare the midsize bar and cover to their actual
collision faces at rest. Run
`python3 -I tools/vehicle-kit/impact/detail/nose_clearance.py "$rig"`.
It samples 384 × 256 parallel front rays over a 1.2 × 0.8 m window
centred at 475 mm height. Positive drawing lead means the drawn layer
lies forward of its own web. Positive gap means space between web and
cover. Each statistic counts only rays hitting both compared surfaces.
Compare sample counts and both tails before interpreting the median.
`FE_STEEL_FACE=1` trials fit the front contour of the single steel
pressing. The outboard hard points remain at the rear bolt flange.
A closer rest fit alone cannot prove a crash improvement.

When steel shows through a cover in an isolated nose shot, compare the
frontmost physical and drawn layers on one ray. The arguments identify
car (0 striker or 1 target), ms and x/y on a 1536 × 1024 image.

```bash
python3 -I tools/vehicle-kit/impact/detail/nose_clearance.py "$rig" "$trial" \
  --ray 0 42 603 778 --ray 0 134 938 820
```

Positive `beamLeadMm` means the reinforcement is nearer the camera.
For a packed hit, `restLeadMm` follows the same material point back to
its undeformed part. Positive means the drawing already lay forward of
its own collision surface along the car's longitudinal axis. This
differs from the camera axis and measures no impact motion.
Missing depth is unknown. `confirmedMs` lists strict triangle pierces at
2 kHz. `uncertainMs` lists pierces confined to faces retiring between
sparse snapshots. Drawing counts depend on tessellation and precede GPU
detail and cuts. `--against NEW_RIG` changes only the evaluated binding.
The isolated screenshots still belong to the original recording.
Compare `drawingGrid384x256.beamInFront` beside the strict hit counts.
It counts rays striking both packed surfaces with steel closer to the
camera, excluding exposed steel where the cover is absent. It ignores
occlusion by other parts, cuts, folds and lighting. A smaller patch can
have more boundary intersections than a larger one.
Within those rays, compare `surviving.missingCover` against
`possible.missingCover` to bracket retirement timing.
`includingRetired` projects even broken triangles at their current
positions for diagnosis only. A drop in missing rays implicates face
retirement. Persistent misses can indicate an offset or an uncovered
return. `coverAhead` counts rays on which both physical surfaces are
present and their depth order is opposite to the packed meshes.

The midsize `FE_FRONT_FACE_FIT=1` trial needs `FE_COVER_TEAR=1` and
`FE_COVER_FIT=1`. Start from the old field on that same tearing cover.
A quick replay can replace just the centre bindings in a new folder.

```bash
KIT_CORNER_RIG="$rig" KIT_FACE_OUTPUT="$PWD/out/front/faces" \
  cargo test --profile fast -p engine-softbody-authoring --lib rebind_bumper_faces -- --ignored
```

Retain real folds and exposed edges. Check both cars at all nose shots,
V9 across both speeds and the full half-wall. Some rays miss a physical
face entirely, so a change in the drawing cannot fully address the gap.

To compare two bindings on the same poses, use the original recording and original export as the first inputs. The comparison rejects any change in the manifest, geometry or simulation files. Use the same nine frames for both 15° runs at 50 and 115 km/h if both recordings reach frame 330.

```bash
"$PY" -I tools/vehicle-kit/impact/detail/bumper_stack.py "$original" "$run/offset.nodes.json" \
  --frames 0,22,24,26,28,32,42,132,330 --compare-rig "$rebound" > "$run/bindings.json"
```

Compare `frames[].steel_hits` with `comparison.frames[].steel_hits` and check `rearward_mm` per part. The steel follows its own contact web. The cover and inserts share a smooth field with a 175 mm central width and a 270 mm upper wrap width. Even a 180 mm centre passed the cover check alone while a louvre stretched 1.623× at 152 ms in S01 variation 3. The 175 mm trial peaked at 1.589× over all four meshes. On the same 50 km/h replay the sum of sampled steel–cover intersections fell from 2,903 to 2,559, yet the worst sampled frame rose from 772 to 793. These counts depend on tessellation and precede shader tearing. They measure neither penetration depth nor live physical crossings.

### Screen front reinforcement recovery from one recorded offset launch

From `engine/`, use a stock two-car `pairTest=offset` recording. Keep `KIT_CORNER_RIG` on its exact original export. `PY` is an absolute Python path with NumPy. Run once without `KIT_PAIR_TRIAL`, then with the alternate export.

```bash
export KIT_CORNER_RIG="$PWD/out/baseline" KIT_PAIR_TRACE="$PWD/out/offset115/offset.nodes.json"
export RUBBLE_STATIC_GUARD=1 RUBBLE_WEIGHTED_SPLIT=1 RUBBLE_BUDGETED_SHIFT=1 RUBBLE_SERIES_BAR=1 DAT_ENERGY=1
KIT_PAIR_TRIAL="$PWD/out/candidate" cargo test --profile fast -p engine-softbody-authoring \
  --test kit_pair_contact rail_setback -- --ignored --nocapture
```

The CPU trial verifies the original recording, checks node order, masses, wheels and contact geometry against the candidate, then reuses only the launch and driver commands. Compare both cars at 50 and 115 km/h. Zero is the first opposed longitudinal kick above 5 N s in both cars. The eight roof anchors register each 2 kHz pose. Compare `peak_steel_mm`, `steel_mm` and `web_mm` at +300 ms to distinguish bar motion from front rail motion. Check bolt release first. A loose bar travelling rearward is not a shorter rail. The +300 ms value is early recovery, never permanent crush at rest. Validate again after withdrawal on the GPU. A check on total mechanical gain from launch cannot exclude positive work in a contact pass.

## Anchor the claim in evidence

- Start at [reference scenarios and measurements](../../../engine/docs/crash-reference.md) and [indexed footage](../../../engine/docs/crash-reference/nhtsa/media/). Match test ID, model generation, test mass, impact speed, overlap, struck side, obstacle compliance and camera. A 40% offset control and a 50% half-wall run are different loads. Label mismatches and use unmatched footage only for qualitative observations. A finite-element run is a model. A real-time game is evidence of feasibility. Neither is a measured test.
- Check each camera's `note`, caption, first contact and acquisition rate. File playback FPS may be unrelated. If zero is a **file index**, use `file0 + round(ms * fps_film / 1000) * repeats`. If zero is a **one-based camera frame**, convert to a zero-based index before applying repeats and check against the burned-in time. Example from test 7520, first file index 150 and three repeats at 1000 Hz give file index 240 at +30 ms. Never reuse one camera's offset blindly.
- For local media use the documented interfaces in `tools/crash-reference/nhtsa_media.py` and `nhtsa_footage.py`. The latter can rewrite the tracked index. Keep raw assets, derived images and per-car results local. Preserve source URLs, camera IDs and frame numbers. Mark any unavailable evidence.
- Align simulation to observed first contact, then compare early loading, peak crush, rebound and residual deformation. Use the same camera side and comparable scale. Compare rail shortening against cabin-relative intrusion, wheel setback, hinge travel, roof drop, pulse duration and rebound. Keep dynamic crush separate from residual crush and velocity change separate from peak acceleration. A late still cannot establish the impact sequence.

## Decide whether to keep a change

Start with one focused case and an unchanged control. For front changes, [front_check.py and panel pulls](../../../engine/docs/vehicle-lab.md#inspect-a-generated-midsize-front-corner) cover frontal, offset and side loading. One run is a smoke check. Use the full eight-run controls and, for reduction changes, the layout spread from the kit twin workflow. Inspect failures even if the page renders. Preserve contact work, total energy and momentum checks. Report missing GPU ledgers explicitly. CPU measurements cannot fill them in.

For drawing-only generator changes, `python3 -I tools/vehicle-kit/impact/verify_drawing.py BEFORE AFTER --runs post wall` compares summary, rig and matching CPU films when those directories exist. For a renderer fix use locked evidence. For physics optimization start with [the scaling analysis](../analyzing-performance-scaling/SKILL.md), then follow the project's measured CUDA and Chrome gates with self-collision. A recorded film is unsuitable for timing.

Show the user one annotated observation per issue. Pair it with the measurable witness, strongest disconfirming control, suspected owner, confidence, severity relative to other issues and next test. Prioritize a reproducible failure of conservation or contact, then wrong load paths and cabin response. A misleading visual defect can be urgent when it obscures those judgments. Report what remains unverified.

### Front cover intervention order for the paired offset test

Keep a no-change control and use new empty output folders. The 7371
experiments use the flags in `front-trial.sh` plus `FE_COVER_SITE=front`,
`FE_HOOD_LOCAL_FOLD=1`, `FE_HOOD_LATCH_TRAVEL=1`, `FE_COVER_TEAR=1`,
`FE_COVER_RELEASE=1`, `FE_COVER_TAB=patch` and `FE_GRILLE_CONTACT=1`.
These are hypotheses, not defaults. Report a failed hood coupon even if
the cover passes. For a separate cover check on the same export, use

```bash
KIT_CORNER_RIG="$PWD/$rig" FE_COVER_TAB=patch cargo test --profile fast \
  -p engine-softbody-authoring --test kit_cover --test kit_bumper_sites -- --ignored
python3 -I tools/vehicle-kit/pull_check.py "$rig" --front-peel --out "$work/peel"
```

`FE_COVER_TAB=1` assumes one tensile ligament. It failed the small outer
pull on the integrated export. The patch trial bounds the second ligament
by the physical span between attachment points, retaining the assembly
rating cap regardless of link count. No coupon data establishes a production
strength. Preserve steel bolt loads and the rear control. Run both speeds
and count lamp-to-cover ties separately from lamp bolts and direct clips.

Set `FE_COVER_SEAMS=1` during generation and the kit_cover test for the
additional panel-side stroke hypothesis. Check that exactly the two lamp
files change on this midsize. The exported regression inspects four tied
sites and two separate body mounts per lamp. The latter keep their own
failure rule. A passed distributed peel does not prove crash calibration.

Test the single-grip seam hypothesis with `FE_LAMP_TAB=1` alongside
`FE_COVER_SEAMS=1` and `FE_COVER_RELEASE=1`. Use the same flags on the
exported tests and keep the reduction audit. Check all four independent
source ties per lamp, their reach and their grip on one plastic strip.
Run `pull_check.py` with `--front-peel --panels` on both control and trial.
The cover-only check misses premature release in the 0.2 m lamp pull.
Compare `released_lamp_ties`, `released_lamp_bolts` and `released_clips`
separately in `rail_setback`. The `lamp_cover_extension_mm` witnesses
follow fixed node pairs on every export. A large separation can be a
loose housing moving away from a still-attached bumper. Check both
groups before calling it a peeled cover.

When fitting a lamp endpoint after reduction, check each tab's final
length times `deformLimitExpansion`. A fixed travel needs a recomputed
fraction, while a material strain stays unchanged. If a pull reports
all failures in one step, inspect each event's `group` and `partNode`.
On the same export, repeat `target/fast/examples/kit_pull "$rig" bpf1l
2 0.2` and its right-side counterpart. Compare the 200 ms pull with the
original 100 ms fixture and both two-point pulls. Two distinct sites on
the same node can coincide in time. Keep the original result and gates.

Set `KIT_COVER_LOADS=1` on the CPU `rail_setback` replay to inspect each
direct clip in `cover_clips`. The 2 kHz peaks start at the opposed kick.
`extension_mm` measures length change while attached, `plastic_mm` measures
permanent rest change including the release step, and `max_swing_deg`
measures rotation in the cabin frame. A large `max_abs_relative_xyz_mm`
with little extension can be a swinging link. Its three axis peaks need
not coincide. Divide `release_step_from_kick` by two for ms and check
the group siblings before attributing release to a particular link.

For the short Chrome run, use the folder containing `offset.nodes.json`
and `film/{trial.json,loads.json.gz}` from the same capture. Regenerate
the budget on the matching rig and inspect target B with

```bash
python3 -I tools/vehicle-kit/impact/detail/offset_loads.py "$rig" "$trial" --trial
python3 -I -c 'import json,sys; print(json.load(open(sys.argv[1]))["cars"][1]["coverClips"])' "$trial/film/budget.json"
```

Omit `--trial` on a full film. These measurements start with the first
opposed kick and stop before the first broken sample of each link. A
null `releaseMs` only means no release during the survey. Use the 2 kHz
`releaseMs` for timing, since a video frame may show several clips
letting go together. The GPU lengths include both elastic and permanent
travel. Only the CPU trace above separates plastic travel.

For a midsize outer clip that swivels without releasing, check where
its physical receiver landed before changing the material. Run

```bash
python3 -I tools/vehicle-kit/impact/detail/cover_receivers.py \
  "$rig" "$summary" "$trial" --require-support
```

Use the matching kit summary with `model.json` and `nodes.f32`.
Omit the trial to check the rest geometry before launching. For a
drawing-only rebind add `--audit-rig "$original"` to verify every
JBeam against the source export. The gate requires a direct link to the
nearest local receiver with grip and receiver within 20 mm of their own
source vertices. The join can lie on the plastic lip. A nearby body
node can still be well off the actual rail. Compare `FE_FRAME_SUPPORT=1`
if the body sample lies on a removable panel. A gap without a direct
link measures relative motion, never a clip stroke or release threshold.
Read each spoke's `lastExtensionMm` from authored rest at the last
intact sample. The direct link can be compressed when another stretches.
All links release together, so this does not identify a triggering link.
Use matching tyre height and the same cover, latch and liner settings.

For the independent 2539 mm subcompact add `--compact` to the same
command. Verify `assembly=subcompact` and the emitted `groups` before
comparing motion. The slot prefix alone does not identify the rig.
Both spawn poses must match the export. Roof, forward sill and rail
points are proxies. The two b21 supports are asymmetric, so the rail
group uses b53 there. The midsize latch gauge and separate lamp and
fender events are unavailable on this assembly. `signedWorkKj` adds
both cars' ordinary and continuous contact work through survey end,
including the energy transferred to the target.

To diagnose the struck hood on a matched 7371 replay and sparse trial, run
`python3 -I tools/vehicle-kit/impact/detail/hood_landmarks.py "$replay/fast" "$trial"`.
The script checks projected hood nodes and outlines on every common shot.
C009 compares each front and rear edge to its own roof disk. `approachPct`
divides that projected retreat by the distance the striker would travel at
its own initial approach speed. Check centre tape separately from the scan.
C004 sees the opposite side. A positive rear dip marks a local notch on the
visible lip. C010 compares leading boundaries in the same two image rows.
Changing visibility and camera angles preclude inferring absolute depth or
a broken hinge from these contours alone.

For compact sparse trials run
`python3 -I tools/vehicle-kit/impact/detail/offset_hood.py "$rig" "$trial"`.
Compare `scanPct` with `fixedImagePct` and `fixedForeAftPct` before blaming
the folding stiffness. The overhead row can move to a different edge as
the cars turn. The latter two follow the initial edge fractions in the
image and in cabin coordinates. They stop on lost faces. Fractions are
approximate in perspective, and the real film has no equivalent material
track. Check both endpoint setbacks. A moving cowl can leave a wide
apparent hood. Compare inner (hd7l–hd4l–hd5l) and outer (hd3l–hd6l–hd0l)
rise relative to their chords. Limb shortening and upward bending give
different signatures. `signedWorkKj` covers both vehicles together.
For a fitted hood with a separate radiator module, screen the authored
join using `FE_FITTED_CONTACT=1 FE_LOCAL_HOOD_LATCH=1 FE_FITTED_LATCH=1`.
Add `FE_HOOD_LATCH_TRAVEL=1` to use the local bracket for pull-through
and `FE_HOOD_LOCAL_FOLD=1` to limit the hinge grip to the plate. Inspect
the emitted links on both cars. A correct carrier alone does not prove
a better fold.

Test `FE_COVER_BACKING=1` with `FE_COVER_RELEASE=1` on the export and
on the checks above. Confirm a single release group per grip, both
carrier triangles, principal spring stiffness and total tab rating.
If the first spoke rotates without loading, check the projection of
each spoke onto the grip-to-seat axis. A negative dot product means
an outward pull initially shortens that spoke. Run both distributed
pulls and both speeds, retaining CPU and browser results separately.

For a cover that stays tied across missing faces, add
`FE_COVER_PATCH_RELEASE=1` to both the tearing export and the
`kit_cover` check above. A passive link can follow up to three groups.
Inspect its whole `breakGroup` list. The browser retention totals by
first group omit secondary triggers. A rim strip can keep carrying load
after losing its last incident triangle. Check the virtual brace across
the gap separately from the real perimeter strip, then compare the 50
and 115 km/h pair and both distributed pulls. A symmetrical appearance
does not exclude far-side clip release.

For the stock steel fender hypothesis, generate an additional export with
`FE_FENDER_TAB=1`. Check the emitted assembly after the wheel-arch fit, then
repeat the unchanged full `--front-peel --panels` controls above.

```bash
KIT_CORNER_RIG="$PWD/$rig" cargo test --profile fast -p engine-softbody-authoring \
  --test kit_fender_tab -- --ignored --nocapture
target/fast/examples/kit_pull "$rig" fender_L_7 0.5 0.1
target/fast/examples/kit_pull "$rig" fender_L_7 0.6 0.12
target/fast/examples/kit_pull "$rig" fender_L_4 0.4 0.1
```

Repeat on the right. The first two strokes have equal tool speed. Check the
actual `outwardM`, event order and `selfSurfaceWorkJ`. If only the rear
`bolt_0` survives the front pull at 0.5 m but releases in the longer stroke
or under direct rear loading, inspect force distribution before diagnosing a
permanent connection. The longer probe never replaces the 0.5 m acceptance
test. The import check bounds the resultant over all axial force signs at
each site. It cannot establish the real pull-through strength of a tab.

### Check a missing front cover face against its actual break step

Run `python3 -I tools/vehicle-kit/impact/detail/cover_faces.py "$rig" "$trial"`
on a midsize offset survey with independent cover tears. Check
`rideHeight` before comparing films. The audit rejects missing or
ambiguous side beams at rest, premature retirement and stale live
faces. A break may still be pending on its own step. Each event lists
the number of remaining sides, length ratios bracketing the break and
the first confirming mask. Two sides surviving merits review of lost
contact area. It does not justify filling the opening with a triangle.
`onlyAfterPriorSideFailureMs` lists times of geometric pierces seen only when
an older mask still includes a face with a previously failed side.
The paths are strict-majority witnesses in the rest mesh, before GPU
cuts. No path is inconclusive. Use the matching isolated image.

### Why a grille can look intact after a rupture

On a full paired run with `sheetFracture=1`, `monitor=1` and `nodeTrace=1`,
run this with NumPy in the engine directory.

```bash
python3 -I tools/vehicle-kit/impact/detail/grille_release.py "$rig" "$trace" > "$work/grille.json"
```

Review both cars' `connected_peak` at the reported sample. A primary tensile
group must have released and its single rim face retired. An alternate path
through surviving faces can keep both sides in one patch. The diagnostic
looks for connected runs on the original paint and trim with a majority
of their positive position votes still on that patch. Rest, peak and last
spans are endpoint distances. They measure neither hole size nor the
visibility of a tear after local corrections, clipping and shading. Check
the film near peak extension even if the rim has folded closed at rest.

For the stock paired recording with a confirmed central grille break, feed
the diagnostic back to the JS test. From the engine directory after
selecting the repo's Node version, use

```bash
KIT_CORNER_RIG="$rig" KIT_RIM_WITNESS="$work/grille.json" \
  node --test crates/engine-webgpu/tests/{rim_tear,rim_recording,fragment_skin}.test.mjs
```

The integration check requires the same rig digest and a surviving path
in both cars' original paint and chrome. It verifies the local seam keys
cross those paths. Compare `rimTear=0` and `rimTear=1` on `sheetFracture=1`
with identical recorded nodes, especially around peak extension and after
the lips close. Check the floor reflection too. A successful assignment is
insufficient if one adjacent support face has failed before the draw.

When only one upper grille edge fails in a survey with `rimTear=1`,
save the output of `cover_faces.py` and supply it as
`KIT_COVER_WITNESS="$work/cover.json"` in place of `KIT_RIM_WITNESS`.
This test requires at least one recorded central rim rupture. For each
such rupture it checks paint and chrome seam keys and all six adjacent
support links at the break step. A rim that is already disconnected
fails this fixture's precondition. Inspect fragment ownership instead
of attributing a missing local cut to the renderer. Inspect later
support loss separately.
A car that never ruptured this edge cannot show that cut.

### Bent hubs and upright tyres

For an upright static half wall, check the steel rim before blaming
paint. From `engine/` with the same midsize export in all four runs,

```bash
export KIT_CORNER_RIG="$rig" CARGO_INCREMENTAL=0 RUBBLE_STATIC_GUARD=1
export RUBBLE_WEIGHTED_SPLIT=1 RUBBLE_BUDGETED_SHIFT=1 DAT_ENERGY=1
status_code=0
for mode in ordinary rim air tyre; do
  echo "$mode"
  (export RUBBLE_RIM_WALL=0 RUBBLE_PRESSURE_WALL=0 RUBBLE_TYRE_WALL=0
   case "$mode" in
     rim) export RUBBLE_RIM_WALL=1 ;;
     air) export RUBBLE_RIM_WALL=1 RUBBLE_PRESSURE_WALL=1 ;;
     tyre) export RUBBLE_TYRE_WALL=1 ;;
   esac
   cargo test --profile fast -p engine-softbody-authoring --test kit_wheel_contact \
     half_wall_rim_sweep -- --ignored --nocapture) || status_code=1
done
test "$status_code" = 0
```

The ordinary measurement may fail on metal penetration. Run the other
three separately even then. Compare all eight S11 Edge placements at
2 kHz. The rim-only stop uses the exported hub dimensions and gives no
rubber reaction. The rigid tread stops sooner. Read the separate wheel
energy losses in joules. Edge total contact work remains unavailable.
Air adds the load of an ideal isothermal chamber to the metal stop.
Use a single broad upright box and initially unloaded pressure tyres
with two hub nodes. The trial rejects incomplete patches. Check gas
storage at peak and at exit, and compare sampled force work with the
change in storage. Count only rim work as wheel constraint loss. Air
omits casing stiffness, bulging and visible deformation.

These controls are CPU-only. Keep
`half_wall_tyre_envelope` and the full visual check independent. Sampling
the forward support of a cylinder can miss a narrow obstacle or an edge.

Run both 7371 offsets at 50 and 115 with and without `hubAxles=1`. The
option changes both tyre forces and the wheel renderer. From `engine/` run

```bash
python3 -I tools/vehicle-kit/impact/detail/offset_wheels.py "$rig" "$drive/offset115" "$work/wheels.json"
```

Add `--survey "$short"` for a matching short movie and 2 kHz loads.
Inspect both cars' FL and FR. Compare the chassis and aligned wheel angles
against the line between the measured hub nodes after registering the cabin.
These are reconstructed unsteered axes. They cannot establish what the GPU
actually drew or a camber angle from an oblique photo. Check the isolated
left views too. In the CPU pair replay, `KIT_HUB_AXLES=1` reports the
actual drive axis error. Run the same test binary with
`aligned_wheels_under_power --ignored --nocapture` to compare zero-steer
drift and twist in both configurations even if both can withdraw.

### Rebound after peak crush

With a complete offset survey from −30 through +300 ms, run this from
`engine/` with NumPy installed.

```bash
python3 -I tools/vehicle-kit/impact/detail/offset_rebound.py "$rig" "$short" "$work/rebound.json"
```

Compare the same steel node (`bpbeam_f0l`), rail (`b20l`), cradle and
firewall landmarks in cabin coordinates. A moving maximum can jump between
nodes. Check the angle change and anchor omission sensitivity before
attributing recovery to rotation. Compare drops in stored energy by part,
bolt fan, stop and shell region. The probe advances the plain/support
plastic rest rule on recorded states, checks summed pre-update energy
against every survey sample and uses recorded breaks. Reject large ledger
mismatches. Aggregate agreement cannot certify individual beam values,
and a drop can include irreversible material loss. Read pair work and
impulse separately. The late sample is early recovery, not final rest.

On a midsize rig, read each car's `barProfile` for left minus right
setback. All intervals use the same peak instant from the 2 kHz survey.
Compare `orientationReturnMm` with `returnPeakTo300Mm` and both lengths
to distinguish rail rotation from a return to its initial length. Check `sites` for
released bolts first. A gap between detached parts can mimic recovery.
Use `pairWindowJ` for the full contact work and `pair94To300` for late work.

For a tyre-height compact offset launch, screen a mount-only change before
recording a second film. Keep the original rig and verified trace together.
Use an absolute path for the NumPy interpreter and run from `engine/`.

```bash
KIT_CORNER_RIG="$rig" KIT_PAIR_TRACE="$short/offset.nodes.json" \
KIT_PAIR_TRIAL="$trial" PY="$python" KIT_PAIR_HISTORY=1 DAT_ENERGY=1 \
RUBBLE_STATIC_GUARD=1 RUBBLE_WEIGHTED_SPLIT=1 RUBBLE_BUDGETED_SHIFT=1 \
RUBBLE_SERIES_BAR=1 RUBBLE_RIM_GROUND=1 cargo test --profile fast \
  -p engine-softbody-authoring --test kit_pair_contact compact_hood -- --ignored --nocapture
```

First omit `KIT_PAIR_TRIAL` for a control. At each half millisecond compare
`motion_mm.bpbeam_f0l[0]` with `b11l` and `b17l` on **each** car. Divide
the +300 ms setback by that same point's peak. Use the timestamp in the
row since the trace can continue past +300. Check `released_bar_bolts`
and `released_engine_mounts` to catch a freely pivoting bar or block.
The opt-in export `FE_MOUNT_SHARED=engine` shares each site's force rating
across its beams, including engine-to-battery sites. It preserves spring
rates. A site can include six links and a centre tie, all representing
one attachment. Check the carrier before counting engine supports.
Report continuous work and rim loss separately. Confirm in Chrome with
the corresponding wheel settings before treating CPU screening as a fix.

### Check apparent target motion in 7371

From `engine/`, use the rig and trace directories above with the two
vehicle detail API files from `offset_profile.py`. Drop `--trial` for full
movies. Add `--compact` for the fitted car.

```bash
detail=tools/vehicle-kit/impact/detail
python3 -I "$detail/offset_loading.py" "$rig" "$short" "$api" --trial > "$work/loading.json"
python3 -I "$detail/offset_side.py" "$movie" --html "$work/side.html" > "$work/side.json"
```

Use `--require-load-match` on the first command when claiming a matched
test mass and CG. The launch check includes tyre masses on hub nodes and
uses each vehicle's own axle axis. Moving the virtual measurement station
only tests rotation sensitivity. It cannot correct a CG mismatch. The
second command needs the directory containing the paired midsize C004
movie and `film.json`. Compare the two side disks with the C009 roof and
UDS instruments before assigning a lead to the suspension or rails.
Side image tilt also includes yaw, perspective and local bending.

For the lower cabin, run
`python3 -I "$detail/offset_cabin.py" "$rig" "$short" "$work/cabin.json" --trial`
with the generation audit in the rig. Add `--compact` for the fitted car.
On midsize, check `proxies.sill` and `groups.sill` before using `sillM`.
Older budgets used the lower hinge pillars (now `hingeFootM`).
Compare `sillForward` and `sillInboard` against the roof fit at each
point. Check both sides' direct chord changes, roof fit error and anchor
omission sensitivity. A large residual alone cannot identify which end
bent. The actual test's sill sensor coordinates remain unknown.
For a midsize C004 trial run
`python3 -I "$detail/offset_cabin_view.py" "$rig" "$short" "$work/cabin"`.
The side view checks registration against recorded hood nodes. Compare
near and far sides before interpreting a mean gap.

For a hood pushed down into the bay, use matched midsize Chrome trials
and their own exports. Run `python3 -I "$detail/offset_seals.py" "$baseRig"
"$baseShort" "$rig" "$short" "$work/seals"`. Compare both cars at the
same instant with and without projected links. Orange marks a downward
spring component. Audit the rest axes separately from the current
directions after rotation. The integrated curves omit damping and other
loads. A bearing angle fix can change the upward impulse substantially
without improving the fold. Recheck both hood sections and the ordinary
pull and wall controls before adopting a change.

For a bumper that appears to recover, run
`python3 -I "$detail/offset_recovery_view.py" "$rig" "$short" "$work/recovery"`.
This projects midsize steel ends on paired Chrome 7371 frames, with the
+64 ms geometry held in a roof-fixed frame. Compare rotation to shortening.
Check `roofRmsMm` and use `offset_recovery.py` for both sides at 2 kHz
or to specify a different time interval. A fixed checkpoint can miss peak
crush. The path split is kinematic, so do not assign forces from it.

On an audited independent-tab midsize, check both ends of every
lamp-to-cover transfer with `python3 -I tools/vehicle-kit/lamp_seats.py
"$rig" --out "$work/lamp-seats.json"`. Use `--local` for the tighter
one-radius screen. Fitted corner samples are estimates. A site that
projects near the correct sheet can still move onto a remote spring end.
Always follow with the paired one- and two-point pulls.

For `FE_LAMP_SEATS=paired` run the same audit with `--paired`. It checks
four independent anchors on each part, source spacing above the clustering
radius, one-patch reach and positive plastic travel. Read `axisMissMm` as
the rest distance from the source grip to the spring segment. The sampled
seam is an estimate. Use the indexed assembly surfaces to reproduce it.
The neutral summary may have subdivision vertices that did not exist
when the lamp was attached. Recheck the generated rig in motion. Sampling
alternative links on another recording ignores the changed load path.

For a transverse return pull use
`target/fast/examples/kit_pull "$rig" --peel r 0.1 > "$work/right.json"`
from engine/. Repeat with `l` and a zero stroke. With the export's matching
seat audit, `KIT_PEEL_RIG="$(cd "$rig" && pwd)" cargo test --profile fast
-p engine-softbody-lab --example kit_pull -- --include-ignored` compares
both sides at three strokes against plain pulls. Read `peel.sites` in
history order. Inspect distances and tool lever arms before assuming
symmetry. At 2 kHz compare live link lengths to starting lengths and
`endShiftM` in the receiver frame. Large shifts can accompany little
extension. Seat gap uses independent local triangles, with potentially
large height offsets and extrapolating weights. A null gap loses support
and cannot certify separation. The moment comes from the tool force and
lever at the start of the step. Only the geometry samples use its end.

For a C004 target arch that stays attached, run
`python3 -I "$detail/offset_transfer.py" "$rig" "$short" --trial > "$work/transfer.json"`.
Omit `--trial` for a complete recording. Distinguish the first active tear
from its passive followers. Zero direct bridges across the car can still
leave a connected path through the two central nodes. Compare signed
impulses in cabin axes through +134 ms and inspect the arch momentum
residual before interpreting the inferred spring loads. The survey begins
after launch and cannot recover prior plastic rest changes or self-contact.
Use `--no-slit-base "$baseRig"` to verify the diagnostic export differs
only by switching off rupture on bpfs1–bpfs2 on both sides. These links
become elastic past the plastic limit. This control tests a proposed cause
of lost load transfer and does not establish a calibrated material law.

For the S11 half-wall painted cover, repeat the exported raw and
post-release V9 checks using this command from engine/. Keep the full
16-case `cover_stretch_matrix` with FE_HOOD_TRIBUTARY=layers as well.
The targeted run covers one jitter and CPU carry only. The three
observation cadences all use the same 2 kHz solver. Edge contact
work can be unavailable. Never read None as zero.

```bash
for hz in 60 250 2000; do
  KIT_CORNER_RIG="$rig" KIT_PAINT_HZ=$hz KIT_REQUIRE_CARRY_V9=1 \
    RUBBLE_STATIC_GUARD=1 RUBBLE_WEIGHTED_SPLIT=1 RUBBLE_BUDGETED_SHIFT=1 DAT_ENERGY=1 \
    cargo test --profile fast -p engine-softbody-authoring --test kit_bumper cover_carry_trace -- --ignored --nocapture || break
done
```

For a binding-only change compare all exported files except .rskin,
then compare query and data inside offset.nodes.json plus both cars'
budget series. The rig digest changes with the skin and is embedded in
the node recording. Retain both original files for provenance checks.

For NHTSA 7371 target B, first distinguish exposed hood from motion
of the same patch. From engine/ run `"$PY" -I tools/vehicle-kit/impact/detail/offset_disk_view.py "$paired" "$review"`
with a paired movie folder containing film.json, hood.json, motion.json
and both C009 and C010. Open the review's index.html. Check the rear
hood disk against its dotted starting ring at impact, +20, +42 and
+94 ms. C010 shows occlusion of the shoulder. C009 still resolves the
disks. Read rearRangePct for the yaw and pixel sensitivity before
classifying any motion mismatch. This registers an image axis, with
no depth recovery. The roof marker is not a mass centre. Keep the
underlying movie and track digests with the exported metrics.

To isolate hood weights on an existing Micro export, set
`FE_HOOD_PITCH_FIT=1 KIT_CORNER_RIG="$rig" KIT_HOOD_OUTPUT="$fresh"`
on `cargo test --profile fast -p engine-softbody-authoring --lib rebind_layered_hood -- --ignored`.
The source must already have the layered lip fit. The test refuses
a mismatched source. For the complete export and controls run
`FRONT_TRIAL=pitch PY="$PY" bash tools/vehicle-kit/front-trial.sh "$out"`.
Compare both pressings, the peak edge and its neighbours. A narrow
change can move the worst stretch onto the next row. The rebind
alone is insufficient for physical acceptance.

Add `--trial "Label=SHORT"` to offset_disk_view.py for each 115 km/h
sparse midsize run. Use `offset_disk_trial.py PAIRED SHORT [SHORT ...]`
for JSON only. Each sparse trial supplies its own measured roof disk,
hood disks and sensitivity flag. Preserve the original and generated
rig digests separately. Do not mix a scratch link replacement with the
final stiffness refit. To verify a three-station hub trial, run
`python3 -I tools/vehicle-kit/front_pickups.py "$rig"`. An ineligible
FE_HUB_SEED_LINKS=tripod request can leave the old hub topology in place.

### Check which part moved beneath a hood marker

For a sparse midsize 7371 trial, pass both `--trial "NAME=$short"` and
`--rig "NAME=$rig"` to `impact/detail/offset_disk_view.py`. At +42 and +94,
compare the body receivers with the pins and the rear hood station in the
same roof frame. Positive is aft. The chord between hd3c and hd9c estimates
the physical station under the painted rear disk. Check the projected
distance from the detected disk in source pixels before trusting the proxy.
The hollow point follows the roof rigidly, so it can move away from the
original dashed circle as the car pitches. The mint point includes physical
deformation. A close match rules out a large screen-space binding error
there only. Never infer real hinge travel from a single overhead view.

### Is a lamp tab releasing, or did its supporting panel disconnect?

Run from engine/ on a generated midsize with independent outer grips.
Use the original audited rig and its sparse 115 launch. The two CPU tests
start from the saved launch only. Each uses its own first opposing 5 N·s
step. They do not change the recorded WebGPU frames.

```bash
export KIT_PEEL_RIG="$PWD/out/upper/pairedCheck2/rig"
export KIT_PAIR_TRACE="$PWD/out/p0/paired_115/offset.nodes.json"
export PY="$PWD/out/cine/venv/bin/python"  # any Python with numpy
export RUBBLE_STATIC_GUARD=1 RUBBLE_WEIGHTED_SPLIT=1 RUBBLE_BUDGETED_SHIFT=1
export RUBBLE_SERIES_BAR=1 RUBBLE_RIM_GROUND=1 DAT_ENERGY=1
report="$PWD/out/checked-tabs"
mkdir -p "$report"
cargo run --profile fast -p engine-softbody-lab --example kit_pull -- \
  "$KIT_PEEL_RIG" --peel r 0.1 --tabs > "$report/pull.json"
for response in standard vel; do
  DAT_RESPONSE="$response" cargo test --profile fast -p engine-softbody-lab \
    --example kit_pull -- --include-ignored --nocapture > "$report/$response.log" 2>&1 || exit 1
done
"$PY" -I tools/vehicle-kit/impact/detail/offset_tabs.py "$KIT_PEEL_RIG" \
  "$(dirname "$KIT_PAIR_TRACE")" out/ccfix/release/offset-study/fast \
  "$report/standard.log" "$report/index.html" --velocity "$report/vel.log"
```

Check both sides. C004 sees B right. The impact-side release can be
hidden. In pulls, `peel.history` tracks the original triangle witness.
`tabs.sites` uses separate affine attachments, which can stay defined
through a fold. Check the support radii and negative weights. Treat
`failedSupport` as lost local connectivity, never as tab rupture.
Compare `energyJ.lawResidual` with `impulseResidual` and `contactShift`.
A near-zero `accountingError` checks the sum only. A large shift can
still change the failure time. A changed clock or a change in the
contact solve needs its own motion and energy comparison. Never select
a response solely by which one releases a part sooner.

### Separate floor reach, fender movement and hood length in paired offset trials

Run from engine with a NumPy-enabled interpreter and ffmpeg. Use the rolling
start and 2 kHz capture from vehicle-contact-debug. Keep the generated
assembly and the exact recording together. The exported audit is required.

```bash
D=tools/vehicle-kit/impact/detail
FRONT_TRIAL=floor PY="$PY" bash tools/vehicle-kit/front-trial.sh "$work/floor"
rig="$work/floor/rig"
"$PY" -I tools/vehicle-kit/floor_sections.py "$rig" --require-midsize-paths
"$PY" -I "$D/offset_floor.py" "$rig" "$run" "$work/floor.json" --trial
"$PY" -I "$D/offset_tunnel.py" "$rig" "$run" "$work/reach.json" --trial
"$PY" -I "$D/tunnel_strip.py" "$rig" "$work/strip"
# Record strip/rig with the control's original query into stripRun first.
"$PY" -I "$D/offset_tunnel_view.py" "$rig" "$study/strip-review" "$run" \
  --strip "$work/strip" "$stripRun"
"$PY" -I "$D/offset_fender_disk.py" "$study/brace/fast" \
  --trial Control "$rig" "$run" --trial Strip "$work/strip/rig" "$stripRun" \
  --html "$study/fender.html" >"$work/fender.json"
```

At `?ms=77.5` the strip comparison shows the control in gold. Compare the
maximum 3D length to the unrolled sheet plus offsets. The ties have slack,
so the initial chord in the floor report is shorter than the unloaded path.
Use offset_rebound for elastic energy. Review peak trial force on first
engagement even if the energy residual passes. The strip assumes intact
welds and a yielding plate. Use its manifest alongside the source reduction
report. The latter predates the added tie. Generate new crash recordings.

For C004 at +134 and +145 ms, compare the motion of the same paint edge
relative to both the fender disk and the headlamp. Leave weak observations
blank. This is a projected distance in the source images. Check the 3D
direction of relative movement in the cabin frame, plus surviving links
and the pull tests, before attributing an apparent opening to tab release.
`FRONT_TRIAL=tension` changes the cover's tensile yield. It fails the 2 m
pulls even though the short pulls and import check pass. Read all 34 rows.

Before changing the hood law, measure both hoods at first contact.
`"$PY" -I "$D/offset_geometry.py" "$study/brace/fast" "$study/geometry" --trial "$run" --compact "$compact"`
takes repeatable sparse recording directories with 2 kHz loads. Use the
matching full paired movie folder containing film.json and both camera
movies. Compare the overhead and contact estimates. The painted film nose
and the forward cover node are distinct landmarks. Camera timing and
perspective limit precision. Never translate the cars to force agreement.
In offset_trials check Paint, Faces and Points on each car at the same
instant. Underlines identify ≥20 percentage points of disagreement with
the live section. A fixed material pair and a moving section can diverge
under yaw even when the drawing follows its nodes correctly.

When a fitted car looks too intact, start in engine/ with
`D=tools/vehicle-kit/impact/detail`. Run
`"$PY" -I "$D/offset_capabilities.py" "$rig" --trial "$run" --json`.
Omit --trial before capture. For the fitted 2539 mm compact, add
`--fitted-cover` to require the cover's normal links to end on the
reinforcement and both fenders. This also counts links declared by the
other end. Two fallback mounts on the body can look fully breakable while
bypassing the intended receiver. Never require this layout on all designs.

For a fitted compact with both fenders, the carrier experiment also uses
KIT_FENDERS=1 KIT_HEADLAMPS=1 FE_HOUSING_DEPTH=1 FE_FITTED_COVER=1
FE_COVER_SITE=front FE_COVER_RELEASE=1 FE_COVER_SEAMS=1.
For fast geometry iteration save the unmodified reduce_once car as
draft JSON before generating hidden surfaces. Use absolute paths.

```sh
KIT_CONTACT_DRAFT="$draft" CARGO_INCREMENTAL=0 cargo test --profile fast -p engine-softbody-authoring --lib fitted_contact_draft -- --ignored --nocapture
KIT_PAIR_TRIAL="$rig" CARGO_INCREMENTAL=0 cargo test --profile fast -p engine-softbody-authoring --test kit_fitted_sheet fitted_cover_grips_release_independently -- --ignored --nocapture
```

The first command adds the inner surfaces and runs the import checks.
The second pulls each imported cover mount alone. A pass does not prove
appropriate release loads or timing. Always repeat on the final export.
An exterior sample on a hidden bar can come from the lamp. Compare the
bar sample to the actual steel web before altering the lamp or cover.

Use the fit instructions at the top of offset_profile.py. A sheet-only
control adds FE_HOOD_FRACTURE=1 FE_HOOD_PATCHES=1 FE_COVER_TEAR=1 to
FE_FITTED_CONTACT=1. Compare it to the same export without sheet flags
under prescribed extension before judging a collision.

```sh
KIT_CORNER_RIG="$control" KIT_PAIR_TRIAL="$tearing" CARGO_INCREMENTAL=0 \
  cargo test --profile fast -p engine-softbody-authoring --test kit_fitted_sheet fitted_sheets_rupture_after_import_without_remounting -- --ignored --nocapture
```

In offset_trials compare Edges to Filled. A surviving sliver can span a
large opening. Filled measures the union of projected live triangles,
including hidden ones. Compare visible paint separately. A failed brace
can accompany a single crack. Read the individual mount sites for each car
at the same instant. For paired compact CPU logs, use
`python3 -I "$D/offset_compact_work.py" "$baseline" "$candidate" --json "$out"`.
Match launches, rim guard settings and node identities. Check early sill
travel as well as the later roof disk, and keep ordinary and continuous
signed work separate. Continuous includes self-contact.

### Trace a fitted 7371 mismatch from film to force

Use one export for both roles. For the local grip and hinge control add
these flags together to the fitted sheet export, retaining the fitted
contact and sheet flags above. These are opt-in experiments.

```sh
FE_FITTED_CONTACT=1 FE_HOOD_FRACTURE=1 FE_HOOD_PATCHES=1 FE_COVER_TEAR=1 \
KIT_FENDERS=1 KIT_HEADLAMPS=1 FE_HOUSING_DEPTH=1 FE_FITTED_COVER=1 \
FE_COVER_SITE=front FE_COVER_RELEASE=1 FE_COVER_SEAMS=1 FE_COVER_TAB=grip \
FE_LOCAL_UPPER=1 FE_FITTED_LATCH=1 FE_LOCAL_HOOD_LATCH=1 \
FE_HOOD_LATCH_TRAVEL=1 FE_HOOD_TERMINAL=1 FE_COVER_WING_TAB=1 FE_HOOD_LOCAL_FOLD=1 \
  target/fast/examples/vehicle_gen_rig kit_midsize --params "$design" --out "$rig" --audit
```

For the side grip pull, omit FE_COVER_WING_TAB from an otherwise identical
control. Run kit_fitted_sheet fitted_fender_tabs_limit_only_the_plastic_grips
with KIT_CORNER_RIG pointing to that control and KIT_PAIR_TRIAL to the
candidate. If the descriptors differ outside the grip ratings, isolate
the extra change before interpreting the pull.

From engine/, use a NumPy Python, the paired film folder (fast), UDS
directory and fresh 2 kHz Chrome rolling offset surveys at 50 and 115.
Use offset_loads.py --trial --compact on each first. Keep the reference
control at pairX=0.38426 for the fitted compact and verify coverOverlap.
The long drive needs matching inputs, withdraw=pose and 5.5 seconds.

```sh
D=tools/vehicle-kit/impact/detail
"$PY" -I "$D/offset_onset.py" "$rig" "$short" "$uds" "$fast" > "$out/onset.json"
"$PY" -I "$D/offset_tears.py" "$rig" "$slow" "$short" > "$out/tears.json"
"$PY" -I "$D/offset_energy.py" "$uds" "$short" --out "$out/energy.json"
"$PY" -I "$D/offset_work.py" "$rig" "$short" --out "$out/work.json"
"$PY" -I "$D/offset_road.py" "$rig" "$short" --out "$out/road.json"
"$PY" -I "$D/offset_rebound.py" "$rig" "$short" "$out/rebound.json" --compact
"$PY" -I "$D/offset_residual.py" "$rig" "$short" "$long" --api "$api" --publish "$out/residual" > "$out/setback.json"
```

- Compare C009 paint, full skin, fixed physical points and the depth of
  surviving faces. Projected overlap can be one hood hiding the other.
  Compare sill, mounted instrument and total mass trajectories separately.
- Count released mounts, broken stabilizers, torn face edges and disconnected
  patches separately. A one-node bridge can still carry load.
- Compare both cars' railKnees minimum and +300 ms angles alongside steel
  corner peak and retained setback. Less reopening can mean less initial
  folding. The b17–b41 distance is geometric. FE_RAIL_BEND=1 adds that
  diagonal and shares longitudinal proof with its legs. A rising estimatedRestMm
  indicates reverse plastic flow. Check maxLedgerErrorJ and compare the
  emitted springs and dampers too, since the node stiffness fit redistributes them.
- Rebuild the world and record again for missing centredNs or restartNs.
  Ordinary and non-pair impulses are queued one step. Beam, centred and
  continuous apply now. Material release is already inside the energy
  change. Continuous includes self-contact. Road reconstructs flat ground
  and cross-checks the axle split, leaving the tyre law unvalidated.
- For the low speed drive omit --api. Compare retained reinforcement in
  vehicle axes after withdrawal. A detached sample is not permanent crush.
  Confirm both cars travelled under power and check crossings separately.

### Reproduce wheel clearance and both hood folds without advancing the renderer

From engine/ with the fitted compact above, set absolute paths for rig, short,
study (published 7371 film and tracks), PY and a fresh writable out. Use the
sparse 115 launch with half-step recording. Check pre-response heights
with offset_sink.py before blaming the final pose. Add --require-clear
for a regression gate on that sample. A shared rigid transform detected by
offset_transfer_path.py can include both cars for just one step. Check
free drift and the impulse channels before inferring an attachment.

```sh
set -e
D=tools/vehicle-kit/impact/detail
"$PY" -I "$D/offset_sink.py" "$rig" "$short" --out "$out/sink.json"
"$PY" -I "$D/offset_transfer_path.py" "$rig" "$short" > "$out/transfer.json"
export KIT_CORNER_RIG="$rig" KIT_PAIR_TRACE="$short/offset.nodes.json" PY
export KIT_PAIR_HISTORY=1 DAT_ENERGY=1 RUBBLE_STATIC_GUARD=1 RUBBLE_WEIGHTED_SPLIT=1
export RUBBLE_BUDGETED_SHIFT=1 RUBBLE_SERIES_BAR=1 CARGO_INCREMENTAL=0
unset KIT_PAIR_TRIAL KIT_PAIR_CARGO DAT_CCD DAT_SOFT DAT_RESPONSE DAT_ZONES
for name in base joint; do
  guard=0
  if [ "$name" = joint ]; then guard=1; fi
  KIT_PAIR_ROAD="$guard" RUBBLE_RIM_GROUND="$guard" KIT_PAIR_EXPORT="$out/pose-$name.json" \
    cargo test --profile fast -p engine-softbody-authoring --test kit_pair_contact \
    compact_hood -- --ignored --nocapture > "$out/pose-$name.log" 2>&1
  LIMIT=190 bash tools/vehicle-lab/run.sh --kitRig "$rig" --size 1536x1024 \
    --offsetCpu "$out/pose-$name.json" --out "$out/draw-$name"
done
"$PY" -I "$D/offset_pose_hood.py" "$rig" "$study" "$out/pose-base.json" "$out/pose-joint.json" > "$out/hood.json"
"$PY" -I "$D/offset_road_screen.py" "$out/pose-base.log" "$out/pose-joint.log" "$study/road-screen/index.html"
"$PY" -I "$D/offset_pose_review.py" "$study" "$out/draw-base" "$out/draw-joint" "$study/road-poses" \
  --rig "$rig" --base-poses "$out/pose-base.json" --joint-poses "$out/pose-joint.json"
```

CPU poses carry beam rest lengths and breaks. Replay in Chrome preserves
the solver geometry but omits history-dependent wheel spin and debris.
A validated beam-only KIT_PAIR_TRIAL uses its own --kitRig for replay.
Compare the C004 near half, C009 live section and C010 seam motion
separately. Record signed ordinary and continuous work for each launch.
The far-side rim can be projected through the visible tyre. A displaced
roof marker also includes parallax. Use offset_parallax.py with short,
paired film, instrument files and test API record to bound that effect.

### Separate within-step crossing from early folding

Use the paired CPU recipe above with KIT_PAIR_HISTORY=1 DAT_ENERGY=1
and fresh output names. Unset DAT_SLIDE, DAT_TURN, DAT_SOFT and
DAT_RESPONSE for the control. For the same coupled road and rim inputs,
run a second control with DAT_SLIDE=2 and a third with DAT_SLIDE=2
DAT_TURN=1. Enable DAT_ZONE_WHY=1 KIT_PAIR_WITNESS=1 on all three.
Keep the failed log. The pose exporter deliberately omits failed runs.
The turn check alone should preserve the reference poses on the original
fitted control. These are CPU experiments. Do not infer Chrome parity.

```sh
"$PY" -I "$D/offset_convergence.py" "$control" "$failed" "$guarded" --json > "$out/sweeps.json"
"$PY" -I "$D/offset_convergence.py" "$control" "$guarded" --strict
"$PY" -I "$D/offset_crossing_path.py" "$failed" "$out/path/index.html"
"$PY" -I "$D/offset_pose_compare.py" "$study" "$rig" "$out" base joint edge2
"$PY" -I "$D/offset_attitude.py" "$rig" "$study/fast/film.json" "$short" > "$out/attitude.json"
"$PY" -I "$D/offset_stack.py" "$rig" "$study/fast/film.json" "$out/pose-joint.json" "$short" --attitude "$out/attitude.json" > "$out/stack.json"
```

Use pose-TAG.json and draw-TAG from the replay above. edge2 denotes
both switches. The path tool requires reciprocal witnesses with a single
interior reversal. Only its endpoints were recorded. A small signed
gap can change sides after initially opening. Check before and after
velocity, total signed contact work and rig identity. A rigid-zone loss
is local and may be counted more than once during relisting. Never add it
to the whole-step work. Use live overlap in both cabin frames to check
which hood sits on top. A near-side tip in C004 can suggest the opposite.

### Isolate a fitted hood drawing from a structural mismatch

From engine/, set D=tools/vehicle-kit/impact/detail, PY to the NumPy interpreter,
and use the verified 115 launch compact recording for each rig. Use a fresh
directory for $skin. Run the grip check before a new capture.

```sh
"$PY" -I "$D/offset_capabilities.py" "$rig" --fitted-cover --json
"$PY" -I "$D/offset_exchange.py" "$rig" "$short" --instruments "$pulse" > "$out/exchange.json"
"$PY" -I "$D/offset_rear.py" "$rig" "$rear" > "$out/bolts.json"
"$PY" -I "$D/offset_shoulder.py" "$rig" "$span" "$out/chords.html"
KIT_CORNER_RIG="$span" KIT_HOOD_OUTPUT="$skin" CARGO_INCREMENTAL=0 cargo test --profile fast -p engine-softbody-authoring --lib rebind_hood_lip -- --ignored --nocapture
"$PY" -I "$D/offset_lip.py" "$span" "$spanRun" > "$out/base.json"
"$PY" -I "$D/offset_lip.py" "$span" "$spanRun" --skin "$skin" > "$out/replay.json"
"$PY" -I "$D/offset_lip_review.py" "$out/lip.html" "Original=$out/base.json" "Local=$out/replay.json" --strict
```

Inspect fender_grip_faces. A missing wing face can coexist with point
contact, a correct clip fan and a painted cover. Use --report-only to
inspect historical controls. Check lamp clearance before mirroring a face.
For the local rear-flange control use FE_LOCAL_REAR_FLANGES=1 alone on top
of the local-grip rig. For the hood use FE_HOOD_SHOULDER=span alone, then
rebind the saved export as above. FE_HOOD_FACE_BIND=1 selects the same
local leading position rule in a new generation. Keep each trial separate.

The replay checks all manifest assets except the changed skin byte for
byte, then uses the base recording. The viewer counts whole outer paint
intersections at +10 through +20 ms before detail and tearing. A single
crossing outside a probe still fails. On a fresh Chrome run compare the
decoded offset.nodes.json excluding only rigDigest. A skin edit changes
the rig digest and thus the raw file hash. Confirm all other fields match.
Check the side contour and late stretching before considering adoption.

Compare +10–20 with +20–42 ms at both cabin proxies and shift the measured
signal clock by ±1 ms. A moving roof mark is not a mass center. Relative
work includes rotation and fragments. Never add a predictor-to-final
kinetic change to continuous contact work already in the step ledger.

For a single export, run offset_wrap.py "$rig" "$out/grips.html" with
the same Python. Insert a second rig before the HTML name for a matched
comparison. Look for an orange point beyond the mint cover triangles,
check the purple housing from both angles, and read the 3D gap separately.
A single incident face can pass the grip check while the lower wrap is
still far from contact.

Pair the early lip test with a late stretch control. Run
`"$PY" -I "$D/offset_skin_strain.py" "$span" "$spanRun" "$skin" --strict`.
Compare each car separately. Counts use unique triangle edges at selected
times through +300 ms before GPU clipping or rupture. An edge longer than
twice rest length is a drawing review trigger. Check whether it crosses
a real tear before diagnosing a material or rendering problem.

For the fitted compact, add `FE_COVER_WRAP=1` to the fitted cover
experiment. Verify with `offset_capabilities.py "$rig" --fitted-cover`
before capture. A point join can satisfy two independent face counts.
The sheet must also be connected across shared edges at rest. After
impact use offset_tears.py to separate clip release from polymer failure.

To trace an early cabin lead, use a rolling 115 launch with the full
beam impulse ledger. Run
`"$PY" -I "$D/offset_mount_path.py" "$rig" "$short" > "$out/mounts.json"`.
Compare the signed engine-to-carrier impulses to engine contact, with
particular attention to +20 through +42 ms. Check the maximum residual
for both cars. The sum is independently verified, individual connector
shares are reconstructed. Measure each receiver from its own to_at in
audit/reduce_report.json. A large impulse through a remote receiver is a
reason to examine authoring. Continuous contact includes self-contact.

To isolate bracket placement, use an unchanged fitted control, then
`FE_ENGINE_FOOTPRINT=engine_mount_7` for that named join or
`FE_ENGINE_FOOTPRINT=1` for all authored engine mounts. Confirm which
endpoint pairs changed, engine links, sag and stop clearance in the
export. A lower speed error at one proxy can coincide with more contact
work loss. See the receiver table in docs/handoff/offset-7371-trials.md.

To check a failed hood edge, repeat offsetTrial with `--noRimTear`
and then `--noRimTear --hoodRim` on the same rupturing hood. Compare
offset.nodes.json and film/loads.json.gz byte for byte, then compare
the three views with offset_trials.py --diagnostic-render. Keep the
original full reference run first. Look at the overhead free edge with
outlines off. Click in a Rubble image for linked 3× detail. Append
`&detail=0.58,0.26&clean=1` to a +94 ms overhead review link to center
on B's edge in the Face/Open trial. Use filmDetail separately. Coordinates
refer to the displayed frame after any centre crop. The reported span
uses the original camera. Check clip timing against offset_tears.py.
