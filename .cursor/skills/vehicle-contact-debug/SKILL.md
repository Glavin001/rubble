---
name: vehicle-contact-debug
description: Investigate apparent penetration, missing contact, impossible attachment or separation in Rubble Vehicle Lab. Find matching crash captures, verify ordinary versus continuous GPU scheduling, locate surviving collision-face crossings, and show the painted surface beside physical evidence.
---

# Trace the reported contact

Start with the [CPU workflow](../../../engine/docs/destruction-validation.md#cpu-workflow)
and [current scorecard](../../../ROADMAP.md#cpu-scorecard). Freeze the failure,
player consequence and severity, inputs, independent prediction and bound,
control, command and stop condition. Apply the 15/30/60/120 minute checkpoints.
Rerun the integrated default against main. Separate gain screens from physical
work balance. Missing loss predictions block sign-off. GPU port and timing follow later.

For stock CPU captures use the [paired paint and collision views](../../../engine/docs/integration-baselines.md#inspect-the-paint-and-live-faces-together).
`flex_chain.py --overlay` uses the same camera and pose with each car's retired
faces removed. Compare world-space signed gaps independently. For X1 run
`roof::canopy_clearance` on both controls. A clear node history can coexist
with roof paint through the falling panel. Check the rest shape before
blaming skin weights. For mixed contact failures, add a disjoint second
probe and reverse pair order. Neither may change the first impulse or work.

For the [two-car V8 opening](../../../engine/docs/v1-acceptance.md#compare-velocity-contact-and-painted-damage),
fetch `origin/main` and use `python3 -B engine/tools/acceptance/production_wall.py --velocity-only`.
The first different work step localizes the search. Confirm the first changed
contact and impulse from the ledger before assigning cause. The wider checks follow.

For a positive work step, [isolate the stage](../../../engine/docs/v1-acceptance.md#localize-work-before-changing-the-solver).
Run the spring and tray controls first. Then run `pileup::chain::before_followers`
with a fresh stock export. To distinguish normal solves from rigid attempts,
run `python3 -B tools/acceptance/cpu.py V8 --only V8-25 V8-26 V8-27 V8-28 V8-29 V8-30`
from `engine/`. V8-25 records `rigid_count` per step. V8-26 stops before
the first rigid projection. Inspect the next step after the last completed
record. For the 100 km/h per-car control run `pileup::chain::deformable_high_speed_opening`
as an [active test](../../../engine/docs/v1-acceptance.md#localize-work-before-changing-the-solver)
(omit `--ignored`). If the velocity residual times the step cannot explain
the gap change, project each node's actual drift minus its velocity times
the step onto the row normal with its signed weight. Inspect `ground_lift`
and offsets before increasing iterations. Compare the material and closest
gaps separately. A changing closest point needs a new geometry check.
The first candidate may already be settled. Use the last velocity pass to
distinguish a failed velocity row, a new hit and a failed sweep. Reconstruct
the residual from free motion and the same impulses before changing the
contact law. For a sweep, check the oriented volume and finite coordinates
at each side change. A probe can cross inside a triangle and finish beyond
its rim. An incoming normal sample precedes the root and is not the impact time.
On relists count newly closing pairs separately from new candidates.
V8-27 through V8-30 check known impulses, release and independent groups.
Run V8-31 separately for the strict 600-step chain. Compare per-car ledger
entries through the last isolated step. Followers can self-contact before
their first external impulse, so comparing the two scene totals would
misdiagnose a coupling bug. Still reconcile all cars against the full ledger.
Inspect the replay even on failure. Check the final participant list, the
first load times and the gap to untouched cars. Preserve the 300 ms gate.
For a gain with zero rigid attempts, run `pileup::chain::legacy_deformable_opening`.
Read `positive_row` and check ½ impulse × (pre + post + prior) against
the signed contribution. A positive pre speed and a negative free speed
identify a reversal during the kick. Check the full ledger before attributing
a defect to any individual row.
Inspect signed residuals, the largest rigid projection's
member IDs and its kinetic and force-kick terms. Compare
`projection.latest_exits` to see which members retain work after relisting.
Do not add these cumulative values to incremental work. Run
`cargo test --locked --profile fast -p engine-softbody --lib normal_zone::tests::loaded`
from `engine/` for independently predicted impulses across three loaded
interfaces. Separate support reactions
from rigid pinning. A row may already carry load on a relist with zero additional
impulse. A cached generator binary can omit mirrors. Regenerate with Cargo
and run `python3 -B engine/tools/acceptance/stock_vehicle.py "$KIT_CORNER_RIG"`.

For a production comparison, fetch `origin/main` and run
`python3 -B engine/tools/acceptance/production_wall.py --pr` from the root.
This checks the half-wall and eight offset crashes. Omit the flag for the
full legacy crash matrix. Check both CCD kinetic loss and mechanical change
across contact. A negative CCD reading can hide a gain in stored energy.
For an offset divergence, inspect contact-enabled points without incident
faces and the painted offsets before changing response. Keep the unskinned
point control in `continuous_points`. Compare each committed revision on
the same car first, then compare the two shipped defaults. Identical traces
for the imported kit can coexist with a worse default. Keep those verdicts
separate in the PR. Compare the guarded and unguarded Kit independently.
Check that the guarded run came from the stock import. Preserve the legacy
projected-shell declaration and never apply it to unskinned Kit points.
See [the merge checks](../../../engine/docs/v1-acceptance.md#compare-vehicle-changes-with-production).

Start with the [stock midsize pair and pileup](../../../engine/docs/integration-baselines.md).
Compare the isolated pair until the first follower impulse. Check signed work on every
0.5 ms step against +0.0001 J even when net work is negative. Inspect the independent
ledger before attributing a gain to a solver phase. The painted replay checks node and
beam order, intact faces at rest, recorded positions and broken flags. Exact node to
surface position equality applies only to this zero-offset export. Keep a separate
nonzero-offset regression and report sampled surface checks separately from all-step checks.

From `engine/`, run `python3 -B tools/acceptance/cpu.py V8 --only V8-19 V8-20 V8-21 V8-22 V8-23 V8-24 V8-25`.
V8-19 through V8-21 isolate reversal and stale pressure. If untouched followers
yield, compare parked, rolling and airborne controls before attributing damage
to impact. V8-23 changes stiffness on a private copy. V8-24 grades stock.
In the V8-25 log, sort the JSON lines prefixed by `phase ` by `delta`. Compare
`rows` and `zones` with `delta`. The traced `rigid` work is already included in
`zones`. Use `biggest` to find the projection round, member count and increment.
Recheck the 143-step isolation window against V8-18 after a model change.
For a strike on a supported pier run X1-9 first. A balanced total impulse can
still send the wrong share to the footing.

Identify the two features, the obstacle, the frame and the intended behaviour. Example questions include whether a door actually crosses a fender, whether paint extends beyond its collider or whether the mirror has a load path that could tear away. A 2D overlap is a lead. Treat independent motion, contact, connection failure and the visible result as separate claims.

## Reuse matching evidence first

Work in `engine/` with a NumPy Python (`PY`), and the exact audited export containing `files.json`. See [building and checking an export](../vehicle-crash-validation/SKILL.md). Search local recording directories, including read-only ones, before recapturing.

```bash
rig=out/front/rig
detail=tools/vehicle-kit/impact/detail
"$PY" -I "$detail/find_pairs.py" "$rig" out --scene corner50
```

Use one **ordinary** and one **continuous** folder from the same numbered candidate group. The search reads the actual export digest, run settings, schedule, rest pose and time grid, and requires node samples, face data and a nonempty movie. `--json` includes skipped and unpaired folders. Exit 1 means no pair. A pair is a candidate for inspection. Old captures cannot establish current solver behaviour or matching engine revisions. Check provenance or record fresh controls for a change.

## Record only what's missing

Use the [capture prerequisites and five-scene recipe](../../../engine/tools/vehicle-kit/impact/README.md#inspect-the-actual-paint-and-collision-geometry-together). Choose fresh output paths. The shell wrapper already takes the GPU lock. Run local GPU jobs sequentially with bounds in the background. Use `nvm use` from the repository root before Node commands.

```bash
ordinary=out/front/ordinary
continuous=out/front/continuous
export KIT_NODE_TRACE=1 KIT_WALL_CONTACT=1 KIT_SHEET_FRACTURE=1 KIT_PANEL_DETAIL=folds
KIT_CONTINUOUS=0 LIMIT=280 bash tools/vehicle-lab/kit-review.sh "$rig" "$ordinary" corner50
KIT_CONTINUOUS=1 LIMIT=280 bash tools/vehicle-lab/kit-review.sh "$rig" "$continuous" corner50
```

Use `controls` to include frontal56 and half108, `post` for the three post speeds, or `all` for five scenes. Read the effective settings in the trace and stats. In this 0.8 s, single-vehicle review at 2 kHz, continuousSchedule should report one vehicle, an active pass and 1600 requested and scheduled steps. Check both counts are zero in the ordinary control. A scheduled pass does not prove a particular contact was detected. A single car still needs self-collision. Keep setup and cold shader compilation separate from step timing.

`bash tools/vehicle-lab/kit-review.sh --list` prints the eight front trial queries without launching Chrome. `mirrors` combines `all` and `clips`. After an interruption, rerun only the missing cases by name, including `clip50`, `clipR50` or `miss50`, in separate fresh folders. For the [front baseline](../../../engine/tools/vehicle-kit/impact/README.md#freeze-the-front-assembly-baseline), supply exactly one trace per case. If a partial trace exists, stage just the complete sets of four files in a new folder. Never mix revisions to make up a set.

## Find a witness before changing physics

```bash
python3 -I tools/vehicle-kit/panel_crossings.py "$rig" "$ordinary/corner50.nodes.json" --pair fender_L door_FL
python3 -I tools/vehicle-kit/panel_crossings.py "$rig" "$continuous/corner50.nodes.json" --all-faces --fail-on-crossing
```

- Use `--json` for the node IDs and events. Sample zero is rest, video frame zero is sample one. Times start at launch. Count distinct poses, since multiple pairs may cross together. The check uses surviving triangles, including same-part folds. `--export-only` can count retired geometry.
- Exit 1 on a strict crossing with the flag, 2 on invalid data. A clean sample excludes strict piercings at that instant. Coplanar contact, endpoint touches, the intervals between samples, rigid obstacles and paint outside the collision skin remain separate questions. For suspected tunnelling, save a substep witness, check initial clearance and whether the objects separate later. Inspect the solver's candidate, response and remaining budget before assigning blame.
- For an obstacle, compare collision-enabled node depth, all-node depth, the reported offending node and actual painted points. See [contact and separation limits](../../../engine/docs/handoff/vehicle-kit.md#one-export-for-the-front-assembly-trial). Test raycast wheels separately. For an attachment, query the source part and its physical owner, then follow surviving tensile paths, fragment membership and relative motion. A cosmetic mesh cannot release independently just because it has its own name.
- If the physical samples look correct, inspect binding weights, rotating offsets, unsupported sheets and live draw order via [render debugging](../vehicle-render-debug/SKILL.md). For a solver change reproduce on a minimal physical fixture, verify energy and momentum, then repeat the full control set. Follow the repository's CPU, CUDA and Chrome verification rules.

## Make the difference legible

Run the following for a compatible pair. `prepare.py` checks the live geometry and rejects crossings in the continuous case. For a failing case use the raw witness or `kit-review.py --pair` instead of weakening the check.

```bash
work=out/front/detail
"$PY" -I "$detail/prepare.py" "$rig" "$ordinary" "$continuous" "$work" corner50
python3 scripts/with-gpu-lock.py --limit 500 -- node "$detail/capture.cjs" \
  "$rig" "$ordinary" "$continuous" "$work" corner50
"$PY" -I "$detail/mirror.py" "$rig" "$continuous" "$work" corner50
"$PY" -I "$detail/build.py" "$rig" "$ordinary" "$continuous" "$work" corner50
```

The second pass verifies the pose before drawing. Open `$work/index.html`. Share a context view, tight synchronized wipe, X-ray witness, second angle and clean view. Check depth occlusion and roof-anchor fit error. Plot the same surviving features in both runs. A different time can pick a different pair.

The optional mirror step applies only to the stock post scenes and left housing's first painted primitive with intact bindings. It tests the finite post at all video samples. Add `--fail-on-overlap` to flag positive depth after saving the report. A paint hit establishes visual overlap, not a load on a mirror fastener. Omit for walls. Rerun after changing any camera or pose.

## Prove a mirror is attached, folds or tears away

Start with the finished stock midsize. From `engine/` run
`python3 -B tools/acceptance/cpu.py V3 --only V3-5` for the six miss, clip
and pull controls. For a fresh export at `$rig`, run
`KIT_CORNER_RIG="$rig" cargo test --locked --profile fast -p engine-softbody-authoring --test kit_mirror -- --ignored --nocapture`.
The 50 km/h body scrapes at ±0.82 and ±0.95 m can turn the door away before
the mirror arrives. Check minimum housing clearance against the contact
range and the far-side mounts before interpreting a surviving mirror.
Use `kit_bumper midsize_visual` to verify housing and base-pad skin ownership.

Use a fresh front trial export (physical mirrors) and the same trial with
`FE_MIRRORS=0` (door-bound control). From `engine/`, set `PY` to a NumPy
Python and use the recording flags above. Run the two captures sequentially.
For a comparison, keep the original videos alongside their traces.

```bash
detail=tools/vehicle-kit/impact/detail
export KIT_NODE_TRACE=1 KIT_WALL_CONTACT=1 KIT_SHEET_FRACTURE=1 KIT_PANEL_DETAIL=folds KIT_CONTINUOUS=1
LIMIT=300 bash tools/vehicle-lab/kit-review.sh "$rig" "$after" mirrors
LIMIT=300 bash tools/vehicle-lab/kit-review.sh "$control" "$before" mirrors
check_mirror_response() { "$PY" -I "$detail/mirror_assembly.py" "$rig" "$after" --require-physical "$@"; }
check_mirror_response corner50 corner90 corner130 --intact R --require-release --fail-on-overlap
check_mirror_response clip50 --intact R --require-fold --fail-on-overlap
check_mirror_response clipR50 --intact L --require-fold --fail-on-overlap
check_mirror_response frontal56 miss50 --intact both
check_mirror_response half108 --require-fold --json > "$after/offset-mirrors.json"
"$PY" -I "$detail/mirror_review.py" "$control" "$before" "$rig" "$after" "$after/mirrors.html"
```

The viewer uses ffprobe and the two left-side cases. A clip can release
the detent while retaining both pins. The fold test catches a free-spinning
hinge as well as a frozen one. The limits are regression checks, pending
hardware measurements. A door can also load its mounts before the post
arrives. Compare the earliest failure to the recorded clearance history.
With a broken pin or a distorted door, read the anchor fit and pivot travel
before interpreting a large angle. Point samples cannot prove the time of
first contact. Run the exported car's `kit_mirror` test for the isolated
CPU cylinder at every 0.5 ms step.

## Separate a lens overlap from a housing crossing

From `engine/`, point `rig` at an audited midsize export with independent lamps.
Use the same contact settings as the failing run. These reproduce the guarded
S11 half-wall case at 108 km/h, seed zero.

```bash
export KIT_CORNER_RIG="$rig" RUBBLE_STATIC_GUARD=1 RUBBLE_WEIGHTED_SPLIT=1 RUBBLE_BUDGETED_SHIFT=1
cargo test --profile fast -p engine-softbody-authoring --test kit_lamp_contact -- --ignored --nocapture
```

Read each lens peak against the weighted support depth and the live triangle
crossing times. A long rotating lens offset can pass into the wall while the
nodes and housing stay clear. The test clips live housing triangles to the
finite box every 4 ms. It measures the packed lens before visual cuts and
cannot establish whether broken glass is still on screen or what happened
between readbacks. Keep the whole-skin `kit_bumper` gate. For wheels repeat
`kit_wheel_contact` separately with identical `RUBBLE_TYRE_WALL` settings.
Edge contact work is unavailable in this replay.

For a stock midsize trial set `FE_HOUSING_DEPTH=1 FE_LAMP_TIP=span` at
generation with finished coachwork. This reserves three of the nine contacts
for the actual lens corners and checks that each has a collision face on
its own housing. Read both overhang notes in `audit/reduce_report.json`.
A corner check cannot bound the gap along the curved middle or prove the
hood still folds correctly. Run `kit_bumper` normally and with `--ignored`
on each export. Keep the static guard, weighted split and budgeted shift
settings identical across controls. Report ordinary and guarded runs separately.
Check Continuous S01 contact work even if the raw wall drawing improves.

## Inspect both wheel arches

For the curved strip behind a wheel, run `wheel_arch.py "$rig" "$continuous"
"$work" corner50 --sample 16` with the matching camera data from the
previous section. Check how far apart the intersecting material points were
at rest. A rolled seam can already intersect before impact. Hit counts depend
on tessellation. A hub stop against a body node cannot by itself prevent a
drawn liner from crossing a separately moving fender.

Check the whole arch sequence on both sides before accepting a fix at one
frame. From engine/ use two matching corner50 captures with node traces and
their original exports. The optional trial is built with
`FE_LINERS=1 FE_TYRE_CARRIER_STOPS=1 bash tools/vehicle-kit/front-trial.sh out/arch`.
For attribution, also run each switch alone.

```bash
"$PY" -I "$detail/arch_review.py" "$control" "$before" corner50 \
  --against "$rig" "$after" --html "$after/arch.html" --json "$after/arch.json"
KIT_CORNER_RIG="$(cd "$rig" && pwd)" cargo test --profile fast \
  -p engine-softbody-authoring --lib tread_contact_on_post -- --ignored --nocapture
```

The CPU test needs the carrier stops. Check loads outside tread width and
energy alongside radial inclusion. In the viewer, max_rest_mm measures how
far apart intersecting points started, not penetration depth. A detached
liner loses its clip stop. Check its later path through the wheel separately.

## When two cars hook together or a bumper looks untouched

From `engine/`, use the exact two-car kit export and current world WASM. A
free-drive URL records options, not past steering, contact speed or pose.
Use `startKmh` for drive launches. A head-on uses that speed **per car**.

```bash
PY="$PY" bash tools/vehicle-lab/kit-pair.sh "$rig" out/pair oblique 50
# Omit the last two arguments for all seven cases. Recheck without Chrome:
REVIEW_ONLY=1 PY="$PY" bash tools/vehicle-lab/kit-pair.sh "$rig" out/pair oblique 50
# After the full suite, inspect stalled withdrawal and packed drawing intersections.
"$PY" -I tools/vehicle-kit/pair_interlock.py "$rig" out/pair/offset50/offset.nodes.json --json
"$PY" -I tools/vehicle-kit/impact/detail/pair_paint.py "$rig" out/pair/side50/side.nodes.json \
  --frames 0,20,21,22,23,24,25,30,60,132,140,146,330 --json out/pair/doors.json
```

Open `out/pair/index.html`. Exit 1 retains red cases. Inspect both
`powered_pass` and `crossings_pass` in each drive.json. Validate both origins,
braking before throttle, signed travel in each car's frame and the final
main-body gap. Zero gap is inconclusive. Use the recorded cameras to compare
the same paused step and the same vehicle. The live replay link assumes
the matched export at localhost port 8787.

### Distinguish a bad driving command from an interlock

If a crash spins both vehicles toward the same heading, the fixed driver
may reverse back into the other car. Keep the fixed run. Repeat with the
same rig and launch in a **separate folder**.

```bash
WITHDRAW=pose CC_TRACE=1 PY="$PY" bash tools/vehicle-lab/kit-pair.sh "$rig" out/escape offset 115
```

The recorder keeps braking until both cabin speeds stay at or below
0.5 m/s for 100 ms. Between 2.20 and 3.40 s, it picks forward or reverse
once per car from the current cabin headings and the line between centres.
It applies those commands for 1.90 s. Missing the deadline leaves the
brakes on and fails the test. The live lab link runs the fixed control.

Compare both node traces through the first driver change. Check
`throttle_signs`, `power_start_s`, `power_end_s` and each car’s speed and travel
in `drive.json`. A successful second run demonstrates powered withdrawal
from that pose. Still check live faces, loose parts and painted overlap.
The contact ledger splits work using the actual throttle frames. Archived
`NAME.contact.json.gz` files can be rechecked directly with `REVIEW_ONLY=1`.

### Measure visual cuts and separate loose hardware

Use the matched rig and 60 Hz node trace. From `engine/` with NumPy:

```bash
"$PY" -I tools/vehicle-kit/impact/detail/pair_severity.py "$rig" \
  out/pair/offset50/offset.nodes.json --json out/pair/offset50/cuts.json
```

This checks the left lamp housing against the opposing nose primitives and
painted front cover against opposing reinforcement steel, in both directions.
Inspect `ownership_changes` and `summary[].sample_runs` before judging a
persistent crossing. All nonzero packed position and tangent influences
must belong to one component for a main or fragment label. Each car has
its own fragment IDs. Mixed bindings warrant a separate inspection.

Sum of strict intersection line lengths counts individual mesh layers.
One-axis span can include empty space between patches. Neither gives
penetration depth on open meshes. Sample runs are inclusive, with no
proof between frames. Check close-ups for actual visibility after GPU
detail and tear clipping. Use the physical contact probes below to test
whether an apparent intersection obstructs withdrawal.

Keep the matching `NAME.trace.json` with the nodes file. A side strike
can plastically deform hundreds of beams while all the monitored joints
survive. `pair_drive.py` verifies the monitor's query, rig, sample times and
retention history. Without new broken links, require car A's count of
intact beams with more than 0.1% rest-length change to rise within the
transfer window and stay above twice the pre-contact maximum afterward.
This conservative check identifies sustained excess counts, not individual
beam IDs. Proximity, opposing velocity changes and both powered travel
checks still apply. Missing monitor data leaves only the broken-link path.
Do not weaken a joint to get a collision counted.

Read stack.json separately. It tracks the same centre vertices in the cabin
frame and projects the bar onto the first car's front view. Check roof fit,
support groups, failed mounts and strict drawing hits. The 60 Hz face check
misses faceless points and motion between samples. Compare incident live
faces to `ccMarkSurface` and `ccList` in `explicit_beams_split_cc.slang`.
Intervehicle contact includes non-retired explicit contact points even
without incident faces. Own-panel contact still needs the surface. A
point can enter around an open edge and then catch under power without
ever piercing the panel. Check `pair_interlock.py` for recurring sub-mm
obstructions. It translates attached nodes along the current horizontal
cabin heading with the sign of each driver's withdrawal command. A ray
hit identifies an obstacle to that translation. It cannot prove a stall.
A plane side change is a candidate until checked at solver cadence.
Check wheel loads, drivetrain, loose fragments and contact work independently.

For the continuous solver's actual 2 kHz steps, rebuild the world WASM and
opt in while recording. The diagnostic copies invalidate timings. Use a fresh
output folder and allow for a large raw file per case.

```bash
CC_TRACE=1 PY="$PY" bash tools/vehicle-lab/kit-pair.sh "$rig" out/pair-cc offset 50
# Recheck the same recording without Chrome:
REVIEW_ONLY=1 CC_TRACE=1 PY="$PY" bash tools/vehicle-lab/kit-pair.sh "$rig" out/pair-cc offset 50
```

Read `offset50/contact.json` for the ledger, `offset50/offset.contact.json`
for every step. Net impulse work removed is minus signed work on both cars,
including self-contact. Inspect positive steps and residual impulse too.
This excludes ordinary force passes, road and beam damping. A raw energy
difference includes spring energy counted repeatedly on held nodes
(`engine/docs/continuous-contact-design.md`). It does not measure dissipation.
Compare strict sign-changing point crossings before and after response. The
`own` and `across` counts distinguish a cover crossing its own steel from
crossings between cars. These probes track selected live moving faces only,
missing edge hits, coplanar paths and same-side double crossings. A clean
subset cannot establish clearance. Extend
`pick` and `changes` in `tools/vehicle-kit/contact_steps.py` before recording
new witnesses. Select points by name against the exact export.

For a suspected hook, keep the matching `.nodes.json` and `.stats.json`
beside the `.contact.json` file. Recheck a single case with
`"$PY" -I tools/vehicle-kit/contact_steps.py "$rig" --trace out/pair-cc/offset50/offset.contact.json`.
Inspect `powered_reaction.cars` in the JSON. Negative `along_command_ns`
means the net continuous-contact impulse resisted that car's command.
The projection uses each 60 Hz interval's starting cabin heading and
every 2 kHz impulse within the interval. Compare `mean_along_command_n`
against a separating control. Pair this with repeated withdrawal ray hits
and check the same node and face at 2 kHz before alleging penetration.
The aggregate reaction includes all pieces. It cannot identify one contact
as the source, measure available tyre force or rule out physical snagging.

### Did a point go through a panel or around its open edge?

From `engine/`, reproduce the 115 km/h offset stress witness on the
recorded `skin2` export. For a fresh recording set `rig` to the matching
kit export and use a new output path. The 2 kHz sample selection must
include all four node IDs. Older captures without them cannot answer this.

```bash
rig=out/mirror-dev/skin2
case_dir=out/ccfix/witness/offset115
# Only if recording afresh, with the lab built and the GPU lock available:
# CC_TRACE=1 PY="$PY" bash tools/vehicle-lab/kit-pair.sh "$rig" out/ccfix/witness offset 115
"$PY" -I tools/vehicle-kit/pair_interlock.py "$rig" "$case_dir/offset.nodes.json"
"$PY" -I tools/vehicle-kit/contact_steps.py "$rig" --trace "$case_dir/offset.contact.json" \
  --source 0 --plane b11l lbattery1 lbattery5 lbattery7
```

With the `4527f81180ae` rig digest prefix, `b11l` met the opposing battery
face along its withdrawal ray within 1 mm in all 114 power samples. At
60 Hz its side appeared to change inside this triangle. At 2 kHz the
only post-response change occurred at step 773, 386.07 ms from launch,
5.699 mm outside the `lbattery5` to `lbattery7` edge. The negative first
barycentric weight identifies the exterior side of that edge. Check the
adjacent faces in the export before calling an edge open. A point can
round the edge and later be blocked by a legitimate contact. Count
`tentative_interior` as predicted events before response only. The probe
checks sign changes on a single live triangle, so a clean result cannot
exclude other crossings, tangencies or multiple roots within a kick.

For a CPU response control, use the matched rig and a complete Chrome
recording, including its stats file. Use absolute paths because Cargo runs
the test from its crate. From `engine/` with NumPy installed in `$PY`:

```bash
PY="$(cd "$(dirname "$PY")" && pwd)/$(basename "$PY")" \
KIT_CORNER_RIG="$(cd "$rig" && pwd)" \
KIT_PAIR_TRACE="$PWD/out/pair/head25/head.nodes.json" \
cargo test --profile fast -p engine-softbody-authoring --test kit_pair_contact -- --ignored --nocapture
```

Repeat with `DAT_RESPONSE=vel` prefixed to compare the experimental CPU
velocity response. Keep both self-contact and intervehicle contact active.
The check imports spawn nodes and driver inputs, then advances the CPU
raycast model independently. Compare phase-end wheel loads, speed, signed
impulse work and raw mechanical change. Negative work removes energy. Centre
distance can grow through rebound or fragments. Keep the two powered
travel measurements and the main-body clearance from Chrome as acceptance.

### Offset video and packed front assemblies

The kit export now rejects a physical group with no usable local collision
face or working wheel axle. The offline audit also checks saved exports.
Neither check guarantees a closed surface. Look at exposed returns and
panel boundaries, then check that the packed drawing follows the contacts.
The stock bumper reinforcement has four non-contact rigidifiers. Count the
other eleven points against the curved web. A convex hull across that bow
or the entire subframe inertia box can span empty space and cause large
contact work. Always run the wall and corner controls after a skin edit.

The pair script produces `noses.json` for offset runs. A pose at 3 seconds is
already under power. Compare 0.47 s (crush) and 2.20 s (before power) too.
To add the drawing report to an old matched recording and build the study
from engine/ with FFmpeg and NumPy:

```bash
detail=tools/vehicle-kit/impact/detail
"$PY" -I "$detail/pair_noses.py" "$oldrig" "$old/offset50/offset.nodes.json" --json "$old/offset50/noses.json"
# Use absolute paths because the Chrome wrapper starts Node at the repo root.
for run in "$new/offset50" "$extra/offset115"; do
  LIMIT=160 bash tools/vehicle-lab/run.sh --kitRig "$(cd "$rig" && pwd)" --size 1536x1024 \
    --offsetViews "$(cd "$run" && pwd)" --out "$(cd "$run" && pwd)/views" || exit 1
done
"$PY" -I "$detail/offset_reference.py" "$old/offset50" "$new/offset50" "$extra/offset115" \
  "$refs/nhtsa-7371/media/videos" "$new/offset-study"
KIT_LAB_PORT=8791 "$PY" -I tools/vehicle-kit/pair_review.py "$new" offset:50 offset:65 head:25 head:50 side:35 side:50 oblique:50
```

The camera pass needs both revised runs' original uncompressed `offset.nodes.json`.
For each selected frame it checks both vehicles' node data and live faces
against the recording, then redraws three views without stepping. If replay
diverges, capture fresh matching evidence. Do not reuse an unrelated run.
C004 sees the striking car moving right to left. C009 and the central square
of C010 look down with travel to the right. These views approximate framing,
not optical calibration. Keep both speeds on the same camera definitions.

### Matched slow motion at 1,000 frames per simulated second

For two offset runs recorded with `CC_TRACE=1`, run this from engine/ after
the still pass above. Use the exact original export for both runs. Keep the
film outside git. The examples use the first 2 kHz substep with more than
1 N·s net continuous impulse on car A. The recorder verifies that index
from the replay and prints the measured step if different. Check the
initial impulse against vehicle approach before choosing it as a time origin.
A net impulse threshold is an alignment convention, not exact first touch.

```bash
detail=tools/vehicle-kit/impact/detail
for speed in 115 50; do
  if [ "$speed" = 115 ]; then run="$extra/offset115"; key=fast; zero=740
  else run="$new/offset50"; key=new; zero=778; fi
  dir=$(cd "$run" && pwd) || exit 1
  LIMIT=400 bash tools/vehicle-lab/run.sh --kitRig "$(cd "$rig" && pwd)" --size 1536x1024     --offsetFilm "$dir" --impactStep "$zero" --out "$dir/film" || exit 1
  LIMIT=400 bash tools/vehicle-lab/run.sh --kitRig "$(cd "$rig" && pwd)" --size 1536x1024 \
    --offsetFilm "$dir" --impactStep "$zero" --out "$dir/film" --hoodTrack || exit 1
  "$PY" -I "$detail/offset_film.py" "$dir" "$refs/nhtsa-7371/media/videos" "$new/offset-study/$key" || exit 1
  "$PY" -I "$detail/offset_motion.py" "$new/offset-study/$key" "$dir/offset.nodes.json" || exit 1
  "$PY" -I "$detail/pair_severity.py" "$rig" "$dir/offset.nodes.json" --json "$dir/severity.json" || exit 1
done
"$PY" -I "$detail/offset_reference.py" "$old/offset50" "$new/offset50" "$extra/offset115"   "$refs/nhtsa-7371/media/videos" "$new/offset-study"
"$PY" -I tools/vehicle-kit/impact/serve_study.py "$new" --port 8793
```

Use a NumPy Python for the motion pass. After an existing film capture,
run the second GPU pass (`--hoodTrack`) for both hoods, then `offset_motion.py`
and `offset_reference.py`. Each car gets its own live faces, GPU envelope,
paint estimate, hand traces and review. Check `/offset-study/#both-42` and
`#both-94`. A (striker, red in Rubble) is on the left overhead and right
in Side. B (target, blue) is opposite. Check that both bars agree with
their own paint and switch from solid to dashed at +43 ms. Both rigs
engage at hd0l. Separate `7371-{striker,target}.json` use crop-local pixel
keys and hashed footage. End a trace at loss of visibility. The exported
`{striker,hood}.json` use normalized half-frame coordinates. The review
rule requires consecutive hand keys in the same direction before braking.

C009 `motion.json` follows the actual quartered disks. For another movie,
check the seed centres, polarity and unobstructed radius at zero, then
check first, peak and final tracked frames. A repeated opening picture
is outside the −18 to −5 ms calibration window. Compare 10, 25 and 50 cm
times on B and check both speeds on A and B. Roof travel uses a single
estimated roof-plane scale per camera. Pitch, yaw and perspective matter.
Rubble's independent mass average includes detached nodes. Check the
60 Hz samples around the impulse threshold before calling zero the first
touch. Earlier target travel suggests checking load timing, initial
overlap, mass ratio and rail engagement. It cannot prove energy loss.
Never retime or fit motion to hide a discrepancy.

Open `/offset-study/`. Use the range server above for exact seeking. A server
returning 200 for MP4 byte ranges can play smoothly but jump to the start
when paused. Check +101 ms on C010 and switch to the side camera while
paused. Check both cars are in the same video frame and that overlay,
wipe and single-frame stepping work. Keep ~1 GiB spare for two captures.

The recorder checks each World sample against the archived nodes and live
faces and draws every second post-response node set in a private rendering
buffer. Wheel rotation, fracture flags and damage are World-rate samples.
Survey marks use the panel’s original coordinates. Use fixed framing and
a uniform first-frame alignment only. Never warp a damaged outline to fit.
C004/C009/C010 have nearest zero at **zero-based indices 22/22/23** (−0.10,
+0.38 and 0 ms), regardless of container rate. These indices apply to
the local NHTSA transcodes of test 7371 only. The older still grid retains
its original frame 23 alignment. Check stamps again for another source.
The scripted brakes start at 550 ms from launch, so limit unbraked
comparisons to the first 180 ms for the 115 km/h recording.

Serve the same export with `python3 -I tools/vehicle-kit/impact/play.py "$rig" --front-trial --port 8791`.
The study needs the official C004, C009 and C010 MP4s (see
`tools/crash-reference/nhtsa_media.py`). Frame 23 is approximately zero on
their burned-in clocks. The test uses 70 mph, 15° and 50% overlap. Use it
for the deformation sequence. The 115 km/h case is a separate severity
control, with different cars and only approximate overlap. Never infer
penetration depth from a silhouette, hit count or initial-point separation.

### Audit simultaneous impacts, fasteners and residual crush

After the paired film recipe, reuse the same variables and the exact rig. Rebuild
world wasm if a full survey lacks `budget`. These readbacks are diagnostic only.
Queue the two replays with the GPU lock in the background, as for the film.

```bash
for speed in 115 50; do
  if [ "$speed" = 115 ]; then run="$extra/offset115"; else run="$new/offset50"; fi
  dir=$(cd "$run" && pwd) || exit 1
  zero=$("$PY" -I -c 'import json,sys;print(json.load(open(sys.argv[1]))["zero"])' "$dir/film/film.json")
  LIMIT=290 bash tools/vehicle-lab/run.sh --kitRig "$(cd "$rig" && pwd)" --size 1536x1024 \
    --offsetFilm "$dir" --impactStep "$zero" --loadTrack --out "$dir/film" || exit 1
  "$PY" -I "$detail/offset_loads.py" "$rig" "$dir" || exit 1
done
dir=$(cd "$extra/offset115" && pwd) || exit 1
LIMIT=290 bash tools/vehicle-lab/run.sh --kitRig "$(cd "$rig" && pwd)" --size 1536x1024 \
  --aftermath "$dir" --out "$dir/inspect" || exit 1
"$PY" -I "$detail/offset_damage.py" "$dir" "$new/offset50" "$refs/nhtsa-7371" "$new/offset-study"
```

For a multi-node part that comes free, follow its actual material points
through separation. Use an empty output directory. Pick 0 for A or 1 for B.

```bash
LIMIT=290 bash tools/vehicle-lab/run.sh --kitRig "$(cd "$rig" && pwd)" --size 1536x1024 \
  --releaseViews "$dir" --releaseCar 1 --out "$dir/release" || exit 1
ffmpeg -framerate 8 -i "$dir/release/part-%03d.jpg" -c:v libx264 -crf 17 \
  -pix_fmt yuv420p -movflags +faststart "$dir/release/release.mp4"
```

Read `release.json` for the original sample times and the node set of the
heaviest multi-node island. Each view isolates one car after matching both
cars' recorded physics. The camera follows the same mass before and after
release. The first independent frame bounds separation at 60 Hz. A broken
clip in the 2 kHz survey is a different event. Check the path between the
remaining nodes before diagnosing a visual gap as a second physical split.

Use NHTSA's public [vehicle database](https://nrd.api.nhtsa.dot.gov/nhtsa/vehicle/swagger-ui/index.html).
Under the local test folder keep the JSON responses to
`get-vehicle-detail-info/{1,2}/7371` at `api/vehicle-detail-info-{1,2}.json`, the
original photos P025, P027, P029, P032 and P045 from `get-multimedia-files/7371`
under `full/`, and the extra MP4s C002, C006, C008 and C016 under `media/videos/`.
Use the v07371 filenames. Rerun offset_reference.py to link the audit at
`/offset-study/damage/`. Both cars are red in the real film. B on the door
means bullet (our A), T means target (our B). Verify the parts actually fitted
in C016 at approach. The staged alignment images show exposed reinforcement.

- Confirm the opposed kick above 5 N·s on both covers before interpreting the
  clock. In these captures the continuous pass begins materially later. Preserve
  the original marker. Correct both time and displacement origin, never stretch
  time to fit the result. The rebased movie rounds to a whole millisecond.
- Separate peak and final cabin-relative reinforcement setback. NHTSA's six CMM
  stations differ from eleven generated nodes. This screens for excessive recovery.
  Repeat before driver input and inspect registration sensitivity before fitting.
- Cross-check broken endpoints with the final tensile group monitor. Group names
  can reflect reduction rather than the manufactured fastener type. Link excursion
  includes panel deformation. Inspect internal strength and sheet failure separately.
- Compare velocity fronts and signed continuous work on both cars. Those include
  self-contact. The free-predictor energy difference is a different measurement.
  A full dissipation split requires separate ordinary-contact and beam work probes.
- Run unittest discovery in both tools/vehicle-kit and tools/vehicle-kit/impact/detail.
  The first directory alone skips the nested tests.

### Screen a new two-car assembly against the same 7371 cameras

Use an existing 115 km/h paired launch with node and continuous traces and
the study above (including `fast/motion.json` and the rebased `damage/` films).
From `engine/`, use the pinned Node, the current web build and a Python with
NumPy. Keep all trial destinations new, including their resolved paths.
An existing export directory may contain links to a different baseline.

```bash
detail=tools/vehicle-kit/impact/detail
record_trial() {
  local input=$1 car=$2 output=$3
  [[ ! -e "$output" && ! -L "$output" ]] || return 2
  LIMIT=295 bash tools/vehicle-lab/run.sh --kitRig "$(cd "$car" && pwd)" \
    --size 1536x1024 --offsetTrial "$(cd "$input" && pwd)" --noRimTear --out "$PWD/$output" || return
  "$PY" -I "$detail/offset_loads.py" "$car" "$output" --trial
}
record_trial "$launch115" "$original" out/t1/original115
record_trial "$launch115" "$candidate" out/t1/new115
record_trial "$launch50" "$candidate" out/t1/new50
"$PY" -I "$detail/offset_trials.py" "$study" "$study/trials" \
  Original=out/t1/original115 Candidate=out/t1/new115
```

Use the same drawing control on both exports. The example explicitly disables
local cracks for compatibility with earlier covers. For two fracturing covers
use `--rimTear` on both. Without either flag, the recorder inherits the source
launch or verified trial's setting and stops if it was never recorded.
`sheetFracture=1` draws separated patches. `rimTear=1` additionally opens a
failed bumper edge even when a path around it survives. Neither changes the
physical trace. `offset_trials.py --diagnostic-render` labels mismatched or
unspecified controls, including fitted intact versus rupturing sheets.
Use such comparisons for diagnosis only.

Only the launch is reused. The sparse run records ten stills from each
camera and 661 half-millisecond samples per car from −30 to +300 ms on the
opposed impulse clock. Review the real footage against the matching launch.
The lower speed is a mechanical control. Check the coverage, pull and
powered-drive tests separately. For a full 115 run captured with `--aftermath`
above, add `--withdrawal "$dir"` to offset_trials.py. It checks the last
trial's physical poses and inputs through the short run, despite extra
lamp telemetry on the drive. Check initial clearance before claiming the
driver pulled the cars free. The long run can already have rebounded apart.

- The roof disk is measured anew on each overhead image. The original
  film supplies scale and a limited search window. A blank means no
  trustworthy detection. Disable zoom to verify the marker centres.
  Displacement along the track includes yaw and pitch. Compare the
  mass-weighted velocity independently. The disk is not a mass sensor.
- C010 uses the centre square. Full-width C010 stills plotted with movie
  coordinates will place the hood incorrectly. Use the cropped comparison.
- Report signed ordinary pair and continuous impulse work separately.
  The latter includes self-contact. The accumulated displacement term
  compares recorded potential with potential at x_start + h v_end at the
  same material state, including gravity. Ground lift and all position
  terms contribute. Do not assign the entire difference to one contact
  or call the remainder dissipated metal work.
- A lamp can lose both body mounts and hang from ties to the cover.
  Count the surviving interfaces, direct cover clips and internal edges
  separately. Failed follower braces do not each represent a new tear.

### Check the launch before judging crush

The full `kit-pair.sh` suite starts on the tyres and checks both initial
poses in `drive.json`. To inspect an older run with no height in its query
use `PAIR_HEIGHT=nodes REVIEW_ONLY=1`. To reproduce that old launch omit
`REVIEW_ONLY`. Mark this control as suspect for physical calibration.
The lowest structural node can be well above a raycast tyre's tread.

When the short `--offsetTrial` uses a historical source run, add
`--rollingPair` to start both vehicles on the road. If the source query
already has `rideHeight=tyres`, it is inherited. Check `spawnRims` (initial
tread) separately from `rims` (minimum metal clearance at 2 kHz) in each
car's `film/budget.json`. Add `--rolling` to `offset_trials.py` to allow
labelled controls against the historical film. The source radius and width
assume a rigid cylindrical rim aligned to the current hub nodes. A negative
clearance can occur even on a good launch. Horizontal car-to-car withdrawal
does not test it. On `compact_hood` only, try `RUBBLE_RIM_GROUND=1` in a
second CPU run. Compare each wheel minimum, the added normal work, the
continuous ledger and the material response. Chrome has no such rim stop.

### Replay a road-height trial against all three cameras

The old continuous-only trigger can be later than the first ordinary
impact. Use the opposed impulse trigger for both the sparse trial and
the full movie. Use the same rig, speed, pose and physical settings. From
`engine/`, set `candidate` to the export, `short` to the matching 115 trial,
`long` to a fresh output root, `reference` to the 7371 video directory
and `study` to the local offset study. Use absolute paths and the pinned Node.

```bash
detail=tools/vehicle-kit/impact/detail
"$PY" -I "$detail/offset_loads.py" "$candidate" "$short" --trial --require-pivots
"$PY" -I "$detail/offset_corner.py" "$candidate" "$short"
# A rejected trial still writes its evidence. Continue for diagnosis only.
WITHDRAW=pose CC_TRACE=1 PY="$PY" bash tools/vehicle-lab/kit-pair.sh "$candidate" "$long" offset 115
dir="$long/offset115"
zero=$("$PY" -I -c 'import json,sys; print(json.load(open(sys.argv[1]))["kickStep"])' "$short/film/budget.json")
for mode in '' --hoodTrack --loadTrack; do
  LIMIT=400 bash tools/vehicle-lab/run.sh --kitRig "$candidate" --size 1536x1024 \
    --offsetFilm "$dir" --impactStep "$zero" --opposedClock $mode --out "$dir/film" || exit 1
done
"$PY" -I "$detail/offset_loads.py" "$candidate" "$dir"
"$PY" -I "$detail/offset_film.py" "$dir" "$reference" "$study/road/fast"
"$PY" -I "$detail/offset_motion.py" "$study/road/fast" "$dir/offset.nodes.json"
"$PY" -I "$detail/offset_replay.py" "$dir" "$study/road" --side --peel-rig "$candidate"
"$PY" -I "$detail/offset_section.py" "$study/road/fast" --ms 94
"$PY" -I "$detail/hood_landmarks.py" "$study/road/fast" "$short" > "$long/landmarks.json"
```

For a hood that stays broad, run `offset_corner.py "$candidate" --require-fit`
before recording. It rejects a physical lip more than 30 mm ahead of the
finished hood at either corner. The source sheet may extend over the lamp
aperture. Try `FE_HOOD_CORNER=1` during stock midsize generation and repeat.
With the matching 2 kHz recording, compare shoulder and centre impulse onset
and cabin-relative travel. An impulse can be shared across a triangle.
Proximity to the opposing edge alone cannot identify which pair applied it.

On C004 check the paint under the target’s right lamp and the attachment
timeline in `road/peel.html`. Lost paint alone cannot identify a broken
clip. Compare rear corner travel to the nearest attachment on the body.
A long lever from the cabin amplifies small rotations at the rear bumper.
For a matched fixture, rebuild kit_pull, then run
`"$PY" -I tools/vehicle-kit/pull_check.py "$candidate" --paired --out "$candidate-pulls"`.
Repeat `--pulls "$candidate-pulls/pulls.json"` per export on offset_trials.py.
With `--withdrawal "$dir" --stations "$candidate" "$api"`, check the signed
range on each reinforcement. The NHTSA six readings have no confirmed
one-to-one match with the attached steel nodes. Exclude released material.
See [the controls](../../../engine/docs/handoff/offset-7371-trials.md#hinge-rim-and-cover-controls).

Use `road/#corner-94` for the roof-aligned target and `road/side.html` for
the independent side markers. The latter requires a visible pair of disks
through +94 ms. Never infer CG velocity from a roof marker alone. Compare
the centre tape with the engaged-side section before changing hood strength.
Use `trials/?base=Road&run=Rail&view=004&ms=94` with your own run labels.
The pink hinge interval marks the first three supports flipping the pin
to the opposite side while the nearby seat stays on its original side.
For four supports, test each other triangle too. A simultaneous inversion
and opposing link extension past its original beamDeform/beamSpring stroke
also turns the interval pink. Inspect both sides in budget.json under
cars[].pivots. The gap plot shows only the struck side. Inspect alternate
counts for shallow excursions. Repeat at both offsets (including --pairX
0.383 for roughly half cover overlap on the midsize) in Chrome. A CPU
pass missed an alternate inversion at +56.5 ms with both the frame
and hinge options enabled. Check the recording again after an export.
A support triangle is a geometric datum, not a collision face.
A hinge can change sides with every beam intact. A zero count after
premature release is not a successful hinge test. Check release times.

### Check for virtual supports across a torn front cover

For this test use two matching Chrome offset trials from the same launch
and camera list. From `engine/`, build the control with `FRONT_TRIAL=rim`
and the candidate with `FRONT_TRIAL=full-cut` via `tools/vehicle-kit/front-trial.sh`.
Use a current build of both the solver and kit_pull. Re-run every paired pull
with that binary when its hash changes, including the control.

```bash
"$PY" -I tools/vehicle-kit/impact/detail/offset_braces.py \
  "$oldrig" "$oldrun" "$candidate" "$short" "$study/braces" --require-clear
```

Serve the study and open `braces/?car=1&view=010&ms=20`. Each projected
brace must join two different patches which both still have faces.
A shared vertex counts as connected. Check both cars, including a second
run at half overlap. The check uses every recorded break, including those
between pictures. It cross-checks live faces on matching 60 Hz snapshots
by exact positions. It cannot establish load, fastener release, or the
motion of dangling strips which have lost all faces. With native tests
inside an outer GPU lock, set `RUBBLE_GPU_LOCK=0` **only on the child
inside that lock** to avoid recursively waiting on the same GPU.

### Check whether a 7371 mismatch comes from the setup, structure or drawing

From `engine/`, use the same `PY`, `study`, `launch115` and `detail` as above.
Run `FRONT_TRIAL=fender bash tools/vehicle-kit/front-trial.sh NEW_OUTPUT [RIG]`
with the NumPy environment on PATH. Without RIG it makes NEW_OUTPUT/rig.
Add `FE_COVER_PATCH_RELEASE=1` on generation and test to include the rim
brace dependencies. Check the exit status. A completed pull suite does
not cover the later raw wall stretch or guarded contact tests.

- To measure initial alignment sensitivity add `--pairX 0.38` to the recorder
  for a separate trial. This sets the target origin in metres. Read the actual
  pre-impact cover overlap in budget.json. Do not mix this launch with a
  vehicle-only trial. Both the full launch and the camera hashes must match.
- For an independent motion check fetch the channels listed at the top of
  `offset_instruments.py` into a local directory and run
  `"$PY" -I "$detail/offset_instruments.py" "$uds"`. Add `--instruments "$uds"`
  to the study build. Compare sills with sills. Channel 149 failed. The
  target CG accelerometers measure a mounted point with changing orientation,
  the roof disk is another point, and the mass average includes debris.
- Re-run offset_loads on the exact rig and short recording for the part
  impulse table. Ordinary impulses apply one step after queuing. Continuous
  includes self-contact. Do not add the instantaneous contact values to
  stored beam energy. To check springback run
  `"$PY" -I "$detail/offset_rebound.py" "$candidate" "$short" "$short/rebound.json"`.
  Check reconstruction error first. Compare setback in cabin axes at peak,
  +300 ms and after withdrawal. Lost elastic energy can also pay for damage.
- For a drawing-only comparison repeat the 115 launch with `--noseViews --noRimTear`,
  then `--noseViews --rimTear` into two fresh directories. Run
  `"$PY" -I "$detail/offset_noses.py" "$left" "$right" "$study/grille"`
  after both offset_loads passes. Rebuild the trials page for its link.
  A joint can retain a path around a crack while both lips move independently.
  Check the actual torn edge and surviving faces. Verify the full 2 kHz
  recording, including the first pose, even if the stills look identical.
  Keep readback chunked. An oversized browser transfer can stall silently.
- For bent hub orientation, compare fixed steering at zero with and without
  `HUB_AXLES=1` on separate runs of
  `WITHDRAW=pose CC_TRACE=1 bash tools/vehicle-lab/kit-pair.sh "$candidate" "$out" offset 115`.
  Run `"$PY" -I "$detail/offset_wheels.py" "$candidate" "$out/offset115" "$out/angles.json"`.
  Check drift independently. The wheel plane reconstructed from the arm and
  upright cannot prove contact on the tyre sidewall.

### Signed 7371 stations and detached material

Use the same inspected 5.5 s drive as the last trial. Add
`--stations "$rig" "$api"` alongside `--withdrawal "$dir"` on
`offset_trials.py` above. The API directory holds the original
`vehicle-detail-info-{1,2}.json` responses described by
`tools/vehicle-kit/impact/detail/offset_profile.py`. Open the page at
`#stations`. Use the physical IDs in `stations.json` to check assumptions.

- The sign is pre-test minus post-test longitudinal length from the rear.
  Positive means pushed back. Keep left and right in the driver's frame,
  even on the opposing car. Compare the plastic and steel separately.
- Registration removes cabin rotation and travel. A fixed node can still
  slide off a survey line or follow a detached assembly. Reject a moving
  datum. Check every fragment's node IDs against recorded mass before
  interpreting any large value. A target cover corner went almost 20 m
  forward relative to the cabin during withdrawal with a detached lamp.
  Report its fragment mass, never plot its flight as permanent crush.
- Cross-check the physical point with the isolated photographs. These
  length measurements belong to the target only. Neither a lack of a
  striker measurement nor a missing landmark means zero damage.

### A lamp stays put when its cover should peel

Run the [clip and lamp checks](../../../engine/docs/handoff/offset-7371-trials.md#separate-clip-opening-tie-rotation-and-visible-peeling).
In `offset_peel.py` compare the attachment count, the lamp-relative paint
edge and `lampMotion.ties`. A large local vector change with little axial
extension flags a link swinging like a pivot. The visible edge can move
with yaw or exposure. Use `KIT_PULL_GAPS=node:seat,node:seat` with distinct
node pairs to check the nearest physical receivers every 0.5 ms in kit_pull.
Rebuild kit_pull and repeat all paired controls on the same binary before
comparing exports. A distance between two samples is not the plastic stroke
of a real clip.

To distinguish an arch bolt from the two outer lamp ties, record the original
and three **diagnostic only** variants on the same rolling 115 launch with
identical fracture drawing controls. Use `offset_wing.py`'s `expected_links`
for the exact bilateral omissions. Run `offset_loads.py --trial` on each and
paired pulls on all four exports with the same
binary. From `engine/`, each option below names an export then its sparse run.

```bash
"$PY" -I tools/vehicle-kit/impact/detail/offset_wing.py "$movie/fast" "$study/wing-test" \
  --base "$original" "$baseRun" --body "$noBolts" "$bodyRun" \
  --lamp "$noTies" "$lampRun" --both "$neither" "$bothRun" \
  --pulls "$basePulls/pulls.json" --pulls "$bothPulls/pulls.json" \
  --pulls "$bodyPulls/pulls.json" --pulls "$lampPulls/pulls.json"
```

The check compares the entire exported file list, including unchanged skin
and geometry, and permits only the named deletions. Open `index.html?ms=64`
then `?ms=134` at 1920 × 1080. If both omissions together expose the lamp
but either alone retains paint, inspect both load paths. Check timing, pull
failures and both cars’ hood pivots. Pre-removal cannot establish a release
threshold or show which real fastener failed.
