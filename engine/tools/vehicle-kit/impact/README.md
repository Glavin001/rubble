# Record and inspect a kit crash

Start in `engine/`. This is an offline experiment on the generated `kit_midsize`.
A single CPU reference run supplies both the visible mesh samples and the structural
overlay of each film. A second run checks energy at every solver step. The same data
feeds the interactive beam inspector, full-resolution 3D viewer and Blender cameras.

## Reproduce the two tests

The workflow needs a release Rust toolchain with the engine build prerequisites,
Python 3 with NumPy and Pillow, Perl, ffmpeg with libx264, ffprobe, and Blender
with Cycles. Set `BLENDER` to the executable if it differs from the regular macOS
installation or `blender` on PATH. Allow several GB of scratch space. The dense
recordings alone take about 1.3 GB. Rendering uses CPU cores and takes substantially
longer than recording.

```sh
export RUSTUP_TOOLCHAIN=stable
export WGPU_BACKEND=vulkan
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json
python3 -m venv out/impact-tools
out/impact-tools/bin/python -m pip install numpy pillow
export NUMPY_PYTHON="$PWD/out/impact-tools/bin/python"
tools/vehicle-kit/impact/make_study.sh out/impact
```

The driver requires a fresh output directory. `THREADS` sets the Blender CPU thread
count. It defaults to 12. The study sets both generator options explicitly.

- `KIT_DRAW_DETAIL=1` fits exterior and interior trim to the generated car.
  The stock mid-size drawing includes this trim by default. Trim has no additional mass, contacts or independent break law.
- `KIT_IMPACT_BIND=1` binds the grille insert and its louvres with their bumper cover.
  The stock coachwork enables this automatically. Use `KIT_IMPACT_BIND=0`
  for a comparison. Other fits still require an explicit opt-in. The structural
  definition and glass triggers are independent of these drawing options.

The simulation uses `RUBBLE_SERIES_BAR=1`, continuous contact, and the kit's self
collision candidates. Check the exported provenance for the step, surface contact,
edge contact and candidate count. S13 is a 32 km/h oblique side strike against a
254 mm square post at 75°. S11 is a 72 km/h full-width rigid wall. These are
scenario variants. They do not establish agreement with a regulatory test or FE
reference. A 0.5 ms solver step gives eight steps per 4 ms observation. Times are
relative to nominal impact. The full report extends beyond the film window.

## Individual stages

To stop before rendering, use the following commands with a new directory. Use
the same export variables as above. Run only the stages needed when resuming.

```sh
t=tools/vehicle-kit/impact
d=out/impact
cargo build --release -p engine-softbody-lab --example vehicle_gen_rig --example fe_bind_check --example energy_probe
KIT_DRAW_DETAIL=1 KIT_IMPACT_BIND=1 target/release/examples/vehicle_gen_rig kit_midsize --out "$PWD/$d/rig"
"$t/record.sh" "$d/rig" "$d/post" S13 32 300
"$t/record.sh" "$d/rig" "$d/wall" S11 72 400
"$NUMPY_PYTHON" "$t/probe.py" "$d/rig" "$d/post" "$d/wall"
"$NUMPY_PYTHON" "$t/structure.py" "$d/post" "$d/wall"
python3 "$t/orbit/keyframes.py" "$d/deliver/3D.html" "$d/post" "$d/wall"
```

Inspect the recordings with [the orbit viewer](orbit/README.md) immediately. The
3D export includes selected poses at full mesh resolution. Use the viewer's
**Open folder** control on either complete `film` folder for every recorded pose.
The optional server switches between them with one click.

```sh
python3 "$t/orbit/serve.py" --pole "$d/post" --wall "$d/wall" --port 8098
```

For the presentation, render each recorded frame. The camera positions are fitted
to these two specific scenarios. Check framing when changing speed or layout.
The controller runs Blender in batches, reuses matching frames, and rejects stale
inputs. Use a new render directory if source data or render settings change.

```sh
for run in "$d/post" "$d/wall"; do
  python3 "$t/movie.py" "$run" --width 1600 --samples 9 --threads 12
  python3 "$t/movie.py" "$run" --shot detail --width 992 --samples 5 --threads 4
  python3 "$t/movie.py" "$run" --shot inside --width 960 --samples 5 --threads 12
done
python3 "$t/review.py" "$d/deliver/index.html" "$d/post" "$d/wall"
"$NUMPY_PYTHON" "$t/study.py" "$d/deliver/Rubble-impact.mp4" "$d/post" "$d/wall"
```

- **index.html** embeds all three cameras and all structural data for offline use.
  Use Overlay or Beams to pick a node group and a beam. Peak set seeks the
  largest absolute fractional change in rest length for this selection. A dash
  in a threshold field means there is no finite force threshold. Support travel
  limits and failures via groups are separate. The overall counters stay global.
- **3D.html** embeds six distinct poses per study when the events occur at distinct
  times. They are initial position, nominal contact, peak force estimate, deepest
  mesh overlap, most bent beams, and the last sample. The cutaway colors identify
  component families. See the legend for what is hidden.
- **Rubble-impact.mp4** shows full speed, 0.1×, an optional 0.2× close-up, a cutaway, and a
  0.1× structural replay. The 50 fps edit holds the first and last poses and uses
  every fifth sample for real speed. The soundtrack synthesizes impacts from the
  force estimate, changes in bent counts and glass events. The 25 fps `track.mp4`,
  `inside.mp4` and `detail.mp4` are silent, clean 0.1× shots.

## Interpret and verify

Each run includes a geometry audit, a full scenario report, a synchronized energy
diagnostic, a per-group `structure.csv` and `checks.json`. Run `structure.py --strict`
to return a nonzero status on failed limits. The presentation remains available for
studying failures. A film rendering successfully says nothing about those limits.

- The body mesh, collision triangles, contacting nodes and beam graph are separate
  representations. The visual depth scan checks recorded vertex positions against
  axis-aligned obstacles at 4 ms intervals, before adding cosmetic wheel spin. It
  includes internal pieces. Node depth alone cannot rule out a crossing.
- The beam table stores initial spring stiffness, damping, compression and tension
  yield, break force, and group. Each node has a name, mass and self-collision group.
  The CSV assigns each length beam once by endpoint groups. Some collision triangles
  span groups. Other contacts can involve a node without a triangle on its own group.
- The recorder exports little-endian f32 XYZ positions in `nodes.bin`, one f32 rest
  length per solver beam in `beam_rest.bin`, and a byte per beam in `beam_flags.bin`.
  Samples are frame-major. Bit 0 means broken. Bit 1 denotes an intact length beam
  with more than 0.1% permanent rest-length change. A beam can yield back. Damage
  triggers for glass latch at the first sampled event in the film. No glass debris
  is simulated. Windshield cracks are procedural.
- Force is a momentum derivative along the travel axis. The probe uses `--loads` to report the maximum absolute pre-yield trial force
  divided by current strength on each live finite-strength JBeam plain link. The
  break test uses the force after plastic relief. The probe compares contact
  work and 4 ms energy metrics to the film, then measures the largest mechanical
  energy increase from a prior minimum with velocities aligned to positions. It
  preserves frame rebasing. A zero at 4 ms sampling can miss shorter excursions.
- Neither replay measures GPU simulation performance. The engine's real-time
  verdict requires separate Chrome WebGPU peak measurements with self-collision.

For a higher sample count on individual inspection plates, pass the recording
and zero-based frame numbers to the cutaway renderer. The following command
draws the frontal crash before contact, at +52 ms and at +400 ms.

```sh
blender -b -t 8 --factory-startup --python-exit-code 1 -P "$t/section.py" -- "$d/wall" 0 38 125 --width 1600 --samples 18
```

For regression checks use `cargo test --release -p engine-softbody-lab --test fe_bind_wall`
with the Git LFS box-car fixture present, then
`cargo test --release -p engine-vehiclegen --test kit_detail`. The optional Node
check of every frame is described in [orbit/README.md](orbit/README.md).

## Inspect the production drawing

Run these commands from `engine/` after the build. The studio imports the rigged
GLB directly and renders on the CPU. It takes a few minutes for the full set.

```sh
KIT_IMPACT_BIND=1 target/release/examples/vehicle_gen_rig kit_midsize --out "$PWD/out/studio/rig"
blender -b -t 12 --factory-startup --python-exit-code 1 -P tools/vehicle-kit/impact/studio.py -- \
  out/studio/rig/kit_midsize/kit_midsize.glb out/studio/views
```

Use `--shots front rear side windows arch lights bonnet tail flank` for a subset. The optional `--orbit 120`
writes a complete turntable. `--match-paint` applies the same blue paint to an
earlier model when comparing shapes. The interior cutaways isolate the furniture.
The engine camera omits the hood and fenders. All other cameras retain the entire car.

For the original frozen fit with the first trim pass, set
`KIT_COACHWORK=0 KIT_DRAW_DETAIL=1`. For the bare fitted drawing set
`KIT_DRAW_DETAIL=0`. A custom parameter file with overrides still uses its own
fitted surface. On the stock car, keep `rig` beside the two recording directories
when running `orbit/keyframes.py`. It matches GLB material ranges against every
recorded triangle and embeds them into the standalone replay. This step uses NumPy.

A shareable studio page embeds the PNGs and shows a comparison slider when a
matching prior view is available. Put the replay beside the page as `3D.html`
before generating it to include a link.

```sh
python3 tools/vehicle-kit/impact/gallery.py out/studio/views out/studio/Studio.html --before out/previous/views
```

Compare two drawing variants made with the same structural parameters using
`python3 tools/vehicle-kit/impact/verify_drawing.py out/previous out/studio --runs post wall`.
Each directory needs the `gen_summary` output under `summary/` and the
`vehicle_gen_rig` output under `rig/`. Omit `--runs post wall` to check the
structural files alone. The check retains glass-trigger assignments on beams.

Add `--impacts` to the gallery command when both sets of studio views have
sibling `post/stills/f0049.png` and `wall/stills/f0048.png` images from the
same cameras. Those labels assume a capture starting at −100 ms with a 4 ms
interval. The stock `record.sh` also attaches the checked GLB material ranges to
the full recording for the folder picker. Older films can be updated with
`inspect_film.py RUN --rig RIG` using the matching car.

## Inspect wheel attachment and crash variation

`attachments.py` measures every rim and tyre vertex against the moving axle
midpoint at every sample. It reports the maximum change in each mesh, including
any deformation of the hub. Checking that the renderer preserves radius during
wheel spin alone misses a tyre fitted to the wrong physical group.

```sh
python3 tools/vehicle-kit/impact/attachments.py out/studio/post out/studio/wall
python3 tools/vehicle-kit/impact/sweep.py out/studio/rig out/studio/variations
```

Use a fresh output directory for the sweep. Each of the two CPU scenarios uses
all eight standard `Jitter::run` inputs with continuous contact. At most two
temporary dense films are active at a time. It saves the diagnostics for each
run, including contact work, and a summary CSV. Use `--strict` for a nonzero
exit status on any failed check. Reproduce one variation by appending its index
(0 through 7) as the sixth argument of `record.sh`. The default is nominal run 0.
The speed in the film is the nominal scenario setting. Keep the run index with
it to identify the actual speed, yaw and lateral variation.

## Compare three speeds per scenario

Keep the rig, nominal run index and solver configuration fixed. For example,
record S11 at 72, 108 and 144 km/h through +400 ms, and S13 at 32, 48 and
64 km/h through +300 ms. Use `record.sh`, `probe.py` and `structure.py` as
above for each speed. The comparison expects each recording in its own directory
under `$d`, named by scenario and speed as shown below.

The full wall moves in world space to allow a fixed approach time. The renderer
translates the recorded car and obstacle together into the first run's studio
coordinates. The offset is constant throughout the shot. The camera metadata
retains its location in the original recording's frame for node projections.
Use fresh sequence directories when the recording or alignment changes.

```sh
t=tools/vehicle-kit/impact
for run in wall72 wall108 wall144 post32 post48 post64; do
  case "$run" in wall*) base=wall72 ;; post*) base=post32 ;; esac
  blender -b -t 12 --factory-startup --python-exit-code 1 -P "$t/render.py" -- \
    "$d/$run/film" "$d/$run/sequence" --align-to "$d/$base/film" \
    --start 15 --stop 101 --step 2 --shot track --width 1024 --samples 6
  blender -b -t 8 --factory-startup --python-exit-code 1 -P "$t/render.py" -- \
    "$d/$run/film" "$d/plan/$run" --align-to "$d/$base/film" \
    --start 49 --stop 101 --step 50 --shot plan --width 1280 --samples 7
done
python3 "$t/speed_study.py" --wall "$d/wall72" "$d/wall108" "$d/wall144" \
  --post "$d/post32" "$d/post48" "$d/post64" --plan "$d/plan" --out "$d/compare"
```

The standalone HTML and MP4 share the same sampled track frames. The overhead
stills are optional. Omit `--plan` and the second render to skip them. The
shared window runs from −40 to +296 ms at 8 ms intervals. Use the CSV for
whole-test diagnostics, including energy removed by contact. Check sampled
physical node overlap separately from visible mesh overlap. A large visual
fold alone does not imply that any beam broke.

## A single kit car on the GPU

The native wgpu recorder accepts one vehicle with edge contact (default)
or continuous moving-panel contact (`--continuous`). It reads the GPU
state every 4 ms. A separate CPU simulation with the same contact setting
feeds the CONTROL log only. The film always uses the GPU state. The
continuous run checks requested and scheduled steps and reports actual
engagement in the JSON. CPU contact work cannot be used as GPU contact
work. Use the repository GPU lock and a time bound for each capture.

To check a single-car full frontal with continuous contact in its own
output file, after building the recorder and setting `RIG`, run

```sh
RUBBLE_SERIES_BAR=1 RUBBLE_STATIC_GUARD=1 RUBBLE_WEIGHTED_SPLIT=1 RUBBLE_BUDGETED_SHIFT=1 \
  python3 scripts/with-gpu-lock.py --limit 280 -- env RUBBLE_GPU_LOCK=0 \
  target/fast/examples/kit_crash_gpu "$RIG" --scenario S11 --crash --continuous \
  --bit-exact --json out/s11-gpu.json
```

For a 50% left overlap, use the same generated rig and script settings on both
sides. From engine/ with the build prerequisites above, run this in a fresh
output directory, setting RIG to the generated kit folder.

```sh
cargo build --profile fast -p engine-webgpu-lab --example kit_crash_gpu
cargo build --profile fast -p engine-softbody-lab --example fe_bind_check
export RUBBLE_SERIES_BAR=1 RUBBLE_STATIC_GUARD=0 RUBBLE_WEIGHTED_SPLIT=0 RUBBLE_BUDGETED_SHIFT=0
for v in 72 108 144; do
  export FE_FILM_SET="speed=$v,overlap=0.5"
  for mode in cpu gpu strict ccd; do
    r="out/offset/half$v/$mode"
    mkdir -p "$r"
    film=--film
    set -- target/fast/examples/fe_bind_check "${RIG:?set RIG to the generated kit rig}"
    case "$mode" in
      gpu|strict)
        set -- python3 scripts/with-gpu-lock.py --limit 225 -- env RUBBLE_GPU_LOCK=0 \
          target/fast/examples/kit_crash_gpu "$RIG"
        if [ "$mode" = strict ]; then set -- "$@" --bit-exact; film=--skin-film; fi ;;
      ccd) set -- "$@" --continuous; film=--skin-film ;;
    esac
    "$@" --scenario S11 --crash --every-ms 8 --start-ms -40 --end-ms 296 \
      "$film" "$r/film" --json "$r/report.json" >"$r/capture.log" 2>&1 || exit 1
    if [ "$film" = --film ]; then
      "$NUMPY_PYTHON" tools/vehicle-kit/impact/inspect_film.py "$r" --rig "$RIG"
      blender -b -t 8 --factory-startup --python-exit-code 1 \
        -P tools/vehicle-kit/impact/render.py -- "$r/film" "$r/sequence" \
        --align-to out/offset/half72/cpu/film --start 0 --step 1 --stop 43 \
        --shot offset --width 864 --samples 5
    fi
  done
done
```

Use separate directories with `--skin-film`, 4 ms samples and a −100 to
+400 ms window for a denser node audit. Edge mode lacks a contact-work
ledger. Only the separate continuous CPU case supplies that measurement.
The CPU energy probe cannot measure GPU contact work.

Run these after capturing all four modes. The second command makes a
matched CPU and GPU movie. The last command uses the structural data only.

```sh
"$NUMPY_PYTHON" tools/vehicle-kit/impact/solver_study.py out/offset
"$NUMPY_PYTHON" tools/vehicle-kit/impact/solver_movie.py out/offset
"$NUMPY_PYTHON" tools/vehicle-kit/impact/solver_movie.py out/offset --nodes
```

## Play the kit car locally in Chrome

From `engine/`, after building the web kernels and World and generating a
kit_midsize rig, run the following with the path to the rig's files.json
directory. It serves the rig directly without copying or changing its files.

```sh
python3 tools/vehicle-kit/impact/play.py out/refine/finish/rig
```

Open [the half-wall start](http://127.0.0.1:8774/) or
[free driving](http://127.0.0.1:8774/drive) with WebGPU available. The
crash starts paused. Choose a speed to launch, or use Launch at 108 km/h.
The kit offset setup gives the car 100 ms of travel before nominal contact.
Use P for pause, R for restart, T to cycle time scales and C for camera.
In Drive use WASD and Space. H and J open controls and readouts.

This runs the live Vehicle Lab World. It uses the World obstacle and
coupling, so results can differ from the standalone S11 recorder. The
display shows simulated seconds and the fraction of real time reached.
The first load can take a while to bind the full body and compile kernels.

## Check every live collision face

From `engine/`, use the same midsize export for capture and inspection.
The recorder saves the resting pose and the surviving collision faces at
each video frame. Use a fresh output folder for each capture.

```sh
KIT_CONTINUOUS=1 KIT_NODE_TRACE=1 KIT_WALL_CONTACT=1 KIT_SHEET_FRACTURE=1 KIT_PANEL_DETAIL=folds \
  LIMIT=280 bash tools/vehicle-lab/kit-review.sh out/front/rig out/front/review all
for scene in corner50 corner90 corner130 frontal56 half108; do
  python3 -I tools/vehicle-kit/panel_crossings.py out/front/rig \
    "out/front/review/$scene.nodes.json" --all-faces --fail-on-crossing --json \
    >"out/front/review/$scene.crossings.json" || exit $?
done
```

`--all-faces` checks for an edge passing through the interior of another
live triangle, including a fold within one part. `samples_with_hits` counts
each affected pose once. `comparisons` lists only part pairs with witnesses.
Use `--pair fender_L door_FL` in place of `--all-faces` to inspect just those
two panels. With `--fail-on-crossing` the command prints the report before
returning 1 for a crossing. Invalid input returns 2. Omit that flag to
collect all reports for a baseline with known crossings.

This checks the sampled vehicle geometry. It cannot establish what happened
between frames, whether a wall was crossed, or how much energy contact removed.
Coplanar overlaps, boundary touches, and hits within 10 µm of the edge's
endpoints are excluded. Check continuous scheduling and energy separately.

## Inspect the actual paint and collision geometry together

To find existing pairs first, run `python3 -I tools/vehicle-kit/impact/detail/find_pairs.py out/front/rig out --scene corner50`
from `engine/` with NumPy. Supply more local search directories after `out` if needed.
Use an ordinary and a continuous capture from the same numbered group. The search
compares the export digest, settings, scheduling, rest pose and timestamps. It does
not verify the engine revision or decode the movies. Run the preparation and camera
checks below before relying on a pair. Use `--json` for an inventory with rejection
reasons. No compatible pair returns exit status 1.

The `detail` tools compare two single-car Chrome recordings of the same
midsize export. Use a NumPy-enabled Python, FFmpeg with libx264, Chrome,
the web project's Playwright and a built lab. Follow the GPU lock and time
limits for both the recorder and the second camera pass. Run `nvm use` at
the repository root. From `engine/`, choose fresh output directories.
The rig is the directory containing files.json.

```bash
rig=out/front/rig
ordinary=out/front/ordinary
continuous=out/front/continuous
work=out/front/detail
tools=tools/vehicle-kit/impact/detail
scenes=(corner50 corner90 corner130 frontal56 half108)
export KIT_NODE_TRACE=1 KIT_WALL_CONTACT=1 KIT_SHEET_FRACTURE=1 KIT_PANEL_DETAIL=folds
KIT_CONTINUOUS=0 LIMIT=280 bash tools/vehicle-lab/kit-review.sh "$rig" "$ordinary" all
KIT_CONTINUOUS=1 LIMIT=280 bash tools/vehicle-lab/kit-review.sh "$rig" "$continuous" all
python3 -I "$tools/prepare.py" "$rig" "$ordinary" "$continuous" "$work" "${scenes[@]}"
python3 scripts/with-gpu-lock.py --limit 500 -- node "$tools/capture.cjs" \
  "$rig" "$ordinary" "$continuous" "$work" "${scenes[@]}"
python3 -I "$tools/mirror.py" "$rig" "$continuous" "$work" corner50 corner90 corner130
python3 -I "$tools/build.py" "$rig" "$ordinary" "$continuous" "$work" "${scenes[@]}"
python3 -I -m unittest discover -s "$tools"
```

For a short run use `corner50` instead of `all`, a one-element scenes
array and only `corner50` in the mirror command. Omit the mirror command
for wall tests. The capture script reads Playwright from `web/node_modules`
or the directory specified by `WEB_MODULES`. It serves a temporary loopback
version of the lab with an extra camera and a readout of the depth buffer.
It checks the served export digest, timestep, nodes, face mask and sheet
damage against each original pose before recording. A camera pass that
diverges must be investigated before using the images.

Open `$work/index.html` offline. The two timelines stay together. The
upper one tracks a selected pair. The lower one covers every surviving
collision face. X-ray marks a strict 3D piercing in orange. The displayed
gap is the closest distance between those two particular features in the
other run. The highlighted pair can change from frame to frame. Both
features must survive in both runs. The underlying full-precision analysis
is separate from the rounded overview drawing.

Paint points show which parts of the selected panel are near the camera's
front depth layer. The camera follows eight roof landmarks and the panel
metrics distinguish translation and rotation from residual shape changes.
The method reports roof fit error because the roof also bends. The gallery
requires a continuous run with zero sampled face crossings. For a failing
run inspect `panel_crossings.py` directly.

The optional left mirror check tests every vertex of the housing's first
paint primitive against the fixed 16-sided post. It assumes the stock
kit-review post configuration and a continuous, uncut mirror skin. Check the
raw GPU output if bindings, break rules or post geometry change. The
`mirrors.json` report records all 48 frames per post speed. Pass `--fail-on-overlap` to
`mirror.py` to return 1 after reporting any sampled overlap. A clean
vehicle-face check says nothing about this obstacle test. Neither test
covers the intervals between samples, detects all possible render clipping
or demonstrates real-time performance.

## Freeze the front assembly baseline

Package the exact exported vehicle, CPU summaries, Chrome videos and matching
node histories before changing simulation or rendering. Work from `engine/`.
Keep the bundle and source recordings in ignored `out/` directories. For an
existing trial, skip directly to the offline step with the matching paths.

**Fresh trial.** Use the normal Rust setup and a clean generator environment.
Keep the physical mirrors and lamp frames enabled. Leave experimental liner
and tire stops off for the comparison vehicle. Avoid inherited `DAT_*` tuning
overrides. The trial builds an audited export and runs the mechanical checks
and both CPU matrices.

```bash
trial=out/front
rig="$trial/rig"
FE_MIRRORS=1 FE_LAMP_FRAME=1 FE_LINERS=0 FE_TYRE_CARRIER_STOPS=0 FE_TYRE_SKIN_STOPS=0 \
  bash tools/vehicle-kit/front-trial.sh "$trial"
```

To rerun CPU checks on an existing audited rig, use
`bash tools/vehicle-kit/front-trial.sh "$trial" "$rig"` with a fresh trial
directory. Keep `rig` pointed at the original export. For a completed trial,
`trial` is the parent of `controls/summary.json` and `guarded/summary.json`.
Each matrix covers S11, S01 and S13 with continuous and edge contact, eight
runs per combination. The CPU offset case and Chrome half wall use different
speeds and overlaps.

**Capture.** Use Chrome WebGPU, FFmpeg with libx264, a built Vehicle Lab
and a `kit_midsize` entry in `crates/engine-webgpu/__mods/designs.json`.
Run `nvm use` at the repository root first. The recorder overrides the files
for that entry with the supplied rig. Queue these bounded jobs sequentially
in the background. Each takes the GPU lock itself.

```bash
bash tools/vehicle-lab/kit-review.sh --list
export KIT_NODE_TRACE=1 KIT_CONTINUOUS=1 KIT_WALL_CONTACT=1 KIT_PANEL_DETAIL=folds KIT_SHEET_FRACTURE=1
LIMIT=280 bash tools/vehicle-lab/kit-review.sh "$rig" "$trial/continuous" all
LIMIT=280 bash tools/vehicle-lab/kit-review.sh "$rig" "$trial/clips" clips
```

The `mirrors` selection runs all eight in one job. For a retry use the exact
case name printed by `--list` and a fresh folder. Keep each original
`vehicle-lab-CASE.mp4` with `CASE.trace.json`, `CASE.nodes.json` and
`CASE.stats.json`. Record the source revision, dirty changes, web build
and flags at capture time. Video timestamps and shape are checked. A
substituted film of the same format and timing can still go undetected.

**Offline step.** Set `PY` to a Python with NumPy and put ffprobe on PATH.
Supply a fresh output directory followed by one or more capture directories
with exactly one trace per required scene. For a single `mirrors` run pass
just its folder. Optionally pass `--capture-ref` with the known capture
revision or build note. This label is supplied by the operator.

```bash
PY=out/impact-tools/bin/python
bundle=out/baseline
"$PY" -I tools/vehicle-kit/impact/detail/front_baseline.py \
  "$rig" "$trial" "$bundle" "$trial/continuous" "$trial/clips"
(cd "$bundle" && shasum -a 256 -c SHA256SUMS)
```

Exit 0 means the checks passed. Exit 1 keeps a failed gallery and witnesses
for diagnosis. Exit 2 means invalid or incomplete inputs, which can leave
a partial directory. Check `BASELINE.md`, open `index.html` offline and use
`results.json` for both mirror histories and the offending live faces.
Keep the original mechanical logs and CPU run files separately.

- The three corner strikes require left release and right retention. Each
  clean clip should fold the struck mirror while retaining its pins. Both
  sides should fold on the half wall and stay intact for a miss or full wall.
  These are regression expectations pending calibration.
- Each recording covers 0.8 seconds from launch, including 1,600 scheduled
  continuous steps. The live-face test samples rest and 48 video poses.
  Check paint, tire contact, later damage and between-frame motion separately.
  CPU contact removal already includes CCD. No GPU energy ledger is inferred.
- For performance work, keep the export, physics settings and camera fixed.
  Profile live playback separately from the frame-locked captures. Follow
  [scaling analysis](../../../../.cursor/skills/analyzing-performance-scaling/SKILL.md)
  and [Chrome profiling](../../../docs/profiling-webgpu.md). Use the stock Vehicle Kit midsize sedan for the standard
  benchmarks. Report any custom kit configuration separately. Check peak GPU
  physics against 8 ms per 1/60 s with self-collision on. Measure drawing
  separately. The on-screen real-time percentage describes total throughput.
