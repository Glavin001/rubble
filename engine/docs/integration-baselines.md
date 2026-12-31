# CPU integration recordings

**Historical vehicle evidence.** The current [defaults and blockers](../../ROADMAP.md#cpu-scorecard) supersede these exports. Rebuild before comparison. Percentages and old failure labels below preserve the original observations. Apply the [CPU workflow](destruction-validation.md#cpu-workflow) for new verdicts.

## Vehicle Kit midsize sedan

The film measurements below use revision `19ad60b9a` with stock `kit_midsize` parameters. All four films below draw the same exported GLB and
packed weights on CPU poses. Each sedan has 469 solver nodes, 3,993 assembled beams, 372
collision triangles and about 1,457 kg. The painted body has 782,427 vertices, 1,163,991
triangles, four bound wheels and zero unbound vertices. The 2 kHz solver advances physics.
Hardware Chrome renders the moving skin. Playback at 25 frames/s with one image per 2 ms
slows the action 20 times. Orbit views also include the intermediate steps with excess gain.
The canopy is its measured surface mesh with illustrative bracket strokes.

| Stock CPU trial | Observed | Open decision |
|---|---|---|
| Pair, 50 km/h each | First impulse at 2 ms. Contact removes 38.494 of 281.010 kJ by 300 ms. | 13.70% loss. The peak step adds 3.41575 J at 54.5 ms. The pair alone reproduces the pileup issue. |
| Eight, 50 km/h each | Identical histories in three runs and byte-identical poses in both runs with pose capture. Opening pair identical to isolation through step 143. New contacts at 2, 72, 159.5, 259.5 and 261.5 ms connect all eight. Zero structural crossings at 600 steps and zero surface crossings in 175 samples. | 25 steps above +0.0001 J. Loss exceeds 5% at 137.5 ms and ends at 81.250 of 1,124.039 kJ (7.23%). Check pre-impact yielding, further damage and powered separation. |
| Pier, 28.8 km/h | First impact at 3.5 ms. Maximum bracket demand 11.04 kN at 45 ms. Both the 16.47 and 164.74 kN variants hold. Net contact loss 2.95% for each. | No release or return strike. The mobile pier receives 0.33 N·s and the fixed supports 11.63 N·s at first impact. Investigate that load path. Both runs peak at +0.0099 J of step work. |

Contact work includes self-contact. Positive work above the meter allowance is a blocker even
when net work is negative. At step 109 in the pileup the contact rows remove 101.366 J and the
rigid groups add 104.782 J. The separate impulse ledger reconciles with cumulative work to
within 0.000001 J over all 600 steps. This locates a contact error. It does not establish a
net increase in total mechanical energy. The former 5% marker is diagnostic only.
The zero-offset kit cannot exercise nonzero-offset rotation. Preserve the dedicated legacy tests.
No conclusion about unsampled intersections, all painted triangles, eight jittered repeats,
multi-storey coupling, GPU parity or live frame time follows from the films.

### Strict deformable contact

Run the [opening and full chain](v1-acceptance.md#localize-work-before-changing-the-solver) separately. V8-31 writes a diagnostic replay even when the full participation check fails. In the 300 ms stock run only cars 0–5 exchanged impulses. Strict mode remains opt-in. Retain V8-18 and both production comparisons when considering a default change.

### Historical contact diagnostics after the recordings

The [stock opening](v1-acceptance.md#stock-vehicle-triage) repeats the pair through
71.5 ms. With exact initialization of isolated normal constraints it still loses
37.230 kJ of 281.010 kJ and gains up to 3.416 J in one step. The largest gain
still involves rigid projection. The separate `pileup::chain::surface_return_work`
trial loses 25.655 kJ and peaks at +0.242 J. Keeping independently settled groups
out of the rigid projection in `pileup::chain::isolated_work` loses 31.864 kJ
and peaks at +0.004033 J. All three fail both gates. The films still show
the original full recordings. Use each phase log’s `rigid` and `biggest`
fields to locate projection work, then check the complete step against the ledger.

### Stock front assembly after the recordings

The current export places all nine nodes of each lamp on its housing and
lens, including three lens corners with collision faces. The cover, grille and
louvres share a local deformation fit. The hood keeps its exposed lip over
the recessed lamp. Both stock mirrors now have folding, breakaway mounts.
The inventory changed from 469 nodes and 372 faces to 481 nodes and 388
collision faces, and to 534 and 410 when its solid parts, tyres and long members
could give ([why](vehicle-kit.md)). Rebuild exports that predate either. Matching
counts alone cannot identify a recording. Regenerate the physical rig, skin,
CPU poses and films together before comparing with the historical trials.

The stock main part carries `rubbleWallContact`. The CPU crash reference
reads it when a scenario includes a wall. The experimental front assembly
in `tools/vehicle-kit/front-trial.sh` has its own contact controls.
Run the two checks below from `engine/` with a freshly exported
`KIT_CORNER_RIG` as in the next section. The S11 test measures all nodes
every 0.5 ms for eight approaches and the complete raw drawing every 4 ms
for the nominal approach. The lifted control checks that the new surface
does not yield under free flight. Its loaded case uses a diagnostic copy.

```bash
cargo test --locked --profile fast -p engine-softbody-authoring --test kit_bumper midsize_visual -- --nocapture
cargo test --locked --profile fast -p engine-softbody-authoring --test kit_unstruck suspension_load_control -- --nocapture
```

### Rebuild the painted gallery

From `engine/`, in a clean shell with no FE, KIT, RIG or DAT overrides, run `nvm use`.
Each capture must use a fresh output directory. The two X1 controls deliberately run to
completion before failing their mechanical checks. Keep their log and inspect it. A missing
or truncated capture is an execution error. The packaging command checks topology and every
saved position and damage flag against the numerical recording. For a modified design with
nonzero surface offsets, record the transform before using this exact-position check.

```bash
mkdir -p out
run=$(mktemp -d "$PWD/out/kit-demo-XXXXXXXX")
export KIT_CORNER_RIG="$run/kit_midsize_new"
cargo run --locked --profile fast -p engine-softbody-lab --example vehicle_gen_rig -- kit_midsize --out "$KIT_CORNER_RIG"
python3 -B tools/acceptance/stock_vehicle.py "$KIT_CORNER_RIG"
trial() { RUBBLE_LAB_OUT="$run/$1" cargo test --locked --profile fast -p engine-softbody-authoring --test "$2" "$3" -- --ignored --exact --nocapture >"$run/$1.log" 2>&1; }
trial pile sedan_flex export_kit_skin
trial pair sedan_crush pileup::chain::two_sedans
trial pile sedan_crush pileup::chain::eight_sedans
trial repeat sedan_crush pileup::chain::eight_sedans
trial bay sedan_crush crossover::sedan_under_canopy
```

Run each audit separately so its exit status is visible. The work and chain checks currently
fail. A Rust recorder completing successfully only confirms that it wrote the observation.

```bash
V8_OFFSET_REPORT="$run/pile/offset-crossings.json" V8_CHAIN="$run/pile/chain.jsonl" V8_ENFORCE_OFFSET=1 cargo test --locked --profile fast -p engine-softbody-authoring --test chain_surface -- --include-ignored --nocapture
python3 -B tools/physics-lab/chain.py "$run/pile"
python3 -B tools/acceptance/chain_baseline.py "$run/pile"
python3 -B tools/acceptance/chain_work.py "$run/pile" --full-phases "$run/pile.log" > "$run/pile/audit.json"
bash tools/physics-lab/film_chain.sh "$run/pile" "$run/repeat/chain.jsonl"
for dir in "$run/pair" "$run/bay/weak" "$run/bay/strong"; do
  python3 -B tools/physics-lab/flex_chain.py "$dir" --skin "$run/pile" &&
  node tools/physics-lab/film.mjs "$dir/impact/index.html" --fps 25
done
python3 -B tools/physics-lab/kit_gallery.py "$run/index.html" "$run/pair" "$run/pile" "$run/bay"
```

Open `$run/index.html`. Keep the linked folders together. The gallery indexes files in
place. The old procedural sedan (`sedan_new`, `car=gen`), hand-authored sedan (`car=sedan`)
and NHTSA experiments with physical overrides have independent baselines.

### Inspect the paint and live faces together

Use the same `run`, `trial` and exported skin as above. Record strict mode twice in
fresh directories. Keep the test exits visible. A complete V8-31 capture currently
fails participation, so run each command separately.

```bash
trial strict sedan_crush pileup::chain::deformable_chain
trial strict-repeat sedan_crush pileup::chain::deformable_chain
bash tools/physics-lab/film_contact_baseline.sh "$run"
RUBBLE_LAB_OUT="$run/bay" cargo test --locked --profile fast -p engine-softbody-authoring --no-default-features --test sedan_flex -- --ignored --exact roof::canopy_clearance --nocapture
```

The script renders `pair/impact/replay.mp4`, `pileup.mp4` and `canopy.mp4`
(weak left, strong right). It replaces the pair and bay pages and their single
views in that run. Use a fresh directory for the two combined movies.
In the pair and pileup, the lower picture copies the upper pose and camera, then draws each car's
surviving triangles through the paint. Toggle the layer to isolate the faces.
Screen overlap alone cannot prove contact. The ordinary pair permits rigid
projection. The strict pileup forbids it. Film samples are 2 ms apart, so
playback at 25 fps runs at 1/20 speed. The interactive timeline also includes
event poses. Inspect the step ledger for spikes between film frames.

For X1, the separate roof test reads every saved pose from both controls and
evaluates the original weighted roof against the two finite canopy triangles.
Positive depth means through the panel. This measures sampled vertices before
shader detail. It cannot certify unsampled motion or all triangle intersections.
Keep the JSON, pose binaries, generated pages and movies outside Git.

## Earlier recordings and building controls

Vehicle results in the historical gallery and analysis below predate the switch unless
explicitly marked as kit. Running the commands again now selects the kit.

Open `index.html` in the output directory from `baselines.py`. Play an MP4, open a
standalone interactive replay, or inspect a still. Each folder is portable.
The gallery contains viewer data. Retain the separate raw files to regrade.

| Scene | What to watch | What remains open |
|---|---|---|
| B8 · both walls faced | Jump to **First L4 hit** at 434.86 ms. Pink rings in the inset identify eight pieces from B that first loaded the upper deck. Select **L4 releases** and compare with the light control. | 271 active bodies at peak. Upper deck release and the first 1 mm of travel share a step. Contact removes 903.73 J against 548.8 J allowed. |
| V6 · pane release | Choose a door at 100 km/h along the vehicle axis. After release the support strain drops back below threshold. The second probe still passes. Switch to the windscreen to see the second point separate from the moving pane. Its axial velocity can still be inward. | Nine coverage trials pass. Eight violated the step gain or net loss limit in this gallery. With the revised carrier impulse all three windscreen shots pass and the six door shots still fail. The slice shows the opening and the retained surface. It does not predict a crack pattern. |
| V7 · uniform sheet | Use **Historical 5%** and **First tear** on two identical sheets struck at opposite offsets. Loss crosses the historical marker at 18 ms, before local tensile failure at 26 ms. | The solver rejects the next step at 26.5 ms. No complete perforation is claimed. |
| V8 · contact work | Jump to the first rigid group at 3 ms and the largest net rigid loss at 18 ms. Switch to Whole cars for the rear. | Rigid groups remove 12.64 kJ out of 16.47 kJ net contact loss. |
| V8 · refined contact | Compare First cut at 9.5 ms with the same time in the contact work replay. The inset shows one edge crossing the other car’s face. | 4.28% contact loss, zero step gain, 272 directed cuts over 18 ms. |
| V6 · paired doors | At 16 ms compare the yellow point in both runs. Try Right door, then jump to 90 ms for the second point. | The original left tap still travels inward at 0.65 m/s. The revised one moves outward at 2.37 m/s. These are launch-axis speeds. Use the measured normal gap to check clearance. |
| V8 · first release | Compare the same edge and face at 7.5 ms with the original moving-surface experiment, impact normal and additional sheet binding. | The combined trial has zero recorded cuts in 18 ms. Contact removes 5.90% of incident kinetic energy. |
| B8 · bonded masonry | An 8 ms pulse releases 70 facing blocks. Follow the wall through the three decks and compare the light control. | 79 active bodies at peak. Heavy passes at 10 µs and fails at 20 µs. |
| V6 · exported glass | At 16 ms the 500 g spring tip changed from 11.26 mm behind the windscreen to 1.44 mm outside. Compare the free point, second strike and miss. | All twelve intact trials now pass, including both tools on both front side windows. They leave the damaged-pane question open. |
| X1 · coupled bay | At 28.8 km/h the generated sedan hits the pier at 3.5 ms. Weak brackets release at 71 and 73 ms. The hinged one-tonne canopy hits the same sedan at 470.5 ms. The stronger control holds. | **Fails** the 5% work limit in both runs at 56 ms, before release. The bay uses beams throughout. A multi-storey rigid building remains open. |
| B7–B8 · coupled street | A single pulse on A releases a wall that strikes B. Three decks in B release in sequence at 639.34, 1038.86 and 1429.42 ms. Reinforcing the first deck prevents the cascade. | Nine simultaneously active bodies out of 52 chunks. No exterior ground beyond the footings. Full scale, settled debris and a late route check remain open. |
| V8 · eight generated sedans | First contact at 2 ms. The isolated pair matched all 133 states before the first followers hit at 66.5 ms. Seven positive pair impulses connected all eight by 235 ms. | **Fails** the step gain limit at 6 ms (peak +22.45 J at 199 ms) and the 5% work limit at 174 ms. At 300 ms contact work was −95.77 kJ out of 1.118 MJ incident (8.57%). The first 240 ms matched a separate run byte for byte, excluding the duration header. |
| B8 · two five-storey frames | The released wall travels across the street, hits the second building at 150.94 ms and releases its wall at 151.40 ms. Compare the offset miss and light shot. The primary route opens by 400 ms. | Two active chunks at peak out of 40. The street test repeated byte for byte. Integrate the cascade and the 10,000 active bodies in the same scene. |
| B7 · three floors | Watch a falling floor overload the one below. Infill, middle and top cuts leave three, one and zero floors held. | Reduced single bay with 80 mm gaps. This test runs independently of B8. |
| X1 · support and panel controls | Same 28.44 N·s strike. The weak support releases at 87 µs and the strong one holds. Compare the independent panel strike on the right. | Support motion after release is extrapolated at release velocity. The panel gets a separate impact. See the coupled bay for causal damage. |

These are CPU observations. Playback duration depends on the recording
cadence. B7 and B8 include event samples, so use the simulated clock for
timing. V8 records geometry every 2 ms and at new hits. The film uses just the
regular samples for 1/20 speed. Inspect the extra events in the interactive
viewer. The coloured surfaces use collision offsets. The structural counter uses node positions at
0.5 ms intervals. Zero there cannot exclude crossings of the offset surfaces,
a crossing between samples, or trapping. Also check the independent damage
control and withdrawal before qualifying V8.

## Reading the evidence

**Releasing brittle joints at the reached pose.** Run the three
`two_facades::endpoint_` tests together as for the original two façades.
Render their common output directory with
`python3 -B tools/physics-lab/observe_street_cascade.py DIR --endpoint --check-energy`.
The 20 µs trial releases L4 one step before 1 mm of travel, losing 343.45 J
against a 548.8 J limit. The light control holds. The 10 µs run passes the
event order but loses 578.74 J, of which 573.62 J is modelled material work.
This remains experimental. The earlier recordings below use the original
release rule.

**Two masonry faces.** The light and heavy trials use the same geometry and
20 µs steps. The pink rings follow the initial donors on B through the replay.
They identify pieces by recorded pair impulses. They do not indicate a
continuing load. The 262 masonry units are free together at 154.68 ms.
The count of 271 includes other active clusters and comes from the solver's
step history. Never add separate peak counts. The 10,000-piece partition
control runs separately and cannot qualify the street.

**V8.** Select **First**, **First ≥1 mm** or **Largest straddle**. Drag to orbit,
then toggle **Show initial gap** to compare the same edge and triangle before
contact. The independent audit found 14,357 directed edge cuts in 154 of 155
saved geometries. Excluding triangles awaiting retirement left the count
unchanged. The smaller absolute endpoint distance to the triangle plane reached
134.58 mm at 86 ms. This measures how the edge spans the plane. It cannot
measure solid-body intrusion or count unique collisions.

**X1.** The 23 late beam changes include further yield on previously damaged
links. Zero changed in the stronger control. The car and canopy exchange about
1,772 N·s vertically during the return. The independent work audit compares
the observed kick to a contact-free prediction for each node. Contact removes
4,021 J (8.68%) and 3,960 J (8.54%) out of 46,349 J. Groups containing fixed
nodes account for 2,087 J and 2,150 J of those losses. Choose **Ledger** for the fixed support and projection reactions at 0.5 ms
intervals. The strong run balances within 100 µN·s at all 1,200 steps. In the
weak run 59 steps exceed that bound after the roof hit. The largest residual
is 631.1 µN·s at 591.5 ms. The replay samples meshes every 3 ms. Keep the
impulse and work failures separate.

With `DAT_PRECISE=1` on the direct canopy test, both trials meet the impulse
tolerance for all 1,200 steps. However the weak brackets now fail together
in tension at 39 ms. The independent bracket calculation confirms overload
in both models. Contact removes 4,388 J and 4,933 J respectively. This
experiment stays opt-in. The gallery shows the default run.

**Street.** The original rebound lost 44,997 J by 2.2 s against a 548.8 J
budget. The first foundation impact was at 1.6972 s. On rebound two newly
crushed surfaces lost their full compressed depths. Bounding recession by
the material's fracture work reduces the loss to 396 J with the same deck
release sequence. Compare the reinforced, displaced and light controls.
All four budgets pass with the opt-in fresh surface model. The light
control initially appeared to miss its 0.007 J budget. Static prestress
and the first dynamic kick had cached potentials at different states
and with different strain formulas. Computing the same corotational
potential at each recorded pose leaves 0.00072 J of imbalance. The raw
caches remain in the recording for an independent cross-check.
The route check is at 400 ms, before the decks land.

**Masonry.** The nine-body result uses the lighter scene. Adding a bonded
facing over the same wall changes the rebound. The original heavy runs lost
4,134 J at 20 µs and 3,539 J at 10 µs. The revised trial uses midpoint free
rotation and charges newly crushed area at the advancing pressure front.
At 20 µs the loss now totals 1,036 J, including 658 J of modeled crush work.
At 10 µs the loss falls to 541 J, just under the 548.8 J limit. The light
control holds. The 400 ms route check passes and clearance at 2.2 s is
positive at both timesteps (25.4 and 24.8 mm). Contact history still resets
after separation. Choose **Largest crush** to jump to the first saved pose
after the 1,887.10 ms onset. Levels 3 and 2 account for 329.2 J in this
episode. The markers show material bounds, not instantaneous contact points.
Across 51 episodes, 643.82 J falls in demonstrably disjoint material patches,
already above the budget. Even if every uncertain patch were double counted,
that alone would not explain the failure on this trajectory. The 377.58 J
difference between measured and modeled loss remains unexplained.

The separate 10,000-box search measures candidate
selection only. Neither test demonstrates 10,000 active bodies in a collapse.

**First release.** Use the white square to locate the section. All three
runs track the same material IDs. An orange edge through a blue segment
indicates a crossing only if the finite triangle contains the intersection.
The audit enumerates both directions independently from the recorded live
triangles. It rejects omitted, extra and duplicate hits using exact arithmetic
on the recorded binary coordinates. It cannot detect an unrecorded triangle
or a crossing that disappears between samples.

| Two-car trial through 18 ms | Directed cuts | Peak step gain | Net loss |
|---|---:|---:|---:|
| A · Moving surface with finite entry | 150 | 4.29 J | 3.68% |
| B · Apply normal load at the swept edge hit | 420 | 9.66 J | 5.73% |
| C · Also carry the offset with the surviving sheet | 0 | 0 J | 5.90% |

B and C first retire six faces at 7.5 ms. Re-evaluating the surviving
surface on identical node positions before and after retirement gives
a maximum jump of 42.42 mm in B and zero in C. This is the largest change
across the whole skin. The square shows one of the affected corners.
All three trials fail at least one check. The eight-car recording uses
the original production contact settings.

**Where the energy goes.** V8-15 traces every rigid projection in C. Each
yellow arrow shows the horizontal velocity change of a member in the group
with the largest absolute work change. Measurements use all three components.
The gold curve sums signed increments, including repeated projections.
The white curve includes every contact. A positive group increment can
coexist with net loss across the step. At 18 ms the seven projections alone
remove 1,997 J. Excluding individual settled rows from the fallback reduced
the loss to 3.83% in an exploratory run but caused 142 sampled cuts and a
peak gain of 18.03 J. Reject that change. Keep work and geometry together.

**Direct normal solve.** V8-17 repeats C with higher precision and a final
direct solve on stalled groups. The first twelve faces retire at 8 ms without
a jump. The first eight cuts appear at 9.5 ms. The same pose can contain
multiple edge cuts, and a cut can persist for several samples. The coral
rings identify the locations. The inset shows the edge with the largest
minimum absolute endpoint distance from the opposing plane. Both distances
and the crossing marker are checked against the actual finite triangle.
The signed distances describe an edge, not a penetration depth.

## Reproduce

From `engine/`, use a fresh folder. Keep each raw capture with the revision
and local changes. The V8 Rust test records observations. Its exit code only
says the recording completed. Run the independent audit even if the movie
looks plausible. It also rejects disconnected collisions, missing isolated
samples and losses hidden by later energy gains.

```sh
mkdir -p out
run=$(mktemp -d "$PWD/out/baselines-XXXXXXXX")
git rev-parse HEAD > "$run/revision.txt"
git status --short >> "$run/revision.txt"
RUBBLE_LAB_OUT="$run/cars" cargo test --locked --profile fast -p engine-softbody-authoring --test sedan_crush pileup::chain::eight_sedans -- --exact --ignored --nocapture
V8_OFFSET_REPORT="$run/cars/offset-crossings.json" V8_CHAIN="$run/cars/chain.jsonl" V8_ENFORCE_OFFSET=1 cargo test --locked --profile fast -p engine-softbody-authoring --test chain_surface -- --include-ignored --nocapture
python3 -B tools/physics-lab/chain.py "$run/cars"
python3 -B tools/acceptance/chain_baseline.py "$run/cars"
```

Run the commands individually. The stock work audit fails. The sampled surface audit passes. The
offset audit writes its observations before failing. Rebuild the replay
afterwards to verify witness coordinates and enable inspection. A partial JSONL stream can be replayed with
`chain.py`. Only a complete 601-state stream can pass the audit.

```sh
RUBBLE_LAB_OUT="$run/cascade" cargo test --release --locked --manifest-path stress-oracle/Cargo.toml -p stress-ref --test street_cascade
python3 -B tools/physics-lab/observe_street_cascade.py "$run/cascade" --check-energy
RUBBLE_LAB_OUT="$run/crossover" cargo test --locked --profile fast -p engine-softbody-authoring --test sedan_crush crossover:: -- --include-ignored --nocapture
RUBBLE_LAB_OUT="$run/buildings" cargo test --release --locked --manifest-path stress-oracle/Cargo.toml -p stress-ref --test two_buildings street_transfer
python3 -B tools/physics-lab/observe_two_buildings.py "$run/buildings"
RUBBLE_LAB_OUT="$run/support" cargo test --locked --profile fast -p engine-fracture --test rail_support landing::film::independent_impact_windows -- --exact
python3 -B tools/acceptance/cpu.py B7 --only B7-2
```

Set `floors` to the printed CPU output directory with `/B7-2` appended.
The recorder needs hardware Chrome and ffmpeg. It takes the project GPU lock
for rendering. Physics uses the existing CPU recording throughout. Run in a
fresh directory to preserve previous captures.

```sh
nvm use
node tools/physics-lab/film.mjs "$run/cars/index.html" --fps 25
node tools/physics-lab/film.mjs "$run/buildings/scene.html" --fps 25
node tools/physics-lab/film.mjs "$floors/index.html" --frames 160
node tools/physics-lab/film.mjs "$run/support/index.html"
node tools/physics-lab/film.mjs "$run/cascade/scene.html"
node tools/physics-lab/film.mjs "$run/crossover/index.html"
python3 -B tools/physics-lab/baselines.py "$run/gallery" --cars "$run/cars" --floors "$floors" --buildings "$run/buildings" --support "$run/support" --cascade "$run/cascade" --crossover "$run/crossover"
```

Optionally add `--original` pointing at the street recording from revision
`24a6c2cd8` to retain its rebound and raw data alongside the revision.

To add a replay, expose `window.rubbleFilm = {count, show(index)}` for the
recorded frames, stop playback when seeking and draw the simulated clock,
inputs and measured response. Read [the acceptance guide](v1-acceptance.md)
for the physical checks and [the roadmap](../../ROADMAP.md#scale-targets)
for what each scene must still demonstrate.

## Additional diagnostic recordings

To reproduce the two-faced street comparison and the two material replays,
run these commands individually from `engine/` using a fresh `run` directory.
The heavy street, glazing energy and hard punch checks currently exit nonzero
after recording. Use the printed V6 and V7 result folders for `glass_run` and
`sheet_run`. Add `--both "$run/both" --impact "$glass_run/V6-41" --tear "$sheet_run/V7-21"`
to the gallery command. Keep earlier recordings in separate directories.

```sh
RUBBLE_LAB_OUT="$run/both" cargo test --release --locked --manifest-path stress-oracle/Cargo.toml -p stress-ref --test street_cascade two_facades -- --include-ignored --nocapture
python3 -B tools/physics-lab/observe_street_cascade.py "$run/both" --both --check-energy
python3 -B tools/acceptance/cpu.py V6 --only V6-40 V6-41 V6-42
python3 -B tools/acceptance/cpu.py V7 --only V7-17 V7-18 V7-19 V7-20 V7-21
nvm use
node tools/physics-lab/film.mjs "$run/both/both.html" --fps 16 --height 1000
node tools/physics-lab/film.mjs "$glass_run/V6-41/index.html" --fps 25
node tools/physics-lab/film.mjs "$sheet_run/V7-21/index.html"
```

Run the following from `engine/` with the fresh `run` directory above.
Run commands individually. The physical failures exit nonzero after writing
their evidence. B8-5 through B8-7 and X1-4 also produce standalone replays
through `tools/acceptance/cpu.py`. Use the combined runs for comparison.

```sh
RUBBLE_LAB_OUT="$run/masonry" cargo test --release --locked --manifest-path stress-oracle/Cargo.toml -p stress-ref --test street_cascade facing:: -- --ignored
python3 -B tools/physics-lab/observe_street_cascade.py "$run/masonry" --masonry --check-energy
V8_SKIN_OUT="$run/skin" cargo test --locked --profile fast -p engine-softbody-authoring --test sedan_crush -- --ignored --test-threads=1 pileup::chain::skin_compression pileup::chain::edge_normal_compression pileup::chain::torn_skin_compression
python3 -B tools/physics-lab/skin_compare.py "$run/skin"
python3 -B tools/acceptance/cpu.py V6 --only V6-34
python3 -B tools/acceptance/cpu.py V8 --only V8-14 V8-15 V8-16 V8-17
```

Set `glass`, `contact` and `refined` to the printed V6-34, V8-15 and V8-17 replay directories. The independent skin
audit must complete before recording the three-way view. Its success means
the observations agree. The two-car grade remains in the Rust tests.

```sh
nvm use
node tools/physics-lab/film.mjs "$run/masonry/masonry.html" --fps 16
node tools/physics-lab/film.mjs "$run/skin/index.html" --fps 5
node tools/physics-lab/film.mjs "$contact/index.html" --fps 5
node tools/physics-lab/film.mjs "$refined/index.html" --fps 5
node tools/physics-lab/film.mjs "$glass/index.html"
python3 -B tools/physics-lab/baselines.py "$run/expanded" --cars "$run/cars" --floors "$floors" --buildings "$run/buildings" --support "$run/support" --cascade "$run/cascade" --crossover "$run/crossover" --masonry "$run/masonry" --skin "$run/skin" --glass "$glass" --contact "$contact" --refined "$refined"
```

To include archived comparisons, pass `--original-masonry` and
`--original-glass` with the earlier recording directories. For the glass pair,
capture all 181 samples in each movie and extract the same 16 ms still in both
directories before packaging.

```sh
ffmpeg -i replay.mp4 -vf 'select=eq(n\,32)' -frames:v 1 contact-16.png
```

For a matched point comparison, set `before` to the V6-34 directory
from before the side-window change (for example revision `187f31b67`).
The builder rejects changed geometry and launch states. Add
`--door "$run/doors"` to the gallery command after recording both runs.

```sh
python3 -B tools/physics-lab/glass_compare.py "$before" "$glass" "$run/doors"
node tools/physics-lab/film.mjs "$run/doors/index.html" --fps 25
```

## Branch preview and experimental checks

The preview builds `/physics-lab/` from fresh CPU component checks.
For integration runs, use the generators above. Keep recordings, films,
JSON and other run outputs under `engine/out/` or in CI artifacts.
Commit only source, tests and reproduction instructions. Do not store
recordings in Git or Git LFS.

The experimental crossover uses the opt-in solver from `b02f01b54`.
To reproduce that trial with the gallery setup above, run
`DAT_PRECISE=1 DAT_EXACT=support-pivot trial bay-pivot sedan_crush crossover::sedan_under_canopy`.
The weak brackets release at steps 77 and 78 and the return hit occurs at 759.
The strong brackets stay attached. Both trials exceed the work limits.

To reproduce the unaccepted variants with the same stock export, run each
command separately from `engine/`. Without KIT_CORNER_RIG the tests generate
an export from source.

```bash
cargo test --locked --profile fast -p engine-softbody-authoring --test kit_service_probe elastic_demand -- --ignored --nocapture
cargo test --locked --profile fast -p engine-softbody-authoring --test kit_unstruck balanced_sections_under_service_load -- --ignored --nocapture
cargo test --locked --profile fast -p engine-softbody-authoring --test sedan_crush pileup::chain::exchange_work -- --ignored --exact --nocapture
```

The first measures elastic demand with yielding suppressed on a test copy.
The second redistributes proof forces on a different copy while preserving
longitudinal section capacity. One link still yields in reverse at −50 km/h.
The third tries exchanging pressure between nearby constraints. It passes
the two-plane analytical control but the 143-step pair loses 40.91 kJ and
peaks at +0.432 J. Neither variant is the default.
