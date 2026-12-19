# CPU integration recordings

Open the generated gallery at `gallery/index.html`. Play an MP4, open a
standalone interactive replay, or inspect a still. Each folder is portable.
The gallery contains viewer data. Retain the separate raw files to regrade.

| Scene | What to watch | What remains open |
|---|---|---|
| V8 · eight generated sedans | First contact at 2 ms. The isolated pair matched all 133 states before the first followers hit at 66.5 ms. Seven positive pair impulses connected all eight by 235 ms. | **Fails** the 5% work limit at 174 ms. At 300 ms contact work was −95.77 kJ out of 1.118 MJ incident (8.57%). The first 240 ms matched a separate run byte for byte, excluding the duration header. |
| B8 · two five-storey frames | The released wall travels across the street, hits the second building at 150.94 ms and releases its wall at 151.40 ms. Compare the offset miss and light shot. The primary route opens by 400 ms. | Two active chunks at peak out of 40. The street test repeated byte for byte. Integrate the cascade and the 10,000 active bodies in the same scene. |
| B7 · three floors | Watch a falling floor overload the one below. Infill, middle and top cuts leave three, one and zero floors held. | Reduced single bay with 80 mm gaps. This test runs independently of B8. |
| X1 · support and panel controls | Same 28.44 N·s strike. The weak support releases at 87 µs and the strong one holds. Compare the independent panel strike on the right. | Support motion after release is extrapolated at release velocity. The panel gets a separate impact. Couple a generated car to the bay and demonstrate falling debris causing new damage. |

These are CPU observations. Playback duration depends on the recording
cadence. B7 and B8 include event samples, so use the simulated clock for
timing. V8 records geometry every 2 ms and at new hits. The film uses just the
regular samples for 1/20 speed. Inspect the extra events in the interactive
viewer. The coloured surfaces use collision offsets, with coordinates rounded
to 0.01 mm for display. The crossing counter uses structural positions at
0.5 ms intervals. Zero there cannot exclude crossings of the offset surfaces,
a crossing between samples, or trapping. Also check the independent damage
control and withdrawal before qualifying V8.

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
python3 -B tools/physics-lab/chain.py "$run/cars"
python3 -B tools/acceptance/chain_baseline.py "$run/cars"
```

The audit currently exits 1. A partial JSONL stream can be replayed with
`chain.py`. Only a complete 601-state stream can pass the audit.

```sh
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
node tools/physics-lab/film.mjs "$run/buildings/scene.html"
node tools/physics-lab/film.mjs "$floors/index.html" --frames 160
node tools/physics-lab/film.mjs "$run/support/index.html"
python3 -B tools/physics-lab/baselines.py "$run/gallery" --cars "$run/cars" --floors "$floors" --buildings "$run/buildings" --support "$run/support"
```

To add a replay, expose `window.rubbleFilm = {count, show(index)}` for the
recorded frames, stop playback when seeking and draw the simulated clock,
inputs and measured response. Read [the acceptance guide](v1-acceptance.md)
for the physical checks and [the roadmap](../../ROADMAP.md#scale-targets)
for what each scene must still demonstrate.
