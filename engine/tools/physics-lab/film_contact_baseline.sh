#!/usr/bin/env bash
# From engine/ after nvm use. See docs/integration-baselines.md for captures.
set -euo pipefail
run=${1:?provide the run directory}
lab=tools/physics-lab
skin="$run/pile"
render() {
    local src=$1 view=$2 width=$3 height=$4
    shift 4
    python3 -B "$lab/flex_chain.py" "$src" --skin "$skin" --view "$view" "$@"
    node "$lab/film.mjs" "$src/$view/index.html" --fps 25 --width "$width" --height "$height"
}

render "$run/pair" impact 1280 1300 --overlay
for view in line impact; do
    render "$run/strict" "$view" 1440 1200 "$run/strict-repeat/chain.jsonl" --overlay
done
for control in weak strong; do
    render "$run/bay/$control" impact 1100 850
done

# Both angles use 2 ms samples. Keep the close view's step ledger and
# hold the last real pose for inspection, without extending simulated time.
combine() {
    ffmpeg -nostdin -loglevel error -i "$1" -i "$2" -filter_complex "$3" \
        -map '[out]' -c:v libx264 -crf 15 -pix_fmt yuv420p -movflags +faststart "$4"
}
combine "$run/strict/line/replay.mp4" "$run/strict/impact/replay.mp4" \
    '[0:v]crop=1440:258:0:198[top];[top][1:v]vstack,tpad=stop_mode=clone:stop=40[out]' "$run/pileup.mp4"
combine "$run/bay/weak/impact/replay.mp4" "$run/bay/strong/impact/replay.mp4" \
    '[0:v][1:v]hstack,tpad=stop_mode=clone:stop=38[out]' "$run/canopy.mp4"
