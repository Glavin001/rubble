#!/usr/bin/env bash
# Run in engine/ after nvm use. The CPU trial and the independent
# baseline must be complete. The second angle shares all pose times.
set -euo pipefail
dir=${1:?provide output directory with sedan.bin and poses.bin}
baseline=${2:?provide path to the original chain.jsonl}
for view in line impact; do
    python3 -B tools/physics-lab/flex_chain.py "$dir" "$baseline" --view "$view"
    node tools/physics-lab/film.mjs "$dir/$view/index.html" --fps 25 --width 1440 --height 900
done
# Preserve the close camera's time, broken beam count and work display.
ffmpeg -nostdin -loglevel error -i "$dir/line/replay.mp4" -i "$dir/impact/replay.mp4" \
    -filter_complex '[0:v]crop=1440:252:0:310[top];[1:v]crop=1440:828:0:72[close];[top][close]vstack=inputs=2[stacked]' \
    -map '[stacked]' -vcodec libx264 -crf 15 -pix_fmt yuv420p -movflags +faststart "$dir/combined.mp4"
ffmpeg -nostdin -loglevel error -ss 6 -i "$dir/combined.mp4" -frames:v 1 "$dir/combined.png"
