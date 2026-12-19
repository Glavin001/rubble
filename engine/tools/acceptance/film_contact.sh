#!/usr/bin/env bash
# After production_wall.py --velocity-only --review DIR --paint, from the repo root.
set -euo pipefail
root=${1:?Pass the review directory}
for side in base candidate; do
    node engine/tools/physics-lab/film.mjs "$root/$side/index.html" --width 1080 --height 1200 --fps 20
    count=$(ffprobe -v error -select_streams v:0 -show_entries stream=nb_frames -of csv=p=0 "$root/$side/replay.mp4")
    test "$count" = 144 || { echo "Incomplete $side replay ($count/144)" >&2; exit 1; }
done
ffmpeg -loglevel error -y -i "$root/base/replay.mp4" -i "$root/candidate/replay.mp4" \
    -filter_complex '[0:v]pad=1088:1200:0:0:color=0x34495a[l];[l][1:v]hstack,tpad=stop_mode=clone:stop_duration=2,format=yuv420p[out]' \
    -map '[out]' -c:v libx264 -crf 15 -movflags +faststart "$root/matched.mp4"
