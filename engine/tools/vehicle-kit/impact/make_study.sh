#!/usr/bin/env bash
# Run from engine/. See README.md for tool requirements and single-stage commands.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=${1:?Provide a new output folder under engine/out}
if [[ -e $root ]]; then
    echo "Output already exists. Resume the stage you need as described in README.md." >&2
    exit 1
fi
export LC_ALL=C
export NUMPY_PYTHON=${NUMPY_PYTHON:-python3}
"$NUMPY_PYTHON" -c 'import numpy, PIL'
for cmd in ffmpeg ffprobe perl cargo; do
    command -v "$cmd" >/dev/null
done
mkdir -p "$root/deliver"
root=$(cd "$root" && pwd)
examples=${CARGO_TARGET_DIR:-target}/release/examples
perl -e 'alarm 295; exec @ARGV' cargo build --release -p engine-softbody-lab \
    --example vehicle_gen_rig --example fe_bind_check --example energy_probe
KIT_IMPACT_BIND=1 KIT_DRAW_DETAIL=1 perl -e 'alarm 285; exec @ARGV' \
    "$examples/vehicle_gen_rig" kit_midsize --out "$root/rig" >"$root/rig.log" 2>&1
"$here/record.sh" "$root/rig" "$root/post" S13 32 300
"$here/record.sh" "$root/rig" "$root/wall" S11 72 400
runs=("$root/post" "$root/wall")
"$NUMPY_PYTHON" "$here/probe.py" "$root/rig" "${runs[@]}"
"$NUMPY_PYTHON" "$here/structure.py" "${runs[@]}"
"$NUMPY_PYTHON" "$here/orbit/keyframes.py" "$root/deliver/3D.html" "${runs[@]}"
for run in "${runs[@]}"; do
    "$NUMPY_PYTHON" "$here/movie.py" "$run" --width 1600 --samples 9 --threads "${THREADS:-12}"
    "$NUMPY_PYTHON" "$here/movie.py" "$run" --shot detail --width 992 --samples 5 --threads "${THREADS:-12}"
    "$NUMPY_PYTHON" "$here/movie.py" "$run" --shot inside --width 960 --samples 5 --threads "${THREADS:-12}"
done
"$NUMPY_PYTHON" "$here/review.py" "$root/deliver/index.html" "${runs[@]}"
"$NUMPY_PYTHON" "$here/study.py" "$root/deliver/Rubble-impact.mp4" "${runs[@]}"
echo "Replay written under $root/deliver. Review each run's checks.json for failures."
