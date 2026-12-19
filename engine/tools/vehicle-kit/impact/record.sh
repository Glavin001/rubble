#!/usr/bin/env bash
# Export the visual surface and solver state from the same CPU reference execution.
# Usage from engine/ after building the release examples:
# tools/vehicle-kit/impact/record.sh out/cine/rig out/cine/pole S13 32 300
set -euo pipefail
rig=${1:?Supply vehicle_gen_rig output directory}
run=${2:?Supply a new output directory}
scenario=${3:?Supply S13 or S11}
speed=${4:?Supply speed in km/h}
end=${5:?Supply end time in ms from nominal contact}
if [[ $scenario != S11 && $scenario != S13 ]]; then
    echo "Use S11 (full wall) or S13 (oblique post) for this camera setup." >&2
    exit 1
fi
if [[ -e "$run/film" ]]; then
    echo "A recording already exists at $run. Choose another output directory." >&2
    exit 1
fi
b=${CARGO_TARGET_DIR:-target}/release/examples
mkdir -p "$run"
export RUBBLE_SERIES_BAR=1 FE_FILM_SCENARIO="$scenario" FE_FILM_SET="speed=$speed"
perl -e 'alarm 240; exec @ARGV' "$b/fe_bind_check" "$rig" \
    --run "${6:-0}" --continuous --every-ms 4 --start-ms -100 --end-ms "$end" \
    --film "$run/film" --json "$run/report.json" > "$run/capture.log" 2>&1 || {
    tail "$run/capture.log" >&2
    exit 1
}
grep -E '^REST |^S[0-9]+ on |^UNIT |^contact ' "$run/capture.log"
"${NUMPY_PYTHON:-python3}" "$(dirname "$0")/inspect_film.py" "$run" --rig "$rig"
