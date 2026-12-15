#!/usr/bin/env bash
# Run from engine after building the web lab. Supply a vehicle_gen_rig export
# with files.json at its root. Example: tools/vehicle-lab/kit-review.sh out/rig
# Optional third argument picks a single case.
set -euo pipefail
rig=${1:?pass the kit_midsize export folder}
out=${2:-out/kit-review}
[[ -f "$rig/files.json" && -f "$rig/kit_midsize/kit_midsize.rskin" ]] || { echo "Incomplete kit export in $rig" >&2; exit 1; }
cases=(
  'corner50:crashKind=pole&offset=0.82&kmh=50&view=corner'
  'frontal56:crashKind=wall&kmh=56&view=side'
  'half108:crashKind=offset&overlap=0.5&kmh=108&view=high'
)
runs=()
for item in "${cases[@]}"; do
  if [[ -z ${3:-} || ${item%%:*} == "$3" ]]; then runs+=("$item"); fi
done
(( ${#runs[@]} )) || { echo 'Expected corner50, frontal56 or half108' >&2; exit 1; }
rig=$(cd "$rig" && pwd)
mkdir -p "$out"
out=$(cd "$out" && pwd)
exec bash "$(dirname "$0")/run.sh" --kitRig "$rig" --out "$out" --secs 0.8 --stills '0.017,0.133,0.2,0.4,0.65' \
  --query 'mode=crash&car=kit_midsize&cam=orbit&visual=full&edge=1&surface=1&seriesBar=1&monitor=1&review=1&slow=1' "${runs[@]}"
