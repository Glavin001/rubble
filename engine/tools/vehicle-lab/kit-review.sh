#!/usr/bin/env bash
# Run from engine after building the web lab. Supply a vehicle_gen_rig export
# with files.json at its root. Example: tools/vehicle-lab/kit-review.sh out/rig
# Third argument selects controls (default), post, mirrors, clips, all, angles, or one case.
# Use --list [selection] to print scene queries without opening a browser.
set -euo pipefail
cases=(
  'corner50:crashKind=pole&offset=0.82&kmh=50&view=corner'
  'corner90:crashKind=pole&offset=0.82&kmh=90&view=high'
  'corner130:crashKind=pole&offset=0.82&kmh=130&view=wide'
  'frontal56:crashKind=wall&kmh=56&view=side'
  'half108:crashKind=offset&overlap=0.5&kmh=108&view=high'
)
# Additional cameras must agree with the original trace, frame for frame.
runs=()
selection=${3:-controls}
if [[ ${1:-} == --list ]]; then selection=${2:-mirrors}; fi
for item in "${cases[@]}"; do
  case "$selection/${item%%:*}" in
    mirrors/*|angles/*|all/*|controls/corner50|controls/frontal56|controls/half108|post/corner*|"$selection/$selection") runs+=("$item") ;;
  esac
done
# Independent housing strikes without body contact, then a clean miss.
for item in 'clip50:crashKind=pole&offset=1.12&kmh=50&view=corner' \
            'clipR50:crashKind=pole&offset=-1.12&kmh=50&view=high' \
            'miss50:crashKind=pole&offset=1.30&kmh=50&view=corner'; do
  case "$selection/${item%%:*}" in
    mirrors/*|clips/*|"$selection/$selection") runs+=("$item") ;;
  esac
done
if [[ $selection == angles ]]; then
  runs+=('half108-corner:crashKind=offset&overlap=0.5&kmh=108&view=corner'
         'frontal56-corner:crashKind=wall&kmh=56&view=corner')
  for speed in 50 90 130; do
    for view in corner side high; do
      if [[ $speed:$view == 50:corner || $speed:$view == 90:high ]]; then continue; fi
      runs+=("post${speed}-${view}:crashKind=pole&offset=0.82&kmh=${speed}&view=${view}")
    done
  done
fi
(( ${#runs[@]} )) || { echo 'Unknown selection. See kit-review.sh --list for individual cases or use controls, post, mirrors, clips, all or angles' >&2; exit 1; }
if [[ ${1:-} == --list ]]; then
  printf '%s\n' "${runs[@]}"
  exit 0
fi
rig=${1:?pass the kit_midsize export folder}
out=${2:-out/kit-review}
[[ -f "$rig/files.json" && -f "$rig/kit_midsize/kit_midsize.rskin" ]] || { echo "Incomplete kit export in $rig" >&2; exit 1; }
rig=$(cd "$rig" && pwd)
mkdir -p "$out"
out=$(cd "$out" && pwd)
if compgen -G "$out/*.trace.json" >/dev/null; then
  echo "Choose a fresh folder to avoid mixing traces in $out" >&2
  exit 1
fi
query='mode=crash&car=kit_midsize&cam=orbit&visual=full&edge=1&surface=1&seriesBar=1&monitor=1&review=1&slow=1'
if [[ ${KIT_CONTINUOUS:-0} == 1 ]]; then query+='&continuous=1'; fi
if [[ ${KIT_WALL_CONTACT:-0} == 1 ]]; then query+='&wallContact=1'; fi
case ${KIT_PANEL_DETAIL:-off} in
  off) ;;
  normals|folds) query+="&panelDetail=$KIT_PANEL_DETAIL" ;;
  *) echo "Expected KIT_PANEL_DETAIL=off, normals or folds" >&2; exit 2 ;;
esac
if [[ ${KIT_SHEET_FRACTURE:-0} == 1 ]]; then query+='&sheetFracture=1'; fi
if [[ ${KIT_NODE_TRACE:-0} == 1 ]]; then query+='&nodeTrace=1'; fi
bash "$(dirname "$0")/run.sh" --kitRig "$rig" --out "$out" --secs 0.8 --stills '0.017,0.133,0.2,0.4,0.65' \
  --query "$query" "${runs[@]}"
python3 "$(dirname "$0")/kit-review.py" "$out" --rig "$rig"
