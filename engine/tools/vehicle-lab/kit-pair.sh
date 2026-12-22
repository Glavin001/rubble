#!/usr/bin/env bash
# From engine/ with NumPy available. Exit 1 for a completed red suite, 2 for invalid evidence.
# WITHDRAW=pose chooses the throttle directions after impact. Record in a
# separate output folder so the default fixed-driver control stays available.
set -eu
if [[ $# -ne 2 && $# -ne 4 ]]; then
  echo "Usage: $0 RIG OUTPUT [side|oblique|offset|head KMH]" >&2
  exit 2
fi
engine=$(cd "$(dirname "$0")/../.." && pwd)
rig=$(cd "$1" && pwd)
mkdir -p "$2"
out=$(cd "$2" && pwd)
py=${PY:-python3}
"$py" -I -c 'import numpy'
cases=(oblique:50 side:35 side:50 offset:50 offset:65 head:25 head:50)
if [[ $# == 4 ]]; then cases=("$3:$4"); fi
kit=$engine/tools/vehicle-kit
withdraw=""
case ${WITHDRAW:-fixed} in
  fixed) ;;
  pose) withdraw="&withdraw=pose" ;;
  *) echo 'WITHDRAW must be fixed or pose' >&2; exit 2 ;;
esac
axles=""
case ${HUB_AXLES:-0} in
  0) ;;
  1) axles="&hubAxles=1" ;;
  *) echo "HUB_AXLES must be 0 or 1" >&2; exit 2 ;;
esac
# Make height part of the recorded query. Old recordings omitted it.
height=""
case ${PAIR_HEIGHT:-tyres} in
  tyres) height="&rideHeight=tyres" ;;
  nodes) ;;
  *) echo 'PAIR_HEIGHT must be tyres or nodes' >&2; exit 2 ;;
esac
contact=""
if [[ ${CC_TRACE:-0} == 1 ]]; then
  ids=$("$py" -I "$kit/contact_steps.py" "$rig")
  contact="&ccTrace=1&ccNodes=$ids"
fi
status=0
for row in "${cases[@]}"; do
  scene=${row%:*}
  speed=${row#*:}
  [[ $scene =~ ^(head|offset|side|oblique)$ && $speed =~ ^[1-9][0-9]{0,2}$ && $speed -le 200 && $((speed%5)) == 0 ]] || exit 2
  target=$out/$scene$speed
  mkdir -p "$target"
  if [[ ${REVIEW_ONLY:-0} != 1 ]]; then
    LIMIT=${LIMIT:-300} bash "$engine/tools/vehicle-lab/run.sh" --kitRig "$rig" --out "$target" \
      --secs 5.5 --stills '0.2,0.45,0.7,2.2,3.6,5.5' \
      "$scene:mode=drive&car=kit_midsize&visual=full&cam=orbit&cars=2&pairTest=$scene&startKmh=$speed&surface=1&wallContact=1&seriesBar=1&edge=1&selfSplit=0&continuous=1&wide=0&debris=0&panelDetail=folds&sheetFracture=1&review=1&nodeTrace=1&slow=1&monitor=1&view=joint$contact$height$withdraw$axles" || exit 2
  fi
  # Detect a stale world build or an inspection of the wrong trajectory.
  "$py" -I - "$target/$scene.stats.json" "${HUB_AXLES:-0}" "${PAIR_HEIGHT:-tyres}" <<'PYAX' || exit 2
import json, sys
from urllib.parse import parse_qs
with open(sys.argv[1]) as stream:
    run = json.load(stream)
if parse_qs(run["query"]).get("rideHeight", ["nodes"]) != [sys.argv[3]]:
    raise SystemExit("Wrong pair ride height, use PAIR_HEIGHT=nodes for historical evidence")
expected = sys.argv[2]
if (parse_qs(run["query"]).get("hubAxles", ["0"]) != [expected] or
        run["stats"].get("hubAxles", False) is not (expected == "1")):
    raise SystemExit("Wheel axis mismatch between request, launch and world readback")
PYAX
  if [[ -n ${WITHDRAW:-} ]]; then
    actual=fixed
    if grep -q 'withdraw=pose' "$target/$scene.stats.json"; then actual=pose; fi
    if [[ $actual != "$WITHDRAW" ]]; then
      echo "Expected $WITHDRAW withdrawal, found $actual in $target" >&2
      exit 2
    fi
  fi
  trace=$target/$scene.nodes.json
  echo "Checking $scene $speed km/h"
  rc=0
  "$py" -I "$kit/pair_drive.py" "$rig" "$trace" --json >"$target/drive.json" || rc=$?
  if [[ $rc != 0 ]]; then
    [[ $rc == 1 && -s $target/drive.json ]] || exit 2
    status=1
  fi
  "$py" -I "$kit/impact/detail/bumper_stack.py" "$rig" "$trace" >"$target/stack.json" || exit 2
  if [[ ${CC_TRACE:-0} == 1 ]] || grep -q 'ccTrace=1' "$target/$scene.stats.json"; then
    "$py" -I "$kit/contact_steps.py" "$rig" --trace "$target/$scene.contact.json" >"$target/contact.json" || exit 2
  fi
  if [[ $scene == offset ]]; then
    "$py" -I "$kit/impact/detail/pair_noses.py" "$rig" "$trace" --json "$target/noses.json" >"$target/noses.log" || exit 2
  fi
  if [[ $scene == side ]]; then
    "$py" -I "$kit/impact/detail/pair_paint.py" "$rig" "$trace" --frames 0,20,21,22,23,24,25,30,60,132,140,146,330 \
      --json "$target/doors.json" >"$target/doors.log" || exit 2
  fi
done
"$py" -I "$engine/tools/vehicle-kit/pair_review.py" "$out" "${cases[@]}" || exit 2
exit "$status"
