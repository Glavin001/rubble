#!/bin/sh
# One fe_cabin run (measuring only): S11 on the CPU reference with the car converted in
# OUT/MODEL/VARIANT/car, written to OUT/MODEL/runs/TAG; then fe_cabin.py's summary.
#   tools/fe-import/fe_cabin_run.sh OUT MODEL VARIANT TAG [fe_cabin knobs ...]   (from engine/)
# MODEL "sedan" runs the scenario's own car (the generated sedan): VARIANT is ignored.
set -e
OUT=$1; M=$2; V=$3; TAG=$4; shift 4
BIN=${FE_BIN:-target/release/examples}
D=$OUT/$M/runs/$TAG
mkdir -p "$D"
if [ "$M" = sedan ]; then
  "$BIN/fe_cabin" S11 --out "$D" "$@" > "$D/run.log" 2>&1
else
  C=$OUT/$M/$V
  NAME=$(python3 -I -c "import json,sys; print(json.load(open(sys.argv[1]))['name'])" "$C/car/coarse.json")
  RUBBLE_LOCAL_MODS=$PWD/$C "$BIN/fe_cabin" S11 --set car=local:car/$NAME/$NAME.pc --coarse "$C/car/coarse.json" --out "$D" "$@" > "$D/run.log" 2>&1
fi
python3 -I tools/fe-import/fe_cabin.py "$D" > "$D/summary.txt" 2>&1 || true
echo "$M $V $TAG done"
