#!/bin/sh
# Sensitivity of a converted car's S11 to measurement-only knobs (fe_crash_audit), run 0.
# Usage (from engine/): tools/fe-import/fe_camry_sweep.sh MODS_PARENT CAR_DIR_NAME OUT_DIR
#   MODS_PARENT: the folder holding CAR_DIR_NAME (fe_convert --out); OUT_DIR: where the JSON goes.
# Nothing here is a proposal to adopt a setting: each row is a measurement.
set -e
P=$1
C=$2
O=$3
mkdir -p "$O"
NAME=$(ls "$P/$C" | grep -v json | head -1)
CAR="local:$C/$NAME/$NAME.pc"
A=target/release/examples/fe_crash_audit
run() {
  tag=$1
  shift
  RUBBLE_LOCAL_MODS=$P $A S11 --set car=$CAR --coarse "$P/$C/coarse.json" --json "$O/$tag.json" "$@" 2>>"$O/sweep.err"
}
run base
run yield08 --yield-scale 0.8
run yield12 --yield-scale 1.2
run damp0 --damp-scale 0
run damp2 --damp-scale 2
run ballast228 --ballast 228
run stopgap --stop-gap-front 0.2 --stop-gap-rear 0.12
run stopsoff --stop-gap-front 5 --stop-gap-rear 5
run stopgap_ballast --stop-gap-front 0.2 --stop-gap-rear 0.12 --ballast 228
python3 -I tools/fe-import/fe_audit_report.py --table "$O"/base.json "$O"/yield08.json "$O"/yield12.json "$O"/damp0.json "$O"/damp2.json "$O"/ballast228.json "$O"/stopgap.json "$O"/stopsoff.json "$O"/stopgap_ballast.json
