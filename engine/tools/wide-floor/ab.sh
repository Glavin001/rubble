#!/bin/sh
# wide-floor (docs/measurements/own-step-floor.md): one scenario-matrix row's saved state replayed
# natively with a switch on and off, in one process (bit for bit and time). From anywhere:
#   tools/wide-floor/ab.sh ROW SWITCH [vehicle_lab args...]   (CARS=N for a fleet row)
# ROW's state: out/scenario-matrix/ROW.fx (run.sh --make ROW). The process takes the GPU lock itself.
R=$1; S=$2; shift 2
E="$(cd "$(dirname "$0")/../.." && pwd)"
BIN=${LAB_BIN:-$E/target/fast/examples/vehicle_lab}
cd "$E" || exit 1
SC=out/scenario-matrix/scenes/$R.json
[ -f "$SC" ] || SC=tools/scenario-matrix/scenes/$R.json
AB_WARM_MS=${AB_WARM_MS:-150} AB_ROUNDS=${AB_ROUNDS:-3} exec perl -e 'alarm 540; exec @ARGV' "$BIN" --mode gpu \
  --measure mountain-perf --rockslide 0 --self-split 1 --timing step --bit-exact 1 --car out/gen/sedan_new \
  --cars "${CARS:-1}" --scenario "$SC" --from-fixture "out/scenario-matrix/$R.fx" --ab-switch "$S" \
  --ab-frames "${FRAMES:-10}" "$@" </dev/null
