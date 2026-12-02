#!/bin/sh
# own-step-floor probes: ROW (own1, own8, ...) replayed natively with extra vehicle_lab args.
# Usage: run.sh ROW [vehicle_lab args...]   (env passes through: RUBBLE_REPEAT_LAUNCH, AB_TIME_ONLY, ...)
R=$1; shift
E=/Users/glavin/Development/rubble-artifacts/own-floor/engine
BIN=${LAB_BIN:-/Users/glavin/Development/rubble-artifacts/lab-late/engine/target/fast/examples/vehicle_lab}
cd "$E" || exit 1
AB_WARM_MS=${AB_WARM_MS:-150} AB_ROUNDS=${AB_ROUNDS:-3} exec perl -e 'alarm 540; exec @ARGV' "$BIN" --mode gpu --measure mountain-perf \
  --rockslide 0 --self-split 1 --timing step --bit-exact 1 --car out/gen/sedan_new --cars ${CARS:-1} \
  --scenario out/scenario-matrix/scenes/$R.json --from-fixture out/scenario-matrix/$R.fx --ab-frames 10 "$@" </dev/null
