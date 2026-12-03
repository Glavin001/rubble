#!/bin/sh
# The rides' bounds (perf-burn-down.md, "Rides: inventory and bounds"): Metal timing of the
# measurement source's ballasts, switch on/off alternated (AB_ROUNDS) on the 8-car fixtures,
# two processes a cell, then the paired round deltas (ride-paired.py). From anywhere; the
# fixtures (fast-check.sh --make 8) and the fast build (fast-check.sh SWITCH, which also
# compiles the measurement kernels with RUBBLE_EB_SRC set) first. Each run locks the GPU itself.
cd "$(dirname "$0")/../.." || exit 1
export RUBBLE_BIT_EXACT=1 RUBBLE_PERF_FLAGS2="${RUBBLE_PERF_FLAGS2:-269}" RUBBLE_EB_SRC="$PWD/slang/kernels/explicit_beams_ride_src.slang"
export AB_ROUNDS="${AB_ROUNDS:-8}" AB_WARM_MS=1500 AB_EACH=1
bin=target/fast/examples/vehicle_lab
out=out/ride
mkdir -p "$out"
for s in ${SWITCHES:-ridepairs riderest}; do
  for t in 2.0 8.0 20.0; do
    for p in 1 2; do
      perl -e 'alarm 590; exec @ARGV' "$bin" --mode gpu --measure mountain-perf --cars 8 --car "$PWD/out/gen/sedan_new" --rockslide 0 --self-split 1 --timing step --bit-exact 1 \
        --from-fixture "out/fixtures/cars8_t$t.fx" --ab-switch "$s" --ab-frames 20 </dev/null > "$out/${s}_t${t}_$p.log" 2>&1
      grep -E "A/B at" "$out/${s}_t${t}_$p.log" | tail -1
    done
    python3 tools/explicit-2khz/ride-paired.py "$out/${s}_t${t}_1.log" "$out/${s}_t${t}_2.log"
  done
done
