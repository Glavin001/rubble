#!/bin/sh
# Vehicle sleep's wake and cost-asleep runs (engine/docs/measurements/vehicle-sleep-lab.md),
# natively in the GPU World, bit-exact results on, the page's schedule:
#   wake-pile.json: four generated sedans parked crosswise in a row 30 m ahead of car 0,
#     which stands until t 8 s, then drives at them (forward 1 until t 12, then brakes).
#     Sleep off twice (the run's own spread) and on: when each car sleeps and wakes, the
#     World steps skipped, every car's final positions against the off run.
#   wake-pile16.json: the same with 12 more parked cars 30 to 48 m to the side (asleep
#     while car 0 drives): a sleeping car's cost is the difference of the two runs'
#     GPU time between t 8.5 and the first contact.
#
#   tools/vehicle-sleep/wake-runs.sh       (from engine/; OUT default ../out/sleep)
cd "$(dirname "$0")/../.." || exit 1
out="${OUT:-../out/sleep}"; mkdir -p "$out"
run() {
  name="$1"; shift
  RUBBLE_VV_WIDE=0 sh scripts/gpu-lock.sh --limit 300 -- ./target/release/examples/vehicle_lab --mode gpu --measure mountain-perf \
    --car ../out/gen/sedan_new --scene flat --surface 0 --self-split 1 --bit-exact 1 --timing step --secs "${SECS:-16}" \
    --gpu-csv "$out/$name.csv" "$@" </dev/null > "$out/$name.log" 2>&1
  echo "$name rc $?: $(grep -E 'gpu ms a step, vehicles .*t >= 0.5' "$out/$name.log" | tail -1)"
  grep -E 'final vehicle sleep|final positions against|wall ms a World' "$out/$name.log"
}
run wake-off-a --scenario tools/vehicle-sleep/wake-pile.json --vehicle-sleep 0 --save-final "$out/wake-off-a.final"
run wake-off-b --scenario tools/vehicle-sleep/wake-pile.json --vehicle-sleep 0 --compare-final "$out/wake-off-a.final"
run wake-on --scenario tools/vehicle-sleep/wake-pile.json --vehicle-sleep 1 --compare-final "$out/wake-off-a.final"
run wake16-on --scenario tools/vehicle-sleep/wake-pile16.json --vehicle-sleep 1
