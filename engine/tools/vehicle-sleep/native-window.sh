#!/bin/sh
# Vehicle sleep over the Chrome peak gate's window, natively: each scenario's 28 s (8 s
# first-load + 20 s measured) in the GPU World with vehicle sleep off and on, the page's
# schedule (self-collision across the GPU, `RUBBLE_VV_WIDE=0` as in a browser, surface
# contact off as the page has it on the mountain and in the derby, rockslide off), every
# step's GPU time and the cars asleep after it in a CSV
# (engine/docs/measurements/vehicle-sleep-lab.md).
#
#   tools/vehicle-sleep/native-window.sh [ROW ...]     (from engine/; ROW: m8 m20 m32 d8 d32,
#                                                       each with -off / -on; default all)
#
# Env: OUT (default ../out/sleep), SECS (28), SLEEP_ARGS (extra arguments for the -on
# runs, e.g. "--sleep-speed 0.5 --sleep-reach-mm 0.5"), TAG (a suffix for the files),
# EXTRA (more vehicle_lab arguments for every run, e.g. "--save-final F").
# Each run is the GPU's one job (scripts/gpu-lock.sh, 300 s kill timer).
cd "$(dirname "$0")/../.." || exit 1
out="${OUT:-../out/sleep}"; secs="${SECS:-28}"; tag="${TAG:-}"
mkdir -p "$out"
rows="$*"; [ -z "$rows" ] && rows="m8-off m8-on m20-off m20-on m32-off m32-on d8-off d8-on d32-off d32-on"
for r in $rows; do
  n="${r#?}"; n="${n%-*}"
  case "$r" in
    m*) scene="--terrain ledges --rockslide 0" ;;
    d*) scene="--scene derby" ;;
  esac
  case "$r" in *-on) s="--vehicle-sleep 1 ${SLEEP_ARGS:-}" ;; *) s="--vehicle-sleep 0" ;; esac
  # shellcheck disable=SC2086
  RUBBLE_VV_WIDE=0 sh scripts/gpu-lock.sh --limit 300 -- ./target/release/examples/vehicle_lab --mode gpu --measure mountain-perf \
    --car out/gen/kit_midsize_new --cars "$n" $scene --surface 0 --self-split 1 --timing step --secs "$secs" $s \
    --gpu-csv "$out/$r$tag.csv" ${EXTRA:-} </dev/null > "$out/$r$tag.log" 2>&1
  echo "$r$tag rc $?: $(grep -E 'gpu ms a step, vehicles .*t >= 0.5' "$out/$r$tag.log" | tail -1)"
  grep -E 'final vehicle sleep' "$out/$r$tag.log" | tail -1
done
