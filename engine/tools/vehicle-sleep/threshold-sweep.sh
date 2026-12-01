#!/bin/sh
# Vehicle sleep's thresholds against the mountain's 8-car pile over the gate's 28 s window
# (engine/docs/measurements/vehicle-sleep-lab.md): sleep off twice (the runs' own spread,
# final node positions saved), then looser settings, each with its final positions against
# the first off run. A comparison of lossy settings: measured, not adopted.
#
#   tools/vehicle-sleep/threshold-sweep.sh [ROW]     (from engine/; ROW default m8)
cd "$(dirname "$0")/../.." || exit 1
out="${OUT:-../out/sleep}"; row="${1:-m8}"
EXTRA="--save-final $out/$row-sw-off-a.final" TAG=-sw-a sh tools/vehicle-sleep/native-window.sh "$row-off"
EXTRA="--compare-final $out/$row-sw-off-a.final" TAG=-sw-b sh tools/vehicle-sleep/native-window.sh "$row-off"
for s in "1 1 1000" "2 5 1000" "5 20 1000" "15 400 1000"; do
  set -- $s
  SLEEP_ARGS="--sleep-speed $1 --sleep-reach-mm $2 --sleep-dwell $3" EXTRA="--compare-final $out/$row-sw-off-a.final" \
    TAG="-sw-$1-$2-$3" sh tools/vehicle-sleep/native-window.sh "$row-on"
done
for f in "$out/$row"-*-sw-*.log; do echo "$f: $(grep -E 'final positions against' "$f")"; done
