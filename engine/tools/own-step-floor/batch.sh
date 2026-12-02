#!/bin/sh
# own-step-floor probes, one GPU job after another (each run.sh call has its own 540 s alarm).
# Usage: batch.sh one|fleet|ablate   (logs in out/floor/logs/)
E=/Users/glavin/Development/rubble-artifacts/own-floor/engine
export LAB_BIN=${LAB_BIN:-$E/target/fast/examples/vehicle_lab}
L=$E/out/floor/logs
mkdir -p "$L"
R=$E/tools/own-step-floor/run.sh
UNITS="explicit_beams_wide_nodes explicit_beams_wide_centred_beams explicit_beams_wide_centred_nodes explicit_beams_wide_beams explicit_beams_wide_hits explicit_beams_wide_aux wide_list self_walk self_pairs"
pat() { case "$1" in wide_list) echo "explicit wide list" ;; self_walk) echo "explicit self walk" ;; self_pairs) echo "explicit self pairs" ;; *) echo "$1" ;; esac; }
repeats() { # ROW CARS
  for u in $UNITS; do
    CARS=$2 AB_TIME_ONLY=1 RUBBLE_REPEAT_LAUNCH="$(pat "$u")" "$R" "$1" --ab-switch repeat > "$L/rep_$1_$u.log" 2>&1
    echo "$1 $u exit $?"
  done
}
case "$1" in
  one)
    "$R" own1 --ab-switch perf=0 --ab-wide-profile > "$L/prof_own1.log" 2>&1; echo "prof own1 exit $?"
    repeats own1 1 ;;
  fleet)
    CARS=8 "$R" own8 --ab-switch perf=0 --ab-wide-profile > "$L/prof_own8.log" 2>&1; echo "prof own8 exit $?"
    CARS=32 "$R" own32 --ab-switch perf=0 --ab-wide-profile > "$L/prof_own32.log" 2>&1; echo "prof own32 exit $?"
    repeats own8 8
    repeats own32 32 ;;
  ablate)
    # The one-workgroup member path (--wide 0): nothing skipped, half the beams, no beams,
    # each step only a sync (time only).
    "$R" own1 --wide 0 --ab-switch perf=0 --ab-ablate 2147483648,2147483648:16384,32,2147483648:1024,2147483648,2147483648:16384,32 > "$L/abl_own1_w0.log" 2>&1; echo "ablate exit $?"
    CARS=8 "$R" own8 --wide 0 --ab-switch perf=0 --ab-ablate 2147483648,2147483648:16384,32 > "$L/abl_own8_w0.log" 2>&1; echo "ablate own8 exit $?"
    CARS=1 AB_TIME_ONLY=1 RUBBLE_REPEAT_LAUNCH="explicit self step" "$R" own1 --wide 0 --ab-switch repeat > "$L/rep_own1_w0_selfstep.log" 2>&1; echo "rep selfstep exit $?" ;;
esac
