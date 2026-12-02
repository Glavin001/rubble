#!/bin/sh
# own-step-floor, second round: the fleet forced onto the wide passes (--wide 1), idempotent
# units only (beams, centred beams, list, pairs, walk), the truss, then the ablations.
E=/Users/glavin/Development/rubble-artifacts/own-floor/engine
export LAB_BIN=${LAB_BIN:-$E/target/fast/examples/vehicle_lab}
L=$E/out/floor/logs
R=$E/tools/own-step-floor/run.sh
for n in 8 32; do
  CARS=$n "$R" own$n --wide 1 --ab-switch perf=0 --ab-wide-profile > "$L/prof_own${n}_w1.log" 2>&1; echo "prof own$n w1 exit $?"
  for u in explicit_beams_wide_beams explicit_beams_wide_centred_beams "explicit wide list" "explicit self pairs"; do
    t=$(echo "$u" | tr ' ' _)
    CARS=$n AB_TIME_ONLY=1 RUBBLE_REPEAT_LAUNCH="$u" "$R" own$n --wide 1 --ab-switch repeat > "$L/rep_own${n}_w1_$t.log" 2>&1
    echo "own$n w1 $t exit $?"
  done
done
"$E/tools/own-step-floor/batch.sh" ablate
