#!/bin/sh
# The second set of cabin rows (measuring only): tension at σ_y·A instead of the mean crush
# force, the cabin at its collapse (first-peak) force, the crash rate with them, the tests' mass.
#   tools/fe-import/fe_cabin_sweep2.sh OUT [MODEL ...]      (from engine/)
OUT=$1; shift
MODELS=${*:-camry yaris taurus rogue silverado}
R=tools/fe-import/fe_cabin_run.sh
for m in $MODELS; do
  (
    sh $R "$OUT" $m base cabin_tension3 --cabin-tension 3
    sh $R "$OUT" $m base tension3 --tension 3
    sh $R "$OUT" $m base cabin_yield3 --cabin-yield 3
    sh $R "$OUT" $m rate rate_cabin_tension3 --cabin-tension 3
    sh $R "$OUT" $m rate rate_cabin_yield2 --cabin-yield 2
  ) &
done
sh $R "$OUT" camry base test_mass --ballast 228 &
sh $R "$OUT" camry rate rate_test_mass --ballast 228 &
wait
