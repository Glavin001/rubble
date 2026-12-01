#!/bin/sh
# The cabin sensitivity rows (measuring only), one change at a time on the built car, for each
# model converted in OUT/MODEL/base (and OUT/MODEL/rate: FE_CRASH_RATE=1), and the generated
# sedan (the scenario's own car).
#   tools/fe-import/fe_cabin_sweep.sh OUT [MODEL ...]      (from engine/)
OUT=$1; shift
MODELS=${*:-camry yaris taurus rogue silverado}
R=tools/fe-import/fe_cabin_run.sh
for m in $MODELS; do
  (
    sh $R "$OUT" $m base base
    sh $R "$OUT" $m base cabin_yield2 --cabin-yield 2
    sh $R "$OUT" $m base cabin_stiff --cabin-stiff
    sh $R "$OUT" $m base doors_latched --doors latched
    sh $R "$OUT" $m base doors_removed --doors removed
    sh $R "$OUT" $m base stops_off --stops off
    sh $R "$OUT" $m rate rate
  ) &
done
sh $R "$OUT" sedan - base &
sh $R "$OUT" sedan - doors_latched --doors latched &
wait
