#!/bin/sh
# relayouts.sh BUILD OUT REF_DIR OTHER_REF_DIR... : a twin's layouts re-reduced with a change to
# the reduction only (hints or environment), crashed, scored against the unchanged build.
#
#   HINTS_SET='{"body_joined": true}' sh tools/vehicle-kit/relayouts.sh out/kit/floors/A out/kit/floors/B REF OTHERS...   (from engine/)
#
# BUILD is a `floors.sh` result whose layouts x4..x10 (and xNd: declared nodes first) each hold
# car/, hints.json and convert.log (its first line names the summary), with BUILD/fit/convert.log
# giving the skin's extra nodes (FE_SKIN_EXTRA). Each layout is reduced again from the same
# summary with HINTS_SET merged into its hints and any NAME=VALUE in the environment, crashed
# (CRASHES, scenario:speed, on the CPU reference with the series bar), the twin's gauges placed
# as the reference's (`twin_gauges.py`), and scored (`twin_score.py`, then `rowcmp.py` BUILD
# against OUT). A control re-reduces x4 unchanged first: it must reproduce BUILD's car byte for
# byte, or the comparison is against a different car (printed). About 5 minutes on 8 cores.
# Needs the lab examples built: gen_summary, fe_convert, crash_ref (release).
cd "$(dirname "$0")/../.." || exit 1
B=${B:-${CARGO_TARGET_DIR:-$PWD/target}/release/examples}
F=${1:?relayouts.sh BUILD OUT REF_DIR OTHERS...}; O=${2:?OUT}; shift 2; REF=${1:?REF_DIR}
CRASHES=${CRASHES:-S11:56 S01:64 S13:32 S11:80 S01:80 S13:80}
mkdir -p "$O/ctl"
sum=$(head -1 "$F/x4/convert.log" | cut -d: -f1)
FE_SKIN_EXTRA=$(sed -n 's/.*N3 \([^ ]*\) nodes: [0-9]* (and \([0-9]*\) skin nodes fitted.*/\1:\2/p' "$F/fit/convert.log" | paste -sd, -); export FE_SKIN_EXTRA
cv() { x=$1; out=$2; hints=$3; k=${x#x}; k=${k%d}; df=; case $x in *d) df=1;; esac
  env FE_SKIN_FIT=1 FE_BODY_SKIN_EXTRA=$k ${df:+FE_DECLARED_FIRST=1} perl -e 'alarm 400; exec @ARGV' "$B/fe_convert" "$sum" --out "$PWD/$out/car" --park 1 --hints "$hints" > "$out/convert.log" 2>&1 </dev/null; }
(unset HINTS_SET; cv x4 "$O/ctl" "$F/x4/hints.json") &
for p in "$F"/x*; do x=$(basename "$p"); mkdir -p "$O/$x"
  python3 -I -c "import json,sys; h=json.load(open(sys.argv[1])); h.update(json.loads(sys.argv[3] or '{}')); json.dump(h,open(sys.argv[2],'w'))" "$p/hints.json" "$O/$x/hints.json" "${HINTS_SET:-}"
  cv "$x" "$O/$x" "$O/$x/hints.json" &
done; wait
cmp -s "$O/ctl/car/coarse.json" "$F/x4/car/coarse.json" && echo "control: x4 reproduced byte for byte" || echo "control: x4 DIFFERS (the comparison is not against BUILD)"
for x in "$O"/x*; do
  cj=$(ls "$x"/car/*/crash.json | head -1); TWIN_GAUGE_FIT=4 TWIN_GAUGE_REACH=0.1 python3 -I tools/vehicle-kit/twin_gauges.py "$x/car/coarse.json" "$REF/car/coarse.json" "$cj" > "$x/twin_gauges.log" 2>&1
  pc=$(ls "$x"/car/*/*.pc | head -1 | sed "s|^$x/||")
  for c in $CRASHES; do s=${c%:*}; sp=${c#*:}
    RUBBLE_SERIES_BAR=1 RUBBLE_LOCAL_MODS=$PWD/$x perl -e 'alarm 300; exec @ARGV' "$B/crash_ref" "$s" --set "car=local:$pc" --set "speed=$sp" --run 0 --json > "$x/$s-$sp.json" 2> "$x/$s-$sp.err" </dev/null &
  done
done; wait
python3 -I tools/vehicle-kit/twin_score.py "$(ls -d "$O"/x* | paste -sd, -)" "$@" > "$O/score.txt" 2>&1; head -24 "$O/score.txt"
python3 -I tools/vehicle-kit/rowcmp.py "$(ls -d "$F"/x* | paste -sd, -)" "$(ls -d "$O"/x* | paste -sd, -)" "$@" > "$O/rows.txt"; grep -E "LEFT|ENTERED" "$O/rows.txt"
