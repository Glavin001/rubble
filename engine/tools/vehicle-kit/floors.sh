#!/bin/sh
# floors.sh SUMMARY_DIR OUT_DIR [EXTRA ...] : the meshing noise floor of a car's crash measures.
#
#   sh tools/vehicle-kit/floors.sh out/kit/kit_fit/latest/summary out/kit/floors/twin 0 2 4 6     (from engine/)
#
# Reduces one summary several times, each with a few more body skin nodes
# (FE_BODY_SKIN_EXTRA; default 0 2 4 6), so the node layout shifts while the steel stays the
# same; crashes each (CRASHES, default "S11:56 S01:64 S13:32"; crash_ref, run 0) and prints,
# per measure, the spread across the meshes (least, most, most - least): a difference between
# two cars inside that spread is the reduction's, not the cars'. (fe_convert's --nodes does not
# move the mesh: the reduction's budget is set per part, from its mass and surface.) Each mesh
# is a folder OUT_DIR/x<EXTRA>/ (car/, <crash>.json); a mesh already crashed is not redone.
# A skin-fitted car (FE_SKIN_FIT) needs FLOOR_FIT=1, below. Everything stays under out/ (local). Needs fe_convert and crash_ref built (see car.sh).
cd "$(dirname "$0")/../.." || exit 1
B=${CARGO_TARGET_DIR:-$PWD/target}/release/examples
sum=${1:?floors.sh SUMMARY_DIR OUT_DIR [EXTRA ...]}; out=${2:?floors.sh SUMMARY_DIR OUT_DIR [EXTRA ...]}; shift 2
EXTRAS=${*:-0 2 4 6}
CRASHES=${CRASHES:-S11:56 S01:64 S13:32}
mkdir -p "$out"
# The meshes and their crashes are kept for the summary they were made from (OUT_DIR/summary.txt):
# an OUT_DIR reused for another summary is started afresh. Before this, a name reused for a new
# build kept every mesh of the old one and scored that car instead.
if [ "$(cat "$out/summary.txt" 2>/dev/null)" != "$(cd "$sum" && pwd)" ]; then
  rm -rf "${out:?}"/fit "${out:?}"/x*
  (cd "$sum" && pwd) > "$out/summary.txt"
fi
# FLOOR_FIT=1 (off by default): the meshes vary the skin-fitted car. A hand count
# (FE_BODY_SKIN_EXTRA) skips the skin fit and its nodes, so without this the meshes past the
# first are the unfitted car. The fit runs once (OUT_DIR/fit); its own counts (its report's
# "and K skin nodes fitted") become FE_SKIN_EXTRA for the other parts and the body's base,
# and each EXTRA is added to that base.
if [ "$FLOOR_FIT" = 1 ]; then
  f=$out/fit; mkdir -p "$f"
  [ "$KIT_HINTS" = 1 ] && python3 -I tools/vehicle-kit/kit_hints.py "$sum" > "$f/hints.json"
  [ -f "$f/car/coarse.json" ] || env FE_SKIN_FIT=1 perl -e 'alarm 400; exec @ARGV' "$B/fe_convert" "$sum" --out "$f/car" --park 1 ${KIT_HINTS:+--hints "$f/hints.json"} > "$f/convert.log" 2>&1 </dev/null
  base=$(sed -n 's/.*N2 body nodes: [0-9]* (and \([0-9]*\) skin nodes fitted.*/\1/p' "$f/convert.log" | head -1)
  FE_SKIN_EXTRA=$(sed -n 's/.*N3 \([^ ]*\) nodes: [0-9]* (and \([0-9]*\) skin nodes fitted.*/\1:\2/p' "$f/convert.log" | paste -sd, -)
  export FE_SKIN_EXTRA
  EXTRAS=$(for x in $EXTRAS; do echo $((${base:-0} + x)); done)
  echo "skin fit: body +${base:-0}, parts ${FE_SKIN_EXTRA:-none}; meshes x$(echo $EXTRAS | sed 's/ / x/g')"
fi
# FLOOR_LAYOUTS=1 (off by default): each mesh twice, the second (x<EXTRA>d) with the declared
# nodes placed first (FE_DECLARED_FIRST=1): a second node layout of the same steel. 30 body nodes
# (7 %) placed otherwise moved a twin's distance from 0.166 to 0.230, where the skin counts above
# moved it little: without both layouts the noise allowance is too small, and a change that only
# moves some nodes (a part added) reads as a change of the car.
[ "$FLOOR_LAYOUTS" = 1 ] && EXTRAS="$EXTRAS $(for x in $EXTRAS; do echo ${x}d; done)"
for xx in $EXTRAS; do (
  x=${xx%d}; first=; [ "$x" != "$xx" ] && first=1
  d=$out/x$xx
  if [ ! -f "$d/car/coarse.json" ]; then
    mkdir -p "$d"
    # KIT_HINTS=1 (off by default): the parts' classes from their catalog names, as car.sh
    [ "$KIT_HINTS" = 1 ] && python3 -I tools/vehicle-kit/kit_hints.py "$sum" > "$d/hints.json"
    env FE_SKIN_FIT=1 FE_BODY_SKIN_EXTRA="$x" ${first:+FE_DECLARED_FIRST=1} perl -e 'alarm 400; exec @ARGV' "$B/fe_convert" "$sum" --out "$d/car" --park 1 ${KIT_HINTS:+--hints "$d/hints.json"} > "$d/convert.log" 2>&1 </dev/null
  fi
  pc=$(ls "$d"/car/*/*.pc 2>/dev/null | head -1 | sed "s|^$d/||")
  [ -n "$pc" ] || { echo "x$xx: no car (see $d/convert.log)"; exit 0; }
  # TWIN_GAUGES=REF_DUMP:REF_CRASH_JSON (unset by default): the reference's gauges on each mesh, as car.sh
  if [ -n "$TWIN_GAUGES" ]; then
    cj=$(ls "$d"/car/*/crash.json | head -1); before=$(shasum < "$cj")
    python3 -I tools/vehicle-kit/twin_gauges.py "$d/car/coarse.json" "${TWIN_GAUGES%%:*}" "$cj" "${TWIN_GAUGES#*:}" 2> "$d/twin_gauges.log"
    [ "$before" = "$(shasum < "$cj")" ] || rm -f "$d"/S*-*.json
  fi
  for c in $CRASHES; do s=${c%:*}; sp=${c#*:}
    [ -s "$d/$s-$sp.json" ] || RUBBLE_LOCAL_MODS=$PWD/$d perl -e 'alarm 300; exec @ARGV' "$B/crash_ref" "$s" --set "car=local:$pc" --set "speed=$sp" --run 0 --json > "$d/$s-$sp.json" 2> "$d/$s-$sp.err" </dev/null
  done ) &
done
wait
python3 -I tools/vehicle-kit/car_table.py --spread "$out"/x*
