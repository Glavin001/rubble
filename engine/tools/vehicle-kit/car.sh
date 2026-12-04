#!/bin/sh
# car.sh NAME [REF=MODS_DIR] : a kit vehicle (or any design) made into a car and crashed beside a reference car; about a minute and a half, cached by the summary's hash.
#
#   tools/vehicle-kit/car.sh sedan_kit camry=$HOME/Development/rubble/inspiration/fe-models/converted/camry     (from engine/)
#
# Writes out/kit/NAME/<hash>/ (local): summary/ (gen_summary), car/ (fe_convert, parked), convert.log,
# <crash>.json per crash (crash_ref on the CPU reference, edge contact, run 0), and car.md
# (car_table.py: nodes and beams, parked drift, rules not met, and each crash's measures beside
# the reference's with the difference and the bar). out/kit/NAME/latest points at it.
# REF's crashes are cached in out/kit/ref/REF/. CRASHES="S11:56 S01:64 S13:32" (scenario:speed)
# chooses the crashes; PARAMS=FILE gives the design its parameters (gen_summary --params); any NAME=VALUE in the environment reaches the generator and the reduction.
# Needs the lab examples built: cargo build --release -p engine-softbody-lab --example gen_summary --example fe_convert --example crash_ref
cd "$(dirname "$0")/../.." || exit 1
B=${CARGO_TARGET_DIR:-$PWD/target}/release/examples
name=${1:?car.sh NAME [REF=MODS_DIR]}; ref=$2
CRASHES=${CRASHES:-S11:56 S01:64 S13:32}
t0=$(date +%s)
tmp=out/kit/$name/.new.$$; rm -rf "$tmp"; mkdir -p "$tmp"
"$B/gen_summary" "$name" ${PARAMS:+--params "$PARAMS"} --out "$PWD/$tmp/summary" > "$tmp/gen.log" 2>&1 || { cat "$tmp/gen.log"; exit 1; }
# the drawn mesh is part of the build: two fits with the same physics and different drawn grids
# (FIT_DRAW_CELL) would otherwise share a folder, and sheets.sh would draw the first one's mesh
hash=$(cat "$tmp/summary/model.json" "$tmp/summary/nodes.f32" "$tmp/summary/tris.u32" "$tmp"/summary/visual/* 2>/dev/null | shasum | cut -c1-12)
d=out/kit/$name/$hash
if [ -d "$d" ]; then rm -rf "$tmp"; else mv "$tmp" "$d"; fi
ln -sfn "$hash" "out/kit/$name/latest"
pc() { ls "$1"/car/*/*.pc 2>/dev/null | head -1 | sed "s|^$1/||"; }
if [ ! -f "$d/car/coarse.json" ]; then
  # KIT_HINTS=1 (off by default): the parts' classes from their catalog names (kit_hints.py)
  [ "$KIT_HINTS" = 1 ] && python3 -I tools/vehicle-kit/kit_hints.py "$d/summary" > "$d/hints.json"
  env FE_SKIN_FIT=1 perl -e 'alarm 300; exec @ARGV' "$B/fe_convert" "$d/summary" --out "$d/car" --park 1 ${KIT_HINTS:+--hints "$d/hints.json"} > "$d/convert.log" 2>&1 </dev/null || echo "convert failed: see $d/convert.log"
fi
# TWIN_GAUGES=REF_DUMP:REF_CRASH_JSON (unset by default): a JBeam reference's gauges, each end on
# the twin's nearest node (twin_gauges.py); a changed gauge set runs the crashes again
if [ -n "$TWIN_GAUGES" ]; then
  cj=$(ls "$d"/car/*/crash.json | head -1); before=$(shasum < "$cj")
  python3 -I tools/vehicle-kit/twin_gauges.py "$d/car/coarse.json" "${TWIN_GAUGES%%:*}" "$cj" "${TWIN_GAUGES#*:}" 2> "$d/twin_gauges.log"
  [ "$before" = "$(shasum < "$cj")" ] || rm -f "$d"/S*-*.json
fi
crash() { # MODS_DIR OUT_DIR : every crash not yet run, side by side
  for c in $CRASHES; do s=${c%:*}; sp=${c#*:}
    [ -s "$2/$s-$sp.json" ] || (RUBBLE_LOCAL_MODS=$1 perl -e 'alarm 300; exec @ARGV' "$B/crash_ref" "$s" --set "car=local:$(pc "$1")" --set "speed=$sp" --run 0 --json > "$2/$s-$sp.json" 2> "$2/$s-$sp.err" </dev/null) &
  done; wait
}
crash "$PWD/$d" "$d"
if [ -n "$ref" ]; then r=out/kit/ref/${ref%%=*}; mkdir -p "$r"; crash "${ref#*=}" "$r"; fi
python3 -I tools/vehicle-kit/car_table.py "$d" ${ref:+"$r"} > "$d/car.md"
cat "$d/car.md"
echo "car.sh: $d in $(( $(date +%s) - t0 )) s"
