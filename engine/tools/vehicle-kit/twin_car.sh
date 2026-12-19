#!/bin/sh
# twin_car.sh NAME DESIGN REF_COARSE REF_DIR OTHER_REF_DIR... : a twin's design made into a car on
# four meshes, crashed six ways, and scored against its reference and the other reference cars.
#
#   sh tools/vehicle-kit/twin_car.sh next out/kit/recipe_next/design.json \
#      out/kit/recipe_next/ref_car/coarse.json out/kit/ref_sb/next out/kit/ref_sb/a ...   (from engine/)
#
# DESIGN is `twin_recipe.py`'s design.json (parameters with the fit and lumps inline).
# 1. `car.sh kit_fit` with the design's parameters (the kit's class hints on), then `floors.sh`
#    with the skin fit (meshes x0 x2 x4 x6);
# 2. on each mesh, the gauges at the reference's places (`twin_gauges.py` against REF_COARSE,
#    the reference's reduced car), then the six crashes (56 wall, 64 offset, 32 pole, and the
#    three at 80 km/h; crash_ref run 0 with the series bar);
# 3. `twin_score.py`: the distance to the reference, the per-crash bar against the other
#    reference cars, the range check, energy created, the ISO 18571 rating.
# Writes out/kit/floors/NAME/ and NAME.score (local). The reference dirs hold each reference
# car's crash runs (`S11-56.json` ...). Long: run it in the background (about 20 minutes).
# Needs gen_summary, fe_convert and crash_ref built (car.sh).
cd "$(dirname "$0")/../.." || exit 1
n=${1:?twin_car.sh NAME DESIGN REF_COARSE REF_DIR OTHER_REF_DIR...}; P=${2:?design}; RC=${3:?reference coarse}; shift 3
B=${CARGO_TARGET_DIR:-$PWD/target}/release/examples
export RUBBLE_SERIES_BAR=1 KIT_HINTS=1 FE_TYRE_STOPS=1 FLOOR_LAYOUTS=1 CRASHES="S11:56 S01:64 S13:32 S11:80 S01:80 S13:80"
mkdir -p out/kit/floors
PARAMS=$(cd "$(dirname "$P")" && pwd)/$(basename "$P") perl -e 'alarm 900; exec @ARGV' sh tools/vehicle-kit/car.sh kit_fit mid=/nonexistent > "out/kit/floors/$n.car.out" 2>&1 </dev/null
d=$(grep -o 'out/kit/kit_fit/[0-9a-f]*' "out/kit/floors/$n.car.out" | tail -1)
[ -n "$d" ] || { tail -5 "out/kit/floors/$n.car.out"; exit 1; }
echo "build $d"
FLOOR_FIT=1 perl -e 'alarm 1500; exec @ARGV' sh tools/vehicle-kit/floors.sh "$d/summary" "out/kit/floors/$n" 0 2 4 6 > "out/kit/floors/$n.log" 2>&1 </dev/null
for x in out/kit/floors/"$n"/x*; do
  cj=$(ls "$x"/car/*/crash.json | head -1)
  TWIN_GAUGE_FIT=4 TWIN_GAUGE_REACH=0.1 python3 -I tools/vehicle-kit/twin_gauges.py "$x/car/coarse.json" "$RC" "$cj" > "$x/twin_gauges.log" 2>&1
  pc=$(ls "$x"/car/*/*.pc | head -1 | sed "s|^$x/||")
  for c in $CRASHES; do s=${c%:*}; sp=${c#*:}
    RUBBLE_LOCAL_MODS=$PWD/$x perl -e 'alarm 300; exec @ARGV' "$B/crash_ref" "$s" --set "car=local:$pc" --set "speed=$sp" --run 0 --json > "$x/$s-$sp.json" 2> "$x/$s-$sp.err" </dev/null &
  done
done
wait
python3 -I tools/vehicle-kit/twin_score.py "$(ls -d out/kit/floors/"$n"/x* | paste -sd, -)" "$@" > "out/kit/floors/$n.score" 2>&1
cat "out/kit/floors/$n.score"
