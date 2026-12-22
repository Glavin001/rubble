#!/bin/sh
# Two reduced cars crashed side by side in 3D (local page; nothing here is committed data).
#
#   sh tools/vehicle-kit/crash_viewer/run.sh OUT LEFT_LABEL=CAR_DIR RIGHT_LABEL=CAR_DIR [CRASH:SPEED ...]
#
# Each CAR_DIR is a reduced car folder holding car/coarse.json and car/<name>/<name>.pc (a
# floors.sh mesh, `out/kit/floors/<build>/x0`). Every crash (default: the six of the twin
# ladder) runs once per car through `crash_outlines --positions` (positions every 3 ms from
# -10 to 150 ms after impact, the static boxes and the collision triangles by group), then
# pack.py writes OUT/data.js and the page is copied beside it. Serve OUT over http (never
# file://) and open index.html: the left car and the right car in two views on one camera,
# the drawn body where the car has a bound visual (see below), a time slider (MOMENTS=ms,ms,... sets the moments recorded), play speed, views, panels and beams on and off. Needs crash_outlines built
# (CARGO_TARGET_DIR's release examples) and three.js from web/node_modules.
set -e
cd "$(dirname "$0")/../../.."
out=$1; left=$2; right=$3; shift 3
crashes=${*:-"S11:56 S01:64 S13:32 S11:80 S01:80 S13:80"}
B=${CARGO_TARGET_DIR:-target}/release/examples
M=${MOMENTS:-$(python3 -c "print(','.join(str(t) for t in range(-10,152,3)))")}
mkdir -p "$out/runs" "$out/lib"
for side in "$left" "$right"; do
  n=${side%%=*}; x=${side#*=}; pc=$(ls $x/car/*/*.pc | head -1 | sed "s|^$x/||")
  for c in $crashes; do s=${c%:*}; sp=${c#*:}
    RUBBLE_SERIES_BAR=1 RUBBLE_LOCAL_MODS=$PWD/$x perl -e 'alarm 300; exec @ARGV' $B/crash_outlines $s --contact edge --moments $M --positions --no-render \
      --out "$out/runs/$n-$s-$sp" --set car=local:$pc --set speed=$sp > "$out/runs/$n-$s-$sp.log" 2>&1 </dev/null &
  done
done
wait
# the drawn body: a car folder with a bound visual (`fe_convert --visual`: a .rskin) is filmed by
# fe_bind_check (its skin on the CPU reference's nodes, a frame every 6 ms from 20 ms before impact)
for side in "$left" "$right"; do
  n=${side%%=*}; x=${side#*=}
  ls $x/car/*/*.rskin > /dev/null 2>&1 || continue
  for c in $crashes; do s=${c%:*}; sp=${c#*:}
    RUBBLE_SERIES_BAR=1 FE_FILM_EVERY_MS=6 FE_FILM_SCENARIO=$s FE_FILM_SET=speed=$sp perl -e 'alarm 900; exec @ARGV' $B/fe_bind_check $x/car \
      --film "$out/runs/$n-$s-$sp/film" > "$out/runs/$n-$s-$sp.film.log" 2>&1 </dev/null &
  done
done
wait
python3 -I tools/vehicle-kit/crash_viewer/pack.py "$out" "$left" "$right" $crashes
three=$(git rev-parse --path-format=absolute --git-common-dir)/../web/node_modules/three
[ -d web/node_modules/three ] && three=web/node_modules/three
cp "$three/build/three.module.min.js" "$three/build/three.core.min.js" "$three/examples/jsm/controls/OrbitControls.js" "$out/lib/"
cp tools/vehicle-kit/crash_viewer/index.html "$out/"
echo "serve $out over http and open index.html"
