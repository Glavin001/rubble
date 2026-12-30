#!/bin/sh
# sheets.sh NAME [PREV_DIR] [REF_DIR] : a kit car's crashes rendered, and tiled beside a previous car's and a reference's.
#
#   sh tools/vehicle-kit/sheets.sh sedan_kit out/kit/sedan/latest/stills out/video/ring/camry
#
# Uses the car `car.sh NAME` last made (out/kit/NAME/latest): reduces it once more with its
# drawn body bound (out/kit/NAME/<hash>/vis), films each of CRASHES (default "S11:56 S01:64
# S13:32", three at a time) and renders stills with Blender into .../stills/<S>-<speed>/.
# With PREV_DIR and REF_DIR (folders of <S>-<speed>/stills/film_K_VIEW.png or
# <S>-<speed>/film_K_VIEW.png) writes one sheet a crash, .../sheets/<S>-<speed>.jpg: rows the
# views, columns previous / new / reference, the last frame. Cached: a crash already
# rendered is not rendered again. Everything stays under out/ (local). Run from engine/.
set -u
# a kit car's own steel is drawn bending with its nodes (gen_visual.py, GEN_VISUAL_BIW)
export GEN_VISUAL_BIW=${GEN_VISUAL_BIW:-1}
name=$1; prev=${2:-}; ref=${3:-}
B=${CARGO_TARGET_DIR:-target}/release/examples
d=$(cd "out/kit/$name/latest" && pwd -P) || { echo "run car.sh $name first"; exit 1; }
if [ ! -f "$d/vis/files.json" ]; then
  mkdir -p "$d/vis"
  env FE_SKIN_FIT=1 perl -e 'alarm 300; exec @ARGV' "$B/fe_convert" "$d/summary" --out "$d/vis" --coarse-only > "$d/vis.log" 2>&1 </dev/null
  python3 -I tools/fe-import/gen_visual.py "$d/summary" "$d/vis" > /dev/null
  env FE_SKIN_FIT=1 perl -e 'alarm 300; exec @ARGV' "$B/fe_convert" "$d/summary" --out "$d/vis" --park 1 --visual "$d/summary/visual" >> "$d/vis.log" 2>&1 </dev/null || echo "visual convert: $(grep -a -A1 'rules not met' "$d/vis.log" | tail -1 | cut -c1-140)"
  # (a rulebook rule not met ends the conversion with an error after the car is written)
  [ -f "$d/vis/files.json" ] || { echo "visual convert failed: $d/vis.log"; exit 1; }
fi
one() { s=${1%:*}; sp=${1#*:}; o=$d/stills/$s-$sp
  [ -f "$o/film_2_front_left.png" ] && return
  mkdir -p "$o"
  FE_FILM_SCENARIO=$s FE_FILM_SET=speed=$sp perl -e 'alarm 300; exec @ARGV' "$B/fe_bind_check" "$d/vis" --film "$o/film" > "$o/film.log" 2>&1 </dev/null || { echo "$1 film failed: $(tail -1 "$o/film.log" | cut -c1-150)"; return; }
  perl -e 'alarm 420; exec @ARGV' /Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup --python tools/fe-import/blender_fe_bind_stills.py -- "$o/film" "$o" --engine cycles --samples 16 > "$o/stills.log" 2>&1 </dev/null
  echo "$1 $(ls "$o" | grep -c png) stills"; }
n=0
for c in ${CRASHES:-S11:56 S01:64 S13:32}; do one "$c" & n=$((n+1)); [ $((n % 3)) -eq 0 ] && wait; done; wait
[ -n "$prev" ] && [ -n "$ref" ] || { echo "$d/stills"; exit 0; }
mkdir -p "$d/sheets"
pick() { for f in "$1/$2/stills/$3" "$1/$2/$3"; do [ -f "$f" ] && { echo "$f"; return; }; done; }
lab() { echo "scale=800:-2,drawtext=text='$1':x=16:y=16:fontsize=26:fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=6"; }
for c in ${CRASHES:-S11:56 S01:64 S13:32}; do k=${c%:*}-${c#*:}; in=""; f=""; i=0; rows=""; r=0
  for v in front_left right_side; do
    a=$(pick "$prev" "$k" "film_2_$v.png"); b=$(pick "$d/stills" "$k" "film_2_$v.png"); e=$(pick "$ref" "$k" "film_2_$v.png")
    [ -n "$a" ] && [ -n "$b" ] && [ -n "$e" ] || { echo "$k $v: a frame is missing (previous '$a' new '$b' reference '$e')"; continue; }
    in="$in -i $a -i $b -i $e"
    f="$f[$i:v]$(lab "previous  $k")[a$i];[$((i+1)):v]$(lab "new  $k")[a$((i+1))];[$((i+2)):v]$(lab "reference  $k")[a$((i+2))];[a$i][a$((i+1))][a$((i+2))]hstack=inputs=3[r$r];"
    rows="$rows[r$r]"; i=$((i+3)); r=$((r+1)); done
  [ $r -gt 0 ] || continue
  [ $r -gt 1 ] && tail="${rows}vstack=inputs=$r[o]" || tail="${rows}null[o]"
  /opt/homebrew/bin/ffmpeg -y -loglevel error $in -filter_complex "$f$tail" -map "[o]" -q:v 3 "$d/sheets/$k.jpg" </dev/null && echo "$d/sheets/$k.jpg"
done
