#!/bin/sh
# drawn_sheets.sh OUT TWIN_SUMMARY REF_CAR : the twin's drawn body beside its reference's, at rest
# and in each crash, as one sheet per crash (rows the views; columns twin and reference at 60 ms
# and at the end) and a rest sheet. The pictures to look at before anything is adopted.
#
#   sh tools/vehicle-kit/drawn_sheets.sh out/kit/sheets/A out/kit/kit_fit/<hash>/summary out/kit/paint/ref/car   (from engine/)
#
# TWIN_SUMMARY is a kit summary (`gen_summary`); the twin is reduced from it with its drawing
# bound (`gen_visual.py`, `fe_convert --visual`; hints from `kit_hints.py`). REF_CAR is a reduced
# car already bound to its drawing (holding files.json). Each crash (CRASHES, scenario:speed) is
# filmed by `fe_bind_check --film` (frames 0, 1, 2: rest, 60 ms, the end) and rendered by
# `blender_fe_bind_stills.py` in VIEWS (front_right front_low top right_side: the struck front
# is seen from its own side and from low, the roof from above). The twin is tinted (TINT,
# default red) so it stands out from the ground and from the reference. Local outputs only:
# never commit them. Films and stills are cached; delete a folder to redo it. About 15 minutes
# for six crashes (24 Cycles renders a car, 16 samples). Needs Blender, ffmpeg, the lab examples
# (gen_summary, fe_convert, fe_bind_check) and FE_SKIN_FIT as the build used it.
cd "$(dirname "$0")/../.." || exit 1
B=${B:-${CARGO_TARGET_DIR:-$PWD/target}/release/examples}
BL=${BLENDER:-/Applications/Blender.app/Contents/MacOS/Blender}
O=${1:?drawn_sheets.sh OUT TWIN_SUMMARY REF_CAR}; S=${2:?TWIN_SUMMARY}; R=${3:?REF_CAR}
CRASHES=${CRASHES:-S11:56 S01:64 S13:32 S11:80 S01:80 S13:80}
VIEWS=${VIEWS:-front_right front_low top right_side}; TINT=${TINT:-0.80,0.16,0.10}
FONT=${FONT:-/System/Library/Fonts/Supplemental/Arial.ttf}
mkdir -p "$O/twin" "$O/ref" "$O/sheets"
if [ ! -f "$O/twin/car/files.json" ]; then
  python3 -I tools/vehicle-kit/kit_hints.py "$S" > "$O/twin/hints.json"
  env FE_SKIN_FIT=1 perl -e 'alarm 400; exec @ARGV' "$B/fe_convert" "$S" --out "$O/twin/car" --coarse-only --hints "$O/twin/hints.json" > "$O/twin/vis.log" 2>&1 </dev/null
  # the kit's own steel drawn bending with its nodes (gen_visual.py); set here, where the drawing
  # is bound: on the film step alone it did nothing, and the roof bows rode one frame each,
  # straight through a bent roof
  env GEN_VISUAL_BIW=${GEN_VISUAL_BIW:-1} python3 -I tools/fe-import/gen_visual.py "$S" "$O/twin/car" > /dev/null
  env FE_SKIN_FIT=1 perl -e 'alarm 400; exec @ARGV' "$B/fe_convert" "$S" --out "$O/twin/car" --park 1 --hints "$O/twin/hints.json" --visual "$S/visual" >> "$O/twin/vis.log" 2>&1 </dev/null
fi
[ -f "$O/twin/car/files.json" ] || { echo "no twin car: see $O/twin/vis.log"; exit 1; }
film() { car=$1; dir=$2; tint=$3; c=$4; s=${c%:*}; sp=${c#*:}; f=$dir/$s-$sp; mkdir -p "$f"
  [ -f "$f/film/frame_0002.bin" ] || GEN_VISUAL_BIW=1 RUBBLE_SERIES_BAR=1 FE_FILM_SCENARIO=$s FE_FILM_SET=speed=$sp perl -e 'alarm 400; exec @ARGV' "$B/fe_bind_check" "$car" --film "$f/film" > "$f/film.log" 2>&1 </dev/null || { echo "$dir $c: film failed"; return; }
  v=$(echo $VIEWS | tr ' ' ,)
  [ -f "$f/film_2_$(echo $VIEWS | cut -d' ' -f1).png" ] || perl -e 'alarm 1500; exec @ARGV' "$BL" -b --factory-startup --python tools/fe-import/blender_fe_bind_stills.py -- "$f/film" "$f" --engine cycles --samples 16 --size 1280x720 --views "$v" $tint > "$f/stills.log" 2>&1 </dev/null; }
for c in $CRASHES; do film "$O/twin/car" "$O/twin" "--paint $TINT" "$c" & film "$R" "$O/ref" "" "$c" & done; wait
sheet() { out=$1; shift; args=""; f=""; i=0; rows=""; r=0
  for v in $VIEWS; do row=""; j=0
    for col in "$@"; do d=${col%%:*}; rest=${col#*:}; k=${rest%%:*}; l=${rest#*:}
      args="$args -i $d/film_${k}_$v.png"
      f="$f[$i:v]scale=480:-2,drawtext=fontfile=$FONT:text='$l $v':x=8:y=6:fontsize=17:fontcolor=white:box=1:boxcolor=black@0.55[p$i];"
      row="$row[p$i]"; i=$((i+1)); j=$((j+1)); done
    f="$f${row}hstack=inputs=$j[r$r];"; rows="$rows[r$r]"; r=$((r+1)); done
  last="${rows}vstack=inputs=$r[o]"; [ $r = 1 ] && last="${rows}null[o]"
  ffmpeg -loglevel error -y $args -filter_complex "$f$last" -map "[o]" -q:v 3 "$out" && echo "$out"; }
for c in $CRASHES; do n=$(echo $c | tr : -)
  sheet "$O/sheets/$n.jpg" "$O/twin/$n:1:twin $n 60ms" "$O/ref/$n:1:reference $n 60ms" "$O/twin/$n:2:twin $n end" "$O/ref/$n:2:reference $n end"
done
c=$(echo $CRASHES | cut -d' ' -f1 | tr : -)
sheet "$O/sheets/rest.jpg" "$O/twin/$c:0:twin at rest" "$O/ref/$c:0:reference at rest"
