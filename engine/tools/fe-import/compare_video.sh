#!/bin/sh
# compare_video.sh : two cars in the same reference crashes, side by side, as videos and
# stills (the bound paint skinned on the CPU reference's nodes; blender_fe_bind_stills.py's
# studio look).
#
#   tools/fe-import/compare_video.sh OUT BEFORE_CAR AFTER_CAR [SCENARIO ...]   (from engine/)
#
# BEFORE_CAR and AFTER_CAR are car folders (files.json, <model>/<model>.pc, .glb, .rskin:
# a generated design's mod folder, or fe_convert's --out). SCENARIO: any reference crash of
# one car against fixed boxes (default: S11 the 56 km/h wall, S01 the 40 % offset block at
# 64 km/h, S13 the side pole). Writes OUT/<scenario>.mp4 (before left, after right),
# OUT/<scenario>_<frame>.jpg stills at 60 ms and at the end, and OUT/all.mp4 (the scenarios
# one after another). Films run from 20 ms before impact to 200 ms after, a frame every
# EVERY_MS (4), played at FPS (30): 8 times slower than life.
#
#   EVERY_MS=4 FPS=30 SIZE=960x540 SAMPLES=16 VIEW=front_left LABELS="before|after"
# Cycles on the CPU (no GPU lock), every film at once. Needs
# ${CARGO_TARGET_DIR:-target}/release/examples/fe_bind_check, Blender and ffmpeg. Rendered
# frames are kept and not rendered again (REFILM=1 starts over).
here="$(cd "$(dirname "$0")" && pwd)"
engine="$(cd "$here/../.." && pwd)"
cd "$engine" || exit 1
[ $# -ge 3 ] || { sed -n 2,18p "$0"; exit 2; }
OUT="$1"; A="$2"; B="$3"; shift 3
[ $# -gt 0 ] || set -- S11 S01 S13
BIN="${FE_BIN:-${CARGO_TARGET_DIR:-target}/release/examples}"
BLENDER="${BLENDER:-/Applications/Blender.app/Contents/MacOS/Blender}"
EVERY_MS="${EVERY_MS:-4}"; FPS="${FPS:-30}"; SIZE="${SIZE:-960x540}"; SAMPLES="${SAMPLES:-16}"
VIEW="${VIEW:-front_left}"; LABELS="${LABELS:-before|after}"
mkdir -p "$OUT"

one() { # scenario side car
  d="$OUT/$1/$2"; mkdir -p "$d"
  if [ -n "$REFILM" ] || ! ls "$d/$VIEW"/f*.png >/dev/null 2>&1; then
    FE_FILM_SCENARIO=$1 FE_FILM_EVERY_MS=$EVERY_MS "$BIN/fe_bind_check" "$3" --film "$d/film" > "$d/film.log" 2>&1 || { echo "$1 $2: fe_bind_check failed ($d/film.log)"; return 1; }
  fi
  if [ -e "$d/film/scene.json" ]; then
    "$BLENDER" -b --factory-startup --python "$here/blender_fe_bind_stills.py" -- "$d/film" "$d" --video --engine cycles --size "$SIZE" --samples "$SAMPLES" --views "$VIEW" > "$d/blender.log" 2>&1
    rm -f "$d/film"/frame_*.bin
  fi
  n=$(ls "$d/$VIEW"/f*.png 2>/dev/null | wc -l | tr -d ' ')
  echo "$1 $2: $n frames; $(grep -a " on .*: impact" "$d/film.log" | cut -c1-150)"
}
for s in "$@"; do
  one "$s" before "$A" &
  one "$s" after "$B" &
done
wait
LA="${LABELS%%|*}"; LB="${LABELS##*|}"
list="$OUT/all.txt"; : > "$list"
for s in "$@"; do
  a="$OUT/$s/before/$VIEW"; b="$OUT/$s/after/$VIEW"
  ls "$a"/f0000.png "$b"/f0000.png >/dev/null 2>&1 || { echo "$s: no frames"; continue; }
  ffmpeg -y -loglevel error -framerate "$FPS" -i "$a/f%04d.png" -framerate "$FPS" -i "$b/f%04d.png" -filter_complex \
    "[0:v]drawtext=text='$LA  $s':x=24:y=20:fontsize=30:fontcolor=white:box=1:boxcolor=black@0.5:boxborderw=8[l];[1:v]drawtext=text='$LB  $s':x=24:y=20:fontsize=30:fontcolor=white:box=1:boxcolor=black@0.5:boxborderw=8[r];[l][r]hstack=inputs=2,format=yuv420p" \
    -c:v libx264 -crf 18 "$OUT/$s.mp4" && echo "file '$s.mp4'" >> "$list"
  n=$(ls "$a"/f*.png | wc -l | tr -d ' ')
  for k in $((20 / EVERY_MS + 60 / EVERY_MS)) $((n - 1)); do
    f=$(printf f%04d.png "$k")
    [ -e "$a/$f" ] && [ -e "$b/$f" ] && ffmpeg -y -loglevel error -i "$a/$f" -i "$b/$f" -filter_complex "[0:v][1:v]hstack=inputs=2" -q:v 3 "$OUT/${s}_$(printf %03d $(( (k - 20 / EVERY_MS) * EVERY_MS )))ms.jpg"
  done
done
[ -s "$list" ] && (cd "$OUT" && ffmpeg -y -loglevel error -f concat -safe 0 -i all.txt -c copy all.mp4)
ls -la "$OUT"/*.mp4 "$OUT"/*.jpg 2>/dev/null
