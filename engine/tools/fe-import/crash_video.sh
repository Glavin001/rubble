#!/bin/sh
# crash_video.sh : a converted car's 56 km/h wall crash (S11) as videos, the bound paint
# skinned on the CPU reference's nodes (the blue studio look of blender_fe_bind_stills.py).
#
#   tools/fe-import/crash_video.sh [MODEL ...]      (from engine/; default: every model in OUT)
#
# Reads OUT/MODEL/car (fleet_accept.py's `convert`), writes OUT/MODEL/video/:
#   MODEL_wall56_front_left.mp4, MODEL_wall56_right_side.mp4, MODEL_wall56.mp4 (both, side by
#   side) and, with two models or more, OUT/fleet_wall56_right_side.mp4 (every car, one grid).
# The film runs from 20 ms before impact to 200 ms after, a frame every EVERY_MS, played at
# FPS: the defaults (4 ms, 30 fps) are 8 times slower than life.
#
#   FE_ACCEPT_OUT=DIR   the acceptance folder (default out/fe-import/accept)
#   EVERY_MS=4 FPS=30 SIZE=1280x720 SAMPLES=24
#   ENGINE=cycles       CPU, no GPU lock, about 5 s a frame; ENGINE=eevee renders on the GPU
#                       under the lock (engine/scripts/with-gpu-lock.py), about 0.2 s a frame
#   JOBS=5              cars rendered at once (cycles only)
#   The engine's switches are the environment's (RUBBLE_WEIGHTED_SPLIT=1 ..., as for `s11`).
# Rendered frames are kept in OUT/MODEL/video/<view>/ and not rendered again; the film's node
# frames (4 MB each) are deleted after the render. Needs target/release/examples/fe_bind_check
# (cargo build --release -p engine-softbody-lab --example fe_bind_check), Blender and ffmpeg.
# Nothing here is committed: the cars and their pictures derive from the FE models.
here="$(cd "$(dirname "$0")" && pwd)"
engine="$(cd "$here/../.." && pwd)"
cd "$engine" || exit 1
OUT="${FE_ACCEPT_OUT:-$engine/out/fe-import/accept}"
BIN="${FE_BIN:-${CARGO_TARGET_DIR:-target}/release/examples}"
BLENDER="${BLENDER:-/Applications/Blender.app/Contents/MacOS/Blender}"
EVERY_MS="${EVERY_MS:-4}"; FPS="${FPS:-30}"; SIZE="${SIZE:-1280x720}"; SAMPLES="${SAMPLES:-24}"
ENGINE="${ENGINE:-cycles}"; JOBS="${JOBS:-5}"
[ $# -gt 0 ] || set -- $(cd "$OUT" && for d in */car; do echo "${d%/car}"; done)

one() {
  m=$1; d="$OUT/$m"; v="$d/video"
  mkdir -p "$v"
  if ! ls "$v"/right_side/f*.png >/dev/null 2>&1 || [ -n "$REFILM" ] || [ ! -e "$v/frames.txt" ]; then
    FE_FILM_EVERY_MS=$EVERY_MS "$BIN/fe_bind_check" "$d/car" --film "$v/film" > "$v/film.log" 2>&1 || { echo "$m: fe_bind_check failed ($v/film.log)"; return 1; }
    ls "$v/film" | grep -c "^frame_" > "$v/frames.txt"
  fi
  if [ -e "$v/film/scene.json" ]; then
    set -- "$BLENDER" -b --factory-startup --python "$here/blender_fe_bind_stills.py" -- "$v/film" "$v" --video --engine "$ENGINE" --size "$SIZE" --samples "$SAMPLES"
    if [ "$ENGINE" = eevee ]; then
      python3 scripts/with-gpu-lock.py --limit 600 -- "$@" > "$v/blender.log" 2>&1
    else
      "$@" > "$v/blender.log" 2>&1
    fi
  fi
  n=$(cat "$v/frames.txt")
  for view in front_left right_side; do
    [ "$(ls "$v/$view" 2>/dev/null | grep -c "^f.*png$")" = "$n" ] || { echo "$m: $view has not all $n frames ($v/blender.log)"; return 1; }
    ffmpeg -loglevel error -y -framerate "$FPS" -i "$v/$view/f%04d.png" -vf "drawtext=text=$m:x=30:y=30:fontsize=40:fontcolor=white:box=1:boxcolor=black@0.5" -c:v libx264 -pix_fmt yuv420p -crf 18 "$v/${m}_wall56_$view.mp4" || return 1
  done
  ffmpeg -loglevel error -y -i "$v/${m}_wall56_front_left.mp4" -i "$v/${m}_wall56_right_side.mp4" -filter_complex hstack -c:v libx264 -pix_fmt yuv420p -crf 20 "$v/${m}_wall56.mp4" || return 1
  rm -f "$v"/film/frame_*.bin "$v"/film/mesh.bin
  echo "$m: $n frames -> $v/${m}_wall56.mp4"
}

running=0
for m in "$@"; do
  if [ "$ENGINE" = eevee ] || [ "$JOBS" -le 1 ]; then one "$m"; else
    one "$m" &
    running=$((running + 1))
    [ "$running" -ge "$JOBS" ] && { wait; running=0; }
  fi
done
wait

# every car in one grid (the side view), two a row
if [ $# -ge 2 ]; then
  ins=""; lay=""; k=0
  for m in "$@"; do
    f="$OUT/$m/video/${m}_wall56_right_side.mp4"; [ -e "$f" ] || continue
    ins="$ins -i $f"
    col=$((k % 2)); row=$((k / 2))
    x=0; [ $col = 1 ] && x=w0
    y=0; r=0; while [ $r -lt $row ]; do y="$y+h0"; r=$((r + 1)); done
    lay="$lay${lay:+|}${x}_${y}"; k=$((k + 1))
  done
  # shellcheck disable=SC2086
  [ $k -ge 2 ] && ffmpeg -loglevel error -y $ins -filter_complex "xstack=inputs=$k:layout=$lay:fill=black,scale=1920:-2" -c:v libx264 -pix_fmt yuv420p -crf 20 "$OUT/fleet_wall56_right_side.mp4" && echo "fleet: $OUT/fleet_wall56_right_side.mp4"
fi
