#!/bin/sh
# The destruction matrix's fixtures: each row's portable fracture world written on this
# machine's GPU (stress-rubble's fracture_fixture: the moment the scene's shots are
# launched) and its wgpu trace beside it (ROW.ffx.wgpu.txt), into
# crates/engine-cuda/tests/fixtures/ (from engine/; untracked but the committed
# wall_shot_spall.threshold.ffx, which this leaves as it is). Run again after a change of
# the fracture's, the ingest's or the rigid step's buffer layouts (a stale fixture fails
# to load or replays wrong) or of a row below. One GPU job at a time (the lock).
#
#   tools/destruction-matrix/make.sh [ROW ...]     (default: every row)
#
# The rows (ROW: the file's name, then the writer's environment, VAR=value words, and its
# arguments): see run.sh and
# docs/measurements/destruction-cuda-profile.md.
here="$(cd "$(dirname "$0")" && pwd)"
engine="$(cd "$here/../.." && pwd)"
cd "$engine" || exit 1
out=crates/engine-cuda/tests/fixtures
rows() {
  cat <<'ROWS'
wall_shot_spall.threshold      --scene wall_shot_spall --profile threshold
wall_shot_spall.load_path      --scene wall_shot_spall --profile load_path
wall_shot_spall.impact_local   --scene wall_shot_spall --profile impact_local
wall_shot_spall.blast_gpu      --scene wall_shot_spall --profile blast_gpu
wall_shot_spall.blast_wide     STRESS_BLAST_WIDE_MIN=64 --scene wall_shot_spall --profile blast_gpu
wall_shot_gated.threshold      --scene wall_shot_spall --profile threshold --gated --delay 6
wall_shot_gated.load_path      --scene wall_shot_spall --profile load_path --gated --delay 6
wall_shot_late.load_path       --scene wall_shot_spall --profile load_path --delay 6
house_breaks.threshold         --scene house_idle --profile threshold --gated --host-breaks 10:0:40,30:200:40
house_idle.threshold           --scene house_idle --profile threshold
crush_wall.threshold           --scene crush_wall --profile threshold
plate_weight.load_path         --scene plate_weight --profile load_path
wall_row_shot.threshold        --scene wall_row_shot --profile threshold
shot_grid.threshold            --scene shot_grid --profile threshold --grid 8x6
b8_sudden.load_path            --scene b8_frame_sudden --profile load_path --frames 250
house_settlement.threshold     --scene s_house_settlement --profile threshold
wall_row2_ball.window          --scene wall_row2_ball --profile load_path --window
ROWS
}
(cd stress-oracle && cargo build -q --offline --release -p stress-rubble --features gpu --example fracture_fixture 2>&1 | grep -E "^error" -A12)
bin="$engine/stress-oracle/target/release/examples/fracture_fixture"
[ -x "$bin" ] || { echo "no $bin"; exit 1; }
rows | while read -r row args; do
  [ -n "$row" ] || continue
  if [ $# -gt 0 ]; then
    case " $* " in *" $row "*) ;; *) continue ;; esac
  fi
  if [ "$row" = wall_shot_spall.threshold ] && git ls-files --error-unmatch "$out/$row.ffx" >/dev/null 2>&1; then
    # The committed fixture stays as committed; its trace is written from a fresh copy.
    dest="$out/.fresh.$row.ffx"
  else
    dest="$out/$row.ffx"
  fi
  # Leading VAR=value words are the writer's environment (the wide row's STRESS_BLAST_WIDE_MIN).
  envs=""
  while :; do
    case "$args" in
      [A-Z]*=*) envs="$envs ${args%% *}"; args="${args#* }" ;;
      *) break ;;
    esac
  done
  # shellcheck disable=SC2086
  python3 scripts/with-gpu-lock.py --limit 240 -- env RUBBLE_GPU_LOCK=0 $envs "$bin" $args --frames "${FRAMES:-60}" --out "$dest" </dev/null >"$out/.make.$row.log" 2>&1 || { echo "$row: failed (see $out/.make.$row.log)"; tail -5 "$out/.make.$row.log"; continue; }
  if [ "$dest" != "$out/$row.ffx" ]; then
    mv "$dest.wgpu.txt" "$out/$row.ffx.wgpu.txt"; rm -f "$dest"
  fi
  head -1 "$out/.make.$row.log"
  rm -f "$out/.make.$row.log"
done
