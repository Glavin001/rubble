#!/bin/sh
# The destruction matrix on CUDA: every saved moment of a fracture world
# (crates/engine-cuda/tests/fixtures/ROW.ffx, written by make.sh on the Mac) replayed by
# engine-cuda's fracture_replay in one T4 container on Modal, one table. Modelled on the
# vehicle matrix's `tools/scenario-matrix/run.sh --cuda` (README "The scenario matrix on
# CUDA"); every Modal call goes through tools/modal/gpu_run.sh.
#
#   tools/destruction-matrix/run.sh [ROW ...]        (from engine/) one build, the working
#       tree's (built on Modal's CPUs): per row the first break (frame, bonds), the totals,
#       whether two runs are bit for bit, the frames whose bond states equal the Mac's
#       wgpu trace, the median GPU ms a frame (frames 10+ of the second run), the launches
#       a frame, then each row's time by kernel from a third, profiled run.
#   tools/destruction-matrix/run.sh --base REF [--head REF] [ROW ...]   two builds of
#       commits (tools/modal/build_ref.sh, kept in a library by commit; built in local
#       Docker; head default: the working tree): per row whether the builds' bond states,
#       bodies and crush events are equal every frame, and the head's ms against the
#       base's. PASS only if every row is bit for bit and none is slower past the noise
#       threshold (THRESHOLD % and NOISE_MS ms, and either build's own spread over its
#       processes: docs/measurements/destruction-cuda-profile.md);
#       each build runs PROCS (default 3) processes a row in alternating order, its ms the
#       median of theirs (as the vehicle matrix's --two-builds).
#   tools/destruction-matrix/run.sh --noise [ROW ...]   the two-build form with the working
#       tree's build against itself (the noise the threshold is set from).
#   FRAMES=n frames a row (default: the fixture's, 60). LINES=1 each row's frame lines.
#   TOP=n the kernels listed a row (default 8).
#   MODAL_OPTS="--gpu L4 ..." passes gpu_run options.
#
# The fixtures are untracked but three (make.sh writes them; the scale row's is 6.5 MB):
# make.sh once, and again after a buffer layout change.
here="$(cd "$(dirname "$0")" && pwd)"
engine="$(cd "$here/../.." && pwd)"
cd "$engine" || exit 1
fx=crates/engine-cuda/tests/fixtures
ls "$fx"/*.ffx >/dev/null 2>&1 || { echo "no fixtures in $fx: tools/destruction-matrix/make.sh"; exit 1; }
refs=""
mode=""
while [ $# -gt 0 ]; do
  case "$1" in
    --base|--head) refs="$refs $1 $2"; shift 2 ;;
    --noise) mode="--noise"; shift ;;
    *) break ;;
  esac
done
extra=""
[ -n "${FRAMES:-}" ] && extra="$extra --frames $FRAMES"
[ "${LINES:-}" = 1 ] && extra="$extra --lines"
[ -n "${TOP:-}" ] && extra="$extra --top $TOP"
envs=""
for k in THRESHOLD NOISE_MS PROCS; do
  v="$(printenv "$k" || true)"
  [ -n "$v" ] && envs="$envs --env $k=$v"
done
if [ -n "$refs" ]; then
  # Two commits: built here (the two-build A/B builds local), no explicit modules (the
  # fracture world launches none; the setting is part of each build's library key).
  export ENGINE_CUDA_EXPLICIT_MODULES=none
  # shellcheck disable=SC2086
  exec "$engine/tools/modal/gpu_run.sh" --build local --cpus 2 --mem 4 --timeout 240 $refs $envs ${MODAL_OPTS:-} \
    --data "engine/$fx" -- -p engine-cuda --features stress --example fracture_replay -- --matrix "$fx" "$@" --two-builds $extra
fi
# shellcheck disable=SC2086
exec "$engine/tools/modal/gpu_run.sh" --build "${RUBBLE_BUILD:-modal}" --cpus 2 --mem 4 --timeout 240 $envs ${MODAL_OPTS:-} \
  --data "engine/$fx" -- -p engine-cuda --features stress --example fracture_replay -- --matrix "$fx" "$@" $mode $extra
