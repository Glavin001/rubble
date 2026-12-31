#!/bin/sh
# The destruction matrix: seventeen fracture worlds built and stepped live, one table
# (stress-rubble's destruction_matrix, which lists the rows: every strength model, crushing,
# the quiet gate, host breaks, a lost support, a standing load, the strike window, 10,560
# chunks). The same program on every platform; from engine/:
#
#   tools/destruction-matrix/run.sh [ROW ...]         on Modal's T4 through CUDA, the working
#       tree's build: per row the first break (frame, bonds), the totals, whether two runs are
#       bit for bit and the median GPU ms a frame.
#   tools/destruction-matrix/run.sh --on metal|cuda|vulkan|gpu|software [ROW ...]   here, on
#       this machine's device.
#   tools/destruction-matrix/run.sh --base REF [--head REF] [ROW ...]   two commits on the T4
#       (tools/modal/build_ref.sh, kept by commit; built in local Docker; head default: the
#       working tree): PASS only if every row is bit for bit and none is slower past the noise
#       (THRESHOLD % and NOISE_MS ms, and either build's own spread over PROCS processes, 3).
#   tools/destruction-matrix/run.sh --noise [ROW ...] the same, the working tree against itself.
#
#   --out DIR and --against DIR (with --on): keep each row's frames, and count the frames whose
#   bonds equal those kept from another platform or build.
#   FRAMES=n frames a row. LINES=1 every frame's line. PROFILE=1 the time by kernel (CUDA).
#   MODAL_OPTS="--gpu L4 ..." passes gpu_run options.
here="$(cd "$(dirname "$0")" && pwd)"
engine="$(cd "$here/../.." && pwd)"
cd "$engine" || exit 1
refs="" on="" args=""
while [ $# -gt 0 ]; do
  case "$1" in
    --base|--head) refs="$refs $1 $2"; shift 2 ;;
    --noise) args="$args --noise"; shift ;;
    --on) on="$2"; shift 2 ;;
    --out|--against) args="$args $1 $2"; shift 2 ;;
    *) break ;;
  esac
done
[ -n "${FRAMES:-}" ] && args="$args --frames $FRAMES"
[ "${LINES:-}" = 1 ] && args="$args --lines"
if [ -n "$on" ]; then
  [ -z "$refs" ] || { echo "destruction-matrix: --base compares commits on Modal, not with --on" >&2; exit 2; }
  features=gpu
  [ "$on" = cuda ] && features=cuda
  [ "${PROFILE:-}" = 1 ] && export RUBBLE_CUDA_PROFILE=1
  # shellcheck disable=SC2086
  RUBBLE_GPU="$on" exec cargo run --release --manifest-path stress-oracle/Cargo.toml -p stress-rubble --features "$features" --example destruction_matrix -- $args "$@"
fi
case " $args " in *" --out "*|*" --against "*) echo "destruction-matrix: --out and --against keep files on this machine: with --on" >&2; exit 2 ;; esac
envs=""
for k in THRESHOLD NOISE_MS PROCS; do
  v="$(printenv "$k" || true)"
  [ -n "$v" ] && envs="$envs --env $k=$v"
done
[ "${PROFILE:-}" = 1 ] && envs="$envs --env RUBBLE_CUDA_PROFILE=1"
unset PROFILE
build="${RUBBLE_BUILD:-modal}"
[ -n "$refs" ] && build=local args="$args --two-builds"
# shellcheck disable=SC2086
exec tools/modal/gpu_run.sh --build "$build" --cpus 2 --mem 4 --timeout 600 $refs $envs ${MODAL_OPTS:-} \
  -- --manifest-path stress-oracle/Cargo.toml -p stress-rubble --features cuda --example destruction_matrix -- $args "$@"
