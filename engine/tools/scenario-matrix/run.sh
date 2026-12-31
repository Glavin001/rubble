#!/usr/bin/env bash
# The scenario matrix: the gate for every perf change (AGENTS.md, "Checking a kernel
# change"). Saved states of a dozen use cases (one soft car driving, tumbling, into a
# wall; piles of 2, 8 and 32; car against car; car into rigid bricks and under rocks; car
# into a node-beam barrier; a loaded truss alone), each replayed with the switch on and
# off from the same state in the same build: every state word compared, each frame timed.
#
#   tools/scenario-matrix/run.sh SWITCH [ROW ...]   (from engine/) one table and a verdict:
#       PASS only if every row is bit for bit and none is slower past the noise threshold.
#       SWITCH: any `vehicle_lab --ab-switch` value (perf=MASK, groupsplit, wide, ...).
#   tools/scenario-matrix/run.sh --baseline [ROW ...]   each row's ms a frame and its target
#   tools/scenario-matrix/run.sh --world [ROW ...]      the World's own cost a step (the rigid
#       step, the coupling's passes, the host) on the scenario rows: fails a row past
#       WORLD_MS (default 2.5 ms; about 30 s). Needs no saved states.
#   tools/scenario-matrix/run.sh --make [ROW ...]       (re)save the states into
#       out/scenario-matrix/kit_midsize/ (minutes; once, and after a change of the buffers' layout)
#   tools/scenario-matrix/run.sh --metal-profile SWITCH [ROW ...]  each row's kernels on this
#       Mac's GPU in profile mode's files: out/metal-profile/TAG/ (PROFILE_TAG), report.html,
#       COMPARE=DIR against a CUDA profile run (tools/modal/README.md "Metal profile mode";
#       a few seconds a row)
#   FRAMES=n (default 10) frames a half, ROUNDS=r (default 3) the halves in turn; PROFILE_SPLIT=1 each row's frame by dispatch
#   kind (isolated passes), PROFILE_SPLIT=wall by dispatch class in wall time (RUBBLE_WALL_CLASSES=split groups them;
#   docs/profiling-metal.md "Wall split"); both slower; PROFILE=fast|release (default fast); THRESHOLD=% and NOISE_MS=ms.
#
# Where it runs: the Mac's GPU, under the GPU lock (the default).
#   tools/scenario-matrix/run.sh --cuda SWITCH [ROW ...]   every row in one T4 container
#       (1 core, 2 GiB) on Modal, on CUDA (engine-cuda's explicit_replay; device code built
#       locally with nvcc, so a kernel edit costs a local build, ~4 min, then ~30 s and half
#       a cent on Modal; MODAL_OPTS="--pack N" spreads the rows over N containers). It
#       replays each row's portable fixture (out/scenario-matrix/kit_midsize/portable/ROW.pfx: run
#       `python3 tools/scenario-matrix/matrix.py --make-portable` under the GPU lock once
#       after --make). Bit for bit holds within CUDA (ENGINE_CUDA_FMAD=0 for strict floats
#       when a switch runs other modules: nvcc fuses multiply-adds per module); timing is
#       directional (a T4, this host's launch overheads).
#   tools/scenario-matrix/run.sh --world --cuda [ROW ...]   the World's own cost a step on
#       CUDA: every row's portable World (out/scenario-matrix/kit_midsize/world/ROW.wfx: run
#       `tools/scenario-matrix/run.sh --make-world` once, on the Mac under the GPU lock)
#       replayed by engine-cuda's world_replay in one T4 container: the coupling's emit,
#       the rigid step, the plan, the explicit frame and the loads on one CUDA stream.
#       Each step's GPU ms (median, p95, worst), the gate's line (World step, frame
#       alone, the World adds) and whether two replays end bit for bit. WORLD_MS=ms fails
#       a row whose World adds more (unset: timing on a T4 is reported, not judged).
#   tools/scenario-matrix/run.sh --modal ...   opt-in: every row in a T4 container of its
#       own on Modal through Vulkan (tools/modal/gpu_run.sh --matrix; build in local
#       Docker). Not for kernel edits: NVIDIA compiles each new kernel version on Modal's
#       hosts (one explicit-beams pipeline took over 28 minutes, past the cap), so a
#       changed kernel costs dollars before a row runs. Use --cuda.
#   MODAL_OPTS="--gpu L4 --allow-cold-compile --timeout 1500" passes gpu_run options.
#   PROFILE=1 with --cuda (either form): after the timed A/B, which runs unchanged, each row
#       under Nsight Systems and Nsight Compute in a container of its own; kernels.md,
#       hot-lines.md, hardware.md, timeline.sqlite and the .ncu-rep files land in
#       <repo>/out/modal-profile/TAG/ROW/ (PROFILE_TAG; query: tools/modal/profile_query.py;
#       tools/modal/README.md "Profile mode"). About 6 minutes and 10 cents a row.
#
# Rows and how the states are made: docs/measurements/scenario-matrix.md.
here="$(cd "$(dirname "$0")" && pwd)"
engine="$(cd "$here/../.." && pwd)"
profile="${PROFILE:-fast}"
cd "$engine" || exit 1
if [ "$1" = "--cuda" ] && { [ "${2:-}" = "--base" ] || [ "${2:-}" = "--head" ]; }; then
  # Two builds: --base REF [--head REF] [ROW ...] (head default: the working tree).
  shift
  refs=()
  while [ "${1:-}" = "--base" ] || [ "${1:-}" = "--head" ]; do refs+=("$1" "$2"); shift 2; done
  # shellcheck disable=SC2086
  exec "$engine/tools/modal/gpu_run.sh" ${MODAL_OPTS:-} "${refs[@]}" --matrix-cuda -- --two-builds "$@"
fi
if [ "$1" = "--world" ] && [ "${2:-}" = "--cuda" ]; then
  shift 2
  ls "$engine"/out/scenario-matrix/kit_midsize/world/*.wfx >/dev/null 2>&1 || {
    echo "no portable World in out/scenario-matrix/kit_midsize/world: tools/scenario-matrix/run.sh --make-world"; exit 1; }
  if [ $# -gt 0 ]; then files=""; for r in "$@"; do files="$files $engine/out/scenario-matrix/kit_midsize/world/$r.wfx"; done
  else files="$(ls "$engine"/out/scenario-matrix/kit_midsize/world/*.wfx)"; fi
  # The explicit modules the rows' vehicles may launch (CPU only: no device code built).
  if [ -z "${ENGINE_CUDA_EXPLICIT_MODULES:-}" ]; then
    # shellcheck disable=SC2086
    ENGINE_CUDA_EXPLICIT_MODULES="$(ENGINE_CUDA_EXPLICIT_MODULES=none cargo run -q --profile fast -p engine-cuda --example world_replay -- --modules $files)" || exit 1
    export ENGINE_CUDA_EXPLICIT_MODULES
  fi
  data=""
  for f in $files; do data="$data --data engine/out/scenario-matrix/kit_midsize/world/$(basename "$f")"; done
  # shellcheck disable=SC2086
  exec "$engine/tools/modal/gpu_run.sh" --cpus 1 --mem 2 ${WORLD_MS:+--env WORLD_MS=$WORLD_MS} ${MODAL_OPTS:-} $data -- -p engine-cuda --example world_replay -- --dir out/scenario-matrix/kit_midsize/world "$@"
fi
if [ "$1" = "--cuda" ]; then
  shift
  # shellcheck disable=SC2086
  exec "$engine/tools/modal/gpu_run.sh" ${MODAL_OPTS:-} --matrix-cuda -- "$@"
fi
if [ "$1" = "--modal" ]; then
  shift
  # shellcheck disable=SC2086
  exec "$engine/tools/modal/gpu_run.sh" ${MODAL_OPTS:-} --matrix -- "$@"
fi
[ "$1" = "--local" ] && shift  # the default; kept for scripts that pass it
# --metal-profile SWITCH [ROW ...]: each row's kernels on this Mac's GPU (metal_profile.py;
# tools/modal/README.md "Metal profile mode"), all rows under one hold of the GPU lock.
metal_profile=""
[ "$1" = "--metal-profile" ] && { metal_profile=1; shift; }
# (--make-world: each --world row's World as a portable World for --world --cuda.)
[ "$profile" = release ] && flag="--release" || flag="--profile $profile"
export LAB_BIN="${LAB_BIN:-$engine/target/$profile/examples/vehicle_lab}"
if [ -z "$SCENARIO_MATRIX_LOCKED" ]; then
  # shellcheck disable=SC2086
  cargo build $flag -p engine-world-lab --example vehicle_lab 2>&1 | grep -E "^error" -A12
  # The kernels compiled for the current sources before the GPU lock is taken (with the
  # fast profile they are compiled at run time, on first use: engine-webgpu kernel_store).
  cargo run -q $flag -p engine-webgpu --bin kernels >/dev/null || exit 1
  [ -x "$LAB_BIN" ] || { echo "no $LAB_BIN"; exit 1; }
  # The machine's one GPU job at a time: the whole matrix under one hold of the lock.
  [ -n "$metal_profile" ] && exec python3 "$engine/scripts/with-gpu-lock.py" --limit "${LIMIT:-590}" -- env RUBBLE_GPU_LOCK=0 python3 "$here/metal_profile.py" "$@"
  exec python3 "$engine/scripts/with-gpu-lock.py" --limit "${LIMIT:-590}" -- env RUBBLE_GPU_LOCK=0 SCENARIO_MATRIX_LOCKED=1 python3 "$here/matrix.py" "$@"
fi
exec python3 "$here/matrix.py" "$@"
