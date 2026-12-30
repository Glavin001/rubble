#!/usr/bin/env bash
# Run wgpu tests and examples on a Modal cloud GPU (Vulkan on the NVIDIA driver)
# instead of this Mac's GPU: build in local Docker (x86_64), upload only the
# binaries and their small data files, run in a single-use container, stream the
# output and return the exit code. Safe to call from several worktrees at once.
# See engine/tools/modal/README.md.
#
#   engine/tools/modal/gpu_run.sh [options] -- <cargo selection> [-- <run args>]
#
#   engine/tools/modal/gpu_run.sh -- -p engine-webgpu --test explicit_beams_bitwise
#   engine/tools/modal/gpu_run.sh --variant old:RUBBLE_COUPLING_LIST=0 --variant new: \
#     -- -p engine-world-lab --example vehicle_lab -- --mode gpu --measure mountain-perf --secs 4
#
# Options:
#   --gpu T4|L4|L40S     GPU (default T4; L40S only for a reason, ~3x the price)
#   --cpus N             CPU cores for the container (default 8: the driver compiles
#                        pipelines on the CPU, one core each, several at once; 1 for
#                        --matrix-cuda, where nothing compiles; may be fractional)
#   --mem GIB            memory for the container (default 8; 2 for --matrix-cuda)
#   --pack N             matrix: the rows in N containers, in turn within each
#                        (default: one per row; 1 for --matrix-cuda, which bills one
#                        container start instead of twelve)
#   --allow-cold-compile run even when this kernel version is new on the host's
#                        driver (minutes of compiling; without it the run stops
#                        at once with the estimate, exit 3)
#   --no-warm            skip the parallel pipeline warm-up before the selection
#   --timeout SECS       hard cap on the container (default 600, max 1800)
#   --queue SECS         how long to wait for a free GPU before giving up (default
#                        300; queueing is not billed)
#   --env K=V            a variable for every run (repeatable)
#   --variant NAME:K=V,K2=V2   run the selection once per variant in the same
#                        container (repeatable; `NAME:` is the unchanged run)
#   --repeat N           run all variants N times (interleaved), for timing spread
#   --monitor SECS       a GPU/CPU use line every SECS while a process runs
#                        (default 30; 0 off)
#   --timing             print the directional-timing banner without variants
#   --no-shader-cache    compile every pipeline cold (the shared NVIDIA shader cache
#                        is neither read nor written)
#   --data PATH          an extra repo-relative file or directory to ship (small)
#   --asset PATH         a large repo-relative file (a baked GLB) the archive does not
#                        carry: kept on Modal by SHA-256 (volume rubble-gpu-run-assets),
#                        uploaded only when it changed, linked at /repo/PATH (repeatable)
#   --sedan DIR          the Vehicle Kit midsize sedan's JBeam export (default
#                        engine/out/gen/kit_midsize_new (the Vehicle Kit midsize sedan from the current code, AGENTS.md));
#                        shipped for the default car in benchmarks or when an
#                        argument says @sedan, which becomes its
#                        path in the container (/scenarios/kit_midsize_new)
#   --fanout             one container per executable of the selection (each test
#                        binary), all at once; one summary and exit code
#   --fanout-tests       one container per test (names listed at build time), all
#                        at once: the shortest wall time for a suite
#   --matrix-cuda        the same on CUDA: engine-cuda's explicit_replay from each row's
#                        portable fixture (engine/out/scenario-matrix/kit_midsize/portable/ROW.pfx,
#                        matrix.py --make-portable); the modules the fixtures need only
#   --matrix             the scenario matrix, one container per row (what
#                        tools/scenario-matrix/run.sh calls): the arguments after
#                        `--` are matrix.py's (SWITCH | --baseline | --make, rows)
#   --base REF           --matrix-cuda: also build explicit_replay from commit REF
#                        (build_ref.sh, cached by commit) and ship it as the base of
#                        matrix.py --two-builds (BASE_BIN); with stress-rubble's
#                        destruction_matrix as the selection, that example from REF
#                        (its own --two-builds, tools/destruction-matrix)
#   --head REF           the same for the head (default: the working tree's build)
#   --build modal|local  where to compile (or RUBBLE_BUILD=modal|local): `modal` on
#                        Modal's CPUs (remote_build.sh; only changed source files leave
#                        this machine, the archive stays on Modal), `local` in Docker here.
#                        Default: modal for --matrix-cuda, local otherwise. The two-build
#                        A/B (--base/--head) builds local. --remote-build = --build modal
#   --build-only         build and pack, do not call Modal
#   --keep               keep the run directory (engine/target/gpu-run/<id>)
#   PROFILE=1            (--matrix-cuda) profile mode: after the timed A/B, each row under
#                        Nsight in a container of its own, files to <repo>/out/modal-profile/
#                        TAG/ (PROFILE_TAG, PROFILE_SIDE=off, PROFILE_BUILD=base; README)
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"

gpu=T4 cpus="" mem="" pack="" allow_cold=0 warm=1 cap=600 queue=300 monitor=30 shader_cache=1 repeat=1 timing=0 build_only=0 keep=0
fanout=""
sedan="$repo/engine/out/gen/kit_midsize_new"
envs=() variants=() data=() pack_opts=() assets=()
while [ $# -gt 0 ]; do
  case "$1" in
    --gpu) gpu="$2"; shift 2 ;;
    --timeout) cap="$2"; shift 2 ;;
    --cpus) cpus="$2"; shift 2 ;;
    --mem) mem="$2"; shift 2 ;;
    --pack) pack="$2"; shift 2 ;;
    --allow-cold-compile) allow_cold=1; shift ;;
    --no-warm) warm=0; shift ;;
    --queue) queue="$2"; shift 2 ;;
    --env) envs+=("$2"); shift 2 ;;
    --variant) variants+=("$2"); shift 2 ;;
    --repeat) repeat="$2"; shift 2 ;;
    --monitor) monitor="$2"; shift 2 ;;
    --timing) timing=1; shift ;;
    --no-shader-cache) shader_cache=0; shift ;;
    --data) data+=(--data "$2"); shift 2 ;;
    --asset) assets+=("$2"); shift 2 ;;
    --sedan) sedan="$2"; shift 2 ;;
    --build-only) build_only=1; shift ;;
    --keep) keep=1; shift ;;
    --fanout) fanout=exe; shift ;;
    --fanout-tests) fanout=tests; pack_opts=(--list-tests); shift ;;
    --matrix) fanout=matrix; shift ;;
    --matrix-cuda) fanout=matrix; matrix_cuda=1; shift ;;
    --build) build_where="$2"; shift 2 ;;
    --remote-build) build_where=modal; shift ;;
    --base) base_ref="$2"; shift 2 ;;
    --head) head_ref="$2"; shift 2 ;;
    --) shift; break ;;
    -h|--help) sed -n '2,69p' "$0"; exit 0 ;;
    *) echo "gpu_run: unknown option $1 (the cargo selection goes after --)" >&2; exit 2 ;;
  esac
done
# The CUDA matrix only runs a binary (no driver compile): one container, one core, 2 GiB.
# Measured 2026-11-21 (T4, 12 rows, perf=0): 12 containers with 8 cores and 8 GiB billed
# 58 s ($0.0167); one container with 1 core and 2 GiB 26 s ($0.0048), wall 29 s.
if [ -n "${matrix_cuda:-}" ]; then
  # COUNTERS=1: Nsight Compute replays every launch, saving and restoring the GPU's memory
  # on the CPU. On 1 core the GPU sat at 0-1 % and two rows passed the 600 s cap
  # (2026-11-21): 8 cores, 8 GiB and the 1800 s cap.
  if [ "${COUNTERS:-}" = 1 ]; then
    : "${cpus:=8}" "${mem:=8}"
    [ "$cap" = 600 ] && cap=1800
  fi
  : "${cpus:=1}" "${mem:=2}" "${pack:=1}"
fi
: "${cpus:=8}" "${mem:=8}" "${pack:=0}"
# Where to compile: --build, else RUBBLE_BUILD, else modal for the CUDA matrix (this
# machine compiles nothing) and local for the rest and for the two-build A/B, whose
# commits build here (build_ref.sh). GPU_RUN_LOCAL_BUILD=1 is RUBBLE_BUILD=local.
if [ -z "${build_where:-}" ] && [ -n "${RUBBLE_BUILD:-}" ] && [ -n "${base_ref:-}${head_ref:-}" ]; then
  # (RUBBLE_BUILD=modal exported for every run: the two-build A/B still builds here.)
  [ "$RUBBLE_BUILD" = modal ] && echo "gpu_run: the two-build A/B builds its commits here (RUBBLE_BUILD=modal applies to the other runs)" >&2
  build_where=local
fi
: "${build_where:=${RUBBLE_BUILD:-}}"
if [ -z "$build_where" ]; then
  if [ "${GPU_RUN_LOCAL_BUILD:-0}" = 1 ]; then build_where=local
  elif [ -n "${matrix_cuda:-}" ] && [ -z "${base_ref:-}${head_ref:-}" ]; then build_where=modal
  else build_where=local; fi
fi
case "$build_where" in
  modal) remote_build=1 ;;
  local) remote_build=0 ;;
  *) echo "gpu_run: --build (RUBBLE_BUILD) must be modal or local, not '$build_where'" >&2; exit 2 ;;
esac
if [ "$remote_build" = 1 ] && [ -n "${base_ref:-}${head_ref:-}" ]; then
  echo "gpu_run: the two-build A/B (--base/--head) builds its commits here: use --build local (RUBBLE_BUILD=local)" >&2
  exit 2
fi
[ $# -gt 0 ] || { echo "gpu_run: nothing to run; see --help" >&2; exit 2; }

# The scenario matrix: its own selection (the lab), data (matrix.py and the scenes),
# car and knobs; the arguments are matrix.py's. Its rows are picked here (matrix.py
# --rows) and each runs in a container of its own.
matrix_args=() matrix_rows=()
if [ "$fanout" = matrix ]; then
  matrix_args=("$@")
  matrix_py="$repo/engine/tools/scenario-matrix/matrix.py"
  rows_out="$(python3 "$matrix_py" --rows "$@")" || exit 2
  # shellcheck disable=SC2206
  matrix_rows=($rows_out)
  data+=(--data engine/tools/scenario-matrix)
  if [ -n "${CAR:-}" ]; then sedan="$CAR"; fi
  envs+=("CAR=@sedan")
  # (explicit_replay's RUBBLE_REPLAY_* too: without them here a matrix run that sets one
  # in the environment replays without it, silently. The fixtures' words carry their
  # maker's perf flags, so RUBBLE_REPLAY_PERF_SET is how a run puts a default back.)
  for k in FRAMES ROUNDS RETRIES THRESHOLD NOISE_MS WARM_MS PROFILE_SPLIT SHOW_HALVES AB_STEPS PROCS ALLOW_DIFF COUNTERS COUNTER_METRICS COUNTER_TOP WORST PROFILE_SIDE PROFILE_BUILD \
    RUBBLE_REPLAY_PERF_SET RUBBLE_REPLAY_PERF_CLEAR RUBBLE_REPLAY_PERF2_SET RUBBLE_REPLAY_PERF2_CLEAR RUBBLE_REPLAY_A2; do
    v="$(printenv "$k" || true)"
    if [ -n "$v" ]; then envs+=("$k=$v"); fi
  done
  mkdir -p "$repo/engine/out/scenario-matrix/kit_midsize"
  if [ -n "${matrix_cuda:-}" ]; then
    envs+=("MATRIX_CUDA=1")
    # The device code the rows' fixtures may launch (their layouts' modules, listed by
    # explicit_replay --modules on this machine: no device needed), unless given.
    if [ -z "${ENGINE_CUDA_EXPLICIT_MODULES:-}" ] && [ "${remote_build:-0}" = 1 ]; then
      # --remote-build: the builder lists them on Modal (remote_build.sh RB_MODULES_FROM);
      # this machine compiles nothing.
      RB_MODULES_FROM=""
      for r in "${matrix_rows[@]}"; do
        f="engine/out/scenario-matrix/kit_midsize/portable/$r.pfx"
        [ -f "$repo/$f" ] || { echo "gpu_run: --matrix-cuda: no portable fixture $f (matrix.py --make-portable)" >&2; exit 2; }
        RB_MODULES_FROM="$RB_MODULES_FROM$f
"
      done
      export RB_MODULES_FROM
    elif [ -z "${ENGINE_CUDA_EXPLICIT_MODULES:-}" ]; then
      pfx=()
      for r in "${matrix_rows[@]}"; do pfx+=("$repo/engine/out/scenario-matrix/kit_midsize/portable/$r.pfx"); done
      ENGINE_CUDA_EXPLICIT_MODULES="$(cd "$repo/engine" && ENGINE_CUDA_EXPLICIT_MODULES=none cargo run -q --profile fast -p engine-cuda --example explicit_replay -- --modules "${pfx[@]}")" || {
        echo "gpu_run: --matrix-cuda: no portable fixtures for the rows (matrix.py --make-portable)" >&2; exit 2; }
      export ENGINE_CUDA_EXPLICIT_MODULES
    fi
    set -- -p engine-cuda --example explicit_replay
  else
    set -- -p engine-world-lab --example vehicle_lab
  fi
fi
case "$gpu" in T4|L4|L40S) ;; *) echo "gpu_run: --gpu must be T4, L4 or L40S" >&2; exit 2 ;; esac
case "$cap" in ''|*[!0-9]*) echo "gpu_run: --timeout takes seconds" >&2; exit 2 ;; esac
if [ "$cap" -lt 30 ] || [ "$cap" -gt 1800 ]; then echo "gpu_run: --timeout must be 30..1800 s" >&2; exit 2; fi

# The adapter probe every run starts with (engine-webgpu's gpu_adapter bin): a branch
# cut before it was added must merge or cherry-pick it first.
if ! grep -q '^name = "gpu_adapter"' "$repo/engine/crates/engine-webgpu/Cargo.toml" \
   || [ ! -f "$repo/engine/crates/engine-webgpu/src/bin/gpu_adapter.rs" ]; then
  echo "gpu_run: this branch lacks engine-webgpu's gpu_adapter bin (src/bin/gpu_adapter.rs and its [[bin]] entry in engine/crates/engine-webgpu/Cargo.toml); merge or cherry-pick it from tools/modal-gpu-runner" >&2
  exit 2
fi

# One directory per invocation: nothing shared between concurrent runs.
id="$(date +%Y%m%d-%H%M%S)-$$-$RANDOM"
run="$repo/engine/target/gpu-run/$id"
mkdir -p "$run"
cleanup() { if [ "$keep" = 0 ]; then rm -rf "$run"; fi; }
trap cleanup EXIT

# --asset: each file hard-linked (else copied) into the run directory under its SHA-256,
# for gpu_run.py to upload when the asset volume lacks it. A Git LFS pointer is refused.
asset_specs=()
for a in ${assets[@]+"${assets[@]}"}; do
  f="$repo/$a"
  [ -f "$f" ] || { echo "gpu_run: --asset $a: no such file (repo-relative)" >&2; exit 2; }
  if head -c 64 "$f" | grep -q '^version https://git-lfs'; then
    echo "gpu_run: --asset $a is a Git LFS pointer: git lfs pull --include '$a' first" >&2; exit 2
  fi
  sha="$(shasum -a 256 "$f" | cut -c1-64)"
  size="$(wc -c < "$f" | tr -d ' ')"
  mkdir -p "$run/assets"
  ln "$f" "$run/assets/$sha" 2>/dev/null || cp "$f" "$run/assets/$sha"
  asset_specs+=("$a" "$sha" "$size")
done

# `@sedan`: stage the export's JBeam text only (files.json, *.jbeam, *.pc; never the
# .glb/.rskin) at the container path, and point the arguments there.
args=()
need_sedan=0
# Native examples resolve the stock alias through SEDAN in gpu_run.py.
# Leave non-vehicle selections and explicitly selected legacy controls alone.
case " $* " in
  *" --car kit_midsize "*) need_sedan=1 ;;
  *" --car "*) ;;
  *)
    prev=""
    for a in "$@"; do
      if [ "$prev" = --example ] || [[ "$a" == --example=* ]]; then
        case "${a#--example=}" in
          explicit_ab|vehicle_lab|brick_ring_drive_probe|showcase_probe|car_step_ladder|vehicle_scale_bench|vehicle_broadphase_bench|explicit_vehicles_bench|explicit_frame_dump|explicit_frame_probe|coupling_wall_gpu|ccd_cannonball|door_orbit|skin_spike_probe|hinge_breaks)
            need_sedan=1 ;;
        esac
      fi
      prev="$a"
    done ;;
esac
for a in "$@"; do
  case "$a" in *@sedan*) need_sedan=1; a="${a//@sedan//scenarios/kit_midsize_new}" ;; esac
  args+=("$a")
done
for e in ${envs[@]+"${envs[@]}"} ${variants[@]+"${variants[@]}"}; do
  case "$e" in *@sedan*) need_sedan=1 ;; esac
done
if [ "$need_sedan" = 1 ]; then
  [ -s "$sedan/files.json" ] && [ -s "$sedan/kit_midsize/kit_midsize.pc" ] || { echo "gpu_run: no Vehicle Kit midsize export at $sedan (--sedan DIR)" >&2; exit 2; }
  dest="$run/stage/scenarios/kit_midsize_new"
  mkdir -p "$dest"
  cp "$sedan/files.json" "$dest/"
  (cd "$sedan" && find . -type f \( -name '*.jbeam' -o -name '*.pc' \) -print0 \
    | while IFS= read -r -d '' f; do mkdir -p "$dest/$(dirname "$f")"; cp "$f" "$dest/$f"; done)
fi

# Build: x86_64 Ubuntu 22.04 (the CUDA build image: Rust + slangc), cargo's target in a
# volume of this worktree's own (two worktrees share /repo as their path inside the
# container, so a shared target dir could take one's stale outputs for the other's).
#
# On Apple silicon the build runs natively: an arm64 Linux image cross-compiling to
# x86_64 (engine/tools/modal/build), about 3x faster than the x86_64 image under Rosetta
# (vehicle_lab from empty: 112 s vs 328 s). The CUDA route too: rustc and slangc native,
# nvcc the x86_64 image's own toolkit through Rosetta, so the device code is the x86_64
# build's (README, "Build speed"); GPU_RUN_X86=1 builds in the x86_64 image instead.
wt_key="$(printf '%s' "$repo" | shasum -a 256 | cut -c1-12)"
cuda_route=0
# (engine-cuda, or any crate with its `cuda` feature: World and all above it.)
case " $* " in *" engine-cuda "*|*" -p engine-cuda"*|*"features cuda "*|*"features="*cuda*|*/cuda*) cuda_route=1 ;; esac
if [ "$(uname -m)" = arm64 ] && [ "${GPU_RUN_X86:-0}" != 1 ]; then
  platform=linux/arm64
  image="rubble-gpurun-build:arm64-$(shasum -a 256 "$here/build/Dockerfile" | cut -c1-12)"
  image_dir="$here/build"
  target_vol="rubble-gpurun-arm-target-$wt_key"
else
  platform=linux/amd64
  image=rubble-cuda-build:slang-2026.19-cuda-12.8
  image_dir="$repo/engine/tools/cuda"
  target_vol="rubble-gpurun-target-$wt_key"
fi
if ! docker image inspect "$image" >/dev/null 2>&1; then
  echo "gpu_run: building $image (once; a minute or a few)" >&2
  docker build --platform "$platform" -q -t "$image" "$image_dir" >/dev/null
fi
t0=$(date +%s)
echo "gpu_run: building in Docker ($platform, target volume $target_vol)" >&2
# ENGINE_* variables reach the build (engine-cuda: ENGINE_CUDA_EXPLICIT_MODULES,
# ENGINE_CUDA_SASS, ...). The CUDA route embeds SASS for the GPU it runs on only.
if [ "$cuda_route" = 1 ] && [ -z "${ENGINE_CUDA_SASS:-}" ]; then
  if [ "$gpu" = T4 ]; then export ENGINE_CUDA_SASS=75; else export ENGINE_CUDA_SASS=89; fi
fi
# The two-build A/B: the base's (and --head's) explicit_replay built from their commits,
# shipped beside the selection (gpu_run.py gives them to matrix.py as BASE_BIN, HEAD_BIN).
if [ -n "${base_ref:-}${head_ref:-}" ]; then
  refs_example=explicit_replay
  if [ -z "${matrix_cuda:-}" ]; then
    case " $* " in
      *" destruction_matrix "*) refs_example=destruction_matrix ;;
      *) echo "gpu_run: --base/--head are for --matrix-cuda or the destruction matrix" >&2; exit 2 ;;
    esac
  fi
  [ -n "${base_ref:-}" ] || { echo "gpu_run: --head needs --base" >&2; exit 2; }
  fx=()
  if [ "$refs_example" = explicit_replay ]; then
    # Every row's fixture, in the matrix's order, whichever rows run (the goal's rows
    # too: their surface contact needs modules the default rows do not): the library's
    # key covers the fixtures, so a build serves any selection of rows.
    for r in $(python3 "$matrix_py" --rows --two-builds all); do
      [ -f "$repo/engine/out/scenario-matrix/kit_midsize/portable/$r.pfx" ] && fx+=("$repo/engine/out/scenario-matrix/kit_midsize/portable/$r.pfx")
    done
  fi
  BUILD_REF_EXAMPLE="$refs_example" "$here/build_ref.sh" "$base_ref" "$run/refs/base_replay" ${fx[@]+"${fx[@]}"}
  pack_opts+=(--exe base_replay=/out/refs/base_replay)
  if [ -n "${head_ref:-}" ]; then
    BUILD_REF_EXAMPLE="$refs_example" "$here/build_ref.sh" "$head_ref" "$run/refs/head_replay" ${fx[@]+"${fx[@]}"}
    pack_opts+=(--exe head_replay=/out/refs/head_replay)
  fi
fi
build_env=()
while IFS='=' read -r k _; do
  case "$k" in ENGINE_*) build_env+=(-e "$k") ;; esac
done < <(env)
# Native builds use every core (the OS shares them with whatever else runs); the
# emulated one keeps its old default.
if [ "$platform" = linux/arm64 ]; then jobs_default=$(sysctl -n hw.ncpu 2>/dev/null || echo 8); rjobs_default=8
# (The CUDA route's build script runs nvcc a module a job: a kernel edit of the parity
# tests' 21 modules took 301 s at 4 jobs, 222 s at 8 and 211 s at 12, peak 6-7 GB, on a
# 16-core M3 Max with Docker given 16 cores and 25 GB; 2026-11-19.)
else jobs_default=6; rjobs_default=12; fi
# The CUDA route keeps nvcc's fatbins (ENGINE_CUDA_FATBIN_CACHE) and slangc's outputs
# (RUBBLE_SLANG_OBJ_CACHE) by content in a volume every worktree and every build_ref.sh
# commit shares: a module whose CUDA source and flags were compiled before is copied, not
# compiled (the rigid and terrain kernels after an explicit-beams edit, the modules an
# edit did not reach, a commit's unchanged ones, an edit undone).
cuda_cache=()
if [ "$cuda_route" = 1 ]; then
  cuda_cache=(-v rubble-cuda-kernels:/cache/kernels -v "$here/fatbin_cache.py:/opt/rubble/fatbin_cache.py:ro"
    -e ENGINE_CUDA_FATBIN_CACHE=/cache/kernels/fatbins -e RUBBLE_SLANG_OBJ_CACHE=/cache/kernels/slang
    -e ENGINE_CUDA_REQUIRE_PTX=1)
fi
if [ "${remote_build:-0}" = 1 ]; then
  stage_opt=()
  if [ -d "$run/stage" ]; then stage_opt=(--stage "$run/stage"); fi
  # (pack_opts here is only --list-tests: --fanout-tests lists each binary's tests there.)
  "$here/remote_build.sh" ${pack_opts[@]+"${pack_opts[@]}"} ${data[@]+"${data[@]}"} ${stage_opt[@]+"${stage_opt[@]}"} \
    --result "$run/remote.json" -- "${args[@]}"
else
docker run --rm --platform "$platform" ${build_env[@]+"${build_env[@]}"} ${cuda_cache[@]+"${cuda_cache[@]}"} \
  -v "$repo:/repo" \
  -v "$run:/out" \
  -v rubble-cuda-cargo:/cache/cargo \
  -v "$target_vol:/cache/target" \
  -e CARGO_HOME=/cache/cargo -e CARGO_TARGET_DIR=/cache/target \
  -e CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-$jobs_default}" -e RUBBLE_BUILD_JOBS="${RUBBLE_BUILD_JOBS:-$rjobs_default}" \
  "$image" bash -c 'if [ -n "${ENGINE_CUDA_FATBIN_CACHE:-}" ]; then python3 /opt/rubble/fatbin_cache.py "$ENGINE_CUDA_FATBIN_CACHE"; python3 /opt/rubble/fatbin_cache.py "$RUBBLE_SLANG_OBJ_CACHE" --max-gib 4; fi
    exec python3 /repo/engine/tools/modal/gpu_run_pack.py "$@"' gpu_run_pack /out ${pack_opts[@]+"${pack_opts[@]}"} ${data[@]+"${data[@]}"} -- "${args[@]}"
fi
t1=$(date +%s)
if [ "${remote_build:-0}" = 1 ]; then
  echo "gpu_run: built on Modal in $((t1 - t0)) s (RUBBLE_BUILD=local to build here)" >&2
else
  echo "gpu_run: built locally in Docker in $((t1 - t0)) s, archive $(du -h "$run/archive.tar.gz" | cut -f1) (RUBBLE_BUILD=modal to build on Modal)" >&2
fi
rm -rf "$run/stage"
if [ "$build_only" = 1 ]; then
  keep=1
  echo "gpu_run: --build-only: $run/archive.tar.gz" >&2
  exit 0
fi

# The run's spec (JSON) for gpu_run.py.
python3 - "$run/spec.json" "$gpu" "$cap" "$repeat" "$timing" "$monitor" "$queue" "$shader_cache" "$id" "$cpus" "$allow_cold" "$warm" "$mem" "$pack" \
  "$fanout" "${#asset_specs[@]}" ${asset_specs[@]+"${asset_specs[@]}"} "${#matrix_args[@]}" ${matrix_args[@]+"${matrix_args[@]}"} "${#matrix_rows[@]}" ${matrix_rows[@]+"${matrix_rows[@]}"} \
  "${#envs[@]}" ${envs[@]+"${envs[@]}"} ${variants[@]+"${variants[@]}"} <<'PY'
import json, sys
out, gpu, cap, repeat, timing, monitor, queue, shader_cache, run_id, cpus, allow_cold, warm, mem, pack, fanout, *rest = sys.argv[1:]
nx = int(rest.pop(0)); flat, rest = rest[:nx], rest[nx:]
assets = [{"path": flat[i], "sha": flat[i + 1], "size": int(flat[i + 2])} for i in range(0, nx, 3)]
na = int(rest.pop(0)); matrix_args, rest = rest[:na], rest[na:]
nr = int(rest.pop(0)); matrix_rows, rest = rest[:nr], rest[nr:]
n = int(rest.pop(0))
def kv(spec):
    # K=V,K2=V2; a comma part without `=` belongs to the value before it (EV_AB_MASKS=1,2).
    parts = []
    for p in spec.split(","):
        if "=" in p or not parts:
            parts.append(p)
        else:
            parts[-1] += "," + p
    d = {}
    for part in filter(None, (p.strip() for p in parts)):
        k, eq, v = part.partition("=")
        if not eq or not k:
            raise SystemExit(f"gpu_run: {part!r} is not K=V")
        d[k] = v.replace("@sedan", "/scenarios/kit_midsize_new")
    return d
env = {}
for e in rest[:n]:
    env.update(kv(e))
variants = []
for v in rest[n:]:
    name, colon, spec = v.partition(":")
    if not colon:
        raise SystemExit(f"gpu_run: --variant {v!r} is not NAME:K=V,...")
    variants.append({"name": name, "env": kv(spec)})
json.dump({"gpu": gpu, "cap": int(cap), "repeat": int(repeat), "timing": timing == "1", "monitor": int(monitor), "queue": int(queue),
           "shader_cache": shader_cache == "1", "id": run_id, "cpus": float(cpus), "mem": float(mem), "pack": int(pack),
           "allow_cold": allow_cold == "1", "warm": warm == "1",
           "env": env, "variants": variants, "assets": assets,
           "fanout": fanout, "matrix_args": matrix_args, "matrix_rows": matrix_rows}, open(out, "w"))
PY
# Profile mode (PROFILE=1, the CUDA matrix): after the timed A/B, each row under Nsight
# Systems and Nsight Compute in a container of its own (gpu_run.py _profile), the files
# downloaded to <repo>/out/modal-profile/TAG/ (PROFILE_TAG, default the time and the switch).
profile_tag=""
if [ "${PROFILE:-}" = 1 ] && [ "$fanout" = matrix ] && [ -n "${matrix_cuda:-}" ] && [ "${matrix_args[0]:-}" != --make ]; then
  what="${matrix_args[0]:-run}"; what="${what#--}"
  profile_tag="${PROFILE_TAG:-$(date +%Y%m%d-%H%M%S)-$(printf '%s' "$what" | tr -c 'A-Za-z0-9_.-' '_')}"
  mkdir -p "$repo/out/modal-profile"
  python3 - "$run/spec.json" "$profile_tag" <<'PY'
import json, sys
spec, tag = sys.argv[1:]
s = json.load(open(spec))
s["nsight_tag"] = tag
json.dump(s, open(spec, "w"))
PY
elif [ "${PROFILE:-}" = 1 ]; then
  echo "gpu_run: PROFILE=1 is for the CUDA matrix (tools/scenario-matrix/run.sh --cuda ...); ignored" >&2
fi
if [ "${remote_build:-0}" = 1 ]; then
  # The archive is on Modal already: its key and manifest go in the spec.
  python3 - "$run/spec.json" "$run/remote.json" <<'PY'
import json, sys
spec, remote = sys.argv[1:]
s, r = json.load(open(spec)), json.load(open(remote))
s.update(archive_key=r["archive"], archive_manifest=r["manifest"])
json.dump(s, open(spec, "w"))
PY
fi

# The Modal CLI in Docker with only this run's directory and the runner script
# mounted: nothing else of the machine is reachable or uploaded. The login volume is
# read-only.
cli=rubble-modal-cli:1.6.2
if ! docker image inspect "$cli" >/dev/null 2>&1; then
  docker build -q -t "$cli" "$here" >/dev/null
fi
# Named, so an interrupted gpu_run.sh stops its own Modal call (SIGINT: the Modal
# CLI then stops the app and its container) instead of leaving it to the cap.
cli_name="rubble-gpurun-$id"
stop_cli() {
  if docker inspect "$cli_name" >/dev/null 2>&1; then
    docker kill --signal INT "$cli_name" >/dev/null 2>&1 || true
    for _ in 1 2 3 4 5 6 7 8 9 10; do
      docker inspect "$cli_name" >/dev/null 2>&1 || break
      sleep 1
    done
    docker rm -f "$cli_name" >/dev/null 2>&1 || true
  fi
}
# Heartbeat for the Modal client (gpu_run.py's watcher): touched while this shell
# lives; the loop ends with it, even when the shell is SIGKILLed (no trap runs then),
# and the client then stops its app and containers within about a minute.
touch "$run/heartbeat"
( while kill -0 $$ 2>/dev/null; do touch "$run/heartbeat" 2>/dev/null; sleep 5; done ) &
trap 'stop_cli; cleanup' EXIT
trap 'exit 130' INT TERM
# The matrix's saved states (read to upload by hash; --make writes the new ones back).
states_mount=()
if [ "$fanout" = matrix ]; then
  states_mount=(-v "$repo/engine/out/scenario-matrix/kit_midsize:/run-dir/states")
fi
if [ -n "$profile_tag" ]; then
  states_mount+=(-v "$repo/out/modal-profile:/run-dir/profile")
fi
set +e
docker run --rm --name "$cli_name" \
  -v "$run:/run-dir" ${states_mount[@]+"${states_mount[@]}"} \
  -v "$here/gpu_run.py:/app/gpu_run.py:ro" \
  -v rubble-modal-config:/config:ro \
  -e MODAL_CONFIG_PATH=/config/modal.toml \
  -w /app \
  "$cli" run /app/gpu_run.py --archive /run-dir/archive.tar.gz --spec /run-dir/spec.json
cli_code=$?
set -e
code=$cli_code
if [ -f "$run/exit_code" ]; then code=$(cat "$run/exit_code"); fi
t2=$(date +%s)
if [ -n "$profile_tag" ] && [ -d "$repo/out/modal-profile/$profile_tag" ]; then
  # Source text for the hot lines from this tree, then the paths and the kernels tables.
  python3 "$here/profile_query.py" finish "$repo/out/modal-profile/$profile_tag" || true
fi
echo "gpu_run: modal $((t2 - t1)) s, total $((t2 - t0)) s, exit $code" >&2
exit "$code"
