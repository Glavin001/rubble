#!/usr/bin/env bash
# World's shared tests (tools/platform-tests) on a Modal NVIDIA GPU: built here, run in one
# container. A run that does not get that GPU stops before the first test.
#
#   engine/tools/modal/platform_tests.sh cuda|chrome [--on T4] [--cap SECS] [runner.py's options]
#
# cuda: through CUDA. Needs Linux with slangc and nvcc (tools/cuda/install_linux_toolchain.sh)
#   or, elsewhere, Docker (tools/cuda's image).
# chrome: in headless Chrome's WebGPU. README.md, "Chrome WebGPU": what this needs of Modal.
# --on: the GPU (default T4). --cap: the container is killed after this long (default 1800 s
# for cuda, 600 s for chrome). runner.py's: --only REGEX, --jobs N, --timed SCENES (chrome).
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
engine="$(cd "$here/../.." && pwd)"
platform=${1:?cuda or chrome}
shift
cd "$engine"
built_at=$engine
case $platform in
chrome) env -u RUBBLE_WEB_TESTS tools/platform-tests/run.sh chrome --build-only ;;
cuda)
    # Device code for the T4, or for every GPU Modal has from Ada on.
    sass=75
    case " $* " in *" --on "*) case " $* " in *" --on T4 "*) ;; *) sass=89 ;; esac ;; esac
    export ENGINE_CUDA_REQUIRE_PTX=1 ENGINE_CUDA_SASS="${ENGINE_CUDA_SASS:-$sass}"
    if command -v "${NVCC:-nvcc}" >/dev/null 2>&1; then
        RUBBLE_BUILD_ONLY="$engine/out/cuda-tests" tools/platform-tests/run.sh cuda
    else
        image=rubble-cuda-build:slang-2026.19-cuda-12.8
        docker image inspect "$image" >/dev/null 2>&1 || docker build --platform linux/amd64 -q -t "$image" tools/cuda >/dev/null
        docker run --rm --platform linux/amd64 -v "$engine/..:/repo" -w /repo/engine \
            -v rubble-cuda-cargo:/cache/cargo -v rubble-platform-tests-target:/cache/target -v rubble-cuda-kernels:/cache/kernels \
            -e CARGO_HOME=/cache/cargo -e CARGO_TARGET_DIR=/cache/target -e ENGINE_CUDA_FATBIN_CACHE=/cache/kernels/fatbins \
            -e ENGINE_CUDA_REQUIRE_PTX -e ENGINE_CUDA_SASS -e RUBBLE_BUILD_ONLY=/repo/engine/out/cuda-tests \
            "$image" bash tools/platform-tests/run.sh cuda
        built_at=/repo/engine
    fi ;;
*)
    echo "platform_tests: cuda or chrome, not $platform" >&2
    exit 2 ;;
esac
cd ..
modal=engine/tools/modal/modal.sh
command -v modal >/dev/null 2>&1 && modal=modal
exec $modal run engine/tools/modal/platform_tests.py "$platform" "$built_at" "$@"
