#!/usr/bin/env bash
# World's shared tests on one platform (runner.py says what is run, skipped and reported).
#
#   tools/platform-tests/run.sh PLATFORM [runner.py's options]     (from engine/)
#
# PLATFORM: metal, vulkan, cuda, gpu (the machine's best), software, or chrome. The tests are
# the same everywhere; only RUBBLE_GPU differs. cuda builds the CUDA kernel library, which
# needs nvcc. RUBBLE_CARGO_ARGS adds to the build (a profile, a target directory).
# RUBBLE_BUILD_ONLY=DIR leaves the programs in DIR instead of running them.
# (bash 3.2, macOS's: no mapfile, no empty array under `set -u`.)
#
# chrome: the same tests in headless Chrome on this machine's GPU, a page each. It needs Chrome
# 137 or newer (or CHROME=its executable) and the wasm32-unknown-unknown target (slangc and
# wasm-pack are fetched when missing). A software renderer is refused (runner.py), and with
# `--gpu nvidia` so is every other GPU. RUBBLE_WEB_TESTS=DIR runs a build made elsewhere (a
# machine with the GPU but no Rust), --build-only makes one. RUBBLE_WEB_PROFILE=fast builds
# quicker, for work on the harness, not for times.
set -euo pipefail
cd "$(dirname "$0")/../.."
platform=${1:?a platform: metal, vulkan, cuda, gpu, software or chrome}
shift
if [[ $platform = chrome ]]; then
    web=${RUBBLE_WEB_TESTS:-${RUBBLE_WEB_TESTS_OUT:-$PWD/out/web-tests}}
    if [[ -z ${RUBBLE_WEB_TESTS:-} ]]; then
        profile=(--release)
        [[ ${RUBBLE_WEB_PROFILE:-release} = fast ]] && profile=(--profile fast --no-opt)
        TOOLS=${RUBBLE_TOOLS:-$HOME/.cache/rubble-tools}
        # shellcheck source=/dev/null
        . scripts/slangc.sh
        # shellcheck source=/dev/null
        . scripts/wasm-pack.sh
        RUBBLE_KERNELS=embed wasm-pack build crates/engine-world-web-tests "${profile[@]}" \
            --target web --no-typescript --out-dir "$web" -- --locked
    fi
    [[ ${1:-} = --build-only ]] && exit
    exec python3 tools/platform-tests/runner.py --platform chrome "$@" "$web"
fi
features=
[[ $platform = cuda ]] && features="--features engine-world/cuda,engine-gpu/cuda"
build() { # the test programs' paths, from cargo's messages
    # shellcheck disable=SC2086
    cargo test --release --no-run --message-format=json ${RUBBLE_CARGO_ARGS:-} \
        -p engine-world -p engine-gpu $features --test platforms --test device |
        python3 -c 'import json, os, sys
for line in sys.stdin:
    m = json.loads(line)
    if m.get("executable") and m.get("profile", {}).get("test"):
        print(m["executable"])
    # (CUDA: the kernels, a file beside the programs that leave this machine.)
    library = os.path.join(m.get("out_dir") or "/nonexistent", "kernels.cudalib")
    if os.path.isfile(library):
        print(library)'
}
programs=() library=
while IFS= read -r built; do
    case $built in *.cudalib) library=$built ;; *) programs+=("$built") ;; esac
done < <(build)
[[ ${#programs[@]} -eq 2 ]] || { echo "the test programs did not build" >&2; exit 1; }
if [[ -n ${RUBBLE_BUILD_ONLY:-} ]]; then
    mkdir -p "$RUBBLE_BUILD_ONLY"
    for program in "${programs[@]}"; do cp "$program" "$RUBBLE_BUILD_ONLY/$(basename "$program" | sed 's/-[0-9a-f]*$//')"; done
    [[ -z $library ]] || cp "$library" "$RUBBLE_BUILD_ONLY/kernels.cudalib"
    exit 0
fi
cd crates/engine-world
exec python3 ../../tools/platform-tests/runner.py --platform "$platform" "$@" "${programs[@]}"
