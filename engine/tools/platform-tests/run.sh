#!/usr/bin/env bash
# World's shared tests on one platform (runner.py says what is run, skipped and reported).
#
#   tools/platform-tests/run.sh PLATFORM [runner.py's options]     (from engine/)
#
# PLATFORM: metal, vulkan, cuda, gpu (the machine's best) or software. The tests are the same
# program everywhere; only RUBBLE_GPU differs. cuda builds the CUDA kernel library, which
# needs nvcc. RUBBLE_CARGO_ARGS adds to the build (a profile, a target directory).
# RUBBLE_BUILD_ONLY=DIR leaves the programs in DIR instead of running them.
# (bash 3.2, macOS's: no mapfile, no empty array under `set -u`.)
set -euo pipefail
cd "$(dirname "$0")/../.."
platform=${1:?a platform: metal, vulkan, cuda, gpu or software}
shift
features=
[[ $platform = cuda ]] && features="--features engine-world/cuda,engine-gpu/cuda"
build() { # the test programs' paths, from cargo's messages
    # shellcheck disable=SC2086
    cargo test --release --no-run --message-format=json ${RUBBLE_CARGO_ARGS:-} \
        -p engine-world -p engine-gpu $features --test platforms --test device |
        python3 -c 'import json, sys
for line in sys.stdin:
    m = json.loads(line)
    if m.get("executable") and m.get("profile", {}).get("test"):
        print(m["executable"])'
}
programs=()
while IFS= read -r program; do programs+=("$program"); done < <(build)
[[ ${#programs[@]} -eq 2 ]] || { echo "the test programs did not build" >&2; exit 1; }
if [[ -n ${RUBBLE_BUILD_ONLY:-} ]]; then
    mkdir -p "$RUBBLE_BUILD_ONLY"
    for program in "${programs[@]}"; do cp "$program" "$RUBBLE_BUILD_ONLY/$(basename "$program" | sed 's/-[0-9a-f]*$//')"; done
    exit 0
fi
cd crates/engine-world
exec python3 ../../tools/platform-tests/runner.py --platform "$platform" "$@" "${programs[@]}"
