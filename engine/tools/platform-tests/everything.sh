#!/usr/bin/env bash
# Everything that is to hold on one platform, in one go, on this machine:
#
#   tools/platform-tests/everything.sh metal        (from engine/; also cuda, vulkan, gpu, software)
#   tools/platform-tests/everything.sh chrome       (WebGPU, on this machine's GPU)
#
# 1. World's shared tests; in Chrome also two scenes timed;
# 2. the destruction scorecard and the held-out hits, and whether they agree with the T4's
#    (docs/measurements/destruction-scorecard/platforms, stress-oracle/scripts/platform_agreement.py);
# 3. the destruction matrix, every row twice, with its GPU time;
# 4. a film's simulation, its loads, its forces and the inside of its hit (film.sh);
# 5. with BASE=REF, outside Chrome: the rigid scenes' step time and hashes against that commit, builds alternating.
#
# A part that fails does not stop the others. Results: out/platforms/PLATFORM (OUT=DIR), the
# summary last and in summary.txt. ONLY="tests scorecard matrix film rigid" picks parts. SMOKE=1: one
# test, scene and row of each, to see that every part runs.
# (bash 3.2, macOS's.)
set -uo pipefail
cd "$(dirname "$0")/../.."
platform=${1:?a platform: metal, cuda, vulkan, gpu, software or chrome}
out=${OUT:-$PWD/out/platforms/$platform}
only=${ONLY:-tests scorecard matrix film rigid}
mkdir -p "$out"
: > "$out/summary.txt"
features=gpu
[[ $platform = cuda ]] && features=cuda
export RUBBLE_GPU=$platform
TOOLS=${RUBBLE_TOOLS:-$HOME/.cache/rubble-tools}
# shellcheck source=/dev/null
. scripts/slangc.sh

tests=() scenes=() rows=() same=() held=yes
if [[ ${SMOKE:-} = 1 ]]; then
    tests=(--only '^strike_through::a_light_shot_goes_through_a_wall$')
    scenes=(--only '^plate_weight$' --sets shots)
    same=(--only '^plate_weight$')
    rows=(plate_weight.load_path)
    held=
    export GATE_SCENES="Wall Smash (2k)" STEPS=${STEPS:-30} WARM=${WARM:-5}
fi

say() { echo "$*" | tee -a "$out/summary.txt"; }
part() { # NAME LOG-LINES COMMAND...: runs it into NAME.txt, then its verdict and its last lines
    local name=$1 lines=$2 start=$SECONDS code=0
    shift 2
    echo "running: $name (its output: $out/$name.txt)"
    "$@" > "$out/$name.txt" 2>&1 || code=$?
    say ""
    say "$([[ $code = 0 ]] && echo ok || echo "FAILED ($code)"): $name, $((SECONDS - start)) s"
    grep -vE '^pass |^(warning|help)|^ *([0-9]* *\||-->|= (note|help)|(Compiling|Finished|Running|Downloaded|Downloading) )|^ *$' "$out/$name.txt" | tail -n "$lines" | sed 's/^/    /' | tee -a "$out/summary.txt"
    return "$code"
}
wants() { [[ " $only " = *" $1 "* ]]; }

say "$(git rev-parse --short HEAD) on $platform, $(date -u +%Y-%m-%dT%H:%MZ), $(uname -sm)"
if wants tests; then
    timed=()
    [[ $platform = chrome ]] && timed=(--timed "pyramid,wall")
    part world-tests 40 tools/platform-tests/run.sh "$platform" --timeout 1800 --out "$out" ${timed[@]+"${timed[@]}"} ${tests[@]+"${tests[@]}"}
fi
bench=stress-oracle/target/release/examples/stress_bench
build_bench() { (cd stress-oracle && cargo build --locked --release -p stress-rubble --features "$features" --example stress_bench); }
matrix() { tools/destruction-matrix/run.sh --on "$platform" --out "$out/matrix" "$@"; }
if [[ $platform = chrome ]]; then # (the same programs, in the page)
    bench=${RUBBLE_WEB_TESTS:-$PWD/out/web-tests}
    build_bench() { [[ -n ${RUBBLE_WEB_TESTS:-} ]] || tools/platform-tests/run.sh chrome --build-only; }
    matrix() { python3 tools/platform-tests/chrome.py --files "$out" --timeout 7200 "$bench" destruction_matrix --out matrix "$@"; }
fi
if wants scorecard || wants matrix || { wants film && [[ $platform = chrome ]]; }; then part build-tools 3 build_bench; fi
if wants scorecard; then
    part scorecard 12 python3 stress-oracle/scripts/platform_scorecard.py --platform "$platform" --out "$out/scorecard" ${scenes[@]+"${scenes[@]}"} "$bench"
    t4=docs/measurements/destruction-scorecard/platforms/t4-cuda
    part agrees-with-the-t4 45 python3 stress-oracle/scripts/platform_agreement.py --base $t4.jsonl --other "$out/scorecard/$platform.jsonl" --md "$out/agreement.md" ${same[@]+"${same[@]}"}
    [[ -z $held ]] || part agrees-with-the-t4-held-out 20 python3 stress-oracle/scripts/platform_agreement.py --base $t4-holdouts.jsonl --other "$out/scorecard/$platform-holdouts.jsonl" --md "$out/agreement-holdouts.md"
fi
wants matrix && part destruction-matrix 25 matrix ${rows[@]+"${rows[@]}"}
if wants film; then
    film() {
        local on=$platform web=
        [[ $platform = chrome ]] && on=gpu web=$bench
        cargo build --locked --release -p engine-world-lab $([[ $platform = cuda ]] && echo --features cuda) --example destruction_film || return 1
        RUBBLE_GPU=$on tools/platform-tests/film.sh target/release/examples/destruction_film "$out/film" "$web"
    }
    part film 12 film
fi
if wants rigid && [[ -n ${BASE:-} && $platform != chrome ]]; then
    rigid() {
        local base="$out/base"
        [[ -d $base ]] || GIT_LFS_SKIP_SMUDGE=1 git worktree add --detach "$base" "$BASE" || return 1
        cargo build --locked --release -p engine-world-lab --example rigid_gate || return 1
        (cd "$base/engine" && cargo build --locked --release -p engine-world-lab --example rigid_gate --target-dir "$out/base-target") || return 1
        tools/platform-tests/rigid.sh "$out/base-target/release/examples/rigid_gate" target/release/examples/rigid_gate "$out/rigid"
    }
    part rigid-against-base 15 rigid
fi
echo
echo "summary: $out/summary.txt"
grep -q '^FAILED' "$out/summary.txt" && exit 1
exit 0
