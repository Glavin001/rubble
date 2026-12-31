#!/usr/bin/env bash
# Everything that is to hold on one platform, in one go, on this machine:
#
#   tools/platform-tests/everything.sh metal        (from engine/; also cuda, vulkan, gpu, software)
#
# 1. World's shared tests; on metal in Chrome too, with two scenes timed;
# 2. the destruction scorecard and the held-out hits, and whether they agree with the T4's
#    (docs/measurements/destruction-scorecard/platforms, stress-oracle/scripts/platform_agreement.py);
# 3. the destruction matrix, every row twice, with its GPU time;
# 4. with BASE=REF: the rigid scenes' step time and hashes against that commit, builds alternating.
#
# A part that fails does not stop the others. Results: out/platforms/PLATFORM (OUT=DIR), the
# summary last and in summary.txt. ONLY="tests scorecard matrix rigid" picks parts. SMOKE=1: one
# test, scene and row of each, to see that every part runs.
# (bash 3.2, macOS's.)
set -uo pipefail
cd "$(dirname "$0")/../.."
platform=${1:?a platform: metal, cuda, vulkan, gpu or software}
out=${OUT:-$PWD/out/platforms/$platform}
only=${ONLY:-tests scorecard matrix rigid}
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
    part world-tests 40 tools/platform-tests/run.sh "$platform" --timeout 1800 --out "$out" ${tests[@]+"${tests[@]}"}
    [[ $platform = metal ]] && part chrome-tests 40 tools/platform-tests/run.sh chrome --timeout 1800 --out "$out" --timed pyramid,wall ${tests[@]+"${tests[@]}"}
fi
bench() { (cd stress-oracle && cargo build --locked --release -p stress-rubble --features "$features" --example stress_bench); }
if wants scorecard && part build-bench 3 bench; then
    part scorecard 12 python3 stress-oracle/scripts/platform_scorecard.py --platform "$platform" --out "$out/scorecard" ${scenes[@]+"${scenes[@]}"} stress-oracle/target/release/examples/stress_bench
    t4=docs/measurements/destruction-scorecard/platforms/t4-cuda
    part agrees-with-the-t4 45 python3 stress-oracle/scripts/platform_agreement.py --base $t4.jsonl --other "$out/scorecard/$platform.jsonl" --md "$out/agreement.md" ${same[@]+"${same[@]}"}
    [[ -z $held ]] || part agrees-with-the-t4-held-out 20 python3 stress-oracle/scripts/platform_agreement.py --base $t4-holdouts.jsonl --other "$out/scorecard/$platform-holdouts.jsonl" --md "$out/agreement-holdouts.md"
fi
wants matrix && part destruction-matrix 25 tools/destruction-matrix/run.sh --on "$platform" --out "$out/matrix" ${rows[@]+"${rows[@]}"}
if wants rigid && [[ -n ${BASE:-} ]]; then
    rigid() {
        local base="$out/base" k b
        [[ -d $base ]] || GIT_LFS_SKIP_SMUDGE=1 git worktree add --detach "$base" "$BASE" || return 1
        cargo build --locked --release -p engine-world-lab --example rigid_gate || return 1
        (cd "$base/engine" && cargo build --locked --release -p engine-world-lab --example rigid_gate --target-dir "$out/base-target") || return 1
        for b in base head; do
            local bin=target/release/examples/rigid_gate
            [[ $b = base ]] && bin="$out/base-target/release/examples/rigid_gate"
            GATE_MODE=hash GATE_SLEEP=off "$bin" | grep ^hash > "$out/hash-$b.txt"
        done
        for k in 1 2 3; do
            "$out/base-target/release/examples/rigid_gate" | grep ^time > "$out/time-base-$k.txt"
            target/release/examples/rigid_gate | grep ^time > "$out/time-head-$k.txt"
        done
        python3 - "$out" <<'PY'
import re, statistics as st, sys
out = sys.argv[1]
def hashes(b):
    return {l.split("\t")[1]: l.rstrip("\n").split("\t")[6:] for l in open(f"{out}/hash-{b}.txt")}
def times(b):
    d = {}
    for k in (1, 2, 3):
        for l in open(f"{out}/time-{b}-{k}.txt"):
            d.setdefault(l.split("\t")[1], []).append(float(re.search(r"median_ms=([\d.]+)", l)[1]))
    return d
h, t = (hashes("base"), hashes("head")), (times("base"), times("head"))
for s in h[0]:
    apart = next((a.split(":")[0] for a, b in zip(h[0][s], h[1].get(s, [])) if a != b), None)
    a, b = st.median(t[0][s]), st.median(t[1][s])
    print(f"{s:20} {'same bits' if apart is None and s in h[1] else f'apart from step {apart}':22} {a:8.3f} -> {b:8.3f} ms a step ({100 * (b / a - 1):+.1f} %)")
PY
    }
    export GATE_MODE=time GATE_SLEEP=off
    part rigid-against-base 15 rigid
fi
echo
echo "summary: $out/summary.txt"
grep -q '^FAILED' "$out/summary.txt" && exit 1
exit 0
