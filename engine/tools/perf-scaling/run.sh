#!/bin/sh
# How Rubble's cost scales, and where each step's time goes, in one command (from engine/):
#
#   tools/perf-scaling/run.sh [--tag TAG] [--compare OLD_TAG] [SWEEP ...]
#
# SWEEPs (default: all of them, about 4 minutes on an M3 Max):
#   rigid     more bodies: 11 rigid scenes from 1k to 110k bodies, native Metal, each step
#             split into its phases and every dispatch replayed alone (metal_profile)
#   settle    the same scene over time: Box Pile 32k collapsing (more contacts, same awake
#             bodies) and Brick Ring 28k settling (fewer awake bodies, same contacts)
#   cars      the bare vehicle fleet apart, 1 to 256 cars (native Metal, surface contact off)
#   vehicles  full fidelity (surface contact on, wgpu on Metal): the scenario matrix's rows
#             apart1-32, clash2-32 (head-on pairs mid-crush) and pile2-32, each frame split
#             by dispatch kind (PROFILE_SPLIT=1). Missing saved states are made first.
#
# Writes out/perf-scaling/TAG/ at the repository root (TAG defaults to the date and commit):
#   insights.md   the findings, ranked, with the frame budget at 60 and 120 Hz
#   report.html   the charts (report.png beside it when a Chrome is found)
#   data.json     every number the report uses; metal/ and vehicles.log the raw runs
# --compare OLD_TAG adds a before-and-after table against out/perf-scaling/OLD_TAG.
# Re-run the report alone: python3 tools/perf-scaling/analyze.py out/perf-scaling/TAG
#
# Every GPU job takes the machine's GPU lock itself (gpu-safe-runs) and is killed after
# 150 to 300 s. A scene that fails (an overflow, an unsupported shape) is recorded in
# failures.txt and reported; the sweep goes on. Needs macOS (native Metal).
# The skill: .cursor/skills/analyzing-performance-scaling/SKILL.md.

here="$(cd "$(dirname "$0")" && pwd)"
engine="$(cd "$here/../.." && pwd)"
repo="$(cd "$engine/.." && pwd)"
cd "$engine" || exit 1

tag="$(date +%Y-%m-%d)-$(git rev-parse --short HEAD 2>/dev/null || echo local)"
compare=""
sweeps=""
while [ $# -gt 0 ]; do
    case "$1" in
        --tag) tag="$2"; shift 2 ;;
        --compare) compare="$2"; shift 2 ;;
        -h|--help) sed -n 2,28p "$0"; exit 0 ;;
        rigid|settle|cars|vehicles) sweeps="$sweeps $1"; shift ;;
        all) sweeps="rigid settle cars vehicles"; shift ;;
        *) echo "unknown argument $1 (see --help)" >&2; exit 2 ;;
    esac
done
[ -n "$sweeps" ] || sweeps="rigid settle cars vehicles"
[ "$(uname)" = Darwin ] || { echo "perf-scaling needs macOS (native Metal)" >&2; exit 1; }

out="$repo/out/perf-scaling/$tag"
mkdir -p "$out/metal"
: > "$out/failures.txt"
log="$out/run.log"
echo "perf-scaling $tag: $sweeps -> $out" | tee "$log"

# One bounded job; its last error line goes to failures.txt.
job() { # job LIMIT_S LABEL CMD...
    limit="$1"; label="$2"; shift 2
    tmp="$out/.job.log"
    perl -e "alarm $limit; exec @ARGV" "$@" </dev/null >"$tmp" 2>&1
    rc=$?
    cat "$tmp" >>"$log"
    [ -n "${KEEP:-}" ] && cat "$tmp" >>"$KEEP"
    if [ $rc -ne 0 ]; then
        why="$(grep -E 'rror|panicked|overflow|sleeps' "$tmp" | tail -1)"
        [ -n "$why" ] || why="exit $rc"
        [ $rc -eq 142 ] && why="killed after ${limit} s"
        echo "$label: $why" | tee -a "$out/failures.txt"
    fi
    rm -f "$tmp"
    return $rc
}

cargo build -q --release -p engine-scenes --bin metal_profile 2>&1 | grep -E "^error" -A8
profile() { # profile SUBDIR LABEL metal_profile-args...
    sub="$1"; label="$2"; shift 2
    LIMIT=140 job 150 "$label" scripts/metal-profile.sh --out "$out/metal/$sub" \
        --steps 30 --reps 3 --split 3 "$@"
}

for s in $sweeps; do
    t0=$(date +%s)
    case "$s" in
    rigid)
        for scene in "Sphere Pile (1k)" "Box Pile (4k)" "Brick Ring (9k)" "10k Grid" \
            "Sphere Pile (10k)" "Brick Walls (27k)" "Brick Ring (28k)" "Box Pile (32k)" \
            "100k Grid" "Brick Ring (110k)"; do
            profile rigid "rigid $scene" --scene "rigid:$scene"
        done
        # Every column sleeps within 60 steps: measure it while it is awake.
        profile rigid "rigid Box Columns (100k)" --warm 3 --scene "rigid:Box Columns (100k)" ;;
    settle)
        for w in 2 30 90 200 400 800; do
            for scene in "Box Pile (32k)" "Brick Ring (28k)"; do
                profile "settle-w$w" "settle $scene step $w" --warm "$w" --steps 20 \
                    --scene "rigid:$scene"
            done
        done ;;
    cars)
        for n in 1 2 4 8 16 32 64 128 256; do
            profile cars "cars $n" --scene "cars:$n"
        done ;;
    vehicles)
        rows="apart1 apart2 apart4 apart8 apart16 apart32 clash2 clash4 clash8 clash16 clash32 pile2 pile8 pile32"
        if [ ! -d out/gen/sedan_new ]; then
            job 300 "vehicles: generate the sedan" cargo run -q --release -p engine-softbody-lab \
                --example vehicle_gen_rig -- sedan --out "$engine/out/gen/sedan_new"
        fi
        missing=""
        for r in $rows; do [ -f "out/scenario-matrix/$r.fx" ] || missing="$missing $r"; done
        # (Saving a state takes 3 to 40 s; a few at a time under the job limit.)
        set -- $missing
        while [ $# -gt 0 ]; do
            batch="$1 ${2:-} ${3:-} ${4:-}"
            job 300 "vehicles: make $batch" tools/scenario-matrix/run.sh --make $batch
            shift $(( $# < 4 ? $# : 4 ))
        done
        : >"$out/vehicles.log"
        for batch in "apart1 apart2 apart4 apart8 apart16 apart32" \
            "clash2 clash4 clash8 clash16 clash32" "pile2 pile8 pile32"; do
            KEEP="$out/vehicles.log" PROFILE_SPLIT=1 job 300 "vehicles $batch" \
                tools/scenario-matrix/run.sh perf=0 $batch
        done ;;
    esac
    echo "== $s: $(( $(date +%s) - t0 )) s" | tee -a "$log"
done

set --
[ -n "$compare" ] && set -- --compare "$repo/out/perf-scaling/$compare"
python3 "$here/analyze.py" "$out" "$@"
