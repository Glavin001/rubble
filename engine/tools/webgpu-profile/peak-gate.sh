#!/usr/bin/env bash
# The Chrome peak gate: the PEAK GPU time of one physics step, per scenario, in WebGPU in
# Chrome, against 8 ms (120 FPS). Medians hide the spikes a player feels; this reports
# median, p90, p99, MAX, the count of steps over 8 ms, the worst step's time and phase
# split, the JS per frame, the first-load window apart (with what its worst steps paid for),
# the configuration each row really ran (read from the page's World, not from the URL) and a
# PASS/FAIL verdict.
#
# The step is timed with every picture timed too (the pages' "Time the drawing", default
# every picture). With about every other picture untimed, the lab's first steps showed 4–10 ms
# rigid spikes (docs/profiling-webgpu.md, "Every picture timed"). The report's "step against
# the drawing" table sets the steps against the pictures on the GPU clock (the window test).
#
#   tools/webgpu-profile/peak-gate.sh [--tag TAG] [--compare OLD_TAG] [--repeat N] [--warm-cache] [SCENARIO...]
#
# From engine/. Writes <repo>/out/chrome-peak/TAG/{summary.json,table.md} (and one folder
# per scenario run with the harness's summary.json, table.txt, peaklog.json). Default TAG:
# the date and time. No SCENARIO: every real-time row (the late rows `*-late` only when
# named, or with LATE=1). --repeat N runs each scenario N times (folders NAME, NAME.r2, …)
# and reports the spread of median and max. --warm-cache keeps one Chrome profile per tag
# (out/chrome-peak/TAG/.chrome-profile) so later loads hit Chrome's shader cache; the first
# run of each page is still cold. Every scenario is a headless-Chrome job; all of them run
# back to back under ONE acquisition of the machine's GPU lock (gpu-run.sh), each with its
# own kill timer (300 s, 600 s for a late row); do not wrap this script in with-gpu-lock.py.
# Build the page wasm first (docs/profiling-webgpu.md): the numbers are only meaningful from
# the normal release build.
#
# Scenarios (page, query, car; the generated sedan `car=gen` is the benchmark car,
# AGENTS.md "The car for every vehicle benchmark"):
#   ring-sedan   brick-ring-drive.html, ring 110k + one car (the authored
#                sedan), sleep off.
#   ring-sedan-sleep  the authored sedan with sleep on (the page default until 2026-12-02); the product row is ring-gen-sleep.
#   ring-gen / ring-gen-sleep  the same two rows with the generated sedan (the page's car=gen)
#   ring-etk-sleep  the ring with the community ETK K-series (needs the local __mods/etkk_tex)
#   lab8-sedan   vehicle-lab mountain, 8 cars, AUTHORED sedan: the 2026-11-30 baseline row
#   lab8-gen / lab20-gen / lab32-gen   the mountain, 8 / 20 / 32 generated sedans
#   derby8-gen / derby32-gen           the lab's demolition derby (head-on, piled up)
#   lab20-late / lab32-late  frame-locked (harness --locked FROM,TO): the 20-car mountain
#                stepped to t = 25 s and recorded to 30 s, the 32-car one to 15 → 20 s; the
#                moments a real-time window never reaches (a 28 s wall window reaches ~11 s
#                of simulated time at 20 cars). Every step timed, no first-load window.
#   ring-gen-lock  frame-locked: the ring with the generated sedan, sleep on, the scripted
#                run (record=1 implies auto=1) stepped to t = 6.5 s unrecorded and recorded to
#                12 s: the impact (step 408, t 6.8; measurements/dawn-rung.md) and the car among
#                the bricks, every step, the same steps every run (wide-floor.md). A DEFAULT
#                row: it is the ring's verdict on the impact. The unlocked ring rows count their
#                first WARM (8) s as first-load, and the scripted impact is at 6.8 s, so they
#                never judge it (they read 6.6-7.3 ms peak where the impact's steps are 8.2-10.6).
# The `*-late` rows run only when named, or with LATE=1.
#
# Env: WARM (seconds counted as first-load, default 8), SECS (measured after it, 20),
# BUDGET (ms, 8), EXTRA_QUERY (page options appended to every lab/derby/ring scenario's query,
# e.g. EXTRA_QUERY=levelsOnceOffsets=1; the lab's perf-flag controls mirror their URL params;
# EXTRA_QUERY=vehicleSleep=1 turns on the lab's "vehicle sleep" control at the engine's
# thresholds, with sleepSpeed=M/S, sleepReach=MM, sleepDwell=STEPS to change them;
# tools/vehicle-sleep/chrome-window.sh runs the rows both ways; EXTRA_QUERY=draw=0 turns
# off the lab's and the ring's "draw the picture" control: the World alone on the GPU;
# EXTRA_QUERY=drawTimer=one|off times the drawing only while no reading is out, or never),
# LOCK_WAIT (seconds the batch may wait for the GPU lock, default 3600), SITE (the page
# folder to serve, default crates/engine-webgpu: a copy of it with another build's
# generated/ measures that build while this tree rebuilds).
set -uo pipefail
# (The whole script is one block, read before it runs: editing this file while a gate is
# queued or running cannot change what that gate does next.)
{
ENGINE="$(cd "$(dirname "$0")/../.." && pwd)"
REPO="$(cd "$ENGINE/.." && pwd)"
ORIG_ARGS=("$@")
TAG="$(date +%Y%m%d-%H%M%S)"; OLD=""; REPEAT=1; WARM_CACHE=0
while [[ "${1:-}" == --* ]]; do
  case "$1" in
    --tag) TAG="$2"; shift 2 ;;
    --compare) OLD="$2"; shift 2 ;;
    --repeat) REPEAT="$2"; shift 2 ;;
    --warm-cache) WARM_CACHE=1; shift ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
done
WARM="${WARM:-8}"; SECS="${SECS:-20}"; BUDGET="${BUDGET:-8}"
SITE="${SITE:-$ENGINE/crates/engine-webgpu}"
OUT="$REPO/out/chrome-peak/$TAG"
if [[ -s "$HOME/.nvm/nvm.sh" ]]; then . "$HOME/.nvm/nvm.sh"; cd "$REPO" && nvm use >/dev/null; cd "$ENGINE"; fi

LAB='mode=mountain&terrain=ledges'
# name|page|query|car|note|locked (FROM,TO simulated seconds; empty: the page's real-time loop)
ALL=(
  "ring-sedan|brick-ring-drive.html|car=sedan&auto=1&sleep=0&timing=step|authored sedan|ring 110k, one car (the page's default car)|"
  "ring-sedan-sleep|brick-ring-drive.html|car=sedan&auto=1&timing=step|authored sedan|ring 110k, the authored sedan, sleep ON (the page default until 2026-12-02; ring-sedan forces every brick awake)|"
  "ring-gen|brick-ring-drive.html|car=gen&auto=1&sleep=0&timing=step|generated sedan|ring 110k, the generated sedan, every brick awake|"
  "ring-gen-sleep|brick-ring-drive.html|car=gen&auto=1&timing=step|generated sedan|ring 110k, the generated sedan, sleep ON|"
  "ring-etk-sleep|brick-ring-drive.html|car=etk&auto=1&timing=step|ETK K-series|ring 110k, the community ETK K-series (local __mods/etkk_tex only), sleep ON|"
  "lab8-sedan|vehicle-lab.html|$LAB&car=sedan&res=low&cars=8&timing=step|authored sedan|2026-11-30 baseline row (14.8 ms median)|"
  "lab8-gen|vehicle-lab.html|$LAB&car=gen&cars=8&timing=step|generated sedan||"
  "lab20-gen|vehicle-lab.html|$LAB&car=gen&cars=20&timing=step|generated sedan||"
  "lab32-gen|vehicle-lab.html|$LAB&car=gen&cars=32&timing=step|generated sedan|the page's maximum (32 cars)|"
  "derby8-gen|vehicle-lab.html|mode=derby&car=gen&derbyCars=8&timing=step|generated sedan|demolition derby|"
  "derby32-gen|vehicle-lab.html|mode=derby&car=gen&derbyCars=32&timing=step|generated sedan|demolition derby, the page's maximum|"
  "lab20-late|vehicle-lab.html|$LAB&car=gen&cars=20&timing=step|generated sedan|frame-locked, t = 25 to 30 s (natively 270-300 ms steps from t = 25 s)|25,30"
  "lab32-late|vehicle-lab.html|$LAB&car=gen&cars=32&timing=step|generated sedan|frame-locked, t = 15 to 20 s|15,20"
  "lab8-late|vehicle-lab.html|$LAB&car=gen&cars=8&timing=step|generated sedan|frame-locked, t = 12 to 21 s (real time: +3 ms from t 16.5, +5.5 ms from 19.5)|12,21"
  "ring-gen-lock|brick-ring-drive.html|car=gen&auto=1&timing=step|generated sedan|frame-locked ring, sleep ON, t = 6.5 to 12 s (impact at 6.8 s, then the car among the bricks)|6.5,12"
  "ring-gen-approach-lock|brick-ring-drive.html|car=gen&auto=1&timing=step|generated sedan|frame-locked ring, sleep ON, t = 0.5 to 6.5 s (the drive up to the wall, which the unlocked rows count as first load)|0.5,6.5"
)
PICK=("$@")
selected() {
  local n="$1"
  if [[ ${#PICK[@]} -eq 0 ]]; then [[ "$n" != *-late || "${LATE:-0}" == 1 ]]; return; fi
  for p in "${PICK[@]}"; do [[ "$p" == "$n" ]] && return 0; done; return 1
}
for p in ${PICK[@]+"${PICK[@]}"}; do ok=0; for e in "${ALL[@]}"; do [[ "${e%%|*}" == "$p" ]] && ok=1; done; [[ $ok == 1 ]] || { echo "unknown scenario $p" >&2; exit 2; }; done

# The generated sedan, served at ./__mods/sedan_new by the harness's server (made outside
# the GPU lock: it needs no GPU).
NEED_GEN=0; for e in "${ALL[@]}"; do if selected "${e%%|*}" && [[ "$e" == *car=gen* ]]; then NEED_GEN=1; fi; done
if [[ $NEED_GEN == 1 && -z "${RUBBLE_GATE_IN_LOCK:-}" ]]; then
  GEN="$REPO/out/gen/sedan_new"
  if [[ ! -e "$GEN/sedan/sedan.pc" ]]; then
    echo "== generating the sedan ($GEN)"
    (cd "$ENGINE" && perl -e 'alarm 1200; exec @ARGV' cargo run --release -p engine-softbody-lab --example vehicle_gen_rig -- sedan --out "$GEN" </dev/null) || { echo "could not generate the sedan" >&2; exit 1; }
  fi
  mkdir -p "$SITE/__mods"
  [[ -e "$SITE/__mods/sedan_new" ]] || ln -s "$GEN" "$SITE/__mods/sedan_new"
fi

# One GPU-lock hold per scenario (with its repeats): the script runs itself again inside
# gpu-run.sh for each scenario, so other sessions' jobs get the GPU between scenarios (a
# single hold stays near ten minutes at most). The lock's limit is that scenario's job
# timers (each job is still killed at its own); the outer alarm bounds the wait for the lock.
# The report is written once, after the last scenario.
OPTS=(--tag "$TAG"); [[ $REPEAT != 1 ]] && OPTS+=(--repeat "$REPEAT"); [[ $WARM_CACHE == 1 ]] && OPTS+=(--warm-cache)
if [[ -z "${RUBBLE_GATE_IN_LOCK:-}" ]]; then
  echo "peak gate $TAG -> $OUT (one GPU-lock hold per scenario)"
  for e in "${ALL[@]}"; do
    n="${e%%|*}"
    selected "$n" || continue
    [[ -n "${e##*|}" ]] && LIMIT=$((REPEAT * 610 + 30)) || LIMIT=$((REPEAT * 310 + 30))
    perl -e 'alarm shift; exec @ARGV' $((LIMIT + ${LOCK_WAIT:-3600})) "$ENGINE/tools/webgpu-profile/gpu-run.sh" --limit "$LIMIT" -- \
      env RUBBLE_GATE_IN_LOCK=1 RUBBLE_GATE_NO_REPORT=1 bash "$ENGINE/tools/webgpu-profile/peak-gate.sh" "${OPTS[@]}" "$n" </dev/null
  done
  RUBBLE_GATE_REPORT_ONLY=1 RUBBLE_GATE_IN_LOCK=1 bash "$ENGINE/tools/webgpu-profile/peak-gate.sh" ${ORIG_ARGS[@]+"${ORIG_ARGS[@]}"}
  exit $?
fi

# Inside the lock. Re-running scenarios under an existing TAG replaces only those rows.
mkdir -p "$OUT"; touch "$OUT/.rows"
if [[ -z "${RUBBLE_GATE_REPORT_ONLY:-}" ]]; then

# Headless browsers that are not this run's: a harness browser left behind by a killed run
# (its parent gone: ppid 1) drives the GPU outside the lock and skews every number after it.
# `stale_sweep` kills those (whole process group) and says so; `other_headless` counts the
# headless Chromes running that are not `$1`'s (another session's harness, or an orphan),
# recorded per row under "Run quality" so a contaminated row is visible.
HARNESS_DIRS='rubble-profile-chrome-|vehicle-lab-chrome-|explicit-wgsl-|/\.chrome/|\.chrome-profile'
stale_sweep() {
  ps -ax -o pid=,ppid=,pgid=,command= | awk -v re="$HARNESS_DIRS" '$2 == 1 && /--headless/ && $0 ~ re { print $1, $3 }' |
    while read -r pid pgid; do
      echo "   killed a stale harness browser (pid $pid, group $pgid, parent gone): $(ps -o command= -p "$pid" | cut -c1-160)"
      kill -9 -- "-$pgid" 2>/dev/null || kill -9 "$pid" 2>/dev/null
    done
}
other_headless() {
  # (Also native engine binaries whose parent is gone: an orphaned job outside the lock.)
  ps -ax -o pid=,ppid=,command= | awk -v mine="$1" '(/--headless/ && /--remote-debugging-port/ && !/--type=/ && index($0, mine) == 0) || ($2 == 1 && /\/target\/(release|fast|debug)\/(examples|deps)\//) { n++ } END { print n + 0 }'
}
kill_run_browser() {
  # (A browser whose node was SIGKILLed cannot be cleaned up by node: find it by its
  # profile path, unique to this run, and kill its group.)
  ps -ax -o pid=,pgid=,command= | awk -v dir="$1" 'index($0, "--user-data-dir=" dir) && !/--type=/ { print $1, $2 }' |
    while read -r pid pgid; do echo "   killed this run's leftover browser (pid $pid)"; kill -9 -- "-$pgid" 2>/dev/null || kill -9 "$pid" 2>/dev/null; done
}
stale_sweep
for e in "${ALL[@]}"; do
  IFS='|' read -r name page query car note locked <<<"$e"
  selected "$name" || continue
  [[ -n "${EXTRA_QUERY:-}" ]] && query="$query&$EXTRA_QUERY"
  for ((rep = 1; rep <= REPEAT; rep++)); do
    run="$name"; [[ $rep -gt 1 ]] && run="$name.r$rep"
    echo "== $run: $page?$query${locked:+ (frame-locked $locked)}"
    if [[ -n "$locked" ]]; then
      LIM=600; MODE=(--locked "$locked")
    else
      LIM=300; MODE=(--warm "$WARM" --secs "$SECS")
    fi
    # (Each run's Chrome profile under OUT/.chrome: a fresh one (a cold load), deleted after
    # the run, or with --warm-cache one per tag kept between runs.)
    if [[ $WARM_CACHE == 1 ]]; then PDIR="$OUT/.chrome-profile"; else PDIR="$OUT/.chrome/$run"; fi
    stale_sweep
    before=$(other_headless "$PDIR")
    perl -e 'alarm shift; exec @ARGV' "$LIM" node "$SITE/profile-webgpu.mjs" \
      --name "$run" --out "$OUT/$run" --page "$page" --query "$query" --peak "${MODE[@]}" --trace 0 --limit 11 \
      --preload "$ENGINE/tools/webgpu-profile/pipeline-log.js" --profileDir "$PDIR" \
      </dev/null > "$OUT/$run.log" 2>&1 &
    job=$!
    # (A gate killed mid-run takes its job and that job's browser with it.)
    trap 'kill -TERM "$job" 2>/dev/null; sleep 1; kill_run_browser "$PDIR"; exit 143' TERM INT HUP
    # Other headless browsers seen while the job ran (sampled every 5 s).
    seen=$before
    while kill -0 "$job" 2>/dev/null; do
      n=$(other_headless "$PDIR"); (( n > seen )) && seen=$n
      sleep 5
    done
    wait "$job"; rc=$?
    trap - TERM INT HUP
    kill_run_browser "$PDIR"
    [[ $WARM_CACHE == 1 ]] || rm -rf "$OUT/.chrome/$run"
    tail -4 "$OUT/$run.log"
    status=ok
    if [[ $rc != 0 ]]; then status="job exited $rc: $(grep -E '^(Error|time limit)|did not start' "$OUT/$run.log" | head -1 | cut -c1-200)"; fi
    others="$seen"
    grep -v "^$run	" "$OUT/.rows" > "$OUT/.rows.tmp"; mv "$OUT/.rows.tmp" "$OUT/.rows"
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$run" "$page" "$query" "$car" "$note" "$status" "$locked" "$name" "$others" >> "$OUT/.rows"
  done
done
fi
[[ -n "${RUBBLE_GATE_NO_REPORT:-}" ]] && exit 0
# Rows in the scenario list's order, repeats together.
: > "$OUT/.rows.ordered"
for e in "${ALL[@]}"; do awk -F'\t' -v n="${e%%|*}" '$8 == n || ($8 == "" && $1 == n)' "$OUT/.rows" >> "$OUT/.rows.ordered"; done
mv "$OUT/.rows.ordered" "$OUT/.rows"

node -e '
const fs = require("fs");
const rows = fs.readFileSync(process.argv[1] + "/.rows", "utf8").trim().split("\n").filter(Boolean).map((l) => {
  const [name, page, query, car, note, status, locked, scenario, others] = l.split("\t");
  return { name, scenario: scenario || name, page, query, car, note: note || undefined, status, locked: locked || null,
    otherHeadless: others === undefined || others === "" ? null : +others,
    warmS: locked ? 0 : +process.argv[2], secs: +process.argv[3] };
});
fs.writeFileSync(process.argv[1] + "/scenarios.json", JSON.stringify(rows, null, 1));
' "$OUT" "$WARM" "$SECS"
ARGS=("$OUT" --budget "$BUDGET"); [[ -n "$OLD" ]] && ARGS+=(--compare "$REPO/out/chrome-peak/$OLD")
node "$ENGINE/tools/webgpu-profile/peak-report.mjs" "${ARGS[@]}"
rc=$?
echo; echo "wrote $OUT/summary.json and table.md"
exit $rc
}
