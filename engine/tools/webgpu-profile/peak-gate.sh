#!/usr/bin/env bash
# The Chrome peak gate: the PEAK GPU time of one physics step, per scenario, in WebGPU in
# Chrome, against 8 ms (120 FPS). Medians hide the spikes a player feels; this reports
# median, p90, p99, MAX, the count of steps over 8 ms, the worst step's time and phase
# split, the JS per frame, and a PASS/FAIL verdict.
#
#   tools/webgpu-profile/peak-gate.sh [--tag TAG] [--compare OLD_TAG] [SCENARIO...]
#
# From engine/. Writes <repo>/out/chrome-peak/TAG/{summary.json,table.md} (and one folder
# per scenario with the harness's summary.json, table.txt, peaklog.json). Default TAG: the
# date and time. No SCENARIO: all of them. Each scenario is one headless-Chrome job through
# gpu-run.sh (the machine's GPU lock, taken per job) with a 300 s kill timer; do not wrap this
# script in with-gpu-lock.py. Build the page wasm first (docs/profiling-webgpu.md): the
# numbers are only meaningful from the normal release build.
#
# Scenarios (page, query, car; the generated sedan `car=gen` is the benchmark car,
# AGENTS.md "The car for every vehicle benchmark"):
#   ring-sedan   brick-ring-drive.html, ring 110k + one car, sleep off. The page offers only
#                the authored sedan (or the local-only ETK): no generated sedan there.
#   ring-sedan-sleep  the same page with sleep on (its default): the product's ring row.
#   lab8-sedan   vehicle-lab mountain, 8 cars, AUTHORED sedan: the 2026-11-30 baseline row
#   lab8-gen / lab20-gen / lab32-gen   the mountain, 8 / 20 / 32 generated sedans
#   derby8-gen / derby32-gen           the lab's demolition derby (head-on, piled up)
#
# Env: WARM (seconds counted as first-load, default 8), SECS (measured after it, 20),
# BUDGET (ms, 8), EXTRA_QUERY (page options appended to every lab/derby/ring scenario's query,
# e.g. EXTRA_QUERY=levelsOnceOffsets=1; the lab's perf-flag controls mirror their URL params).
set -uo pipefail
ENGINE="$(cd "$(dirname "$0")/../.." && pwd)"
REPO="$(cd "$ENGINE/.." && pwd)"
TAG="$(date +%Y%m%d-%H%M%S)"; OLD=""
while [[ "${1:-}" == --* ]]; do
  case "$1" in
    --tag) TAG="$2"; shift 2 ;;
    --compare) OLD="$2"; shift 2 ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
done
WARM="${WARM:-8}"; SECS="${SECS:-20}"; BUDGET="${BUDGET:-8}"
OUT="$REPO/out/chrome-peak/$TAG"
if [[ -s "$HOME/.nvm/nvm.sh" ]]; then . "$HOME/.nvm/nvm.sh"; cd "$REPO" && nvm use >/dev/null; cd "$ENGINE"; fi

LAB='mode=mountain&terrain=ledges'
# name|page|query|car|note
ALL=(
  "ring-sedan|brick-ring-drive.html|car=sedan&auto=1&sleep=0&timing=step|authored sedan|ring 110k, one car; this page has no generated sedan"
  "ring-sedan-sleep|brick-ring-drive.html|car=sedan&auto=1&timing=step|authored sedan|ring 110k, one car, sleep ON: the page as it ships (ring-sedan forces every brick awake)"
  "lab8-sedan|vehicle-lab.html|$LAB&car=sedan&res=low&cars=8&timing=step|authored sedan|2026-11-30 baseline row (14.8 ms median)"
  "lab8-gen|vehicle-lab.html|$LAB&car=gen&cars=8&timing=step|generated sedan|"
  "lab20-gen|vehicle-lab.html|$LAB&car=gen&cars=20&timing=step|generated sedan|"
  "lab32-gen|vehicle-lab.html|$LAB&car=gen&cars=32&timing=step|generated sedan|the page's maximum (32 cars)"
  "derby8-gen|vehicle-lab.html|mode=derby&car=gen&derbyCars=8&timing=step|generated sedan|demolition derby"
  "derby32-gen|vehicle-lab.html|mode=derby&car=gen&derbyCars=32&timing=step|generated sedan|demolition derby, the page's maximum"
  "lab8-gen-s|vehicle-lab.html|$LAB&car=gen&cars=8&surface=1&timing=step|generated sedan|full fidelity: surface contact on (the pages ship with it off)"
  "lab20-gen-s|vehicle-lab.html|$LAB&car=gen&cars=20&surface=1&timing=step|generated sedan|full fidelity: surface contact on"
  "derby8-gen-s|vehicle-lab.html|mode=derby&car=gen&derbyCars=8&surface=1&timing=step|generated sedan|full fidelity: surface contact on, demolition derby"
)
PICK=("$@")
selected() { local n="$1"; [[ ${#PICK[@]} -eq 0 ]] && return 0; for p in "${PICK[@]}"; do [[ "$p" == "$n" ]] && return 0; done; return 1; }
for p in ${PICK[@]+"${PICK[@]}"}; do ok=0; for e in "${ALL[@]}"; do [[ "${e%%|*}" == "$p" ]] && ok=1; done; [[ $ok == 1 ]] || { echo "unknown scenario $p" >&2; exit 2; }; done

# The generated sedan, served at ./__mods/sedan_new by the harness's server.
NEED_GEN=0; for e in "${ALL[@]}"; do if selected "${e%%|*}" && [[ "$e" == *car=gen* ]]; then NEED_GEN=1; fi; done
if [[ $NEED_GEN == 1 ]]; then
  GEN="$REPO/out/gen/sedan_new"
  if [[ ! -e "$GEN/sedan/sedan.pc" ]]; then
    echo "== generating the sedan ($GEN)"
    (cd "$ENGINE" && perl -e 'alarm 1200; exec @ARGV' cargo run --release -p engine-softbody-lab --example vehicle_gen_rig -- sedan --out "$GEN" </dev/null) || { echo "could not generate the sedan" >&2; exit 1; }
  fi
  mkdir -p "$ENGINE/crates/engine-webgpu/__mods"
  [[ -e "$ENGINE/crates/engine-webgpu/__mods/sedan_new" ]] || ln -s "$GEN" "$ENGINE/crates/engine-webgpu/__mods/sedan_new"
fi

# Re-running scenarios under an existing TAG replaces only those scenarios' rows.
mkdir -p "$OUT"; touch "$OUT/.rows"
echo "peak gate $TAG -> $OUT"
for e in "${ALL[@]}"; do
  IFS='|' read -r name page query car note <<<"$e"
  selected "$name" || continue
  [[ -n "${EXTRA_QUERY:-}" ]] && query="$query&$EXTRA_QUERY"
  echo "== $name: $page?$query"
  # The job: the GPU lock (gpu-run.sh, one lock per job; its --limit starts once the lock is
  # held, so waiting behind another session's job is not charged to the job) and a 300 s
  # alarm inside it. The outer alarm only bounds a lock wait of an hour.
  perl -e 'alarm 3900; exec @ARGV' "$ENGINE/tools/webgpu-profile/gpu-run.sh" --limit 330 -- \
    perl -e 'alarm 300; exec @ARGV' node "$ENGINE/crates/engine-webgpu/profile-webgpu.mjs" \
      --name "$name" --out "$OUT/$name" --page "$page" --query "$query" --peak --warm "$WARM" --secs "$SECS" --trace 0 --limit 5 \
      </dev/null > "$OUT/$name.log" 2>&1
  rc=$?
  tail -4 "$OUT/$name.log"
  status=ok
  if [[ $rc != 0 ]]; then status="job exited $rc: $(grep -E '^(Error|time limit)|did not start' "$OUT/$name.log" | head -1 | cut -c1-200)"; fi
  grep -v "^$name	" "$OUT/.rows" > "$OUT/.rows.tmp"; mv "$OUT/.rows.tmp" "$OUT/.rows"
  printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$name" "$page" "$query" "$car" "$note" "$status" >> "$OUT/.rows"
done
# Rows in the scenario list's order.
: > "$OUT/.rows.ordered"
for e in "${ALL[@]}"; do grep "^${e%%|*}	" "$OUT/.rows" >> "$OUT/.rows.ordered"; done
mv "$OUT/.rows.ordered" "$OUT/.rows"

node -e '
const fs = require("fs");
const rows = fs.readFileSync(process.argv[1] + "/.rows", "utf8").trim().split("\n").filter(Boolean).map((l) => {
  const [name, page, query, car, note, status] = l.split("\t");
  return { name, page, query, car, note: note || undefined, status, warmS: +process.argv[2], secs: +process.argv[3] };
});
fs.writeFileSync(process.argv[1] + "/scenarios.json", JSON.stringify(rows, null, 1));
' "$OUT" "$WARM" "$SECS"
ARGS=("$OUT" --budget "$BUDGET"); [[ -n "$OLD" ]] && ARGS+=(--compare "$REPO/out/chrome-peak/$OLD")
node "$ENGINE/tools/webgpu-profile/peak-report.mjs" "${ARGS[@]}"
rc=$?
echo; echo "wrote $OUT/summary.json and table.md"
exit $rc
