#!/usr/bin/env bash
# The pages' kernel warm-up changes when pipelines are compiled, never the results: this
# runs the vehicle lab frame-locked (each step's readback awaited, so the run does not
# depend on the GPU's speed) with the warm-up on, off, and off again, saves the vehicles'
# state at the same simulated times (vehicle-lab-record.mjs --probe --locked --ab 0
# --abSaveAll), and compares the saved states byte for byte.
#
#   tools/webgpu-profile/warmup-bitcmp.sh [OUT_DIR] [QUERY]
#
# From engine/. Default QUERY: the 8-car mountain with the Vehicle Kit midsize sedan, the pages'
# default arithmetic (bitExact=0), states at t = 2, 4, 6 s. SITE (default
# crates/engine-webgpu) picks the page folder. One GPU-lock acquisition for all three
# runs, each with a 300 s kill timer.
set -uo pipefail
ENGINE="$(cd "$(dirname "$0")/../.." && pwd)"
REPO="$(cd "$ENGINE/.." && pwd)"
OUT="${1:-$REPO/out/warmup-bitcmp}"
QUERY="${2:-mode=mountain&terrain=ledges&car=kit_midsize&cars=8&bitExact=0}"
SITE="${SITE:-$ENGINE/crates/engine-webgpu}"
EVERY="${EVERY:-2}"; UNTIL="${UNTIL:-6}"
if [[ -z "${RUBBLE_BITCMP_IN_LOCK:-}" ]]; then
  if [[ -s "$HOME/.nvm/nvm.sh" ]]; then . "$HOME/.nvm/nvm.sh"; cd "$REPO" && nvm use >/dev/null; fi
  mkdir -p "$OUT"
  exec perl -e 'alarm 4600; exec @ARGV' "$ENGINE/tools/webgpu-profile/gpu-run.sh" --limit 960 -- \
    env RUBBLE_BITCMP_IN_LOCK=1 bash "$ENGINE/tools/webgpu-profile/warmup-bitcmp.sh" "$OUT" "$QUERY" </dev/null
fi
for side in on off off2; do
  q="$QUERY"; [[ $side != on ]] && q="$QUERY&warmup=0"
  echo "== warm-up $side: $q"
  perl -e 'alarm 300; exec @ARGV' node "$SITE/vehicle-lab-record.mjs" --probe --locked --ab 0 --abSaveAll "_$side" \
    --abEvery "$EVERY" --abUntil "$UNTIL" --abOut "$OUT" --limit 6 "lab:$q" </dev/null 2>&1 | tail -6
done
fail=0
for f in "$OUT"/*_on.fx; do
  for other in off off2; do
    g="${f%_on.fx}_$other.fx"
    if [[ ! -e "$g" ]]; then echo "missing $g"; fail=1; continue; fi
    if cmp -s "$f" "$g"; then echo "bit for bit: $(basename "$f") = $(basename "$g") ($(wc -c < "$f") bytes)"; else echo "DIFFER: $(basename "$f") vs $(basename "$g")"; fail=1; fi
  done
done
exit $fail
