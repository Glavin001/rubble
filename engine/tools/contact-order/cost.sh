#!/usr/bin/env bash
# Each contact-order option's cost on CUDA (Modal), against today's levels on the levels-once
# path (AB_PERF_BOTH: PERF_LEVELS_ONCE with PERF_LEVELS_ONCE_OFFSETS, both halves), the frame
# by kernel (PROFILE_SPLIT=1). Results differ by design, so every row prints "NO" in the
# bit-for-bit column: the timing is what this measures.
#
#   tools/contact-order/cost.sh TAG ORDER [ROW ...]     (from engine/; log out/contact-order/cost_TAG.log)
set -euo pipefail
cd "$(dirname "$0")/../.."
tag="$1" order="$2"
shift 2
mkdir -p out/contact-order
AB_PERF_BOTH=268435460 PROFILE_SPLIT=1 ENGINE_CUDA_FMAD=0 RETRIES=0 MODAL_OPTS="${MODAL_OPTS:---pack 1}" \
  perl -e 'alarm 2400; exec @ARGV' tools/scenario-matrix/run.sh --cuda "order=$order" "$@" \
  >"out/contact-order/cost_$tag.log" 2>&1 </dev/null || true
echo "out/contact-order/cost_$tag.log"
