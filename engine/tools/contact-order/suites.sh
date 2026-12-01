#!/usr/bin/env bash
# The GPU suites with a contact-order option on (RUBBLE_CONTACT_ORDER=ORDER at construction),
# on this Mac's GPU under one hold of the lock (scripts/gpu-lock.sh). Bit-for-bit suites are
# expected to fail where the option changes results: the log names each failure.
#
#   tools/contact-order/suites.sh ORDER [TEST ...]   (from engine/; log out/contact-order/suites_ORDER.log)
set -uo pipefail
cd "$(dirname "$0")/../.."
order="$1"
shift
tests=("$@")
[ ${#tests[@]} -gt 0 ] || tests=(explicit_contact_gpu group_split_gpu fleet_contact_gpu levels_once_offsets_gpu explicit_loop_cap)
mkdir -p out/contact-order
log="out/contact-order/suites_${order//:/_}.log"
args=()
for t in "${tests[@]}"; do args+=(--test "$t"); done
scripts/gpu-lock.sh --limit "${LIMIT:-1500}" -- env RUBBLE_CONTACT_ORDER="$order" \
  cargo test --profile fast -p engine-webgpu "${args[@]}" --no-fail-fast -- --test-threads 1 >"$log" 2>&1 </dev/null
echo "$log: exit $?"
