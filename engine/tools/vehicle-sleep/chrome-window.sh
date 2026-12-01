#!/bin/sh
# Vehicle sleep in Chrome: the peak gate's lab and derby rows (generated sedan) with the
# page's "vehicle sleep" control off and on, ROUNDS rounds each side, alternating
# (engine/docs/measurements/vehicle-sleep-lab.md). From engine/, after the web build.
#
#   tools/vehicle-sleep/chrome-window.sh [SCENARIO ...]
#
# Env: ROUNDS (2), RUN_TAG (tags: RUN_TAG-off-K, RUN_TAG-on-K; default sleep; not PREFIX, which nvm reads), SLEEP_QUERY
# (the on side's page options, default vehicleSleep=1: the engine's thresholds).
cd "$(dirname "$0")/../.." || exit 1
rows="$*"; [ -z "$rows" ] && rows="lab8-gen lab20-gen lab32-gen derby8-gen derby32-gen"
prefix="${RUN_TAG:-sleep}"
k=1
while [ "$k" -le "${ROUNDS:-2}" ]; do
  # shellcheck disable=SC2086
  EXTRA_QUERY=vehicleSleep=0 bash tools/webgpu-profile/peak-gate.sh --tag "$prefix-off-$k" $rows
  # shellcheck disable=SC2086
  EXTRA_QUERY="${SLEEP_QUERY:-vehicleSleep=1}" bash tools/webgpu-profile/peak-gate.sh --tag "$prefix-on-$k" $rows
  k=$((k + 1))
done
