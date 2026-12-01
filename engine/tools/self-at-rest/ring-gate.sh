#!/bin/sh
# The Chrome peak gate on the ring page, the kept pair list off (?wideList=0) and on (the
# default), alternately, ROUNDS rounds (default 3) in one build: car-step-floor.md §8. From
# engine/, in the background: tools/self-at-rest/ring-gate.sh [SCENARIO...]
rounds="${ROUNDS:-3}"
scen="${*:-ring-sedan-sleep ring-sedan}"
stamp=$(date +%Y%m%d-%H%M)
i=1
while [ "$i" -le "$rounds" ]; do
  # shellcheck disable=SC2086
  EXTRA_QUERY=wideList=0 tools/webgpu-profile/peak-gate.sh --tag "wl-off-$stamp-$i" $scen
  # shellcheck disable=SC2086
  tools/webgpu-profile/peak-gate.sh --tag "wl-on-$stamp-$i" $scen
  i=$((i + 1))
done
echo "tags: wl-off-$stamp-N, wl-on-$stamp-N"
