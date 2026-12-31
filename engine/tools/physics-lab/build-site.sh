#!/usr/bin/env bash
# Publish the same self-contained replay as a local recording. Never depend
# on engine/out or publish the duplicate JSON used by offline analysis.
set -euo pipefail
out="${1:?usage: build-site.sh SITE_DIRECTORY}"
mkdir -p "$out/physics-lab"
dest="$(cd "$out/physics-lab" && pwd)"
cd "$(dirname "$0")/../.."

# The recorder writes its files even on a failed check for local diagnosis.
# Stage in a fresh directory so a failure or a renamed test can't ship a
# failing recording or reuse an earlier successful one.
stage="$(mktemp -d)"
trap 'rm -rf "$stage"' EXIT
unset RUBBLE_LAB_PROBE_TIP_G RUBBLE_LAB_FAST_RIM
# The same packages and profile as build-web.sh's host tools, which build this test: cargo
# then runs that build instead of making its own. Only engine-softbody-authoring has it.
RUBBLE_LAB_OUT="$stage" cargo test --locked --profile fast \
  -p engine-softbody-lab -p engine-softbody-authoring --test host physics_lab::bench::
test -s "$stage/index.html"
python3 -B tools/acceptance/replay.py "$stage/specimens.json"
cp "$stage/index.html" "$dest/index.html"
