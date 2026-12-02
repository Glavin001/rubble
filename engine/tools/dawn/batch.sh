#!/usr/bin/env bash
# Several Dawn runs at once, each in its own Modal container, each capped:
#   engine/tools/dawn/batch.sh BUNDLE RUNS_FILE [SUFFIX]
# (SUFFIX is appended to every TAG: the same runs on another bundle.)
# RUNS_FILE: one run a line, `TAG world_ab.mjs args...` (shell quoting, so JSON goes in
# single quotes); `#` lines are skipped. Each run's log is engine/out/logs/TAG.log and its
# RESULT engine/out/dawn/TAG.json. DAWN_CAP (default 590 s) caps each run, under an outer
# alarm of 660 s; --max-compile-s 60 is added unless the line sets it (timing runs never
# fill a cache). Waits for every run (wait on these PIDs only).
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
engine="$(cd "$here/../.." && pwd)"
bundle="$1" file="$2" suffix="${3:-}"
mkdir -p "$engine/out/logs"
pids=()
while IFS= read -r line; do
  [[ -z "$line" || "$line" == \#* ]] && continue
  eval "set -- $line"
  tag="$1$suffix"; shift
  extra=(); [[ " $* " == *" --max-compile-s "* ]] || extra=(--max-compile-s 60)
  ( cd "$engine" && DAWN_CAP="${DAWN_CAP:-590}" perl -e 'alarm 660; exec @ARGV' \
      "$here/run.sh" --bundle "$bundle" --tag "$tag" -- "$@" "${extra[@]}" </dev/null >"out/logs/$tag.log" 2>&1
    echo "exit $?" >>"out/logs/$tag.log" ) &
  pids+=($!)
  echo "batch: $tag (pid $!)"
done <"$file"
for p in "${pids[@]}"; do wait "$p"; done
echo "batch: done"
