#!/usr/bin/env bash
# The rigid scenes of two builds of `rigid_gate` on this machine's GPU: the same bits, and the
# time a step.
#
#   RUBBLE_GPU=metal tools/platform-tests/rigid.sh BASE_BIN HEAD_BIN OUT
#
# The hashes are of every body after 1, 60 and more steps, sleep off; the times are the median
# of three runs each, builds alternating (a run is itself a median of STEPS steps).
# (bash 3.2, macOS's.)
set -euo pipefail
base=${1:?BASE_BIN} head=${2:?HEAD_BIN} out=${3:?OUT}
mkdir -p "$out"
export GATE_SLEEP=off
for b in base head; do
    GATE_MODE=hash "${!b}" | grep ^hash > "$out/hash-$b.txt"
done
for k in 1 2 3; do
    for b in base head; do
        GATE_MODE=time "${!b}" | grep ^time > "$out/time-$b-$k.txt"
    done
done
python3 - "$out" <<'PY'
import re, statistics as st, sys
out = sys.argv[1]
def hashes(b):
    return {l.split("\t")[1]: l.rstrip("\n").split("\t")[6:] for l in open(f"{out}/hash-{b}.txt")}
def times(b):
    d = {}
    for k in (1, 2, 3):
        for l in open(f"{out}/time-{b}-{k}.txt"):
            d.setdefault(l.split("\t")[1], []).append(float(re.search(r"median_ms=([\d.]+)", l)[1]))
    return d
h, t = (hashes("base"), hashes("head")), (times("base"), times("head"))
for s in h[0]:
    apart = next((a.split(":")[0] for a, b in zip(h[0][s], h[1].get(s, [])) if a != b), None)
    a, b = st.median(t[0][s]), st.median(t[1][s])
    print(f"{s:20} {'same bits' if apart is None and s in h[1] else f'apart from step {apart}':22} {a:8.3f} -> {b:8.3f} ms a step ({100 * (b / a - 1):+.1f} %)")
PY
