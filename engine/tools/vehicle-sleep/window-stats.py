#!/usr/bin/env python3
"""Vehicle sleep window statistics from vehicle_lab's --gpu-csv files
(engine/docs/measurements/vehicle-sleep-lab.md).

    window-stats.py FILE.csv ...

Per file: the cars asleep at t 4, 8, 12, 16, 20, 24, 28 s; the vehicles' GPU ms a step
(frame + coupling passes) and the whole step's span over the gate's measured window
(t >= WARM, default 8 s): median, p99, max, and the share of steps at most BUDGET ms (8).
"""
import csv
import os
import sys

WARM = float(os.environ.get("WARM", 8))
BUDGET = float(os.environ.get("BUDGET", 8))


def q(v, p):
    return v[round((len(v) - 1) * p)] if v else float("nan")


print(f"{'file':<28} {'asleep at t 4/8/12/16/20/24/28':<32} {'vehicles med/p99/max':<24} {'span med/p99/max':<24} {'<=8ms':>6}")
for path in sys.argv[1:]:
    rows = list(csv.DictReader(open(path)))
    if not rows:
        continue
    asleep = []
    for t in (4, 8, 12, 16, 20, 24, 28):
        r = [x for x in rows if float(x["t"]) <= t]
        asleep.append(r[-1].get("asleep", "?") if r else "-")
    w = [x for x in rows if float(x["t"]) >= WARM]
    veh = sorted(float(x["vehicles_ms"]) for x in w)
    span = sorted(float(x["span_ms"]) for x in w)
    under = sum(1 for s in span if s <= BUDGET) / max(len(span), 1)
    name = os.path.basename(path)[:-4]
    print(f"{name:<28} {'/'.join(asleep):<32} "
          f"{q(veh, .5):6.2f}/{q(veh, .99):6.2f}/{veh[-1]:7.2f}   "
          f"{q(span, .5):6.2f}/{q(span, .99):6.2f}/{span[-1]:7.2f}   {100 * under:5.1f}%")
