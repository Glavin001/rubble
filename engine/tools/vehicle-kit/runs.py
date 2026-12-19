#!/usr/bin/env python3
"""Several cars' crashes side by side, a few measures each (the progress of a part group).

    python3 -I tools/vehicle-kit/runs.py NAME=DIR [NAME=DIR ...]

Each DIR holds `<scenario>-<speed>.json` (`car.sh`'s folders; the last is usually the
reference, `out/kit/ref/NAME`). Prints, per crash every car has, one row a measure and one
column a car. Standard library only; converted cars' numbers stay local.
"""
import json
import os
import re
import sys

ROWS = [("pitch, peak", "car.pitch_peak_deg", 1, "deg"), ("pitch, end", "car.pitch_end_deg", 1, "deg"), ("peak deceleration", "car.com.cfc60_peak_decel_g", 1, "g"),
        ("dynamic crush", "car.com.dyn_crush", 1000, "mm"), ("time to stop", "car.com.stop_ms", 1, "ms"), ("front upper's work", "car.zone.front_upper.work_frac", 100, "%"),
        ("front lower's work", "car.zone.front_lower.work_frac", 100, "%"), ("cabin's work", "car.zone.cabin.work_frac", 100, "%"), ("roof height, peak", "car.gauge.roof_height.change_peak", 1000, "mm"),
        ("cabin width, peak", "car.gauge.cabin_width.change_peak", 1000, "mm"), ("left door opening, peak", "car.gauge.door_left.change_peak", 1000, "mm"), ("energy created", "all.energy_gain_frac", 100, "%")]


def main():
    cars = [a.split("=", 1) for a in sys.argv[1:]]
    files = [{f for f in os.listdir(d) if re.fullmatch(r"S\d+-\d+\.json", f)} for _, d in cars]
    for f in sorted(set.intersection(*files)):
        m = [json.load(open(os.path.join(d, f)))["metrics"] for _, d in cars]
        print(f"## {f[:-5]}\n\n| measure | " + " | ".join(n for n, _ in cars) + " | |\n|---|" + "---:|" * len(cars) + "---|")
        for label, k, scale, unit in ROWS:
            print(f"| {label} | " + " | ".join(f"{x[k] * scale:.3g}" if k in x else "-" for x in m) + f" | {unit} |")
        print()


if __name__ == "__main__":
    main()
