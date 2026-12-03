#!/usr/bin/env python3
"""A car's crashes beside a reference car's, measure by measure (the table `car.sh` prints).

    python3 -I tools/vehicle-kit/car_table.py CAR_DIR [REF_DIR]
    python3 -I tools/vehicle-kit/car_table.py --spread DIR DIR ...   (`floors.sh`: one car meshed several ways)

CAR_DIR holds `car/coarse.json`, `convert.log` and one `<scenario>-<speed>.json` per crash
(`crash_ref --json`); REF_DIR the same crash files of the reference car. Prints markdown: the
car's size (nodes, beams), what its reduction reported (parked drift, rulebook rules not
met), and per crash each measure of ROWS as car, reference, difference, bar, verdict; then
the ten measures that differ most of all the report's, so a difference no row names still
shows. The bars are the twin table's (docs/vehicle-kit.md); a bar is never tighter than the
noise floor `floors.sh` measured. Standard library only.
"""
import json
import math
import os
import re
import sys

# (label, metric key, how: "rel" fraction of the reference | "abs" in the metric's unit, bar, unit scale, unit)
ROWS = [
    ("peak deceleration", "car.com.cfc60_peak_decel_g", "rel", 0.15, 1, "g"),
    ("dynamic crush", "car.com.dyn_crush", "rel", 0.10, 1000, "mm"),
    ("time to stop", "car.com.stop_ms", "abs", 10, 1, "ms"),
    ("restitution", "car.com.restitution", "abs", 0.05, 1, ""),
    # (the crash suite's own invariant: the total energy's largest rise, at most 0.1 % of the kinetic energy at the start)
    ("energy created", "all.energy_gain_frac", "zero", 1e-3, 100, "%"),
    ("front structure's share of the work", "car.zone.front.work_frac", "abs", 0.08, 100, "%"),
    ("cabin's share of the work", "car.zone.cabin.work_frac", "abs", 0.08, 100, "%"),
    ("rear's share of the work", "car.zone.rear.work_frac", "abs", 0.08, 100, "%"),
    ("front beams bent", "car.zone.front.bent_frac", "abs", 0.10, 100, "%"),
    ("cabin beams bent", "car.zone.cabin.bent_frac", "abs", 0.05, 100, "%"),
    ("left door opening, peak", "car.gauge.door_left.change_peak", "abs", 0.015, 1000, "mm"),
    ("left door opening, residual", "car.gauge.door_left.change_residual", "abs", 0.015, 1000, "mm"),
    ("right door opening, peak", "car.gauge.door_right.change_peak", "abs", 0.015, 1000, "mm"),
    ("right door opening, residual", "car.gauge.door_right.change_residual", "abs", 0.015, 1000, "mm"),
    ("roof height, peak", "car.gauge.roof_height.change_peak", "abs", 0.010, 1000, "mm"),
    ("cabin width, peak", "car.gauge.cabin_width.change_peak", "abs", 0.020, 1000, "mm"),
    ("wheelbase left, peak", "car.gauge.wheelbase_left.change_peak", "abs", 0.020, 1000, "mm"),
]
PULSE_BAR = 0.10  # RMS difference of the cabin's velocity, as a fraction of the impact speed


def crashes(d):
    out = {}
    for f in sorted(os.listdir(d)):
        m = re.fullmatch(r"(S\d+)-(\d+)\.json", f)
        if m:
            try:
                out[(m.group(1), int(m.group(2)))] = json.load(open(os.path.join(d, f)))
            except ValueError:
                out[(m.group(1), int(m.group(2)))] = None
    return out


def pulse(a, b):
    """RMS difference of the two cabins' speed along the impact, over the time both ran, as a
    fraction of the impact speed; and the time (ms) the curves first part by a tenth of it."""
    def curve(j):
        s = j["series"]
        r = s["bodies"][0]["reference"]
        return s["t_ms"], [math.hypot(x, y) for x, y in zip(r["vx"], r["vy"])]
    (ta, va), (tb, vb) = curve(a), curve(b)
    v0 = max(va[0], vb[0], 1e-9)
    at = dict(zip([round(t) for t in tb], vb))
    pairs = [(t, v, at[round(t)]) for t, v in zip(ta, va) if round(t) in at and t >= 0]
    if not pairs:
        return None, None
    rms = math.sqrt(sum((v - w) ** 2 for _, v, w in pairs) / len(pairs)) / v0
    part = next((t for t, v, w in pairs if abs(v - w) > 0.1 * v0), None)
    return rms, part


def verdict(how, bar, c, r):
    if how == "zero":
        return abs(c) <= bar, c
    diff = c - r
    if how == "rel":
        return abs(diff) <= bar * max(abs(r), 1e-9), diff
    return abs(diff) <= bar, diff


def metric(j, key):
    v = (j or {}).get("metrics", {}).get(key)
    return v if isinstance(v, (int, float)) else None


def spread(dirs):
    """per crash and measure: each mesh's value, least, most and the spread (most - least)"""
    runs = [(os.path.basename(d.rstrip("/")), crashes(d)) for d in dirs]
    keys = sorted({k for _, cs in runs for k in cs})
    print("# meshing noise floor: " + ", ".join(n for n, _ in runs) + "\n")
    for k in keys:
        print(f"## {k[0]} at {k[1]} km/h\n\n| measure | " + " | ".join(n for n, _ in runs) + " | spread |\n|---|" + "---|" * (len(runs) + 1))
        for label, key, how, bar, scale, unit in ROWS:
            vs = [metric(cs[k], key) if cs.get(k) else None for _, cs in runs]
            have = [v * scale for v in vs if v is not None]
            cells = " | ".join("" if v is None else f"{v * scale:.4g}" for v in vs)
            print(f"| {label} | {cells} | {max(have) - min(have):.3g} {unit} |" if have else f"| {label} | {cells} | |")
        print()


def main():
    if sys.argv[1] == "--spread":
        return spread(sys.argv[2:])
    d = sys.argv[1]
    ref = sys.argv[2] if len(sys.argv) > 2 else None
    print(f"# {d}\n")
    try:
        c = json.load(open(os.path.join(d, "car", "coarse.json")))
        print(f"- nodes {len(c.get('nodes', []))}, beams {len(c.get('beams', []))}, triangles {len(c.get('triangles', c.get('tris', [])))}")
    except (OSError, ValueError) as e:
        print(f"- no reduced car ({e})")
    try:
        log = open(os.path.join(d, "convert.log"), errors="replace").read()
        for line in log.splitlines():
            if "parked" in line or "rules not met" in line or line.startswith(("error", "Error")):
                print("- " + line.strip()[:200])
        tail = log.split("band rules not met", 1)
        if len(tail) > 1:
            for line in tail[1].splitlines()[1:8]:
                print("  - " + line.strip()[:160])
    except OSError:
        pass
    mine, theirs = crashes(d), crashes(ref) if ref else {}
    passed = total = 0
    for key in sorted(mine):
        a, b = mine[key], theirs.get(key)
        print(f"\n## {key[0]} at {key[1]} km/h\n")
        if a is None:
            print("the crash did not finish (see its .err file)")
            continue
        m = a["metrics"]
        if b is None:
            print("| measure | car |\n|---|---|")
            for label, k, how, bar, scale, unit in ROWS:
                if k in m:
                    print(f"| {label} | {m[k] * scale:.4g} {unit} |")
            continue
        n = b["metrics"]
        print("| measure | car | reference | difference | bar | |\n|---|---|---|---|---|---|")
        rms, part = pulse(a, b)
        if rms is not None:
            ok = rms <= PULSE_BAR
            passed, total = passed + ok, total + 1
            print(f"| cabin velocity curve (RMS) | | | {100 * rms:.1f} % of impact speed{'' if part is None else f', parts at {part:.0f} ms'} | {100 * PULSE_BAR:.0f} % | {'pass' if ok else 'FAIL'} |")
        for label, k, how, bar, scale, unit in ROWS:
            if k not in m or k not in n:
                continue
            ok, diff = verdict(how, bar, m[k], n[k])
            passed, total = passed + ok, total + 1
            bar_s = f"{bar * scale:g} {unit}" if how != "rel" else f"{100 * bar:.0f} %"
            print(f"| {label} | {m[k] * scale:.4g} {unit} | {n[k] * scale:.4g} {unit} | {diff * scale:+.3g} {unit} | {bar_s} | {'pass' if ok else 'FAIL'} |")
        far = sorted(((abs(m[k] - n[k]) / max(abs(n[k]), abs(m[k]), 1e-9), k) for k in m if k in n and max(abs(m[k]), abs(n[k])) > 1e-6), reverse=True)[:10]
        print("\nfurthest apart of every measure: " + "; ".join(f"`{k}` {m[k]:.3g} against {n[k]:.3g}" for _, k in far))
    if total:
        print(f"\n**{passed} of {total} rows pass** (bars provisional until the noise floors are measured)")


if __name__ == "__main__":
    main()
