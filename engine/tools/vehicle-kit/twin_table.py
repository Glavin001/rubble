#!/usr/bin/env python3
"""The twin acceptance table: the plan's fifteen rows, each with its bar and a verdict.

    python3 -I tools/vehicle-kit/twin_table.py TWIN_RUN[,TWIN_RUN...] REF_RUN [--ref-car DIR] [--md OUT.md]

A RUN is a folder `twin_car.sh` / `floors.sh` writes: `car/` (the reduced car: `coarse.json`,
`reduce_report.json` and a folder of `.jbeam` files) and one `<scenario>-<speed>.json` per crash
(`crash_ref --json`). Several twin runs (its meshes) are joined by commas: a crash measure is their
median. The reference's run is the converted car's (or the node-beam car's) own, reduced and
crashed the same way; `--ref-car` names the folder holding its `car/` when that is elsewhere.

The rows and bars are the approved plan's (docs/handoff/vehicle-kit.md, "Success criteria").
A row passes only if it passes in every crash. A row this tool cannot measure from these files
says so and names the tool that measures it: it is never counted as passed. The verdict line
counts passed rows out of fifteen. Standard library only; the numbers stay local (the output
goes under `out/`), the committed tool names no car.
"""
import glob
import json
import math
import os
import re
import sys

CRASHES = ("S11-56", "S01-64", "S13-32", "S11-80", "S01-80", "S13-80")
NOT_HERE = {  # rows these files cannot measure: the tool that does
    3: "each catalog part's mass, gauge, grade, size: `twin_parts.py TWIN_SUMMARY REF_SUMMARY`",
    4: "construction cuts on the summaries: `steel_table.py`",
    6: "static torsion, bending, racking: the `kit_stiffness` rig",
    12: "deformed shape distance per part: not built (`shape.py` compares shapes at rest)",
    13: "the reference's own published crash test: `crash_ref` reference data",
    15: "paint against collision skin at rest: `fe_bind_check` / `seam_gaps.py`",
}


def crash(d, c):
    f = os.path.join(d, c + ".json")
    return json.load(open(f)) if os.path.exists(f) else None


def median(v):
    s = sorted(v)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def jbeam_nodes(d):
    """{name: (pos, weight)} of a reduced car's node-beam files"""
    out = {}
    for f in sorted(glob.glob(os.path.join(d, "car", "*", "*.jbeam"))):
        j = json.loads(re.sub(r",(\s*[\]}])", r"\1", re.sub(r"//[^\n]*", "", open(f).read())))
        for part in j.values():
            opts = {}
            for row in part.get("nodes", [])[1:]:
                if isinstance(row, dict):
                    opts.update(row)
                elif isinstance(row, list) and len(row) >= 4:
                    o = dict(opts)
                    for x in row[4:]:
                        if isinstance(x, dict):
                            o.update(x)
                    w = o.get("nodeWeight", 0)
                    out[row[0]] = (row[1:4], w if isinstance(w, (int, float)) else 0.0)
    return out


def mass_props(nodes):
    m = sum(w for _, w in nodes.values())
    cg = [sum(p[k] * w for p, w in nodes.values()) / m for k in range(3)]
    inert = []
    for a, b in ((0, 1), (1, 2), (0, 2)):  # about jbeam z (yaw), x (pitch, across), y (roll, along)
        inert.append(sum(w * ((p[a] - cg[a]) ** 2 + (p[b] - cg[b]) ** 2) for p, w in nodes.values()))
    return m, cg, inert


def pulse_rms(t, r):
    """RMS of the cabin velocity difference over the first 150 ms after contact, over the
    impact speed (the travel axis: the one with the larger speed before contact)"""
    def series(d):
        s = d["series"]
        b = s["bodies"][0]["reference"]
        return s["t_ms"], b["vx"], b["vy"]
    tt, tx, ty = series(t)
    rt, rx, ry = series(r)
    v0x, v0y = abs(rx[0]), abs(ry[0])
    rv, tv = (rx, tx) if v0x >= v0y else (ry, ty)
    v0 = max(v0x, v0y)

    def at(ts, vs, x):
        for i in range(1, len(ts)):
            if ts[i] >= x:
                u = (x - ts[i - 1]) / (ts[i] - ts[i - 1])
                return vs[i - 1] + u * (vs[i] - vs[i - 1])
        return vs[-1]
    xs = [k * 2.0 for k in range(76)]
    return math.sqrt(sum((at(tt, tv, x) - at(rt, rv, x)) ** 2 for x in xs) / len(xs)) / v0


# per-crash rows: (row, label, metric, how, bar, scale, unit); how: rel (fraction of the
# reference), abs (in the metric's unit), zero (at most the bar), same (within the bar of it)
CRASH_ROWS = [
    (7, "peak deceleration", "car.decel_peak_g", "rel", 0.15, 1, "g"),
    (8, "dynamic crush", "car.com.dyn_crush", "rel", 0.10, 1000, "mm"),
    (8, "residual crush", "car.crush_residual", "rel", 0.10, 1000, "mm"),
    (8, "time to stop", "car.com.stop_ms", "abs", 10, 1, "ms"),
    (9, "front structure's share of the work", "car.zone.front.work_frac", "abs", 0.08, 100, "pt"),
    (9, "cabin's share of the work", "car.zone.cabin.work_frac", "abs", 0.08, 100, "pt"),
    (9, "rear's share of the work", "car.zone.rear.work_frac", "abs", 0.08, 100, "pt"),
    (9, "energy created", "all.energy_gain_frac", "zero", 0.001, 100, "%"),
    (10, "left door opening", "car.gauge.door_left.change_peak", "abs", 0.015, 1000, "mm"),
    (10, "right door opening", "car.gauge.door_right.change_peak", "abs", 0.015, 1000, "mm"),
    (10, "roof height", "car.gauge.roof_height.change_peak", "abs", 0.010, 1000, "mm"),
    (10, "pitch", "car.pitch_peak_deg", "abs", 1.5, 1, "deg"),
    (10, "struck side's crush (poles)", "car.side_crush_left_peak", "abs", 0.020, 1000, "mm"),
    (11, "fastenings opened", "car.fastenings_opened", "abs", 1, 1, ""),
    (11, "parts detached", "car.detached_parts", "abs", 0, 1, ""),
    (11, "seam opening p90", "car.seam.open_p90", "abs", 0.015, 1000, "mm"),
]


def judge(how, bar, tv, rv):
    if how == "rel":
        return abs(tv - rv) <= bar * max(abs(rv), 1e-9)
    if how == "zero":
        return tv <= bar
    return abs(tv - rv) <= bar + 1e-9


def crash_rows(twins, ref):
    """[(row, label, crash, twin, ref, ok, scale, unit)] for every crash both cars have"""
    out = []
    for c in CRASHES:
        T = [crash(d, c) for d in twins]
        R = crash(ref, c)
        if R is None or any(t is None for t in T):
            continue
        for row, lab, k, how, bar, s, u in CRASH_ROWS:
            if c[:3] != "S13" and "poles" in lab:
                continue
            if k not in R["metrics"] or any(k not in t["metrics"] for t in T):
                continue
            tv = median([t["metrics"][k] for t in T])
            rv = R["metrics"][k]
            out.append((row, lab, c, tv, rv, judge(how, bar, tv, rv), s, u))
        rms = median([pulse_rms(t, R) for t in T])
        out.append((7, "cabin velocity RMS / impact speed", c, rms, 0.0, rms <= 0.10, 100, "%"))
    return out


def car_rows(twins, ref, ref_car):
    """rows 1, 2, 5, 14 from the reduced cars and the fastening counts"""
    out = []
    f = [(crash(d, c) or {}).get("metrics", {}).get("car.fastenings") for d in twins for c in CRASHES]
    g = [(crash(ref, c) or {}).get("metrics", {}).get("car.fastenings") for c in CRASHES]
    f, g = [x for x in f if x is not None], [x for x in g if x is not None]
    if f and g:
        tf, rf = median(f), median(g)
        out.append((5, "fastening count (whole car; per pair not here)", "-", tf, rf, abs(tf - rf) <= 0.2 * rf, 1, ""))
    tr = json.load(open(os.path.join(twins[0], "car", "reduce_report.json")))
    rp = os.path.join(ref_car, "car", "reduce_report.json")
    if not os.path.exists(rp):
        # a node-beam reference (not reduced from a summary): its mass as the crash weighs it;
        # centre of mass, inertia, counts and drift need its reduced car and are not measured
        tm = median([crash(d, c)["metrics"]["car.mass"] for d in twins for c in CRASHES if crash(d, c)])
        rm = median([crash(ref, c)["metrics"]["car.mass"] for c in CRASHES if crash(ref, c)])
        out.append((1, "total mass (as crashed)", "-", tm, rm, abs(tm - rm) <= 0.03 * rm, 1, "kg"))
        return out
    rr = json.load(open(rp))
    tm, rm = tr["mass"]["summary_kg"], rr["mass"]["summary_kg"]
    out.append((1, "total mass", "-", tm, rm, abs(tm - rm) <= 0.03 * rm, 1, "kg"))
    tn, rn = jbeam_nodes(twins[0]), jbeam_nodes(ref_car)
    (m1, c1, i1), (m2, c2, i2) = mass_props(tn), mass_props(rn)
    out.append((2, "centre of mass (distance)", "-", 1000 * math.dist(c1, c2), 0.0, math.dist(c1, c2) <= 0.020, 1, "mm"))
    for lab, a, b in zip(("yaw inertia", "pitch inertia", "roll inertia"), i1, i2):
        out.append((2, lab, "-", a, b, abs(a - b) <= 0.05 * b, 1, "kg m2"))
    # the counts of the twin's smallest mesh: the others carry the noise floor's extra skin nodes
    # (`floors.sh` EXTRA), which the reference's first mesh does not
    reps = [json.load(open(os.path.join(d, "car", "reduce_report.json"))) for d in twins]
    for lab, k in (("nodes", "nodes"), ("beams", "beams")):
        a, b = min(r["counts"][k] for r in reps), rr["counts"][k]
        out.append((14, lab + " (at most the reference's)", "-", a, b, a <= b, 1, ""))
    d = tr["park"]["worst_drift_m"]
    out.append((14, "parked drift", "-", d, rr["park"]["worst_drift_m"], d <= 0.005, 1000, "mm"))
    return out


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    twins, ref = sys.argv[1].split(","), sys.argv[2]
    md = sys.argv[sys.argv.index("--md") + 1] if "--md" in sys.argv else None
    ref_car = sys.argv[sys.argv.index("--ref-car") + 1] if "--ref-car" in sys.argv else ref
    rows = car_rows(twins, ref, ref_car) + crash_rows(twins, ref)
    lines = ["| # | measure | crash | twin | reference | verdict |", "|---|---|---|---|---|---|"]
    verdict = {}
    for row, lab, c, tv, rv, ok, s, u in sorted(rows, key=lambda r: (r[0], r[1], r[2])):
        verdict.setdefault(row, True)
        verdict[row] &= ok
        lines.append(f"| {row} | {lab} | {c} | {tv * s:.1f} {u} | {rv * s:.1f} {u} | {'pass' if ok else 'FAIL'} |")
    lines += ["", "| # | row | verdict |", "|---|---|---|"]
    passed = 0
    for row in range(1, 16):
        if row in verdict:
            passed += verdict[row]
            lines.append(f"| {row} | | {'pass' if verdict[row] else 'FAIL'} |")
        else:
            why = NOT_HERE.get(row, "the reference is a node-beam car without a reduction report")
            lines.append(f"| {row} | | not measured here: {why} |")
    lines += ["", f"rows passed: {passed} of 15 ({len(verdict)} measured here)"]
    text = "\n".join(lines)
    print(text)
    if md:
        open(md, "w").write(text + "\n")


if __name__ == "__main__":
    main()
