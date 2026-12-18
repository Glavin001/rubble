"""V2 opt-in generated sedan comparison. No GPU or solver changes.

The wall and pair have the same incident speed per car. Theoretical equality
requires perfect symmetry. Use the existing 5% V2 envelope for this screen.
Measure mean left/right 3D rail shortening, residual geometry and outgoing
COM speed over 350–400 ms after launch. Reject an unresolved or still loaded
comparison. Distinguish settling and transient shape from material plasticity.
"""
import argparse
from decimal import Decimal
import json
import os
import subprocess
from math import ceil, dist, isfinite
from pathlib import Path
from statistics import mean

from contracts import require
from cpu import ENGINE, exact_pass, output
from evidence import grade

EXPECTED = [(50, False, 0), (50, True, 0), (50, False, 1), (50, False, -1),
            (2, False, 0), (0, False, 0)]
LABELS = ["Wall", "Pair", "Left", "Right", "Light", "Settling"]
FLOOR = .001
# Each row measures the 3D distance between two generated nodes on each
# side. Nose and wheel are relative to the forward sill station.
GAUGES = {"rail": (0, 1), "bumper": (4, 2), "wheel": (5, 2), "cabin": (2, 3)}


def launch(run):
    # The plane of symmetry is stationary. For each heavy shot the car
    # travels 6.94 mm per step, reaching the full face during step four.
    # The slower case encounters suspension motion before impact.
    gaps = run.get("gaps", [])
    require(len(gaps) == 1 + run["pair"] and all(abs(g-.025) <= 1e-6 for g in gaps),
            "expected 25 mm skin clearance per car")
    first = next((f["step"] for f in run["frames"] if f["load"] > 0), None)
    if run["kmh"] == 50 and not run["side"]:
        require(first == ceil(.025 * 2000 * 3.6 / 50), "wrong first loaded step")
    if run["kmh"] == 0:
        require(first is None, "settling contacts wall")
    return first


def vehicle(cars, i, speed):
    require(abs(cars[0]["momentum"]/cars[0]["mass"] - (1-2*i)*speed/3.6) < .001, "launch")
    require(all(c["mass"] == cars[0]["mass"] > 0 and len(c["p"]) == 12 and
                isfinite(c["momentum"]) and all(len(p)==3 and all(map(isfinite,p)) for p in c["p"])
                for c in cars), "inventory")
    metrics = {}
    for name, (a, b) in GAUGES.items():
        def spans(c):
            return [dist(c["p"][a+k], c["p"][b+k]) for k in (0, 6)]
        initial = spans(cars[0])
        changes = [[x-y for x, y in zip(initial, spans(c))] for c in cars]
        both = [mean(x) for x in changes]
        metrics[name] = dict(peak=max(both), residual=mean(both[700:]),
                             spread=max(both[700:])-min(both[700:]),
                             first=[next((t for t, p in enumerate(changes) if p[k] > FLOOR), None)
                                    for k in (0, 1)])
    metrics["rebound"] = mean((2*i-1)*c["momentum"]/c["mass"] for c in cars[700:])
    return metrics


def review(folder):
    runs = json.loads((folder / "sedan.json").read_text())
    require([(r["kmh"], r["pair"], r["side"]) for r in runs] == EXPECTED, "wrong matrix")
    rows, issues, invalid = [], [], []
    for label, r in zip(LABELS, runs):
        frames = r["frames"]
        require([f["step"] for f in frames] == list(range(801)), "step coverage")
        require(all(len(f["cars"]) == 1 + r["pair"] and isfinite(f["work"]) and
                    isfinite(f["load"]) and f["load"] >= 0 for f in frames), "contact trace")
        require(len(set(r["ids"])) == 12 and len(set(r["names"])) == 12, "duplicate gauges")
        require(all(r[k] == runs[0][k] for k in ["ids", "names", "topology"]), "wrong gauges")
        cars = [vehicle([f["cars"][i] for f in frames], i, r["kmh"])
                for i in range(1 + r["pair"])]
        if frames[-1]["unresolved"] or (r["kmh"] and not any(f["load"] > 0 for f in frames)):
            invalid.append(label + " unresolved or missing contact")
        if not r["side"] and any(f["load"] > 0 for f in frames[700:]):
            invalid.append(label + " still carrying contact in the residual window")
        rows.append(dict(label=label, cars=cars, first_load=launch(r), contact_J=-frames[-1]["work"],
                         late_impulse=max(f["load"] for f in frames[700:]),
                         initial_J=r["kinetic"], unresolved=frames[-1]["unresolved"]))
    def triplet(c):
        return [c["rail"]["peak"], c["rail"]["residual"], c["rebound"]]
    wall = triplet(rows[0]["cars"][0])
    pair = list(map(triplet, rows[1]["cars"]))
    offsets = [r["cars"][0]["rail"]["first"] for r in rows[2:4]]
    light = rows[4]["cars"][0]["rail"]
    baseline = rows[5]["cars"][0]["rail"]
    if baseline["peak"] > FLOOR or abs(baseline["residual"]) > FLOOR:
        invalid.append("settling exceeds 1 mm resolution")
    if light["peak"] <= FLOOR:
        invalid.append("light hit below 1 mm resolution")
    if any(t is None for times in offsets for t in times):
        invalid.append("unresolved offset load order")
    elif offsets[0][0] >= offsets[0][1] or offsets[1][1] >= offsets[1][0]:
        issues.append("wrong first loaded rail")
    for car, observed in zip("AB", pair):
        for name, a, b in zip(["peak", "residual", "rebound"], observed, wall):
            if name != "peak" and (rows[0]["late_impulse"] or rows[1]["late_impulse"]):
                continue
            if b > 0 and not 95*Decimal(str(b)) <= 100*Decimal(str(a)) <= 105*Decimal(str(b)):
                issues.append(f"{car} {name} {100*(a/b-1):+.1f}% vs wall")
    primary = dict(wall=wall, pair=pair, offsets=offsets)
    companion = dict(light_peak=light["peak"], light_set=light["residual"], resolution_m=FLOOR)
    if not invalid:
        try:
            grade("V2", primary, companion)
        except ValueError as error:
            issues.append(str(error))
    report = dict(rows=rows, primary=primary, companion=companion, invalid=invalid, issues=issues)
    (folder / "observations.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    page = (ENGINE / "tools/physics-lab/sedan_crush.html").read_text()
    (folder / "index.html").write_text(page.replace("__REPORT__", json.dumps(report))
                                       .replace("__RUNS__", json.dumps(runs)))
    print(folder / "index.html")
    for r in rows:
        print(f"{r['label']} contact removed {r['contact_J']:.3f} J of {r['initial_J']:.3f} J")
    print("INVALID" if invalid else "FAIL" if issues else "Screen passed", invalid, issues)
    return 2 if invalid else int(bool(issues))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review", type=Path, help="Regrade saved sedan.json in this directory")
    args = parser.parse_args()
    if args.review:
        return review(args.review)
    folder = output(["V2"], "sedan-crush-")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("RUBBLE_LAB_", "DAT_", "BARS_", "RIG_"))}
    cmd = ["cargo", "test", "--locked", "--offline", "--profile", "fast", "-p",
           "engine-softbody-authoring", "--test", "sedan_crush", "sedan_crush", "--",
           "--ignored", "--exact", "--nocapture"]
    result = subprocess.run(cmd, cwd=ENGINE, env={**env, "RUBBLE_LAB_OUT": str(folder)},
                            text=True, stdout=subprocess.PIPE, timeout=300)
    (folder / "runner.log").write_text(result.stdout)
    require(result.returncode == 0 and exact_pass(result.stdout, "sedan_crush"), "recording failed")
    return review(folder)


if __name__ == "__main__":
    raise SystemExit(main())
