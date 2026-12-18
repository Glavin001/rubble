"""V2 opt-in generated sedan comparison. No GPU or solver changes.

The wall and pair have the same incident speed per car. Theoretical equality
requires mirrored geometry and equivalent boundary conditions. The paired
cars can touch along edges and share one contact tolerance. The rigid face
contacts vertices. Keep the 5% V2 screen and diagnose the first divergence.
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


def vehicle(cars, i, speed, late=700):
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
        metrics[name] = dict(peak=max(both), residual=mean(both[late:]),
                             spread=max(both[late:])-min(both[late:]),
                             first=[next((t for t, p in enumerate(changes) if p[k] > FLOOR), None)
                                    for k in (0, 1)])
    metrics["rebound"] = mean((2*i-1)*c["momentum"]/c["mass"] for c in cars[late:])
    return metrics


# The node ledger and continuous contact meter bracket the velocity
# correction independently. contact_de also includes displacement effects
# and is a diagnostic, never a second debit to the kinetic budget.
SOURCES = ("gravity", "air", "ground", "continuous", "beam", "slides", "self", "contact")


def budget(frame, launch_j):
    e = frame["energy"]
    require(all(map(isfinite, e.values())) and e["kinetic"] >= 0, "invalid ledger")
    change = sum(e[k] for k in SOURCES) - e["discretisation"]
    error = e["kinetic"] - launch_j - change
    # Four f32 epsilons at the incident energy scale. A 1 kJ floor
    # allows 0.48 mJ of accumulated roundoff in the zero-speed control.
    require(abs(error) <= 2**-21 * max(1000, launch_j), "unbalanced step ledger")
    require(abs(frame["work"] - e["continuous"]) < 1e-6, "continuous contact work")
    loss = frame["loss"]
    if loss:
        # Signed normal work of the largest individual compression row.
        # Other rows and restitution also enter the world total.
        predicted = .5 * loss["impulse"] * (loss["pre"] + loss["post"] + loss["prior"])
        require(loss["impulse"] > 0 and abs(loss["work"] - predicted) < 1e-6,
                "inconsistent contact loss")
    return abs(error)


def check_pair(run):
    # A half-turn exchanges the left and right world coordinates, while
    # a reflection preserves X. Verify the launch against actual gauges.
    x = 1 if run["mirror"] else -1
    a, b = run["frames"][0]["cars"]
    require(a["mass"] == b["mass"] and
            all(dist((x*u,v,-w), q) < 1e-6 for (u,v,w),q in zip(a["p"], b["p"])),
            "incorrect orientation or mass")


def phase_work(frames, launch_j):
    """Check every step against the independent work meter, before summation."""
    if all("response" not in f for f in frames):
        return None  # older archive
    prior = 0.
    peak_error = 0.
    for f in frames:
        r = f.get("response")
        require(isinstance(r, dict) and type(r.get("zone_nodes")) is int and r["zone_nodes"] >= 0
                and all(isinstance(r.get(k), (float, int)) and isfinite(r[k]) for k in ("rows","zones")),
                "incomplete response ledger")
        require(r["zone_nodes"] or r["zones"] == 0., "zone work without a zone")
        error = abs(f["work"] - prior - r["rows"] - r["zones"])
        require(error <= 2**-21 * max(1000, launch_j), "contact phase mismatch")
        peak_error = max(error, peak_error)
        prior = f["work"]

    def phase(key):
        values = [f["response"][key] for f in frames]
        def peak(sign):
            i = max(range(len(values)), key=lambda i: sign*values[i])
            return frames[i]["step"] if sign*values[i] > 0 else None
        return dict(added_J=sum(max(0., v) for v in values),
                    removed_J=sum(max(0., -v) for v in values),
                    gain_step=peak(1), loss_step=peak(-1))
    return dict(rows=phase("rows"), zones=phase("zones"), max_error_J=peak_error)


def audit(run):
    frames = run["frames"]
    if run["pair"]:
        check_pair(run)
    errors = [budget(f,run["kinetic"]) for f in frames]
    for f in frames:
        require(all(isfinite(c["front"]) and isfinite(c["core"]) and c["front"] >= c["core"]
                    and isfinite(c["road"]) and c["road"] >= 0 for c in f["cars"]),
                "bad envelope or tyre load")
        require((run["pair"] and type(f["crossings"]) is int and f["crossings"] >= 0)
                or (not run["pair"] and f["crossings"] is None), "crossing measurement")
    first = next((f for f in frames if f["load"] > 0), None)
    end = frames[800]["energy"]
    summary = dict(
        phases=phase_work(frames, run["kinetic"]),
        balance_error_J=max(errors), last_load=max((f["step"] for f in frames if f["load"]), default=None),
        first_loss=first["loss"] if first else None,
        first_work_J=first["work"] if first else None,
        first_tyre_N=[c["road"] for c in first["cars"]] if first else None,
        retired_step=next((f["step"] for f in frames if any(c["dead"] for c in f["cars"])), None),
        beam_dissipation_J=-end["beam"] - end["elastic"] + frames[0]["energy"]["elastic"],
        max_crossings=max(f["crossings"] for f in frames) if run["pair"] else None)
    if len(frames) > 801:
        # Independent follow-up window. It never replaces a failed or
        # loaded observation in the original 350–400 ms comparison.
        window = frames[1500:1601]
        require(len(window) == 101, "missing rebound window")
        def gap(key):
            return min(-sum(c[key] for c in f["cars"]) for f in window)
        summary["follow_up"] = dict(
            load=max(f["load"] for f in window), core_gap_m=gap("core"), all_gap_m=gap("front"),
            cars=[vehicle([f["cars"][i] for f in frames],i,run["kmh"],late=1500)
                  for i in range(1+run["pair"])])
    return summary


def controls(rows):
    """Grade extra controls separately. They cannot erase a baseline failure."""
    alt = rows[6]
    rail = alt["cars"][0]["rail"]
    resolved = (not alt["late_impulse"] and not alt["unresolved"] and
                abs(rail["residual"]) <= FLOOR < rail["peak"] < rows[0]["cars"][0]["rail"]["peak"])
    wall, pair = [r["audit"]["follow_up"] for r in rows[:2]]
    # Required independently of the missing retained impulse. The cabin
    # components can be apart with detached fragments still in the way.
    apart = all(r["load"] == 0 and r["core_gap_m"] > FLOOR for r in (wall,pair))
    def deviation(a,b):
        return 100*(a/b - 1) if b > 0 else None
    reference = wall["cars"][0]
    follow_up = []
    if apart:
        for car in pair["cars"]:
            follow_up.append(dict(
                residual_percent=deviation(car["rail"]["residual"],reference["rail"]["residual"]),
                rebound_percent=deviation(car["rebound"],reference["rebound"])))
    return dict(light_resolved=resolved, core_separated=apart, follow_up=follow_up,
                reflected_peak_percent=[deviation(c["rail"]["peak"],rows[0]["cars"][0]["rail"]["peak"])
                                        for c in rows[7]["cars"]])


def review(folder):
    runs = json.loads((folder / "sedan.json").read_text())
    legacy = len(runs) == len(EXPECTED) and all("mirror" not in r for r in runs)
    matrix = EXPECTED if legacy else EXPECTED + [(8, False, 0), (50, True, 0)]
    require([(r["kmh"], r["pair"], r["side"]) for r in runs] == matrix, "wrong matrix")
    rows, issues, invalid = [], [], []
    if legacy:
        invalid.append("archive lacks the energy and reflection controls")
    for label, r in zip(LABELS + ["Light ×4", "Reflected"], runs):
        if not legacy:
            require(r["mirror"] is (label == "Reflected"), "wrong orientation")
        full = r["frames"]
        end = 1600 if not legacy and label in ("Wall","Pair") else 800
        require([f["step"] for f in full] == list(range(end+1)), "step coverage")
        frames = full[:801]
        require(all(len(f["cars"]) == 1 + r["pair"] and isfinite(f["work"]) and
                    isfinite(f["load"]) and f["load"] >= 0 for f in full), "contact trace")
        require(len(set(r["ids"])) == 12 and len(set(r["names"])) == 12, "duplicate gauges")
        require(all(r[k] == runs[0][k] for k in ["ids", "names", "topology"]), "wrong gauges")
        cars = [vehicle([f["cars"][i] for f in frames], i, r["kmh"])
                for i in range(1 + r["pair"])]
        if full[-1]["unresolved"] or (r["kmh"] and not any(f["load"] > 0 for f in frames)):
            invalid.append(label + " unresolved or missing contact")
        if label in ("Wall","Pair","Light") and any(f["load"] > 0 for f in frames[700:]):
            invalid.append(label + " still carrying contact in the residual window")
        analysis = {} if legacy else audit(r)
        if analysis.get("max_crossings"):
            issues.append(label + " has raw collision-mesh crossings")
        rows.append(dict(audit=analysis,label=label, cars=cars, first_load=launch(r), contact_J=-frames[-1]["work"],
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
    if not legacy:
        report["controls"] = controls(rows)
    (folder / "observations.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    page = (ENGINE / "tools/physics-lab/sedan_crush.html").read_text()
    (folder / "index.html").write_text(page.replace("__REPORT__", json.dumps(report))
                                       .replace("__RUNS__", json.dumps(runs)))
    print(folder / "index.html")
    for r in rows:
        print(f"{r['label']} at 400 ms contact removed {r['contact_J']:.3f} J of {r['initial_J']:.3f} J")
    if not legacy:
        print("Supplementary controls", report["controls"])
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
