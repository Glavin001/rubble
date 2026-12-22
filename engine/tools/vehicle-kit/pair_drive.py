"""Check powered withdrawal from a recorded two-car WebGPU collision.

From engine/, with NumPy and a matching NAME.stats.json:
    python3 -I tools/vehicle-kit/pair_drive.py RIG NAME.nodes.json --json

Reports separate verdicts for the powered manoeuvre and all sampled live
collision faces (including loose fragments). Contact is inferred from
proximity, opposing changes in longitudinal velocity and new damage. With
NAME.trace.json we can also verify plastic deformation without a broken joint.
This does not measure wheel torque, GPU contact work or between-frame
crossings. Exit 1 on either failed check, 2 on unusable evidence.
"""
import argparse
from itertools import groupby
import json
import math
from pathlib import Path
import runpy
from urllib.parse import parse_qs

import numpy as np

HERE = Path(__file__).resolve().parent
pair = runpy.run_path(str(HERE / "pair_crossings.py"))
prepare = runpy.run_path(str(HERE / "impact/detail/prepare.py"))
# Vehicle B's spawn yaw and withdrawal throttle sign in vehicle-lab-pair.mjs.
SECOND = {"side": (90, 1), "oblique": (63, 1), "offset": (165, -1), "head": (180, -1)}
ROOF = [p+s for p in ("bs10", "b63", "bs19", "bs20") for s in "lr"]


def validate(trace, run, digest, count):
    query = parse_qs(trace["query"], keep_blank_values=True, strict_parsing=True)
    recorded = parse_qs(run["query"], keep_blank_values=True, strict_parsing=True)
    if (not recorded or any(query.get(k) != v for k, v in recorded.items())
            or any(len(v) != 1 for v in query.values()) or trace["rigDigest"] != digest
            or query["car"] != ["kit_midsize"] or query["continuous"] != ["1"]
            or query["mode"] != ["drive"] or query["visual"] != ["full"] or query["cars"] != ["2"]
            or query["pairTest"][0] not in SECOND):
        raise ValueError("Mismatched vehicle, query or scenario")
    data = trace["data"]
    stats = run["stats"]
    if (not data or not math.isclose(stats["t"], data[-1]["t"], abs_tol=1e-5)
            or any(not math.isclose(s["t"], i/60, abs_tol=1e-5) for i, s in enumerate(data))
            or stats["car"]["nonFinite"] or stats["car"]["nodes"] != count
            or not all(stats[k] for k in ("surfaceContact", "edgeContact", "wallContact", "seriesBar"))):
        raise ValueError("Invalid pose timeline or contact configuration")
    cc = stats["continuousSchedule"]
    steps = (len(data)-1) * 2000 / 60
    if (cc["vehicles"] != 2 or not cc["requested"] or not cc["vehicleContactActive"]
            or cc["scheduledSteps"] != cc["requestedSteps"] or abs(cc["scheduledSteps"]-steps) >= 1):
        raise ValueError("Incomplete two-car continuous schedule")
    phases = [phase for phase, _ in groupby(s["phase"] for s in data)]
    policy = query.get("withdraw", ["fixed"])[0]
    if policy not in ("fixed", "pose"):
        raise ValueError("Unknown withdrawal policy")
    timeout = policy == "pose" and phases == ["approach", "brake", "stop"]
    if not timeout and phases != ["approach", "brake", "power", "stop"]:
        raise ValueError(f"Expected approach, brake, power and stop, got {phases}")
    return query["pairTest"][0]


def cabin(data, i, rest, stations=ROOF):
    """Horizontal vehicle frame. Measure cabin motion without detached panels or wheels."""
    ids = [list(rest).index(n) for n in stations]
    local = np.array([rest[n] for n in stations], dtype=float)[:, (0, 2)]
    local -= local.mean(axis=0)
    cars = [s["cars"][i] for s in data]
    words = np.asarray([c["n"] for c in cars], dtype=float)
    nodes = words[:, :-4].reshape(len(data), len(rest), 12)[:, ids]
    points = nodes[:, :, (0, 2)] + words[:, None, (-4, -2)]
    centre = points.mean(axis=1)
    velocity = nodes[:, :, (4, 6)].mean(axis=1)
    centred = points - centre[:, None, :]
    # Best-fit yaw of the same eight roof landmarks used by the panel viewer.
    dot = (centred*local).sum(axis=(1, 2))
    turn = (centred[:, :, 0]*local[:, 1] - centred[:, :, 1]*local[:, 0]).sum(axis=1)
    heading = prepare["unit"](np.column_stack((turn, dot)))
    controls = np.array([[c["forward"], c["brake"]] for c in cars], dtype=float)
    if (not np.isfinite(velocity).all() or not np.isfinite(controls).all() or np.any(np.abs(controls) > 1)
            or np.any(controls[:, 1] < 0) or np.any(np.hypot(dot, turn) < 1e-6)):
        raise ValueError("Invalid velocity, input or cabin orientation")
    damage = [sum(d["broken"] for d in c["retention"]["damaged"]) for c in cars]
    return dict(pos=centre, v=velocity, heading=heading, controls=controls, damage=damage)


def motion(car, times, brake, power, stop, sign, start_direction):
    # Inputs on frame j acted over [j-1, j]. Never credit rebound, braking or coasting.
    v, pos, controls = car["v"], car["pos"], car["controls"]
    start = power-1
    direction = sign * car["heading"][power:stop]
    travel = np.diff(pos[start:stop], axis=0)
    along = (travel*direction).sum()
    aligned_speed = (v[power:stop]*direction).sum(axis=1)
    integrated = np.dot(aligned_speed, np.diff(times[start:stop]))
    initial_speed = np.linalg.norm(v[start])
    peak_speed = aligned_speed.max() if len(aligned_speed) else 0.
    displacement = np.linalg.norm(pos[stop-1]-pos[start])
    failures = []
    if np.dot(car["heading"][0], start_direction) < .99:
        failures.append("wrong initial orientation")
    if np.any(controls[:brake] != 0):
        failures.append("unexpected input during coast-in")
    if (np.any(controls[brake:power, 1] < .99) or np.any(controls[brake:power, 0] != 0)
            or np.any(controls[stop:, 1] < .99) or np.any(controls[stop:, 0] != 0)):
        failures.append("missing brake command")
    if initial_speed > .5:
        failures.append("still rolling before throttle")
    if power == stop or np.any(controls[power:stop, 0]*sign <= 0) or np.any(controls[power:stop, 1] != 0):
        failures.append("missing or opposing throttle")
    if displacement <= 1 or along <= 1 or integrated <= 1:
        failures.append("insufficient powered travel")
    if peak_speed <= initial_speed+.5:
        failures.append("no clear acceleration under throttle")
    return dict(launch_kmh=float(3.6*np.dot(v[0], start_direction)),
                pre_power_mps=float(initial_speed), peak_aligned_mps=float(peak_speed),
                displacement_m=float(displacement), aligned_travel_m=float(along),
                integrated_aligned_m=float(integrated), final_mps=float(np.linalg.norm(v[-1])),
                failures=failures)


def yield_history(trace, monitor):
    """Car A's intact beams with >0.1% permanent rest-length change."""
    frames, data = monitor["frames"], trace["data"]
    if (monitor["rigDigest"] != trace["rigDigest"] or monitor["query"] != trace["query"]
            or not frames or len(frames) != len(data)-1):
        raise ValueError("Mismatched beam monitor")
    total = frames[0]["beams"]["total"]
    counts = [0]  # reset pose precedes the first monitor sample
    for i, (frame, pose) in enumerate(zip(frames, data[1:])):
        b = frame["beams"]
        if (frame["frame"] != i or frame["t"] != pose["t"]
                or frame["retention"] != pose["cars"][0]["retention"]
                or any(type(b[k]) is not int or b[k] < 0 for k in ("total", "yielded", "broken"))
                or not total or b["total"] != total or b["yielded"] + b["broken"] > total):
            raise ValueError(f"Inconsistent beam monitor at frame {i}")
        counts.append(b["yielded"])
    return counts


def withdrawal(cars):
    """Independently reconstruct the driver decision from the recorded poses."""
    speed = np.maximum(*(np.linalg.norm(car["v"], axis=1) for car in cars))
    # The 7 samples span 100 ms. The next input acts over the following frame.
    for i in range(132, 205):
        if np.all(speed[i-6:i+1] <= .5):
            signs = []
            for j, car in enumerate(cars):
                away = car["pos"][i] - cars[1-j]["pos"][i]
                signs.append(1 if np.dot(car["heading"][i], away) >= 0 else -1)
            return i, signs
    return None, [0, 0]


def evaluate(scene, data, cars, geometry, yielded=None, policy="fixed"):
    times = np.array([s["t"] for s in data])
    brake, stop = [next(i for i, s in enumerate(data) if s["phase"] == p) for p in ("brake", "stop")]
    power = next((i for i, s in enumerate(data) if s["phase"] == "power"), stop)
    gap = np.array([f["gap_m"] for f in geometry["frames"]])
    near = np.flatnonzero(gap[:power] < .05)
    failures = []
    if not len(near) or near[0] == 0:
        failures.append("no approach from clear to close")
    first = int(near[0]) if len(near) else int(np.argmin(gap[:power]))
    # In each layout A drives +Z into B. Look for A losing and B gaining +Z.
    lo, hi = max(0, first-3), min(power, first+13)
    changes = [sign*(car["v"][lo:hi, 1]-car["v"][lo, 1]) for sign, car in zip((-1, 1), cars)]
    transfer = float(np.minimum(*changes).max())
    damage = [max(car["damage"][first:power])-car["damage"][lo] for car in cars]
    if transfer < .5:
        failures.append("no opposing cabin velocity change near contact")
    # A collision need not tear off a part. Require a rise during the
    # transfer window that persists through braking and withdrawal, larger
    # than the entire pre-contact settling count. Counts do not identify IDs.
    excess = None
    plastic = False
    if yielded is not None and first > 1 and hi < power:
        baseline = max(yielded[:first])
        excess = min(max(yielded[first:hi]), min(yielded[hi:])) - baseline
        plastic = excess > baseline
    if max(damage) <= 0 and not plastic:
        failures.append("no new damage during collision")
    touched = not failures
    yaw, sign = SECOND[scene]
    angle = math.radians(yaw)
    signs = [-1, sign]
    if policy == "pose":
        if len(data) < 331:
            raise ValueError("Incomplete pose withdrawal recording")
        decision, signs = withdrawal(cars)
        if decision is None:
            failures.append("cars did not settle by the withdrawal deadline")
            expected = (34, 206, 206)
        else:
            expected = (34, decision+1, decision+115)
        if (brake, power, stop) != expected:
            failures.append("unexpected pose withdrawal timing")
    controls = [(signs[0], (0, 1)), (signs[1], (math.sin(angle), math.cos(angle)))]
    reports = [motion(car, times, brake, power, stop, *control) for car, control in zip(cars, controls)]
    for i, report in enumerate(reports):
        failures.extend(f"car {i} {error}" for error in report["failures"])
    if gap[stop-1] <= gap[power-1]:
        failures.append("clearance did not increase under power")
    if gap[-1] <= 1:
        failures.append("final clearance at most one metre")
    hits = geometry["samples_with_hits"]
    witnesses = [f["hits"] for f in geometry["frames"] if f["hits"]]
    main_hits = sum(any(h["edge_component"] == h["face_component"] == "main" for h in w)
                    for w in witnesses)
    return dict(scene=scene, first_witness=witnesses[0][0] if witnesses else None,
                samples_with_main_hits=main_hits, powered_pass=not failures, crossings_pass=hits == 0, failures=failures,
                samples=geometry["samples"], samples_with_hits=hits, first_crossing_s=geometry["first_crossing_s"],
                last_crossing_s=geometry["last_crossing_s"], contact_inferred=touched,
                first_close_s=float(times[first]) if len(near) else None,
                opposing_delta_v_mps=transfer, new_broken_links=damage,
                sustained_yield_excess_a=excess, plastic_damage_confirmed_a=plastic,
                withdrawal=policy, throttle_signs=signs,
                power_start_s=float(times[power-1]) if power < stop else None,
                power_end_s=float(times[stop-1]) if power < stop else None,
                gap_before_power_m=float(gap[power-1]),
                gap_after_power_m=float(gap[stop-1]), final_gap_m=float(gap[-1]),
                final_all_gap_m=geometry["final_all_gap_m"], gap_scope=geometry["gap_scope"], cars=reports)


def resolve_cabin(rig, trace, rest, compact):
    """One physical roof selection for driving and contact impulse projection."""
    if compact:
        loads = runpy.run_path(str(HERE / "impact/detail/offset_loads.py"))
        doc = {k: v for f in (rig / "kit_midsize").glob("*.jbeam")
               for k, v in json.loads(f.read_text()).items()}
        active = {k.removeprefix("kit_midsize_"): doc[k] for _,k,*_ in doc["kit_midsize"]["slots"][1:]}
        roof = loads["compact_groups"](active, trace["data"][0]["cars"],
                                       prepare["skin"]["check_rest"])["cabin"]
    else:
        resolver = runpy.run_path(str(HERE / "impact/detail/offset_roof.py"))
        roof = resolver["resolve"](list(rest), list(rest.values()))
    return roof


def inspect(rig, trace, run, monitor=None, *, compact=False):
    rest, _ = pair["load_rig"](rig)
    digest = prepare["rig_digest"](rig, json.loads((rig / "files.json").read_text()))
    scene = validate(trace, run, digest, len(rest))
    rolling = parse_qs(trace["query"]).get("rideHeight") == ["tyres"]
    roof = resolve_cabin(rig, trace, rest, compact)
    if rolling:
        # Detect a stale WASM module that accepted the launch but placed
        # one or both axles below the floor. Work in the car's world frame.
        check = runpy.run_path(str(HERE / "impact/detail/offset_rims.py"))
        parts = {k: v for f in (rig / "kit_midsize").glob("*.jbeam")
                 for k, v in json.loads(f.read_text()).items()}
        wheels = list(check["rims"](parts, list(rest)))
        if len(wheels) != 4:
            raise ValueError("Expected all four rim dimensions")
        starts = []
        for car in trace["data"][0]["cars"]:
            words = np.array(car["n"])
            points = words[:-4].reshape(-1,12)[:, :3] + words[-4:-1]
            starts.append(check["launch"](points, wheels, True))
    geometry = pair["inspect"](rig, trace)
    cars = [cabin(trace["data"], i, rest, roof) for i in range(2)]
    counts = yield_history(trace, monitor) if monitor is not None else None
    policy = parse_qs(trace["query"]).get("withdraw", ["fixed"])[0]
    report = evaluate(scene, trace["data"], cars, geometry, counts, policy)
    requested = float(parse_qs(trace["query"]).get("startKmh", [50])[0]) or 50.
    for i, car in enumerate(report["cars"]):
        target = 0. if i == 1 and scene != "head" else requested
        if not math.isclose(car["launch_kmh"], target, abs_tol=.1):
            report["failures"].append(f"car {i} launch speed differs from scene")
            report["powered_pass"] = False
    if rolling:
        report["spawnRims"] = starts
    if compact:
        report.update(assembly="subcompact", roofStations=roof)
    report.update(rigDigest=digest, continuousSchedule=run["stats"]["continuousSchedule"])
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("rig", type=Path)
    ap.add_argument("trace", type=Path)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--compact", action="store_true", help="Validate the fitted 2539 mm assembly and its cabin stations")
    args = ap.parse_args()
    if not args.trace.name.endswith(".nodes.json"):
        ap.error("Expected NAME.nodes.json alongside NAME.stats.json")
    stats = args.trace.with_name(args.trace.name.removesuffix(".nodes.json") + ".stats.json")
    try:
        monitor = stats.with_name(args.trace.name.removesuffix(".nodes.json") + ".trace.json")
        result = inspect(args.rig, json.loads(args.trace.read_text()), json.loads(stats.read_text()),
                         json.loads(monitor.read_text()) if monitor.exists() else None, compact=args.compact)
    except (ValueError, KeyError, TypeError, OSError, IndexError) as exc:
        ap.error(str(exc))
    if args.json:
        print(json.dumps(result, allow_nan=False))
    else:
        print(result["scene"], "powered separation", result["powered_pass"],
              "final clearance", round(result["final_gap_m"], 3), "m")
        print(result["samples_with_hits"], "of", result["samples"], "poses with crossings")
        for i, car in enumerate(result["cars"]):
            print("Car", i, "powered travel", round(car["aligned_travel_m"], 3), "m")
        for failure in result["failures"]:
            print(failure)
    raise SystemExit(int(not (result["powered_pass"] and result["crossings_pass"])))
