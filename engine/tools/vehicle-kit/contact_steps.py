"""Select paired witnesses and inspect the recorder's 2 kHz continuous contact trace.

ccNodes are local slot indices for both cars. Select by name against this
exact export. Every step records the before/after response of the full pair
for energy and selected points for geometric diagnostics. Work and energy
refer to continuous response only, not grip, the ground, static obstacles,
beam damping or the ordinary force solve.
"""
import argparse
import gzip
import json
from pathlib import Path
import runpy
from urllib.parse import parse_qs

import numpy as np

drive = runpy.run_path(str(Path(__file__).with_name("pair_drive.py")))
BATTERY = {f"lbattery{i}" for i in range(1, 9)}
BODY_POINTS = {"bs13l", "bs13r", "b11l", "b11r", "b22r", "headlamp_l_7"}


def pick(names):
    """Cover, steel, head-on and angled withdrawal witnesses on both cars."""
    witnesses = BATTERY | BODY_POINTS | {"b35r", "bs3r", "bs18r"}
    return [i for i, name in enumerate(names) if name.startswith(("bpbeam_f", "bpfs"))
            or name in witnesses]


def piercing(a, b, include_outside=False):
    """Strict interior sign-changing crossings on the linear substep path.

    For each [step, point + triangle, xyz], bracket a moving-plane root
    on one substep, bisect it and require interior barycentric coordinates.
    With include_outside, also label plane roots outside the triangle.
    Only an interior hit indicates a piercing. Excludes coplanar paths and
    same-side double roots, so zero is inconclusive.
    """
    def plane(q):
        p, x, y, z = q.transpose(1, 0, 2)
        normal = np.cross(y-x, z-x)
        return ((p-x)*normal).sum(1), np.linalg.norm(normal, axis=1)

    u, n = plane(a)
    v, m = plane(b)
    ids = np.flatnonzero((u*v < 0) & (np.abs(u) > n*1e-6) & (np.abs(v) > m*1e-6))
    if not len(ids):
        return
    origin, delta = a[ids], b[ids] - a[ids]
    lo, hi = np.zeros(len(ids)), np.ones(len(ids))
    for _ in range(30):
        mid = (lo+hi)*.5
        d, _ = plane(origin + mid[:, None, None]*delta)
        left = d*u[ids] > 0
        lo[left], hi[~left] = mid[left], mid[~left]
    p, x, y, z = (origin + mid[:, None, None]*delta).transpose(1, 0, 2)
    normal = np.cross(y-x, z-x)
    with np.errstate(divide='ignore', invalid='ignore'):
        normal /= (normal*normal).sum(1, keepdims=True)
    r = (np.cross(p-x, z-x)*normal).sum(1)
    s = (np.cross(y-x, p-x)*normal).sum(1)
    inside = np.minimum(np.minimum(r, s), 1-r-s) > 1e-5
    for k in np.flatnonzero(inside | include_outside):
        i = int(ids[k])
        hit = dict(fraction=float(mid[k]), signed_mm=[1000*u[i]/n[i], 1000*v[i]/m[i]],
                   weights=[1-r[k]-s[k], r[k], s[k]])
        if include_outside:
            verts = np.array([x[k], y[k], z[k]])
            edges = np.roll(verts, -1, axis=0)-verts
            along = ((p[k]-verts)*edges).sum(1)/(edges*edges).sum(1)
            nearest = verts + np.clip(along, 0, 1)[:, None]*edges
            distances = np.linalg.norm(p[k]-nearest, axis=1)
            j = int(distances.argmin())
            hit.update(side="interior" if inside[k] else
                       "outside" if min(hit["weights"]) < -1e-5 else "boundary",
                       nearest_edge=[j, (j+1) % 3], edge_distance_mm=1000*distances[j])
        yield i, hit


def plane_probe(steps, selected, names, source, point, face):
    """Check a 60 Hz side-change candidate on the opposing live face at 2 kHz.

    Bisection finds a sign-changing root of the swept plane per kick. Its
    position relative to the triangle distinguishes going around an edge
    from going through. Coplanar paths and same-side double roots are unseen.
    """
    ids = [names.index(n) for n in [point, *face]]
    if len(set(ids[1:])) != 3 or not set(ids).issubset(selected):
        raise ValueError("need the recorded point and three distinct recorded face nodes")
    target = 1-source
    slots = [selected.index(i) for i in ids]
    tri = set(ids[1:])
    rows = []
    for i, step in enumerate(steps):
        live = step["cars"][target]["faces"]
        if any(set(live[j:j+3]) == tri for j in range(0, len(live), 3)):
            rows.append(i)
    if not rows:
        raise ValueError("target face was never live in the recording")

    def pose(state):
        xyz = np.asarray([[car[state] for car in steps[i]["cars"]] for i in rows])
        if not np.isfinite(xyz).all():
            raise ValueError("invalid positions")
        return xyz.reshape(len(rows), 2, len(selected), 3)[:, [source, target, target, target], slots]

    start = pose("start")
    tentative = sum(1 for _ in piercing(start, pose("before")))
    after = []
    for i, hit in piercing(start, pose("after"), include_outside=True):
        hit["nearest_edge"] = [face[j] for j in hit["nearest_edge"]]
        hit.update(step=rows[i]+1, time_ms=(rows[i]+hit["fraction"])*.5)
        after.append(hit)
    return dict(point_car=source, point=point, face_car=target, face=face,
                live_steps=len(rows), tentative_interior=tentative, plane_changes_after=after)


def changes(steps, selected, names):
    slots = {n: j for j, n in enumerate(selected)}
    points = {state: np.array([[car[state] for car in s["cars"]] for s in steps]).reshape(
        len(steps), 2, len(selected), 3) for state in ("start", "before", "after")}
    if not all(np.isfinite(v).all() for v in points.values()):
        raise ValueError("invalid positions")
    # Use a common swept box spanning both the free and corrected path.
    # Node-major arrays keep early rejection cheap on the stationary tail.
    lo = np.minimum.reduce(list(points.values())).transpose(1, 2, 3, 0).copy()
    hi = np.maximum.reduce(list(points.values())).transpose(1, 2, 3, 0).copy()
    events = []
    for target in range(2):
        coverage = {}
        for i, step in enumerate(steps):
            faces = step["cars"][target]["faces"]
            if len(faces) % 3:
                raise ValueError("invalid face data")
            for j in range(0, len(faces), 3):
                tri = tuple(sorted(faces[j:j+3]))
                if tri not in coverage:
                    coverage[tri] = np.zeros(len(steps), dtype=bool)
                coverage[tri][i] = True
        for tri, alive in coverage.items():
            face = [names[n] for n in tri]
            cover = all(n.startswith("bpfs") for n in face)
            steel = all(n.startswith("bpbeam_f") for n in face)
            if not (cover or steel or set(face) <= BATTERY or set(face) == {"b35r", "bs3r", "bs18r"}):
                continue
            ids = [slots[n] for n in tri]
            lower = lo[target, ids].min(axis=0)
            upper = hi[target, ids].max(axis=0)
            for node in selected:
                name = names[node]
                if not (name.startswith(("bpbeam_f", "bpfs")) or name in BODY_POINTS):
                    continue
                for source in range(2):
                    if source == target and not (
                            (cover and name.startswith("bpbeam_f"))
                            or (steel and name.startswith("bpfs"))):
                        continue
                    j = slots[node]
                    rows = np.flatnonzero(alive & (lo[source, j] <= upper).all(0)
                                          & (hi[source, j] >= lower).all(0))
                    if not len(rows):
                        continue

                    def pose(mode):
                        xyz = points[mode]
                        return np.concatenate((xyz[rows, source, j, None],
                                               xyz[rows[:, None], target, ids]), axis=1)
                    start = pose("start")
                    for mode in ("before", "after"):
                        for i, hit in piercing(start, pose(mode)):
                            events.append(dict(step=int(rows[i])+1, point_car=source, face_car=target,
                                               point=name, face=face, stage=mode, **hit))
    return sorted(events, key=lambda h: h["step"])


def powered_reaction(impulse, power, cars):
    """Project each interval's total CC impulse onto its starting cabin heading.

    The inputs reported at frame j acted over [j-1,j]. Negative projections
    resist the commanded movement. Includes self-contact and every component.
    Does not assign impulse to an individual node, triangle or wheel.
    """
    if impulse.shape != (len(impulse), 2, 3) or len(cars) != 2:
        raise ValueError("expected 3D impulses for both cars")
    power = np.asarray(power, dtype=int)
    if not len(power) or power[0] < 1 or np.any(np.diff(power) != 1):
        raise ValueError("invalid power phase")
    # Vehicle Lab schedules 33, 33, 34 kicks for successive 60 Hz frames.
    edges = np.arange(power[0]-1, power[-1]+1) * 2000 // 60
    if edges[-1] > len(impulse):
        raise ValueError("missing power steps")
    duration = (edges[-1]-edges[0])/2000
    interval = np.add.reduceat(impulse[:edges[-1]], edges[:-1], axis=0)
    results = []
    for k, car in enumerate(cars):
        sign = np.sign(car["controls"][power, 0])
        if np.any(sign == 0) or np.any(sign != sign[0]):
            raise ValueError("inconsistent power direction")
        axis = car["heading"][power-1] * sign[:, None]
        projected = float((interval[:, k][:, [0, 2]] * axis).sum())
        results.append(dict(along_command_ns=projected, mean_along_command_n=projected/duration))
    return dict(first_step=int(edges[0]+1), last_step=int(edges[-1]), cars=results)


def inspect(rig, path, plane=None, source=0, *, compact=False):
    # Stored suites gzip the raw per-step files after rendering their reports.
    # Resolve siblings from the original stem in either case.
    raw = path
    if path.suffix == ".gz":
        path = path.with_suffix("")
    elif not path.exists():
        raw = path.with_suffix(".json.gz")
    with (gzip.open(raw, "rt") if raw.suffix == ".gz" else raw.open()) as f:
        capture = json.load(f)
    rest, _ = drive["pair"]["load_rig"](rig)
    names = list(rest)
    digest = drive["prepare"]["rig_digest"](rig, json.loads((rig/"files.json").read_text()))
    stats = json.loads(path.with_name(path.name.removesuffix(".contact.json")+".stats.json").read_text())
    schedule = stats["stats"]["continuousSchedule"]
    steps, selected = capture["steps"], capture["selected"]
    query = parse_qs(capture["query"])
    recorded = parse_qs(stats["query"])
    if (not recorded or any(query.get(k) != v for k, v in recorded.items())
            or query.get("ccTrace") != ["1"]
            or selected != [int(n) for n in query.get("ccNodes", [""])[0].split(",") if n]
            or capture["rigDigest"] != digest or not steps or capture["ledger"]["hz"] != 2000
            or not schedule["requested"] or schedule["requestedSteps"] != len(steps)
            or schedule["scheduledSteps"] != len(steps)
            or any(row["step"] != i+1 or len(row["cars"]) != 2 for i, row in enumerate(steps))
            or len(selected) != len(set(selected)) or any(n < 0 or n >= len(names) for n in selected)):
        raise ValueError("missing, stale or incomplete substep trace")
    if plane:
        return plane_probe(steps, selected, names, source, plane[0], plane[1:])
    terms = ("deltaJ", "workJ", "kineticJ", "gravityJ", "storedJ")
    series = np.array([[[c[k] for k in terms] for c in row["cars"]] for row in steps])
    totals = series.sum(axis=1)
    if (not np.isfinite(series).all() or not np.allclose(series[:, :, 0], series[:, :, 2:].sum(2))
            or not np.allclose(totals.sum(0), [capture["ledger"][k] for k in terms], atol=1e-6)):
        raise ValueError("inconsistent energy ledger")
    impulse = np.array([[c["impulseNs"] for c in row["cars"]] for row in steps])
    if not np.isfinite(impulse).all():
        raise ValueError("invalid impulse")
    change, work = totals[:, 0], totals[:, 1]
    start = float(query.get("startKmh", [50])[0]) or 50.
    launch = .5 * stats["stats"]["car"]["mass"] * (start/3.6)**2 * (2 if query["pairTest"] == ["head"] else 1)
    # Fixed driver fallback boundaries for historical captures. Pose-driven
    # withdrawal must use the actual throttle frames, including any delay.
    power_start, power_end = 4400, 8200
    # Older stand-alone contact recordings may have no companion pose file.
    reaction = None
    nodes = path.with_name(path.name.removesuffix(".contact.json")+".nodes.json")
    if nodes.exists() and len(steps) >= 8200:
        trace = json.loads(nodes.read_text())
        if parse_qs(trace["query"]) != query:
            raise ValueError("mismatched pose and contact recordings")
        drive["validate"](trace, stats, digest, len(rest))
        power = [i for i, frame in enumerate(trace["data"]) if frame["phase"] == "power"]
        if power:
            roof = drive["resolve_cabin"](rig, trace, rest, compact)
            cars = [drive["cabin"](trace["data"], k, rest, roof) for k in range(2)]
            reaction = powered_reaction(impulse, power, cars)
            power_start, power_end = reaction["first_step"]-1, reaction["last_step"]
        else:
            stop = next(i for i, frame in enumerate(trace["data"]) if frame["phase"] == "stop")
            power_start = power_end = (stop-1)*2000//60
    elif query.get("withdraw") == ["pose"]:
        raise ValueError("pose withdrawal requires a matching full control trace")
    phases = {}
    for label, span in (("through_braking", slice(0, power_start)), ("power", slice(power_start, power_end)),
                        ("final_braking", slice(power_end, None))):
        phases[label] = dict(zip(terms, totals[span].sum(0).tolist()))
    hits = changes(steps, selected, names) if selected else []
    after = [h for h in hits if h["stage"] == "after"]
    across = sum(h["point_car"] != h["face_car"] for h in after)
    return dict(rigDigest=digest, query=capture["query"], steps=len(steps),
                selected=[names[n] for n in selected], ledger=capture["ledger"],
                phases=phases, nominal_launch_j=launch, powered_reaction=reaction,
                net_impulse_work_removed_j=-work.sum(),
                removed_percent_of_launch=-100*work.sum()/launch,
                peak_positive_work_j=max(0., work.max()),
                sum_positive_work_j=work[work > 0].sum(),
                peak_cumulative_work_j=max(0., work.cumsum().max()),
                peak_kinetic_gain_j=max(0., totals[:, 2].max()),
                raw_mechanical_delta_j=change.sum(),
                peak_raw_increase_j=max(0., change.max()),
                peak_raw_decrease_j=max(0., -change.min()),
                impulse_by_car_ns=impulse.sum(0).tolist(),
                net_impulse_ns=impulse.sum((0, 1)).tolist(),
                peak_net_impulse_ns=np.linalg.norm(impulse.sum(1), axis=1).max(),
                tentative=sum(h["stage"] == "before" for h in hits),
                remaining=len(after), own=len(after)-across, across=across, witnesses=hits)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rig", type=Path)
    parser.add_argument("--nodes", help="comma-separated override by name")
    parser.add_argument("--trace", type=Path, help="inspect NAME.contact.json instead of listing indices")
    parser.add_argument("--plane", nargs=4, metavar=("POINT", "A", "B", "C"),
                        help="inspect one point against an opposing triangle, including outside roots")
    parser.add_argument("--source", type=int, choices=(0, 1), default=0, help="point's car index")
    parser.add_argument("--compact", action="store_true", help="Use verified 2539 mm cabin stations for reaction")
    args = parser.parse_args()
    if args.plane and not args.trace:
        parser.error("--plane requires --trace")
    if args.trace:
        print(json.dumps(inspect(args.rig, args.trace, args.plane, args.source, compact=args.compact), allow_nan=False))
        raise SystemExit
    names = list(drive["pair"]["load_rig"](args.rig)[0])
    ids = [names.index(n) for n in args.nodes.split(",")] if args.nodes else pick(names)
    if not ids or len(ids) != len(set(ids)):
        parser.error("no matching nodes or duplicate witnesses")
    print(",".join(map(str, ids)))
