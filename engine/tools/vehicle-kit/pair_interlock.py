"""Diagnose stalled withdrawal in matched kit pair_drive recordings.

python3 -I tools/vehicle-kit/pair_interlock.py RIG TRACE.nodes.json [--json]

For each car translate its attached collision nodes along its current
horizontal cabin heading with the recorded power-phase throttle sign,
against frozen opposing main-body faces. A
short ray hit shows an obstruction to that translation, not a force or an
inside/outside classification. Beam segments are secondary witnesses only.
They need not be collision geometry. Hub measurements are geometric, not
drive torque or tire load. Interior side changes flag consecutive samples
on opposite sides of one surviving face, both projecting strictly inside.
Motion between samples could go around an edge. Verify at solver cadence
before concluding tunnelling. See pair_drive.py for acceptance.
"""
import argparse
import json
from pathlib import Path
import runpy
from urllib.parse import parse_qs

import numpy as np

drive = runpy.run_path(str(Path(__file__).with_name("pair_drive.py")))
pair = drive["pair"]


def through(p, q, tris):
    """Batch strict two-sided segment/triangle tests, independent of the x-sweep."""
    low, high = np.minimum(p, q), np.maximum(p, q)
    a, b = tris.min(1), tris.max(1)
    overlap = np.ones((len(p), len(tris)), dtype=bool)
    for k in range(3):
        overlap &= (low[:, k, None] <= b[:, k]) & (high[:, k, None] >= a[:, k])
    i, j = np.nonzero(overlap)
    x, y, z = tris[j].transpose(1, 0, 2)
    u, v, d = y-x, z-x, q[i]-p[i]
    normal = np.cross(u, v)

    def dot(m, n):
        return np.einsum("ij,ij->i", m, n)

    det = dot(normal, d)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = dot(normal, x-p[i])/det
        side = np.cross(p[i]-x, d)
        beta, gamma = -dot(side, v)/det, dot(side, u)/det
    ok = ((np.abs(det) >= 1e-12) & (np.minimum(t, 1-t)*np.linalg.norm(d, axis=1) > 1e-5)
          & (beta > 1e-5) & (gamma > 1e-5) & (1-beta-gamma > 1e-5))
    return zip(i[ok].tolist(), j[ok].tolist(), t[ok].tolist())


def side_changes(before, after, car, collide):
    """Narrow candidates with signed planes, then require two interior projections."""
    other = 1-car
    ids = np.flatnonzero(collide & before[car][1] & after[car][1])

    def faces(frame):
        _, keep, triangles = frame[other]
        return set(map(tuple, triangles[keep[triangles].all(1)]))

    targets = np.array(sorted(faces(before) & faces(after)))
    if not len(targets):
        return

    def planes(frame):
        x, y, z = frame[other][0][targets].transpose(1, 0, 2)
        n = np.cross(y-x, z-x)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-15)
        return frame[car][0][ids] @ n.T - (n*x).sum(1)

    a, b = planes(before), planes(after)
    rows, cols = np.nonzero((a*b < 0) & (np.minimum(abs(a), abs(b)) > 1e-5))
    if not len(rows):
        return

    def weights(frame):
        x, y, z = frame[other][0][targets[cols]].transpose(1, 0, 2)
        u, v, w = y-x, z-x, frame[car][0][ids[rows]]-x
        n = np.cross(u, v)
        with np.errstate(divide="ignore", invalid="ignore"):
            n /= (n*n).sum(1, keepdims=True)
            beta = (np.cross(w, v)*n).sum(1)
            gamma = (np.cross(u, w)*n).sum(1)
        return np.column_stack((1-beta-gamma, beta, gamma))

    p, q = weights(before), weights(after)
    for k in np.flatnonzero((p.min(1) > 1e-5) & (q.min(1) > 1e-5)):
        i, j = rows[k], cols[k]
        yield int(ids[i]), targets[j], [float(1000*a[i, j]), float(1000*b[i, j])], [p[k].tolist(), q[k].tolist()]


def geometry(car, names, t):
    pos = np.array(pair["reader"]["positions"](car["n"], len(names)))
    loose = pair["fragments"](car, t, names)
    if loose is None:
        raise ValueError("Missing component labels")
    keep = np.array([n not in loose for n in names])
    faces = np.array(sorted(pair["panel"]["surviving"](car, range(len(names)))))
    if not len(faces) or np.any(keep[faces].any(1) != keep[faces].all(1)):
        raise ValueError("Missing or bridging faces")
    return pos, keep, faces


def withdrawal_axes(scene, data, rest, power):
    """Each car's hypothetical powered direction at every pose, including yaw after impact."""
    axes = []
    for k, sign in enumerate((-1, drive["SECOND"][scene][1])):
        cabin = drive["cabin"](data, k, rest)
        if not np.all(cabin["controls"][power, 0] * sign > 0):
            raise ValueError("Unexpected withdrawal throttle direction")
        x, z = cabin["heading"].T
        axes.append(sign * np.column_stack((x, np.zeros_like(x), z)))
    return axes


def sample(first, second, edges, collide, axis, detailed):
    pos, keep, faces = first
    opp, main, other = second
    live = np.unique(np.sort(faces[:, [[0, 1], [0, 2], [1, 2]]], axis=2).reshape(-1, 2), axis=0)
    count = sum(1 for _ in through(pos[live[:, 0]], pos[live[:, 1]], opp[other]))
    targets = other[main[other].all(1)]
    tris = opp[targets]
    ids = np.flatnonzero(keep & collide)
    supported = set(faces.ravel())
    rays = {(int(ids[i]), tuple(targets[j])): 500*t for i, j, t in
            through(pos[ids], pos[ids]+.5*axis, tris)}
    if not detailed:
        return rays, count, None
    links = edges[keep[edges].all(1)]
    beam_hits = list(through(pos[links[:, 0]], pos[links[:, 1]], tris))
    return rays, count, dict(withdrawal_axis=axis.tolist(), faceless_nodes=len(set(ids)-supported), withdrawal_hits=len(rays),
                             faceless_hits=sum(i not in supported for i, _ in rays),
                             unbreakable_beam_hits=len(beam_hits))


def inspect(rig, trace):
    scene, = parse_qs(trace["query"])["pairTest"]
    rest, owners = pair["load_rig"](rig)
    names, index = list(rest), {n: i for i, n in enumerate(rest)}
    manifest = json.loads((rig / "files.json").read_text())
    if trace["rigDigest"] != drive["prepare"]["rig_digest"](rig, manifest):
        raise ValueError("Wrong rig for trace")
    parts = [v for f in manifest if f.endswith(".jbeam") for v in json.loads((rig / f).read_text()).values()]
    flags = {n: opt["collision"] for p in parts for n, _, _, _, opt in p.get("nodes", [])[1:]}
    collide = np.array([flags[n] for n in names], dtype=bool)
    edges = np.array([(index[a], index[b]) for p in parts for row in p.get("beams", [])[1:]
                      if isinstance(row, list) for a, b, opt in [row]
                      if opt["beamType"] == "|NORMAL" and opt["beamStrength"] == "FLT_MAX" and not opt["breakGroup"]])
    wheels = [(row[0], index[row[3]], index[row[4]]) for p in parts for row in p.get("pressureWheels", [])[1:]
              if isinstance(row, list)]
    data = trace["data"]
    power = [i for i, s in enumerate(data) if s["phase"] == "power"]
    if not power:
        raise ValueError("Missing power phase")
    axes = withdrawal_axes(scene, data, rest, power)
    snapshots = {0, power[0]-1, power[-1], len(data)-1}
    frames, paths, crossings, changes = [], {}, [], []
    previous = None
    for i, s in enumerate(data):
        cars = [geometry(c, names, s["t"]) for c in s["cars"]]
        if (len(cars) != 2 or not np.isfinite([c[0] for c in cars]).all()
                or not np.isclose(s["t"], i/60, atol=1e-5)):
            raise ValueError("Invalid two-car geometry or sample timing")
        if i == 0:
            for pos, _, _ in cars:
                pair["reader"]["check_rest"](list(rest.values()), pos)
        details = []
        for k in range(2):
            if previous is not None:
                for node, tri, distances, weights in side_changes(previous, cars, k, collide):
                    face = [names[j] for j in tri]
                    changes.append(dict(samples=[i-1, i], car=k, node=names[node], face=face,
                                        target=owners[tuple(sorted(face))], signed_mm=distances,
                                        node_faces=s["cars"][k]["collisionFaces"].count(node), weights=weights))
            rays, count, detail = sample(cars[k], cars[1-k], edges, collide, axes[k][i], i in snapshots)
            if count:
                crossings.append(dict(sample=i, edge_car=k, intersections=count))
            for (node, face), distance in rays.items():
                path = paths.setdefault((k, node, face), {})
                path[i] = distance
            if detail:
                pos = cars[k][0]
                detail["wheels"] = {}
                for wheel, a, b in wheels:
                    dx, dy, dz = pos[b]-pos[a]
                    detail["wheels"][wheel] = dict(centre_m=((pos[a]+pos[b])*.5).tolist(),
                                                   axle_yaw_deg=float(np.degrees(np.arctan2(dz, dx)) % 180))
                details.append(detail)
        previous = cars
        if details:
            frames.append(dict(sample=i, time_s=s["t"], cars=details))
    locks = []
    for (car, node, face), hits in paths.items():
        close = [i for i in power if hits.get(i, 500) < 1]
        if close:
            tri = tuple(names[j] for j in face)
            live = data[close[0]]["cars"][car]["collisionFaces"]
            locks.append(dict(car=car, node=names[node], node_faces_at_first_close=live.count(node),
                              target=owners[tuple(sorted(tri))], face=tri,
                              power_samples_below_1mm=len(close), first_close_s=data[close[0]]["t"],
                              clearance_mm=hits))
    locks.sort(key=lambda h: -h["power_samples_below_1mm"])
    return dict(scene=scene, samples=len(data), power_samples=len(power), strict_live_crossings=crossings,
                snapshots=frames, reverse_obstructions=locks, interior_side_changes=changes)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("rig", type=Path)
    ap.add_argument("trace", type=Path)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    try:
        report = inspect(args.rig, json.loads(args.trace.read_text()))
    except (ValueError, OSError, KeyError, TypeError, IndexError) as exc:
        ap.error(str(exc))
    if args.json:
        print(json.dumps(report, allow_nan=False))
    else:
        print("Live edge piercings", sum(r["intersections"] for r in report["strict_live_crossings"]))
        print("Sampled interior side changes", len(report["interior_side_changes"]))
        for row in report["snapshots"]:
            print("Sample", row["sample"], "at", round(row["time_s"], 3), "s")
            for i, car in enumerate(row["cars"]):
                print(" ", i, car["faceless_nodes"], "faceless colliders,", car["unbreakable_beam_hits"],
                      "beam hits,", car["withdrawal_hits"], "withdrawal obstructions")
        for h in report["reverse_obstructions"][:10]:
            print(h["car"], h["node"], "on", h["node_faces_at_first_close"], "faces vs", h["target"], h["face"],
                  h["power_samples_below_1mm"], "power samples within 1 mm of obstruction")
