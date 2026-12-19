"""Audit transverse floor support in an audited Vehicle Kit export.

Run python floor_sections.py RIG [RIG ...] [--json] [--strict] with NumPy.
At 50 mm intervals across each tunnel-to-sill stamping, compare the actual
constant-X cut with nearby body links. Use the two edge assumptions of strength.rs
on the isolated open sheet. The welded assembly may have different capacity.
Projected link yield is generous: even braces carrying other loads count.
A low ratio is evidence for review, not a multiplier for the generator.
The strict path test uses weld centroids. Actual spot proximity and paths
use the same cut graph as supplementary evidence, independent of the gate.
Proximity to a body node does not establish weld capacity or force transfer.
"""
import argparse
import json
import math
import struct
from collections import defaultdict, deque
from pathlib import Path

import numpy as np

NEAR = .080  # strength_wire::RUN_NEAR
PITCH = .050
LOW = .75  # Y1 lower band, used here as a one-sided diagnostic


def sheets(path, names):
    """Read the kit's packed, untransformed indexed triangles, in metres."""
    with path.open("rb") as f:
        magic, version, size, n, kind = struct.unpack("<4sIII4s", f.read(20))
        if (magic, version, size, kind) != (b"glTF", 2, path.stat().st_size, b"JSON"):
            raise ValueError("Expected kit GLB v2")
        doc = json.loads(f.read(n))
        length, tag = struct.unpack("<I4s", f.read(8))
        if tag != b"BIN\0" or length + f.tell() > size:
            raise ValueError("Missing GLB buffer")
        base = f.tell()

        def accessor(i, shape):
            a = doc["accessors"][i]
            v = doc["bufferViews"][a["bufferView"]]
            if (a["type"] != shape or "sparse" in a or "byteStride" in v
                    or v["buffer"] != 0 or a.get("normalized")):
                raise ValueError("Expected packed kit geometry")
            dtype = np.dtype({5126: "<f4", 5125: "<u4", 5123: "<u2"}[a["componentType"]])
            if (shape == "VEC3") != (dtype.kind == "f"):
                raise ValueError("Unexpected GLB component type")
            count = a["count"] * (3 if shape == "VEC3" else 1)
            offset = a.get("byteOffset", 0)
            if (offset + count * dtype.itemsize > v["byteLength"]
                    or v.get("byteOffset", 0) + v["byteLength"] > length):
                raise ValueError("Out-of-range GLB accessor")
            f.seek(base + v.get("byteOffset", 0) + offset)
            return np.fromfile(f, dtype=dtype, count=count).reshape(-1, 3)

        result = {}
        for i, mesh in enumerate(doc["meshes"]):
            name = mesh.get("name")
            if name not in names:
                continue
            nodes = [d for d in doc["nodes"] if d.get("mesh") == i]
            if (name in result or len(nodes) != 1
                    or any(k in nodes[0] for k in ("translation", "rotation", "scale", "matrix"))):
                raise ValueError(f"Ambiguous or transformed sheet {name}")
            pieces = []
            for p in mesh["primitives"]:
                if p.get("mode", 4) != 4:
                    raise ValueError("Expected GLB triangles")
                pts = accessor(p["attributes"]["POSITION"], "VEC3")
                pieces.append(pts[accessor(p["indices"], "SCALAR")])
            result[name] = np.concatenate(pieces).astype(float)
    if result.keys() != names:
        raise ValueError(f"Missing floor geometry {names - result.keys()}")
    return result


def section(triangles, x):
    """Intersect with a transverse station, counting vertices on one side."""
    dist = triangles[:, :, 0] - x
    side = dist >= 0
    hit = side != np.roll(side, -1, axis=1)
    u = dist[hit] / (dist - np.roll(dist, -1, axis=1))[hit]
    along = np.roll(triangles, -1, axis=1) - triangles
    seg = (triangles[hit] + u[:, None] * along[hit]).reshape(-1, 2, 3)
    return seg[np.linalg.norm(seg[:, 1] - seg[:, 0], axis=1) > 1e-8]


def runs(seg):
    """Straight runs separated by >30° bends, preserving each free end."""
    adj = defaultdict(set)
    for a, b in seg.round(7):
        a, b = tuple(a), tuple(b)
        if a != b:
            adj[a].add(b)
            adj[b].add(a)
    if not adj or any(len(n) > 2 for n in adj.values()):
        raise ValueError("Empty or branched section")
    while adj:
        start = next((p for p in adj if len(adj[p]) == 1), None)
        if start is None:
            raise ValueError("Closed cells require a separate collapse check")
        chain = [start]
        while True:
            neighbours = adj.pop(chain[-1])
            if len(chain) > 1:
                neighbours.remove(chain[-2])
            if not neighbours:
                break
            chain.append(neighbours.pop())
        delta = np.diff(chain, axis=0)
        length = np.linalg.norm(delta, axis=1)
        uv = delta / length[:, None]
        split = np.flatnonzero((uv[:-1] * uv[1:]).sum(axis=1) < math.cos(math.pi/6)) + 1
        strips = np.split(length, split)
        for i, strip in enumerate(strips):
            yield float(strip.sum()), i in (0, len(strips) - 1)


def winter(width, free, thickness, young, sy):
    """N under axial compression. Match winter_outstanding / winter_effective_width."""
    k, cutoff, factor = (.43, .748, .188) if free else (4., .673, .22)
    critical = k * math.pi**2 * young / (12 * (1 - .3**2)) * (thickness/width)**2
    lam = math.sqrt(sy / critical)
    rho = 1. if lam <= cutoff else min(1., (lam - factor) / lam**2)
    return width * thickness * sy * rho


def crossings(seg, x, pos, beams):
    """Use the closest point on the actual cut, not a part's bounding box."""
    d = seg[:, 1] - seg[:, 0]
    l2 = (d*d).sum(axis=1)
    result = []
    for i, j, force in beams:
        a, b = pos[i], pos[j]
        if not min(a[0], b[0]) <= x < max(a[0], b[0]):
            continue
        p = a + (b-a) * ((x-a[0]) / (b[0]-a[0]))
        delta = p - seg[:, 0]
        u = np.clip((delta*d).sum(axis=1) / l2, 0., 1.)
        miss = np.linalg.norm(delta - u[:, None]*d, axis=1).min()
        if miss <= NEAR:
            projected = force * abs(b[0]-a[0]) / np.linalg.norm(b-a)
            result.append(dict(nodes=[i, j], mm=round(1000*miss, 2), projectedN=round(projected, 2)))
    return result


def support_path(graph, starts, stops):
    """Shortest witness with distinct tunnel and sill nodes, deterministic on ties."""
    queue = deque([[node] for node in sorted(starts)])
    visited = set(starts)
    while queue:
        path = queue.popleft()
        for other in sorted(graph[path[-1]] - visited):
            if other in stops:
                return path + [other]
            visited.add(other)
            queue.append(path + [other])
    return []


def continuity(rows, pos, ends):
    """Require each spanning link close at every sampled cut it crosses."""
    centres, spots, witness = [], [], []
    nodes = list(pos)
    xyz = np.array([pos[n] for n in nodes])
    for points in ends:
        points = np.atleast_2d(points)
        centre = points.mean(axis=0)
        distances = np.linalg.norm(xyz-centre, axis=1)
        centres.append({n for n, d in zip(nodes, distances) if d <= NEAR})
        # Count each distinct weld site once, even if it has multiple nodes nearby.
        gap = np.linalg.norm(xyz[None, :, :]-points[:, None, :], axis=2)
        spots.append({n for n, d in zip(nodes, gap.min(axis=0)) if d <= NEAR})
        covered = int((gap.min(axis=1) <= NEAR).sum())
        witness.append(dict(xyzM=centre.tolist(), nearest=nodes[distances.argmin()],
                            missMm=round(float(distances.min())*1000, 2),
                            spotMissMm=round(float(gap.min())*1000, 2),
                            spotsInReach=covered, spotCount=len(points),
                            spotFraction=covered / len(points)))
    edges = defaultdict(set)
    for row in rows:
        for b in row['links']:
            edges[tuple(b['nodes'])].add(row['xMm'])
    graph = defaultdict(set)
    for (a, b), good in edges.items():
        lo, hi = sorted([pos[a][0], pos[b][0]])
        if all(row['xMm'] in good for row in rows if lo <= row['xMm']/1000 < hi):
            graph[a].add(b)
            graph[b].add(a)
    return witness, bool(support_path(graph, *centres)), support_path(graph, *spots)


def assess(part, triangles, ends, pos, beams):
    name = part['name']
    delta = triangles[:, 1:] - triangles[:, :1]
    area = .5 * np.linalg.norm(np.cross(delta[:, 0], delta[:, 1]), axis=1).sum()
    if not (np.isfinite(triangles).all() and
            math.isclose(area, part['area_m2'], rel_tol=1e-4) and
            np.allclose(triangles.min((0, 1)), part['box_lo_m'], atol=1e-5) and
            np.allclose(triangles.max((0, 1)), part['box_hi_m'], atol=1e-5)):
        raise ValueError(f"{name}: drawn geometry does not match source area and bounds")
    props = part['thickness_m'], part['material']['e_pa'], part['material']['yield_pa']
    if not all(math.isfinite(v) and v > 0 for v in props):
        raise ValueError(f"{name}: invalid sheet material")
    rows, issues = [], []
    lo, hi = sorted(points.mean(axis=0)[0] for points in ends)
    for k in range(math.floor(lo / PITCH)+1, math.ceil(hi / PITCH)):
        mm = round(1000*k*PITCH)
        x = mm/1000.
        seg = section(triangles, x)
        if not len(seg):
            issues.append(f"no sheet at {mm} mm")
            continue
        strips = list(runs(seg))
        lower = sum(winter(width, free, *props) for width, free in strips)
        upper = sum(winter(width, False, *props) for width, _ in strips)
        links = crossings(seg, x, pos, beams)
        capacity = sum(item['projectedN'] for item in links)
        low = bool(capacity < LOW*lower)
        if low:
            issues.append(f"low projected yield at {mm} mm")
        rows.append(dict(xMm=mm, wallMm=round(1000*sum(w for w, _ in strips), 2),
                         freeEndsN=round(lower, 1), supportedN=round(upper, 1),
                         coarseN=round(capacity, 1), ratio=round(capacity/lower, 4),
                         low=low, links=links))
    if not rows:
        raise ValueError(f"{name}: no transverse stations between welds")
    witnesses, connected, spot_path = continuity(rows, pos, ends)
    if not connected:
        issues.append("no local tunnel-to-sill path")
    return dict(name=name, tunnel=witnesses[0], sill=witnesses[1], connected=connected,
                sections=rows, issues=issues, spotConnected=bool(spot_path), spotPath=spot_path)


def welds(model, part_id, prefix):
    ids = {p["id"] for p in model["parts"] if p["name"].startswith(prefix)}
    pts = [p for join in model["joins"]
           if join["kind"] == "spotweld" and part_id in (join["a"], join["b"])
           and {join["a"], join["b"]} & ids for p in join["points_m"]]
    if not pts or not np.isfinite(pts).all():
        raise ValueError(f"Missing {prefix} welds for part {part_id}")
    return np.unique(pts, axis=0)


def audit(rig):
    def read(p):
        return json.loads((rig / p).read_bytes())

    model = read('audit/model.json')
    car = model['name']
    body = car + '_body'
    exported = read(f'{car}/{body}.jbeam')[body]
    pos = {key: np.array([x, z, -y]) for key, x, y, z, *_ in exported['nodes'][1:]}
    if not pos or not all(np.isfinite(p).all() for p in pos.values()):
        raise ValueError("Invalid exported body nodes")
    beams = []
    for a, b, spec in exported['beams'][1:]:
        if a not in pos or b not in pos or spec['beamType'] != '|NORMAL':
            continue
        force = float(spec['beamDeform'])
        if spec['beamStrength'] != 'FLT_MAX':
            force = min(force, float(spec['beamStrength']))
        if not math.isfinite(force) or force <= 0 or not spec['beamSpring'] > 0:
            raise ValueError(f"Unrated body link {a}–{b}")
        beams.append((a, b, force))
    parts = {}
    for part in model['parts']:
        if part['name'].startswith('floor_cross_member_'):
            dx, dy, dz = np.subtract(part['box_hi_m'], part['box_lo_m'])
            if dx > max(dy, dz):  # ignore longitudinal floor reinforcements
                parts[part['name']] = part
    if not parts:
        raise ValueError("No transverse floor stampings")
    meshes = sheets(rig / f"{car}/{car}.glb", set(parts))
    members = []
    for name, part in parts.items():
        ends = [welds(model, part['id'], prefix) for prefix in ('tunnel_', 'sill_')]
        members.append(assess(part, meshes[name], ends, pos, beams))
    return dict(rig=str(rig), pitchMm=1000*PITCH, reachMm=1000*NEAR, minimumRatio=LOW,
                members=members, passed=not any(z['issues'] for z in members))


def require_midsize_paths(report):
    """All four stamped members must carry a local path between actual welds."""
    members = report['members']
    names = {f"floor_cross_member_{side}{suffix}" for side in "lr" for suffix in ("", "_2")}
    if len(members) != len(names) or {m["name"] for m in members} != names:
        raise ValueError("Expected both pairs of midsize floor crossmembers")
    for member in members:
        if not member["spotConnected"] or not member["tunnel"]["spotCount"] or (
            member["tunnel"]["spotsInReach"] != member["tunnel"]["spotCount"]
        ):
            raise ValueError(f"Missing tunnel weld support or path to sill on {member['name']}")


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('rig', type=Path, nargs='+')
    cli.add_argument('--strict', action='store_true', help='exit 1 on any review item')
    cli.add_argument('--json', action='store_true', help='include all cut and beam details')
    cli.add_argument('--require-midsize-paths', action='store_true',
                     help='require both pairs, complete tunnel support and a path to a sill weld')
    args = cli.parse_args(argv)
    reports = [audit(rig) for rig in args.rig]
    if args.require_midsize_paths:
        for report in reports:
            require_midsize_paths(report)
    if args.json:
        print(json.dumps(reports, allow_nan=False))
    else:
        print(f"X cuts every {PITCH*1000:g} mm. Review below {LOW:.0%} of isolated sheet collapse "
              f"load or missing centroid path within {NEAR*1000:g} mm. "
              "Spot checks are supplementary.")
        for report in reports:
            print(report['rig'])
            for m in report['members']:
                worst = min(m['sections'], key=lambda r: r['ratio'])
                low = sum(r['low'] for r in m['sections'])
                print(f"  {m['name']}  centroid miss (tunnel/sill) {m['tunnel']['missMm']:.1f}/"
                      f"{m['sill']['missMm']:.1f} mm  path {'yes' if m['connected'] else 'no'}"
                      f"  low {low}/{len(m['sections'])}  worst {worst['xMm']} mm"
                      f"  {worst['coarseN']/1000:.1f} / {worst['freeEndsN']/1000:.1f} kN"
                      f"  {'REVIEW' if m['issues'] else 'OK'}")
                counts = '  '.join(f"{end} {m[end]['spotsInReach']}/{m[end]['spotCount']}"
                                   f" (nearest {m[end]['spotMissMm']:.1f} mm)"
                                   for end in ('tunnel', 'sill'))
                print(f"    spots in reach  {counts}  path {' → '.join(m['spotPath']) or 'none'}")
    return int(args.strict and not all(r['passed'] for r in reports))


if __name__ == '__main__':
    raise SystemExit(main())
