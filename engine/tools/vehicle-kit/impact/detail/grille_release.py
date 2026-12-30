"""Look for a torn rim still spanned by the same patch of painted cover or trim.

Run from engine/ with NumPy. Example
  python3 -I tools/vehicle-kit/impact/detail/grille_release.py RIG offset.nodes.json

The recorder samples collision faces and break groups, not per-vertex GPU
history. This is an ownership and topology witness, not a pixel test. An
edge growing longer is not a measured hole width or a tear in a real car.
"""
import argparse
from collections import defaultdict
import itertools
import json
from pathlib import Path
import runpy
from urllib.parse import parse_qs

import numpy as np

root = Path(__file__).resolve().parent
prep = runpy.run_path(str(root / "prepare.py"))
pair = runpy.run_path(str(prep["KIT"] / "pair_crossings.py"))
cover = "kit_midsize_bumper_F"


def rim(part):
    """Only a sole incident face gives an unambiguous inward reference."""
    adjacent = defaultdict(list)
    for tri in pair["panel"]["panel_faces"]({cover: part}, "bumper_F"):
        for a, b, c in [(tri[i-2], tri[i-1], tri[i]) for i in range(3)]:
            adjacent[tuple(sorted((a, b)))].append(c)
    out = {}
    for a, b, spec in part["beams"][1:]:
        opp = adjacent.get(tuple(sorted((a, b))), [])
        if len(opp) != 1 or not spec.get("rubbleBreakAtExpansion") or spec.get("breakGroupType"):
            continue
        group = spec.get("breakGroup")
        if not isinstance(group, str) or not group or group in out:
            raise ValueError("Expected a unique primary group for each tensile rim edge")
        out[group] = (a, b, opp[0])
    return out


def patch(faces, a, b):
    """Require a path of live triangles sharing whole edges, even around a tear."""
    pending = set(faces)
    while pending:
        current = pending.pop()
        island = set(current)
        edges = set(itertools.combinations(sorted(current), 2))
        while True:
            next_faces = {t for t in pending if not edges.isdisjoint(itertools.combinations(sorted(t), 2))}
            if not next_faces:
                break
            pending -= next_faces
            island.update(*next_faces)
            for tri in next_faces:
                edges.update(itertools.combinations(sorted(tri), 2))
        if a in island and b in island:
            return island
    return set()


def meshes(base, part, index):
    """One position vote per vertex using only positive packed weights."""
    nodes = [r[0] for r in part["nodes"][1:]]
    columns = {index[n]: i for i, n in enumerate(nodes)}
    results = []
    for name, *_ in part["flexbodies"][1:]:
        skin = prep["skin"]["hood_skin"](base.with_suffix(".rskin"), index, name)
        votes = np.zeros((len(skin), len(columns)))
        for i, (weights, _) in enumerate(skin):
            for n, w, *_ in weights:
                if n not in columns:
                    raise ValueError(f"Foreign cover support on {name}")
                votes[i, columns[n]] += max(w, 0.)
        total = votes.sum(1)
        if (total <= 0).any():
            raise ValueError(f"Missing positive position votes on {name}")
        votes /= total[:, None]
        start = 0
        for mat, pts, tris in prep["view"]["primitives"](base.with_suffix(".glb"), name):
            stop = start + len(pts)
            results.append((name, mat, np.array(pts), np.array(tris), votes[start:stop]))
            start = stop
        if start != len(skin):
            raise ValueError(f"Primitive and skin counts differ on {name}")
    return nodes, results


def bridge(pts, tris, majority, triangle):
    """Find a connected run across the outer half of a retired rim face.

    Measure in its rest plane. Limit projection depth to one edge length
    so the opposite side of the assembly cannot count as a crossing.
    Require a path between the left and right quarters of the edge.
    """
    a, b, c = triangle
    x = b - a
    y = c - (a + b) / 2
    normal = np.cross(x, y)
    if np.linalg.norm(normal) < 1e-10:
        raise ValueError("Degenerate rim triangle")
    normal *= np.linalg.norm(x) / np.linalg.norm(normal)
    u, v, z = ((pts - (a + b) / 2) @ np.linalg.inv(np.stack((x, y, normal)))).T
    near = (abs(u) <= .5) & (v >= 0) & (v <= .5) & (abs(z) <= 1)
    runs = tris[(near & majority)[tris].all(axis=1)]
    edges = defaultdict(set)
    for tri in runs.tolist():
        for i in tri:
            edges[i].update(tri)
    previous = {i: None for i in edges if u[i] <= -.25}
    todo = list(previous)
    for i in todo:
        if u[i] >= .25:
            path = [i]
            while previous[path[-1]] is not None:
                path.append(previous[path[-1]])
            return path[::-1]
        for j in sorted(edges[i]):
            if j not in previous:
                todo.append(j)
                previous[j] = i
    return []


def inspect(rig, trace):
    options = parse_qs(trace["query"])
    if any(options.get(k) != [v] for k, v in (("car", "kit_midsize"), ("sheetFracture", "1"),
                                              ("visual", "full"), ("cars", "2"))):
        raise ValueError("Expected a full two-car sheet-fracture recording")
    digest = prep["rig_digest"](rig, json.loads((rig / "files.json").read_text()))
    if trace["rigDigest"] != digest:
        raise ValueError("Recording and rig digest differ")
    base = rig / "kit_midsize/kit_midsize"
    part = json.loads((base.parent / f"{cover}.jbeam").read_text())[cover]
    rest, owners = pair["load_rig"](rig)
    index = {n: i for i, n in enumerate(rest)}
    nodes, drawings = meshes(base, part, index)
    edges = rim(part)
    if not edges or not drawings:
        raise ValueError("Missing fracturing cover or drawing")
    times = [f["t"] for f in trace["data"]]
    if (not times or times[0] != 0 or not np.isfinite(times).all() or (np.diff(times) <= 0).any()
            or any(len(f["cars"]) != 2 for f in trace["data"])):
        raise ValueError("Expected spawn and ordered two-car samples")
    result = []
    for vehicle in [0, 1]:
        frames = [f["cars"][vehicle] for f in trace["data"]]
        poses = np.array([prep["skin"]["positions"](s["n"], len(index)) for s in frames])
        prep["skin"]["check_rest"](list(rest.values()), poses[0])
        if not np.isfinite(poses).all():
            raise ValueError("Non-finite pose")
        before = {t for t, owner in owners.items() if owner == "bumper_F"}
        original = before
        members = set(nodes)
        events = {}
        for i, row in enumerate(frames):
            live = pair["panel"]["surviving"](row, list(rest))
            faces = {t for t in live if set(t) <= members}
            if not faces <= before or (i == 0 and faces != before):
                raise ValueError("Missing or reactivated cover geometry")
            before = faces
            for damaged in row["retention"]["damaged"]:
                group = damaged["name"]
                if group not in edges or damaged["firstReleasedS"] is None:
                    continue
                a, b, c = edges[group]
                if (not 0 < damaged["firstReleasedS"] <= times[i]
                        or not damaged["broken"] == damaged["total"] > 0):
                    raise ValueError(f"Inconsistent release evidence for {group}")
                if tuple(sorted((a, b, c))) in faces:
                    continue
                span = np.linalg.norm(poses[i, index[a]] - poses[i, index[b]])
                event = events.setdefault(group, dict(group=group, edge=[a, b], opposite=c,
                    first_sample=i, first_s=times[i], rest_mm=1000*np.linalg.norm(np.subtract(rest[a], rest[b])),
                    peak_mm=0., connected_peak=None))
                event.update(last_mm=1000*span, peak_mm=max(event["peak_mm"], 1000*span))
                current = event["connected_peak"]
                if current and current["span_mm"] >= span * 1000:
                    continue
                island = patch(faces, a, b)
                if not island:
                    continue
                cols = [n in island for n in nodes]
                peak = dict(sample=i, t=times[i], span_mm=span * 1000, surface_nodes=sorted(island), paths=[])
                for mesh, mat, points, tris, votes in drawings:
                    # Exclude depth braces from this lower bound. A strict
                    # majority on the surviving faces alone suffices even
                    # if every off-surface vote chooses another fragment.
                    support = votes[:, cols].sum(axis=1)
                    majority = support > .5
                    path = bridge(points, tris, majority, np.array([rest[n] for n in (a, b, c)]))
                    if path:
                        peak["paths"].append(dict(mesh=mesh, material=mat, vertices=path,
                                                  min_vote=float(support[path].min())))
                event["connected_peak"] = peak
        result.append(dict(car=vehicle, initial_faces=len(original), final_faces=len(before),
                           retired_faces=sorted(original - before), events=list(events.values())))
    return dict(rigDigest=digest, samples=len(times), cars=result,
                note="Spans are endpoint distances. Paths predict shared patch ownership before rendering, "
                     "not observed pixels, a measured physical opening or a tear trajectory.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rig", type=Path)
    parser.add_argument("trace", type=Path)
    options = parser.parse_args()
    print(json.dumps(inspect(options.rig, json.loads(options.trace.read_text())), allow_nan=False))
