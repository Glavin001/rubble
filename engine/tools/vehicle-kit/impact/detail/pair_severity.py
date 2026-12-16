"""Sample strict triangle cuts on opposing packed visual parts at 60 Hz.

From engine/ with NumPy:
  python3 -I tools/vehicle-kit/impact/detail/pair_severity.py RIG offset.nodes.json --json cuts.json

Checks both directions for the left lamp housing against selected nose
primitives, plus paint against opposing bumper steel. Never infers a solid
interior, penetration depth or impulse from these open sheets. This is the
packed binding before render-time folds, tear/discard and visibility.

First and second mean car A and car B. Owner labels refer to all nonzero
skin influences per primitive. Fragment numbers are local to each vehicle.
Mixed supports stay separate. Occupancy weights each positive sample by
1/60 s. Span is the time from first to last observation within a consecutive
run. Neither establishes contact between samples. For an isolated hit only
the sample is known. Use sample_runs to compare duration at the same cadence.
"""
import argparse
import json
from pathlib import Path
import runpy

import numpy as np

nose = runpy.run_path(str(Path(__file__).with_name("pair_noses.py")))
prep, pair, arch = nose["prep"], nose["pair"], nose["paint"]["arch"]
LAMP = "headlamp_l"
COVER = "bumper_cover_front_c"
STEEL = "bumper_beam_front_"


def cut_points(a, b):
    """The two possible cuts on each triangle pair, excluding edge coincidences."""
    starts = np.zeros((len(a), 3))
    ends = np.zeros_like(starts)
    counts = np.zeros(len(a), int)
    for left, right in ((a, b), (b, a)):
        x, y, z = right.transpose(1, 0, 2)
        u, v = y-x, z-x
        for i in range(3):
            p = left[:, i]
            d = left[:, (i+1) % 3]-p
            h, t = np.cross(d, v), np.cross(p-x, u)
            det = (u*h).sum(1)
            with np.errstate(divide="ignore", invalid="ignore"):
                f = (v*t).sum(1)/det
                r, s = ((p-x)*h).sum(1)/det, (d*t).sum(1)/det
                valid = ((np.abs(det) >= 1e-12) & (np.minimum.reduce([r, s, 1-r-s]) > 1e-5)
                         & (np.minimum(f, 1-f)*np.linalg.norm(d, axis=1) > 1e-5))
            first = valid & (counts == 0)
            starts[first] = p[first] + f[first, None]*d[first]
            ends[valid] = p[valid] + f[valid, None]*d[valid]
            counts[valid] += 1
    return starts, ends, counts


def severity(a, b):
    """Total strict cut length in mm, counting each triangle pair once.

    Two endpoints are required per segment. Coplanar faces, tangencies and
    cuts near mesh edges can be missed. Multiple layers contribute separately.
    The maximum single-axis span of all strict points includes empty space
    if patches are disconnected. Neither measure is a penetration depth.
    """
    lo, hi = np.maximum(a[0].min(0), b[0].min(0)), np.minimum(a[0].max(0), b[0].max(0))
    if (lo > hi).any():
        return None
    tris = []
    for pts, faces in (a, b):
        tri = pts[faces]
        keep = ((tri.max(1) >= lo) & (tri.min(1) <= hi)).all(1)
        if not keep.any():
            return None
        tris.append(tri[keep])
    first, second = tris
    i, j = arch["candidates"](first, second)
    if not len(i):
        return None
    start, end, cuts = cut_points(first[i], second[j])
    if not cuts.any():
        return None
    good = cuts == 2
    xyz = np.concatenate((start[cuts > 0], end[good]))
    length = np.linalg.norm(start[good]-end[good], axis=1).sum()
    return dict(length_mm=float(length*1000), axis_span_mm=float(np.ptp(xyz, axis=0).max()*1000),
                segments=int(good.sum()), incomplete=int(((cuts > 0) & ~good).sum()),
                point_m=xyz[0].tolist())


def owner(support, fragments):
    """Use all nonzero position and tangent influences on the primitive."""
    if fragments is None:
        raise ValueError("missing fragment classification")
    labels = {fragments.get(n) for n in support}
    if len(labels) != 1:
        return "mixed"
    first = labels.pop()
    return "main" if first is None else f"fragment-{first}"


def runs(ids):
    """Inclusive runs of consecutive sample IDs. No interpolation over gaps."""
    periods = []
    for i in sorted(set(ids)):
        if periods and periods[-1][1] + 1 == i:
            periods[-1][1] = i
        else:
            periods.append([i, i])
    return periods


def summary(rows):
    """Time coverage and severity per oriented pair with unchanged owner labels."""
    groups = {}
    for row in rows:
        key = (row["first"], row["second"], *row["owners"])
        groups.setdefault(key, []).append(row)
    result = []
    for (first, second, a, b), hits in sorted(groups.items()):
        periods = runs(row["sample"] for row in hits)
        n = sum(hi-lo+1 for lo, hi in periods)
        peak = max(hits, key=lambda h: h["length_mm"])
        result.append(dict(first=first, second=second, owners=[a, b], sample_runs=periods,
                           hit_samples=n, sampled_occupancy_ms=n*1000/60,
                           longest_observed_span_ms=max(hi-lo for lo, hi in periods)*1000/60,
                           peak_length_mm=peak["length_mm"], peak_sample=peak["sample"],
                           peak_axis_span_mm=max(row["axis_span_mm"] for row in hits)))
    return result


def inspect(rig, trace, stop=None):
    digest = prep["rig_digest"](rig, nose["paint"]["read"](rig / "files.json"))
    if stop is not None and not 0 < stop <= len(trace["data"]):
        raise ValueError("stop must fit the recorded sequence")
    data = trace["data"][:stop]
    if trace["rigDigest"] != digest or not data:
        raise ValueError("need a matched rig and recording")
    index = arch["build"]["scene_nodes"](rig)
    rest, _ = pair["load_rig"](rig)
    times = np.asarray([s["t"] for s in data])
    if list(rest) != list(index) or not np.allclose(times, np.arange(len(data))/60, rtol=0, atol=1e-5):
        raise ValueError("invalid node order or frame times")
    nodes = np.asarray([[prep["skin"]["positions"](c["n"], len(index)) for c in s["cars"]]
                        for s in data])
    if nodes.shape != (len(data), 2, len(index), 3) or not np.isfinite(nodes).all():
        raise ValueError("expected two finite cars")
    for p in nodes[0]:
        prep["skin"]["check_rest"](list(rest.values()), p)
    base = rig / "kit_midsize/kit_midsize"
    pairs = {(LAMP, name) for name, _ in nose["parts"]}
    pairs.update((COVER, name) for name, _ in nose["parts"] if name.startswith(STEEL))
    pairs |= {(b, a) for a, b in pairs}
    meshes = {}
    for name, mat in nose["parts"]:
        _, f, binding = arch["arch"]["mesh"](base, name, mat, index, nodes[0])
        support = arch["arch"]["influences"](index, binding, f)
        if not support:
            raise ValueError(f"{name} has no packed support")
        meshes[name] = f, binding, support
    rows, transitions, last = [], [], {}
    for start in range(0, len(data), 8):
        block = nodes[start:start+8].reshape(-1, len(index), 3)
        vertices = {name: prep["draw"](block, b) for name, (_, b, _) in meshes.items()}
        if not all(np.isfinite(v).all() for v in vertices.values()):
            raise ValueError("invalid packed position")
        for i in range(len(block)//2):
            sample = start+i
            row = data[sample]
            for k, car in enumerate(row["cars"]):
                fragments = pair["fragments"](car, row["t"], list(index))
                for name, (_, _, support) in meshes.items():
                    label = owner(support, fragments)
                    if last.get((k, name), "main") != label:
                        transitions.append(dict(sample=sample, car=k, part=name, owner=label))
                    last[k, name] = label
            for a, b in sorted(pairs):
                hit = severity((vertices[a][2*i], meshes[a][0]), (vertices[b][2*i+1], meshes[b][0]))
                if hit:
                    rows.append(dict(sample=sample, first=a, second=b,
                                     owners=[last[0, a], last[1, b]], **hit))
    return dict(query=trace["query"], rigDigest=digest, samples=len(data), primitives=nose["parts"],
                sample_hz=60, pairs=sorted(pairs), ownership_changes=transitions,
                summary=summary(rows), hits=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("rig", type=Path)
    p.add_argument("trace", type=Path)
    p.add_argument("--json", type=Path, required=True)
    p.add_argument("--stop", type=int, help="first omitted sample (default: all recorded samples)")
    args = p.parse_args()
    result = inspect(args.rig, json.loads(args.trace.read_text()), args.stop)
    args.json.write_text(json.dumps(result, allow_nan=False))
    print(len(result["hits"]), "pair observations in", result["samples"], "samples")
