"""Audit detached wall fragments in B2 walk.json, independent of player clearance.

Run python3 -B engine/tools/acceptance/debris.py PATH/TO/walk.json.
Only sampled poses and independently moving, unsupported wall components count.
Depth is the minimum translation needed to separate two recorded boxes, in mm.
It includes any modeled compression. The independent centre test rejects gross penetration
without interpreting shallow compression as a crossing.
"""
import argparse
from itertools import combinations
import json
from math import dist, hypot
from pathlib import Path

from contracts import require
from lanes import stock, supports
from route import check_box, cross, dot, projected_radius


def separation(a, b):
    """Signed SAT margin in metres. Zero is touch, negative is overlap."""
    left = tuple(zip(*a["rotation"]))
    right = tuple(zip(*b["rotation"]))
    axes = (*left, *right, *(cross(u, v) for u in left for v in right))
    delta = [x-y for x, y in zip(a["center"], b["center"])]
    return max((abs(dot(delta, n)) - projected_radius(a, n) - projected_radius(b, n)) / length
               for n in axes if (length := hypot(*n)) > 0)


def centre_depth(a, b):
    """Signed distance inside the nearest face of b from a's centre."""
    delta = [x-y for x,y in zip(a["center"], b["center"])]
    return min(h-abs(dot(delta,n)) for h,n in zip(b["half"],zip(*b["rotation"])))


def loose_pairs(boxes, edges, broken):
    """Reconstruct connected components even after they lose both supports."""
    reached = supports(edges, broken, len(boxes))
    require(all(b["anchored"] == (i in reached) for i, b in boxes.items()),
            "support disagrees with remaining wall joints")
    groups = {i:i for i in boxes if i not in reached}
    for i, j in edges - broken:
        if i in groups and groups[i] != groups[j]:
            old, new = groups[i], groups[j]
            groups = {k:(new if g == old else g) for k, g in groups.items()}
    for i, j in combinations(sorted(groups), 2):
        if groups[i] != groups[j]:
            yield i, j


def audit(shot, start=400):
    """Peak overlap per detached pair since the first attempted crossing."""
    centers, edges = stock(shot["braced"])
    expected = set(range(len(centers)))
    half = [.2, .1, shot["height"]/2]
    diameter = 2*hypot(*half)
    peaks = {}
    deepest = None
    prior = set()
    step = -1
    samples = 0
    for frame in shot["frames"]:
        require(frame["step"] > step, "non-monotonic recording")
        step = frame["step"]
        broken = {tuple(sorted(p)) for p in frame["breaks"]}
        require(prior <= broken <= edges and len(broken) == len(frame["breaks"]),
                "invalid wall fracture history")
        prior = broken
        if step < start:
            continue
        samples += 1
        boxes = {b["id"][1]: b for b in frame["boxes"] if b["id"][0] == 0}
        require(set(boxes) == expected and len(frame["boxes"]) == len(expected)+1
                and sum(b["id"] == [1,0] for b in frame["boxes"]) == 1,
                "missing or duplicate wall piece or ram")
        for b in boxes.values():
            check_box(b, half)
        for i, j in loose_pairs(boxes, edges, broken):
            a, b = boxes[i], boxes[j]
            if dist(a["center"], b["center"]) > diameter:
                continue
            depth = -separation(a, b)
            if depth > 0:
                for source, target in ((i,j),(j,i)):
                    inside = centre_depth(boxes[source],boxes[target])
                    if inside > 0 and (deepest is None or inside*1000 > deepest["inside_mm"]):
                        deepest = dict(source=source,target=target,step_ms=step,inside_mm=inside*1000)
            if depth > peaks.get((i, j), (0,))[0]:
                peaks[i, j] = depth, step
    require(samples > 0, "no recorded samples in interval")
    results = sorted(peaks.items(), key=lambda item: -item[1][0])
    return dict(deepest=deepest,height_m=6*shot["height"], lane=shot["lane"], ties=len(shot.get("ties", [])),
                start_ms=start, end_ms=step, samples=samples,
                peaks=[dict(pair=pair, depth_mm=1000*d, step_ms=t)
                       for pair, (d, t) in results])


def annotate(shot, report):
    hit = report["deepest"]
    shot["debrisHit"] = hit
    # The most compressed pair need not contain the deepest centre.
    # Follow the same IDs through the run, even before their joints fail.
    peak = next(iter(report["peaks"]), None)
    shot["debrisPeak"] = None
    if peak:
        i, j = peak["pair"]
        shot["debrisPeak"] = dict(peak, source=i, target=j)
    for event in (hit, shot["debrisPeak"]):
        if event:
            margins = []
            for frame in shot["frames"]:
                boxes = {b["id"][1]: b for b in frame["boxes"] if b["id"][0] == 0}
                margins.append(1000 * separation(boxes[event["source"]], boxes[event["target"]]))
            event["margin_mm"] = margins


def check_walk(shots):
    """Require the centres of separate loose pieces to stay outside each other."""
    issues = []
    for shot in shots:
        report = audit(shot)
        annotate(shot, report)
        hit = report["deepest"]
        if hit:
            issues.append(f"{6*shot['height']:.2f} m wall, lane {shot['lane']}, "
                          f"{len(shot['ties'])} ties: block {hit['source']} centre "
                          f"{hit['inside_mm']:.2f} mm inside block {hit['target']} at {hit['step_ms']} ms")
    return issues


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--start-ms", type=int, default=400)
    parser.add_argument("--json", action="store_true", help="all pairs in machine-readable form")
    args = parser.parse_args()
    data = json.loads(args.recording.read_text())
    rows = [audit(s, args.start_ms) for s in (data if isinstance(data, list) else [data])]
    if args.json:
        print(json.dumps(rows, indent=2))
    else:
        for r in rows:
            print(f"{r['height_m']:.2f} m · lane {r['lane']} · {r['ties']} ties · "
                  f"{r['samples']} samples from {r['start_ms']}–{r['end_ms']} ms")
            for p in r["peaks"][:3]:
                print(f"  {p['pair']} · {p['depth_mm']:.3f} mm at {p['step_ms']} ms")
            if not r["peaks"]:
                print("  No sampled overlap between detached components")
