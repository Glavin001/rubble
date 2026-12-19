"""Independent B2 geometry check for the reduced three-tile CPU rig."""
import json
from math import hypot, isfinite

from contracts import require, validate

AXES = ((1, 0, 0), (0, 1, 0), (0, 0, 1))


def dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def cross(a, b):
    return tuple(a[i-2]*b[i-1] - a[i-1]*b[i-2] for i in range(3))


def projected_radius(box, axis):
    return sum(h * abs(dot(u, axis)) for u, h in zip(zip(*box["rotation"]), box["half"]))


def lane_margin(box, lane):
    # Sweep a 100 mm square section along Y through the full 200 mm wall.
    return sweep_margin(box, (.6 * lane, 0, 0), (.05, .1, .05))


def sweep_margin(box, center, half):
    # The swept volume is an axis-aligned box. The other box can rotate.
    # Positive means separated on at least one of the 15 candidate axes.
    # This is an axis margin, not an estimate of Euclidean distance.
    delta = [v - c for v, c in zip(box["center"], center)]
    basis = tuple(zip(*box["rotation"]))
    axes = (*AXES, *basis, *(cross(a,b) for a in AXES for b in basis))
    gaps = []
    for axis in axes:
        length = hypot(*axis)
        if length == 0:
            continue
        sweep = dot(half, map(abs,axis))
        gaps.append((abs(dot(delta,axis)) - projected_radius(box,axis) - sweep)/length)
    return max(gaps)


def check_box(b, half):
    rot = b["rotation"]
    require(b["half"] == half and type(b["anchored"]) is bool and
            all(len(v) == 3 and all(type(x) in (int,float) and isfinite(x) for x in v)
                for v in [b["center"], *rot]), "invalid box")
    require(len(rot) == 3 and abs(dot(cross(rot[0],rot[1]),rot[2])-1) < 1e-10
            and all(abs(hypot(*u)-1) < 1e-10 for u in rot)
            and all(abs(dot(u,v)) < 1e-10 for i,u in enumerate(rot) for v in rot[:i]),
            "invalid rigid transform")


def measure(r):
    require(r["steps"] == 600 and r["dt"] == .0001 and r["gap"] == .001
            and r["density"] == 2400, "changed target, clearance or duration")
    boxes = r["boxes"]
    require(sorted(b["id"] for b in boxes) == [[0,i] for i in range(6)]+[[1,0]],
            "missing or duplicate body")
    for b in boxes:
        check_box(b, [.1]*3)
    source, = [b for b in boxes if b["id"] == [1,0]]
    rear = source["center"][1] - projected_radius(source, AXES[1]) - .1
    lanes = [min(lane_margin(b,i) for b in boxes) for i in (-1,1)]
    mass = sum(.2**3*r["density"] for b in boxes if b["id"][0] == 0 and b["anchored"])
    return [rear, *lanes, mass]


def observations(log):
    records = [json.loads(line[6:]) for line in log.splitlines() if line.startswith("route ")]
    runs = {}
    for r in records:
        lane, = r["lanes"]
        runs[lane,r["speed"]] = measure(r)
    require(len(records) == 4 and set(runs) == {(s,v) for s in (-1,1) for v in (.1,12)},
            "need four independent shots")
    return [dict(weak=runs[s,.1], left=runs[-1,12], right=runs[1,12]) for s in (-1,1)]


def check(log):
    for values in observations(log):
        try:
            validate("B2", values)
        except ValueError as e:
            return [f"{e} · rear, left, right (m), supported mass (kg) · {values}"]
