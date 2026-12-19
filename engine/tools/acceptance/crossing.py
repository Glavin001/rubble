"""Recheck a recorded segment through a finite triangle with exact rationals."""
from fractions import Fraction
import math


def strict_crossing(xyz):
    """True only for an interior intersection, excluding coplanar and grazing hits.

    Work on the actual binary coordinates saved in the replay. Intersect
    the supporting plane and solve for both coefficients in the triangle
    basis, independently of the engine's signed tetrahedron predicates.
    """
    def sub(a, b):
        return tuple(x-y for x, y in zip(a, b, strict=True))

    def dot(a, b):
        return sum(x*y for x, y in zip(a, b, strict=True))

    p, q, a, b, c = [tuple(map(Fraction, point)) for point in xyz]
    u, v = sub(b, a), sub(c, a)
    x, y, z = u
    i, j, k = v
    normal = (y*k-z*j, z*i-x*k, x*j-y*i)
    start, end = dot(sub(p, a), normal), dot(sub(q, a), normal)
    if start*end >= 0:
        return False
    t = start/(start-end)
    r = tuple(x+t*d for x, d in zip(sub(p, a), sub(q, p), strict=True))
    uu, uv, vv = dot(u, u), dot(u, v), dot(v, v)
    ru, rv = dot(r, u), dot(r, v)
    first = ru*vv - rv*uv
    second = rv*uu - ru*uv
    return first > 0 and second > 0 and first+second < uu*vv-uv*uv


def _box(points):
    return tuple((min(d), max(d)) for d in zip(*points, strict=True))


def audit_surfaces(sample):
    """Only prune by disjoint world boxes. The impact axis is Z."""
    xyz, faces = sample['xyz'], sample['faces']
    if len(xyz) != 2 or len(faces) != 2 or not all(faces):
        raise ValueError("missing collision surface")
    for nodes, tris in zip(xyz, faces):
        if any(len(p) != 3 or not all(map(math.isfinite, p)) for p in nodes):
            raise ValueError("bad surface coordinates")
        if any(len(f) != 3 or len(set(f)) != 3 or
               any(type(k) is not int or not 0 <= k < len(nodes) for k in f) for f in tris):
            raise ValueError("invalid triangle connectivity")
    actual = set()
    for i in range(2):
        edges = {tuple(sorted((a, b))) for f in faces[i] for a, b in zip(f, f[1:]+f[:1])}
        target = [(tuple(f), [xyz[1-i][j] for j in f]) for f in faces[1-i]]
        bounds = [(f, tri, _box(tri)) for f, tri in target]
        low = min(b[2][0] for _, _, b in bounds)
        high = max(b[2][1] for _, _, b in bounds)
        for e in edges:
            p, q = (xyz[i][j] for j in e)
            if max(p[2], q[2]) < low or min(p[2], q[2]) > high:
                continue
            (x, X), (y, Y), (z, Z) = _box([p, q])
            for face, tri, ((a, A), (b, B), (c, C)) in bounds:
                if X < a or A < x or Y < b or B < y or Z < c or C < z:
                    continue
                if strict_crossing([p, q, *tri]):
                    actual.add((i, e, face))
    reported = {(h['edge_car'], tuple(h['edge']), tuple(h['face'])) for h in sample['hits']}
    if actual != reported or len(actual) != len(sample['hits']):
        raise ValueError(f"step {sample['step']}, inconsistent cuts {actual ^ reported}")
