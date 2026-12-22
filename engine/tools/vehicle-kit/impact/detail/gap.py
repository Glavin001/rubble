"""3D clearance of a selected collision edge and face at one recorded pose."""
from fractions import Fraction
from math import sqrt


def _sub(a, b):
    return a[0]-b[0], a[1]-b[1], a[2]-b[2]


def _dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]


def _cross(a, b):
    return a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]


def _point_edge_sq(x, a, b):
    v, w = _sub(b, a), _sub(x, a)
    d = _dot(v, v)
    t = min(1, max(0, _dot(v, w) / d)) if d else 0
    return sum((y - t*z)**2 for y, z in zip(w, v))


def gap(p, q, a, b, c) -> float:
    """Minimum distance in metres between closed segment pq and filled triangle abc."""
    # Offline, just one tracked pair per pose. Keep the recorded coordinates
    # exact through the closest-feature tests, even for nearly parallel edges.
    p, q, a, b, c = (tuple(map(Fraction, v)) for v in (p, q, a, b, c))
    edges = ((a, b), (b, c), (c, a))
    u = _sub(q, p)
    normal = _cross(_sub(b, a), _sub(c, a))
    nn = _dot(normal, normal)
    if nn:
        # If the nearest point to the plane projects inside the triangle,
        # that plane distance is attainable, including an interior piercing.
        h, slope = _dot(_sub(p, a), normal), _dot(u, normal)
        t = min(1, max(0, -h / slope)) if slope else 0
        x = tuple(y + t*z for y, z in zip(p, u))
        if all(_dot(_cross(_sub(j, i), _sub(x, i)), normal) >= 0 for i, j in edges):
            return sqrt((h + t*slope)**2 / nn)

    # Otherwise a minimum lies on the boundary, also for parallel projections
    # that enter the face, coplanar contact and collapsed triangles.
    best = min(_point_edge_sq(x, p, q) for x in (a, b, c))
    for i, j in edges:
        best = min(best, _point_edge_sq(p, i, j), _point_edge_sq(q, i, j))
        v, w = _sub(j, i), _sub(i, p)
        n = _cross(u, v)
        d = _dot(n, n)
        # Common perpendicular meets the interiors of both segments.
        if d and 0 < _dot(_cross(w, v), n) < d and 0 < _dot(_cross(w, u), n) < d:
            best = min(best, _dot(w, n)**2 / d)
    return sqrt(best)
