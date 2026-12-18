"""Recheck a recorded segment through a finite triangle with exact rationals."""
from fractions import Fraction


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
