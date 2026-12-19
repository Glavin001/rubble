"""Spatial check for the V7 shear-band control at the end of the shot."""
from itertools import combinations
import math


def sub(a, b):
    return tuple(x-y for x,y in zip(a,b))


def dot(a, b):
    return sum(x*y for x,y in zip(a,b))


def cross(a, b):
    x,y,z = a
    u,v,w = b
    return y*w-z*v, z*u-x*w, x*v-y*u


def at(p, direction, t):
    return tuple(x+d*t for x,d in zip(p,direction))


def point_edge(p, a, b):
    u = sub(b,a)
    t = dot(sub(p,a),u) / dot(u,u) if a != b else 0
    return math.dist(p, at(a,u,min(1,max(0,t))))


def edges(p, q, a, b):
    # A minimizer either touches an endpoint or is orthogonal to both
    # directions. Parallel segments always admit an endpoint minimizer.
    u, v, r = sub(q,p), sub(b,a), sub(a,p)
    n = cross(u,v)
    d = dot(n,n)
    if d:
        s,t = dot(cross(r,v),n)/d, dot(cross(r,u),n)/d
        if 0 <= s <= 1 and 0 <= t <= 1:
            return math.dist(at(p,u,s),at(a,v,t))
    return min(point_edge(p,a,b), point_edge(q,a,b), point_edge(a,p,q), point_edge(b,p,q))


def clearance(p, q, a, b, c):
    """Minimum 3D distance between a closed segment and a closed triangle."""
    n = cross(sub(b,a),sub(c,a))
    border = ((a,b),(b,c),(c,a))
    if not dot(n,n):
        raise ValueError("degenerate live triangle")
    def inside(x):
        return all(dot(cross(sub(v,u),sub(x,u)),n) >= 0 for u,v in border)
    d,e = (dot(n,sub(x,a)) for x in (p,q))
    if d*e < 0 and inside(at(p,sub(q,p),d/(d-e))):
        return 0.
    # For interior closest points, a nonparallel segment must either
    # pierce the plane or end here. A parallel one can reach the border.
    best = min(edges(p,q,u,v) for u,v in border)
    for x,h in ((p,d),(q,e)):
        if inside(x):
            best = min(best, abs(h)/math.sqrt(dot(n,n)))
    return best


def measure(case):
    """The first eight live triangles surround the already detached plug."""
    f = case["frames"][-1]
    xyz = f["positions"]
    mobile = list(range(12,17))
    rods = {tuple(sorted((i,j))) for k,(i,j,role) in enumerate(case["links"])
            if role == "Probe" and k not in f["broken"]}
    if f["step"] != 180 or rods != set(combinations(mobile,2)):
        raise ValueError("incomplete final punch truss")
    active = f["sheet"]["contact"]
    if sorted(active) != [*range(8),16,17]:
        raise ValueError("missing rim, attached seam or missing plug")
    rim = case["faces"][:8]
    if {i for face in rim for i in face} != set(range(8)):
        raise ValueError("wrong rim vertices")
    gap,rod,face = min((clearance(xyz[i],xyz[j],*(xyz[k] for k in tri)),(i,j),index)
                       for i,j in rods for index,tri in enumerate(rim))
    axial = min(xyz[i][2] for i in range(8)) - max(xyz[i][2] for i in mobile)
    return dict(axial_mm=1000*axial, spatial_mm=1000*gap, rod=rod, face=face)


if __name__ == "__main__":
    import argparse
    import json
    from replay import read
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("specimens")
    cases = read(parser.parse_args().specimens)
    print(json.dumps({side: measure(cases["Wall punch · "+side])
                      for side in ("punch alone","left rim","right rim")}, indent=2))
