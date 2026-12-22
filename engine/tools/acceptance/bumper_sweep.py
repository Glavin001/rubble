"""Verify the contact skin independently of the solver's own pair list.

For each pair of moving triangles a single axis separating their projections
at both ends (in the same order) proves separation throughout linear drift.
The plane itself may translate. Failure to find an axis is inconclusive and
blocks acceptance. No depth allowance and no sampling between saved steps.
"""
from math import hypot, isfinite
from struct import Struct

from contracts import require
from route import cross, dot
import withdrawal

TEST = "withdrawal::loaded_bumpers"
MM = .001


def sub(a, b):
    return a[0]-b[0], a[1]-b[1], a[2]-b[2]


def edges(t):
    return [sub(t[i-1], t[i]) for i in range(3)]


def axes(a, b):
    x, y = edges(a), edges(b)
    yield cross(x[0], x[1])
    yield cross(y[0], y[1])
    for u in x:
        for v in y:
            yield cross(u, v)


def separated(a, b, c, d):
    # a,b at the start and c,d at the end. Normalize the tolerance
    # to length units. Keep even micron-sized ambiguities fail-closed.
    for n in axes(a,b):
        eps = 1e-10 * hypot(*n)
        if not eps:
            continue
        p, q = [dot(n,x) for x in a], [dot(n,x) for x in b]
        if max(p)+eps < min(q):
            if max(dot(n,x) for x in c)+eps < min(dot(n,x) for x in d):
                return True
        if max(q)+eps < min(p):
            if max(dot(n,x) for x in d)+eps < min(dot(n,x) for x in c):
                return True
    return False


def candidates(start, end, faces, band=0.):
    left = max(max(p[2] for p in x[0]) for x in (start,end))
    right = min(min(p[2] for p in x[1]) for x in (start,end))
    if left + band < right:
        return

    def near(i, sign, limit):
        ids = {k for x in (start,end) for k,p in enumerate(x[i]) if sign*p[2] >= limit-band}
        for k,face in enumerate(faces[i]):
            if ids.isdisjoint(face):
                continue
            a,b = [[x[i][j] for j in face] for x in (start,end)]
            yield k, a, b, [(min(u),max(u)) for u in zip(*a,*b)]
    second = list(near(1, -1, -left))
    for i,a,c,box in near(0,1,right):
        for j,b,d,other in second:
            if all(l <= v+band and u <= h+band for (l,h),(u,v) in zip(box,other)):
                yield i,j,a,b,c,d


def upper(p, tri):
    # Any point in the opposing triangle is a valid upper bound.
    # Project onto each edge, then onto the face if inside it.
    a,b,c = tri
    u,v,w = sub(b,a), sub(c,a), sub(p,a)
    n = cross(u,v)
    n2 = dot(n,n)
    if n2:
        x,y = dot(cross(w,v),n),dot(cross(u,w),n)
        if x >= 0 and y >= 0 and x+y <= n2:
            yield abs(dot(w,n))/hypot(*n)
    for i,t in enumerate(tri):
        e,h = sub(tri[i-1],t), sub(p,t)
        k = max(0,min(1,dot(e,h)/dot(e,e))) if dot(e,e) else 0
        yield hypot(*(a-k*b for a,b in zip(h,e)))


def distances(a, b):
    for src,dst in ((a,b),(b,a)):
        for p in src:
            yield from ((gap,None) for gap in upper(p,dst))
    # Skew edges can meet in their interiors with every vertex far
    # from the opposite face. Only take projections on both segments.
    for i,(p,u) in enumerate(zip(a,edges(a))):
        for j,(q,v) in enumerate(zip(b,edges(b))):
            w = sub(q,p)
            n = cross(u,v)
            d = dot(n,n)
            if d and 0 <= dot(cross(w,v),n) <= d and 0 <= dot(cross(w,u),n) <= d:
                yield abs(dot(w,n))/hypot(*n), (i,j)


def witness(frame, faces):
    best = float("inf")
    closest = None
    for i,j,a,b,_,_ in candidates(frame,frame,faces,MM):
        for gap, edge in distances(a,b):
            if gap < best:
                best = gap
                closest = None if edge is None else [
                    [t[k],t[k-1]] for t,k in zip((faces[0][i], faces[1][j]), edge)]
    return best, closest


def settle(hold):
    require(200 <= len(hold) <= 6000, "preload length")
    held = 0
    for i,(a,b,j) in enumerate(hold,1):
        require(all(map(isfinite,(a,b,j))), "invalid preload")
        held = held+1 if max(abs(a),abs(b)) < .005 and j > 0 else 0
        if held == 200:
            require(i == len(hold), "skipped first settled fork")
            return i
    raise ValueError("preload did not settle")


def verify(data, path):
    steps = settle(data["hold"])
    require(data["hold"][-1][2] == data["powered"][0]["load"], "wrong preload impulse")
    require(len(data["live"]) == len(data["faces"]) == len(data["outer"]) == 2, "missing car")
    for ids, tri, outer in zip(data["live"], data["faces"], data["outer"]):
        require(ids and sorted(set(ids)) == ids and 0 <= ids[0] <= ids[-1] < len(tri)
                and outer and set(outer) <= set(ids), "invalid live surface")
    faces = [[t[i] for i in ids] for t,ids in zip(data["faces"], data["live"])]
    exterior = [[t[i] for i in ids] for t,ids in zip(data["faces"], data["outer"])]
    lengths = [len(m) for m in data["mass"]]
    require(len(lengths)==2 and all(len(set(t)) == len(t) == 3 and min(t)>=0 and max(t)<n
            for car,n in zip(faces,lengths) for t in car), "invalid topology")
    xyz = Struct("<fff")

    def read(stream):
        raw = stream.read(xyz.size * sum(lengths))
        require(len(raw)==xyz.size * sum(lengths), "truncated skin")
        pts = list(xyz.iter_unpack(raw))
        require(all(isfinite(x) for p in pts for x in p), "nonfinite skin")
        return [pts[:lengths[0]], pts[lengths[0]:]]

    with path.open("rb") as stream:
        for name,n in (("hold",steps), ("powered",1000), ("coast",1000)):
            previous = None
            for step in range(n+1):
                frame = read(stream)
                if previous is not None:
                    for i,j,a,b,c,d in candidates(previous,frame,faces):
                        require(separated(a,b,c,d), f"uncertified {name} step {step}, faces {i} and {j}")
                if name != "hold":
                    if not step:
                        require(frame == fork, "different fork geometry")
                    if step%40 == 0:
                        saved = data[name][step//40]["surface"]
                        require(frame == [list(map(tuple,car)) for car in saved], "different replay geometry")
                previous = frame
            if name=="hold":
                fork = frame
                distance, edges_at_fork = witness(fork,exterior)
                require(0 < distance <= MM, "no close bumper pair at fork")
        require(not stream.read(1), "unexpected extra skin frames")
    withdrawal.measure(data, surface_gap=distance)
    require(not withdrawal.gains(data), "positive withdrawal work")
    gains = [sum(max(0,q[-1]-p[-1]) for p,q in zip(run,run[1:])) for run in data["samples"]]
    require(max(gains) <= .0001, "positive increments exceed the withdrawal meter allowance")
    return dict(steps=steps+2000, settle=steps, upper_m=distance, edges=edges_at_fork, gains=gains, faces=list(map(len,faces)))
