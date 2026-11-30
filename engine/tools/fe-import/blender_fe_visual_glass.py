"""Glass panes for blender_fe_visual.py: one smooth, curved, closed pane per glazed opening.

A pane is all the FE parts of one opening (every laminate layer; `panes` finds them: glass
parts of one physics part whose surfaces overlap within `LAYER_GAP`) drawn as ONE mesh:

- the outer layer's surface (the layers' mean offset along the pane's normal parts them; the
  outer half are the outer layer), fitted by one polynomial height field over the pane's own
  plane (degree 2-6, the lowest within `FIT_TOL` of the outer layer's nodes): smooth by
  construction, no facets;
- its outline the outer layer's FE boundary (the opening's edge), resampled every
  `EDGE_STEP`; inside it an even grid every `GRID_STEP` (in the pane's plane), triangulated
  (constrained Delaunay);
- a closed solid of uniform thickness (the layers and interlayers summed, at least 3 mm): the
  inner face is the outer face moved back along its own normal, the rim two triangles an
  outline edge. Normals are the height field's own (smooth shading over the faces, the rim
  sharp).

Nothing here is decimated or welded: the pane's triangles are its own, fixed by the geometry.
"""

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.geometry import delaunay_2d_cdt

LAYER_GAP = 0.03    # m: glass parts of one physics part this close over half of either are one pane
GRID_STEP = 0.04    # m: the even grid inside the outline
EDGE_STEP = 0.015   # m: the outline's spacing
FIT_TOL = 0.0003    # m: the height field's p99 off the outer layer's nodes it settles for
MAX_DEGREE = 6
PANE_SHARE = 0.08   # of the budget at most, else the grid coarsens


def _nearest_frac(A, B, gap):
    """Share of points A within `gap` of a point of B (B's FE nodes are 1-3 cm apart)."""
    if len(A) == 0 or len(B) == 0:
        return 0.0
    near = np.zeros(len(A), bool)
    for s in range(0, len(A), 256):
        d = np.linalg.norm(A[s:s + 256, None, :] - B[None, :, :], axis=2).min(1)
        near[s:s + 256] = d < gap
    return float(near.mean())


def panes(P, T, tpart, glass_pis, group_of):
    """Glass part indices grouped into panes: within one physics part, two parts are one pane
    when over half the nodes of either lie within LAYER_GAP of the other's (laminate layers,
    however far apart the deck put them); a pane beside another (a door's quarter light)
    shares only its edge and stays apart. Deterministic: parts in index order."""
    pts = {}
    for pi in glass_pis:
        ids = np.unique(T[tpart == pi])
        pts[pi] = P[ids[:: max(1, len(ids) // 400)]]
    root = {pi: pi for pi in glass_pis}

    def find(x):
        while root[x] != x:
            x = root[x]
        return x
    for a in glass_pis:
        for b in glass_pis:
            if b <= a or group_of[a] != group_of[b]:
                continue
            if max(_nearest_frac(pts[a], pts[b], LAYER_GAP), _nearest_frac(pts[b], pts[a], LAYER_GAP)) > 0.5:
                root[find(b)] = find(a)
    out = {}
    for pi in glass_pis:
        out.setdefault(find(pi), []).append(pi)
    return [sorted(v) for _, v in sorted(out.items())]


def _terms(u, v, deg):
    return np.stack([u ** i * v ** (k - i) for k in range(deg + 1) for i in range(k + 1)], 1)


def _dterms(u, v, deg):
    du = [i * u ** max(i - 1, 0) * v ** (k - i) if i else 0 * u for k in range(deg + 1) for i in range(k + 1)]
    dv = [(k - i) * u ** i * v ** max(k - i - 1, 0) if k - i else 0 * u for k in range(deg + 1) for i in range(k + 1)]
    return np.stack(du, 1), np.stack(dv, 1)


class Field:
    """h(u, v) over the pane's plane: c + u e1 + v e2 + h n."""

    def __init__(self, c, e1, e2, n, scale):
        self.c, self.e1, self.e2, self.n, self.s = c, e1, e2, n, scale
        self.deg, self.coef = 0, np.zeros(1)

    def local(self, X):
        d = X - self.c
        return d @ self.e1, d @ self.e2, d @ self.n

    def fit(self, u, v, h, deg):
        A = _terms(u / self.s, v / self.s, deg)
        self.coef = np.linalg.lstsq(A, h, rcond=None)[0]
        self.deg = deg
        return np.abs(A @ self.coef - h)

    def h(self, u, v):
        return _terms(u / self.s, v / self.s, self.deg) @ self.coef

    def point_normal(self, u, v):
        h = self.h(u, v)
        du, dv = _dterms(u / self.s, v / self.s, self.deg)
        hu, hv = du @ self.coef / self.s, dv @ self.coef / self.s
        X = self.c + u[:, None] * self.e1 + v[:, None] * self.e2 + h[:, None] * self.n
        N = self.n[None, :] - hu[:, None] * self.e1 - hv[:, None] * self.e2
        return X, N / np.linalg.norm(N, axis=1, keepdims=True)


def _frame(X, outward_from):
    c = X.mean(0)
    w, vec = np.linalg.eigh(np.cov((X - c).T))
    n = vec[:, 0]
    if np.dot(c - outward_from, n) < 0:
        n = -n
    e1 = vec[:, 2]
    e2 = np.cross(n, e1)
    return c, e1, e2, n


def _border(F):
    """Edges in one triangle of F (as the triangle winds them)."""
    E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    _, inv, cnt = np.unique(np.sort(E, 1), axis=0, return_inverse=True, return_counts=True)
    return E[cnt[inv.ravel()] == 1]


def _loops(F):
    """Boundary loops (vertex index lists) of a triangle set, walked along its border edges
    whatever their winding (the FE's is arbitrary)."""
    adj = {}
    for a, c in _border(F):
        adj.setdefault(int(a), []).append(int(c))
        adj.setdefault(int(c), []).append(int(a))
    loops, seen = [], set()
    for start in sorted(adj):
        if start in seen or len(adj[start]) != 2:
            continue
        loop, prev, x = [start], None, start
        seen.add(start)
        while True:
            nxt = [y for y in adj[x] if y != prev]
            if not nxt:
                break
            prev, x = x, nxt[0]
            if x == start or x in seen or len(adj[x]) != 2:
                break
            seen.add(x)
            loop.append(x)
        if len(loop) >= 3:
            loops.append(loop)
    return loops


def _area2(Q):
    return 0.5 * float(np.sum(Q[:, 0] * np.roll(Q[:, 1], -1) - np.roll(Q[:, 0], -1) * Q[:, 1]))


def _resample(Q, step, corner_deg=25.0):
    """The closed outline Q resampled about every `step`, keeping its corners (a turn over
    `corner_deg`): a window's corner stays where the FE edge has it."""
    d0, d1 = Q - np.roll(Q, 1, 0), np.roll(Q, -1, 0) - Q
    cos = (d0 * d1).sum(1) / np.maximum(np.linalg.norm(d0, axis=1) * np.linalg.norm(d1, axis=1), 1e-12)
    corners = np.nonzero(cos < np.cos(np.radians(corner_deg)))[0]
    if len(corners) == 0:
        return _resample_open(np.concatenate([Q, Q[:1]]), step)[:-1]
    out = []
    for k, a in enumerate(corners):
        b = corners[(k + 1) % len(corners)]
        idx = np.arange(a, b + 1) if b > a else np.concatenate([np.arange(a, len(Q)), np.arange(0, b + 1)])
        out.append(_resample_open(Q[idx], step)[:-1])
    return np.concatenate(out)


def _resample_open(Q, step):
    """A polyline from Q[0] to Q[-1] (both kept) at even spacing about `step`."""
    seg = np.linalg.norm(Q[1:] - Q[:-1], axis=1)
    L = np.concatenate([[0], np.cumsum(seg)])
    n = max(1, int(round(L[-1] / step)))
    s = np.linspace(0, L[-1], n + 1)
    k = np.clip(np.searchsorted(L, s, side="right") - 1, 0, len(seg) - 1)
    t = np.clip((s - L[k]) / np.maximum(seg[k], 1e-12), 0, 1)[:, None]
    return Q[k] * (1 - t) + Q[k + 1] * t


def _inside(pts, poly):
    x, y = pts[:, 0:1], pts[:, 1:2]
    a, b = poly, np.roll(poly, -1, 0)
    cond = ((a[:, 1] > y) != (b[:, 1] > y))
    xi = a[:, 0] + (y - a[:, 1]) * (b[:, 0] - a[:, 0]) / np.where(b[:, 1] == a[:, 1], 1e-12, b[:, 1] - a[:, 1])
    return (cond & (x < xi)).sum(1) % 2 == 1


def _seg_dist(pts, poly):
    a, b = poly, np.roll(poly, -1, 0)
    ab = b - a
    t = np.clip(((pts[:, None, :] - a[None]) * ab[None]).sum(2) / np.maximum((ab * ab).sum(1), 1e-12)[None], 0, 1)
    q = a[None] + t[..., None] * ab[None]
    return np.linalg.norm(pts[:, None, :] - q, axis=2).min(1)


def build(P, T, tpart, pis, parts, thickness, car_centre, grid=GRID_STEP):
    """The pane of glass parts `pis` (part indices): outer face vertices X (n x 3, Rubble's
    axes), faces F (outer first, then inner, then rim), and its facts. `thickness` (m)."""
    tri = [np.nonzero(tpart == pi)[0] for pi in pis]
    allv = np.unique(np.concatenate([T[t].ravel() for t in tri]))
    c, e1, e2, n = _frame(P[allv], car_centre)
    span = float(np.abs((P[allv] - c) @ np.stack([e1, e2], 1)).max())
    f = Field(c, e1, e2, n, span)
    # layers: each part's mean offset off one quadratic through every layer
    u, v, h = f.local(P[allv])
    f.fit(u, v, h, 2)
    off = []
    for t in tri:
        uu, vv, hh = f.local(P[np.unique(T[t])])
        off.append(float(np.mean(hh - f.h(uu, vv))))
    off = np.array(off)
    if off.max() - off.min() > 0.001:
        outer = [pis[k] for k in range(len(pis)) if off[k] > 0.5 * (off.max() + off.min())]
    else:
        outer = list(pis)
    ot = np.concatenate([np.nonzero(tpart == pi)[0] for pi in outer])
    ov = np.unique(T[ot].ravel())
    u, v, h = f.local(P[ov])
    for deg in range(2, MAX_DEGREE + 1):
        if (deg + 1) * (deg + 2) // 2 * 4 > len(ov):
            break
        res = f.fit(u, v, h, deg)
        if np.percentile(res, 99) <= FIT_TOL:
            break
    res = f.fit(u, v, h, f.deg)
    # outline: the outer layer's largest boundary loop in the pane's plane (nodes at one
    # position welded: tiles of one layer meet without sharing nodes)
    _, first, inv = np.unique(np.round(P[ov] / 2e-4).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    canon = np.zeros(len(P), np.int64)
    canon[ov] = ov[first[inv.ravel()]]
    # (layers on one set of nodes, the deck's shell offsets: the Camry's, are one surface)
    OT = canon[T[ot]]
    loops = _loops(OT[np.unique(np.sort(OT, 1), axis=0, return_index=True)[1]])
    uvP = np.stack([(P - c) @ e1, (P - c) @ e2], 1)
    best = max(loops, key=lambda lp: abs(_area2(uvP[lp])))
    Q = uvP[best]
    if _area2(Q) < 0:
        Q = Q[::-1]
    edge = grid * EDGE_STEP / GRID_STEP
    Q = _resample(Q, edge)
    lo, hi = Q.min(0), Q.max(0)
    gu = np.arange(lo[0] + 0.5 * grid, hi[0], grid)
    gv = np.arange(lo[1] + 0.5 * grid, hi[1], grid)
    G = np.stack(np.meshgrid(gu, gv), -1).reshape(-1, 2)
    G = G[_inside(G, Q)]
    if len(G):
        G = G[_seg_dist(G, Q) > 0.6 * grid]
    pts = np.concatenate([Q, G])
    nb = len(Q)
    edges = [(k, (k + 1) % nb) for k in range(nb)]
    r = delaunay_2d_cdt([Vector((float(a), float(b))) for a, b in pts], edges, [], 0, 1e-7)
    W = np.array([tuple(x) for x in r[0]], np.float64)
    F = np.array([tuple(x) for x in r[2] if len(x) == 3], np.int64)
    cen = W[F].mean(1)
    F = F[_inside(cen, Q)]
    sa = np.cross(W[F[:, 1]] - W[F[:, 0]], W[F[:, 2]] - W[F[:, 0]])
    F[sa < 0] = F[sa < 0][:, [0, 2, 1]]
    used = np.unique(F)
    remap = np.full(len(W), -1)
    remap[used] = np.arange(len(used))
    W, F = W[used], remap[F]
    X, N = f.point_normal(W[:, 0], W[:, 1])
    # each grid vertex on the outer layer's own surface: the first FE face along the
    # height field's normal (the field, where the ray misses at the very edge)
    tree = BVHTree.FromPolygons([tuple(x) for x in P[ov]], [tuple(int(i) for i in t) for t in np.searchsorted(ov, T[ot])])
    on_fe = 0
    for k in range(len(X)):
        o = X[k] + 0.03 * N[k]
        hit = tree.ray_cast(Vector(o), Vector(-N[k]), 0.06)
        if hit[0] is None:
            # (an outline vertex: the ray grazes the edge) the nearest point of the layer
            hit = tree.find_nearest(Vector(X[k]), 0.01)
        if hit[0] is not None:
            X[k] = np.array(hit[0])
            on_fe += 1
    N = vertex_normals(X, F)
    nv = len(X)
    rim = []
    for a, b in _border(F):
        rim += [(b, a, a + nv), (b, a + nv, b + nv)]
    V = np.concatenate([X, X - thickness * N])
    Fall = np.concatenate([F, F[:, [0, 2, 1]] + nv, np.array(rim, np.int64).reshape(-1, 3)])
    fn = np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]])
    fn /= np.linalg.norm(fn, axis=1, keepdims=True)
    info = {"fe_parts_outer": [parts[pi]["id"] for pi in outer],
            "fe_parts_inner": [parts[pi]["id"] for pi in pis if pi not in outer],
            "layer_offsets_mm": [round(x * 1e3, 2) for x in off],
            "vertices_on_fe": round(on_fe / max(len(X), 1), 4), "degree": f.deg, "fit_p99_mm": round(float(np.percentile(res, 99)) * 1e3, 3),
            "fit_max_mm": round(float(res.max()) * 1e3, 3),
            "grid_mm": round(grid * 1e3, 1), "edge_mm": round(edge * 1e3, 1), "outline_loops": len(loops),
            "outer_triangles": int(len(F)), "thickness_mm": round(thickness * 1e3, 2),
            "max_neighbour_angle_deg": round(_max_neighbour_angle(F, fn), 2)}
    return V, Fall, len(F), ot, info


def vertex_normals(X, F):
    """Area-weighted vertex normals of the outer face (the inner face moves back along them)."""
    cr = np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]])
    n = np.zeros_like(X)
    for k in range(3):
        np.add.at(n, F[:, k], cr)
    return n / np.maximum(np.linalg.norm(n, axis=1), 1e-20)[:, None]


def _max_neighbour_angle(F, fn):
    """Largest angle between the normals of two outer faces sharing an edge (smoothness)."""
    E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    fid = np.tile(np.arange(len(F)), 3)
    key = np.sort(E, 1)
    order = np.lexsort((key[:, 1], key[:, 0]))
    k, fi = key[order], fid[order]
    same = np.all(k[1:] == k[:-1], 1)
    a, b = fi[:-1][same], fi[1:][same]
    if len(a) == 0:
        return 0.0
    cos = np.clip((fn[a] * fn[b]).sum(1), -1, 1)
    return float(np.degrees(np.arccos(cos)).max())


def poking_through(pane, others, mesh_arrays):
    """Vertices of other meshes inside the pane's slab (behind its outer face, in front of its
    inner face, over its outline): what pokes through the glass. Count and the worst depth
    into the slab from the inner face (mm)."""
    ob, n_outer, th = pane["obj"], pane["solid"]["outer_triangles"], pane["pane"]["thickness_mm"] * 1e-3
    V, F = mesh_arrays(ob.data)
    tree = BVHTree.FromPolygons([tuple(x) for x in V], [tuple(x) for x in F[:n_outer]])
    lo, hi = V.min(0) - 0.01, V.max(0) + 0.01
    cnt, worst = 0, 0.0
    for o in others:
        W, _ = mesh_arrays(o.data)
        W = W + np.array(o.location)
        W = W[np.all((W > lo) & (W < hi), 1)]
        for w in W:
            loc, nrm, _, d = tree.find_nearest(Vector(w), th)
            if loc is None:
                continue
            q = Vector(w) - loc
            # over the pane (not beyond its outline), between its faces
            if q.length > 1e-6 and abs(q.normalized().dot(nrm)) > 0.95 and -th + 0.0005 < q.dot(nrm) < -0.0005:
                cnt += 1
                worst = max(worst, (q.dot(nrm) + th) * 1e3)
    return {"vertices": cnt, "max_above_inner_mm": round(worst, 2)}


def grid_step(P, T, tpart, glass_specs, budget):
    """The panes' grid: GRID_STEP, coarser where the panes would take over PANE_SHARE of the
    budget (a pane costs about 4 triangles per grid cell: its outer and inner faces)."""
    area = 0.0
    for _, pis in glass_specs:
        t = T[np.isin(tpart, pis)]
        area += 0.5 * np.linalg.norm(np.cross(P[t[:, 1]] - P[t[:, 0]], P[t[:, 2]] - P[t[:, 0]]), axis=1).sum() / len(pis)
    return max(GRID_STEP, float(np.sqrt(4.0 * area / max(PANE_SHARE * budget, 1.0))))


def make_meshes(P, T, tpart, glass_specs, parts, gauge_of, car_centre, name_of, vm, coll, fecoll, budget):
    """The pane meshes (dicts as blender_fe_visual.py's meshes, closed and final) of
    `glass_specs` [(group, part indices)]: `gauge_of(pis)` the drawn thickness, `name_of(group,
    centroid, normal)` the mesh's name."""
    out = []
    grid = grid_step(P, T, tpart, glass_specs, budget)
    for g, pis in glass_specs:
        V, F, n_outer, ot, info = build(P, T, tpart, pis, parts, gauge_of(pis), car_centre, grid)
        X = V[:len(V) // 2]
        cen = X.mean(0)
        nrm = np.cross(X[F[0, 1]] - X[F[0, 0]], X[F[0, 2]] - X[F[0, 0]])
        nrm = nrm / max(np.linalg.norm(nrm), 1e-12)
        name = name_of(g, cen, nrm)
        ob = vm.new_object(name, V, F, coll)
        fe = fe_object("fe_" + name, P, T, ot, vm.to_blender, fecoll)
        info["triangles"] = int(len(F))
        out.append({"name": name, "group": g, "look": "glass", "parts": [parts[i]["id"] for i in pis],
                    "obj": ob, "fe_obj": fe, "fe_tris": int(len(ot)), "border_fe": 0, "border_after": 0,
                    "lock": [], "border_merged": 0, "outward_share": 1.0, "walls": int(len(F) - 2 * n_outer),
                    "area": float(sum(parts[i].get("area_m2") or 0 for i in pis)),
                    "seen_area": float(sum(parts[i].get("area_m2") or 0 for i in pis)),
                    "solid": {"outer_triangles": n_outer, "inner_triangles": n_outer,
                              "wall_triangles": int(len(F) - 2 * n_outer)},
                    "fpart": np.array([parts[i]["id"] for i in tpart[ot]]), "pane": info})
    return out


def fe_object(name, P, T, ids, to_blender, collection):
    """The pane's outer FE layer as a reference object (for the surface checks)."""
    used = np.unique(T[ids])
    remap = np.full(len(P), -1)
    remap[used] = np.arange(len(used))
    me = bpy.data.meshes.new(name)
    V = to_blender(P[used]).astype(np.float32)
    F = remap[T[ids]]
    me.vertices.add(len(V))
    me.vertices.foreach_set("co", V.ravel())
    me.loops.add(len(F) * 3)
    me.loops.foreach_set("vertex_index", F.astype(np.int32).ravel())
    me.polygons.add(len(F))
    me.polygons.foreach_set("loop_start", np.arange(0, len(F) * 3, 3, dtype=np.int32))
    me.update()
    ob = bpy.data.objects.new(name, me)
    collection.objects.link(ob)
    return ob
