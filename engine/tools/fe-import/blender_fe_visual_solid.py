"""Closed solid panels for the visual mesh (rules section 8 V6).

The primitives of closing (`blender_fe_visual_close.py` uses them): each sheet of a render
mesh (its outer face: the decimated FE mid-surface, oriented so the side the visibility
passes saw faces out) becomes a closed solid:

* outer face: the decimated sheet itself, untouched (paint stays on the FE surface);
* inner face: a copy of the sheet decimated further with its open borders and its
  non-manifold edges locked (inner faces are seen only through openings, from below, with a
  closure open), each vertex moved back along its normal by the local thickness (the FE
  part's gauge, at least the look's visible minimum; even thickness at creases, at most 2x),
  winding reversed;
* rim: two triangles per open border edge joining the outer edge to its inner copy.

Islands made of FE solid elements (cast lumps, foam blocks) are already closed surfaces and
are kept as they are. The checks (`check_solid`) count open, non-manifold and misoriented
edges of the result, the signed volume per closed island (outward when positive) and inner
samples lying in front of the outer face (an inner face poking through).

Coordinates are Blender's (the mesh's own); thickness in metres.
"""

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

import blender_fe_visual_mesh as vm


def _edges(F):
    """Directed edges of F (3 per face), the undirected key and the face of each."""
    a = np.concatenate([F[:, 0], F[:, 1], F[:, 2]])
    b = np.concatenate([F[:, 1], F[:, 2], F[:, 0]])
    fi = np.tile(np.arange(len(F)), 3)
    return a, b, fi


def edge_census(F, nv):
    """(open, non-manifold, misoriented) undirected edge counts and the open directed edges."""
    a, b, _ = _edges(F)
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    key = lo * nv + hi
    u, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    fwd = np.bincount(inv, weights=(a < b).astype(np.float64), minlength=len(u))
    two = cnt == 2
    mis = int((two & (fwd != 1)).sum())
    one = cnt[inv] == 1
    return int((cnt == 1).sum()), int((cnt > 2).sum()), mis, np.stack([a[one], b[one]], 1)


def vertex_normals(V, F):
    """Area-weighted vertex normals and the even-thickness factor (1 / the smallest cosine to
    an adjacent face, at most 2); where the faces round a vertex nearly cancel (a fold back on
    itself) the largest adjacent face's normal."""
    cr = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    ln = np.linalg.norm(cr, axis=1)
    fn = cr / np.maximum(ln, 1e-20)[:, None]
    n = np.zeros_like(V)
    for k in range(3):
        np.add.at(n, F[:, k], cr)
    tot = np.zeros(len(V))
    for k in range(3):
        np.add.at(tot, F[:, k], ln)
    big = np.full(len(V), -1)
    best = np.zeros(len(V))
    order = np.argsort(ln, kind="stable")
    for k in range(3):
        big[F[order, k]] = order
        best[F[order, k]] = ln[order]
    m = np.linalg.norm(n, axis=1)
    weak = m < 0.3 * np.maximum(tot, 1e-20)
    n = n / np.maximum(m, 1e-20)[:, None]
    n[weak] = fn[np.maximum(big[weak], 0)]
    cmin = np.ones(len(V))
    for k in range(3):
        np.minimum.at(cmin, F[:, k], np.einsum("ij,ij->i", n[F[:, k]], fn))
    return n, 1.0 / np.clip(cmin, 0.5, 1.0)


def face_islands(F, nv):
    return _islands(F, nv)


def _islands(F, nv):
    """Connected components of faces over shared vertices (edge-connected is not needed:
    a solid's rim follows every open edge either way)."""
    lab = np.arange(nv)
    for _ in range(400):
        old = lab.copy()
        for x, y in ((0, 1), (1, 2), (2, 0)):
            m = np.minimum(lab[F[:, x]], lab[F[:, y]])
            np.minimum.at(lab, F[:, x], m)
            np.minimum.at(lab, F[:, y], m)
        lab = lab[lab]
        if np.array_equal(lab, old):
            break
    return lab[F[:, 0]]


def unpinch(F, V):
    """Split the sheet at every edge that is not a clean pair and at every vertex where
    sheets touch only at a point, so each sheet is a manifold of its own and closes with its
    own rim. Across an edge of three or more faces (a flange or bracket welded on by shared
    nodes) the two faces wound against each other that are nearest to one plane stay joined
    (the panel runs on), the others are split off; two faces wound alike are split. Corners
    are joined across joined edges only; each group of corners is one vertex. Returns (F',
    the original vertex of each new one, edges split)."""
    nf, nv = len(F), len(V)
    a, b, _ = _edges(F)
    j = np.arange(3 * nf)
    start = j                                   # corner id k * nf + f of the edge's start
    end = ((j // nf + 1) % 3) * nf + j % nf     # and of its end
    key = np.minimum(a, b) * nv + np.maximum(a, b)
    order = np.argsort(key, kind="stable")
    ks = key[order]
    first = np.r_[True, ks[1:] != ks[:-1]]
    gid = np.cumsum(first) - 1
    cnt = np.bincount(gid)
    c = cnt[gid]
    pair = np.nonzero((c == 2) & first)[0]
    e1, e2 = order[pair], order[pair + 1]
    clean = a[e1] == b[e2]
    bad = int((cnt > 2).sum() + (~clean).sum())
    e1, e2 = e1[clean], e2[clean]
    cr = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    fn = cr / np.maximum(np.linalg.norm(cr, axis=1), 1e-20)[:, None]
    extra = {}
    for g0 in np.nonzero(first & (c > 2))[0]:
        uses = order[g0:g0 + c[g0]]
        best = None
        for x in uses:
            for y in uses:
                if x != y and a[x] == b[y]:
                    d = float(fn[x % nf] @ fn[y % nf])
                    if best is None or d > best[0]:
                        best = (d, x, y)
        if best is not None:
            extra[int(key[best[1]])] = (best[1], best[2])
    # a kept pair can make the split-off faces meet the panel again round a vertex: drop the
    # pairs of edges that come out non-manifold and group again
    for _ in range(6):
        x1 = np.array([p[0] for p in extra.values()], np.int64)
        x2 = np.array([p[1] for p in extra.values()], np.int64)
        Fn, orig = _group(F, nf, start, end, np.concatenate([e1, x1]), np.concatenate([e2, x2]))
        an, bn, _ = _edges(Fn)
        kn = np.minimum(an, bn) * (int(Fn.max()) + 1) + np.maximum(an, bn)
        u, inv, cn = np.unique(kn, return_inverse=True, return_counts=True)
        badk = set(key[(cn[inv.ravel()] > 2)].tolist())
        drop = [k for k in extra if k in badk]
        if not drop:
            break
        for k in drop:
            extra.pop(k)
    bad = int((cnt > 2).sum() + (~clean).sum()) - len(extra)
    return Fn, orig, bad


def _stray_faces(F0, F, nv, small=8):
    """Faces of small pieces (at most `small` faces after `unpinch`) wound against a larger
    piece they share an edge with: the decimation or a face's own visibility vote turned
    them, and as they are each would close into a speck of its own. Turned back, they join."""
    lab = _islands(F, int(F.max()) + 1)
    _, inv, cnt = np.unique(lab, return_inverse=True, return_counts=True)
    size = cnt[inv.ravel()]
    a, b, fi = _edges(F0)
    key = np.minimum(a, b) * nv + np.maximum(a, b)
    order = np.argsort(key, kind="stable")
    ks = key[order]
    same = np.nonzero(ks[1:] == ks[:-1])[0]
    x, y = order[same], order[same + 1]
    two = np.ones(len(x), bool)
    if len(same) > 1:
        two &= np.r_[True, same[1:] != same[:-1] + 1] & np.r_[same[:-1] + 1 != same[1:], True]
    x, y = x[two], y[two]
    alike = a[x] == a[y]
    fx, fy = fi[x[alike]], fi[y[alike]]
    turn = np.zeros(len(F0), bool)
    sx, sy = size[fx], size[fy]
    pick = np.where(sx <= sy, fx, fy)
    ok = np.minimum(sx, sy) <= small
    lab_turn = np.unique(lab[pick[ok]])
    turn[np.isin(lab, lab_turn)] = True
    return turn


def _group(F, nf, start, end, e1, e2):
    """Corners joined across the edge pairs (e1, e2): one vertex per group."""
    u = np.concatenate([start[e1], end[e1]])
    v = np.concatenate([end[e2], start[e2]])
    lab = np.arange(3 * nf)
    for _ in range(400):
        old = lab.copy()
        m = np.minimum(lab[u], lab[v])
        np.minimum.at(lab, u, m)
        np.minimum.at(lab, v, m)
        lab = lab[lab]
        if np.array_equal(lab, old):
            break
    _, newv = np.unique(lab, return_inverse=True)
    newv = newv.ravel()
    Fn = np.stack([newv[k * nf + np.arange(nf)] for k in range(3)], 1)
    orig = np.zeros(int(newv.max()) + 1, np.int64)
    orig[newv] = np.concatenate([F[:, 0], F[:, 1], F[:, 2]])
    return Fn, orig


def _clamp(V, F, t, n, even, sheet):
    """A sheet is never drawn thicker than the room behind it: where another face of the
    mesh lies behind a vertex (the hem's flange behind the outer skin, a reinforcement behind
    a panel) closer than its offset, the thickness is cut to 0.45 of that gap, so the inner
    faces of the two meet in the middle and neither passes through the other's paint.
    Returns the vertices cut."""
    tree = BVHTree.FromPolygons([tuple(x) for x in V], [tuple(int(i) for i in f) for f in F])
    on = np.unique(F[sheet])
    cut = 0
    for v in on:
        o = t[v] * even[v]
        d = Vector(tuple(-n[v]))
        hit = tree.ray_cast(Vector(tuple(V[v])) + d * 2e-5, d, 2.2 * o)
        if hit[0] is not None and hit[3] < o / 0.45:
            t[v] = max(0.45 * hit[3], 0.0) / even[v]
            cut += 1
    return cut


def _offset(W, G, src, V, used, t, n_out, even):
    """The inner face's vertices: each moved back along its normal by its thickness (a locked
    border vertex along its outer vertex's normal; another its nearest outer vertex's
    thickness), even at creases."""
    n_in, even_in = vertex_normals(W, G)
    have = src >= 0
    t_in = np.empty(len(W))
    t_in[have] = t[src[have]]
    if (~have).any():
        kd = KDTree(len(used))
        for k, x in enumerate(V[used]):
            kd.insert(x, k)
        kd.balance()
        t_in[~have] = [t[used[kd.find(Vector(x))[1]]] for x in W[~have]]
    n_in[have] = n_out[src[have]]
    even_in[have] = even[src[have]]
    return W - n_in * (t_in * even_in)[:, None]


def _in_front(tree, pts, tol=5e-5):
    """How many points lie in front of the surface in `tree` (signed along the nearest face's
    normal)."""
    n = 0
    for p in pts:
        hit = tree.find_nearest(Vector(p))
        if hit[0] is not None and (Vector(p) - hit[0]).dot(hit[1]) > tol:
            n += 1
    return n


def _inner(ob, V, Fs, used, remap, lock, ratio, collection):
    """The sheet's faces decimated to `ratio` with `lock` (global vertex ids) fixed. Returns
    (W, G, src: the global id of each locked vertex, else -1) or None."""
    Vt = _distinct(V[used])
    tmp = vm.new_object(ob.name + "_inner", vm.from_blender(Vt), remap[Fs], collection)
    vm.decimate(tmp, ratio, remap[lock], strength=1000.0)
    W, G = vm.mesh_arrays(tmp.data)
    bpy.data.objects.remove(tmp)
    key_o = {k.tobytes(): int(x) for k, x in zip(Vt[remap[lock]].astype(np.float32), lock)}
    src = np.array([key_o.get(k.tobytes(), -1) for k in W.astype(np.float32)], np.int64)
    if len(G) == 0 or len(key_o) != len(lock) or (src >= 0).sum() != len(lock):
        return None
    W = W.astype(np.float64)
    W[src >= 0] = V[src[src >= 0]]
    return W, G.astype(np.int64), src


def _distinct(X):
    """X (float64, from float32) with repeated points moved apart by 2 um steps along x, so
    every vertex has its own float32 position."""
    X = X.astype(np.float32).astype(np.float64)
    _, inv, cnt = np.unique(X.astype(np.float32), axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    if (cnt > 1).any():
        order = np.argsort(inv, kind="stable")
        rank = np.empty(len(X), np.int64)
        st = np.searchsorted(inv[order], inv[order])
        rank[order] = np.arange(len(X)) - st
        X[:, 0] += rank * 2e-6
    return X


def _same_border(open_dir, src, G):
    """Every open edge of the outer sheet is an open edge of the decimated inner copy (the
    locked borders survived decimation exactly)."""
    if len(G) == 0:
        return False
    nv = max(int(src.max()) + 1, int(open_dir.max()) + 1 if len(open_dir) else 1)
    _, _, _, od = edge_census(G, len(src))
    if len(od) != len(open_dir) or (src[od] < 0).any():
        return False
    got = set((src[od[:, 0]] * nv + src[od[:, 1]]).tolist())
    want = set((open_dir[:, 0] * nv + open_dir[:, 1]).tolist())
    return got == want


def _replace(ob, V, F):
    old = ob.data
    me = bpy.data.meshes.new(ob.name)
    me.vertices.add(len(V))
    me.vertices.foreach_set("co", V.astype(np.float32).ravel())
    me.loops.add(len(F) * 3)
    me.loops.foreach_set("vertex_index", F.astype(np.int32).ravel())
    me.polygons.add(len(F))
    me.polygons.foreach_set("loop_start", np.arange(0, len(F) * 3, 3, dtype=np.int32))
    me.update()
    for m in old.materials:
        me.materials.append(m)
    ob.data = me
    bpy.data.meshes.remove(old)


def check_solid(ob, n_outer, cap=6000):
    """Closedness, orientation by signed volume and inner faces in front of the outer one.
    `n_outer`: the first n_outer faces of `ob` are its outer face (as `solidify` leaves it)."""
    V, F = vm.mesh_arrays(ob.data)
    V = V.astype(np.float64)
    F = F.astype(np.int64)
    if len(F) == 0:
        return {"open_edges": 0, "nonmanifold_edges": 0, "misoriented_edges": 0}
    n_open, n_nm, n_mis, _ = edge_census(F, len(V))
    isl = _islands(F, len(V))
    vol6 = np.einsum("ij,ij->i", V[F[:, 0]], np.cross(V[F[:, 1]], V[F[:, 2]]))
    a, b, fi = _edges(F)
    key = np.minimum(a, b) * len(V) + np.maximum(a, b)
    _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    bad_face = np.zeros(len(F), bool)
    bad_face[fi[cnt[inv.ravel()] != 2]] = True
    u, iinv = np.unique(isl, return_inverse=True)
    iinv = iinv.ravel()
    closed = np.bincount(iinv, weights=bad_face, minlength=len(u)) == 0
    vol = np.bincount(iinv, weights=vol6, minlength=len(u)) / 6.0
    res = {"open_edges": n_open, "nonmanifold_edges": n_nm, "misoriented_edges": n_mis,
           "islands": int(len(u)), "closed_islands": int(closed.sum()),
           "volume_cm3": round(float(vol[closed].sum()) * 1e6, 3),
           "negative_volume_islands": int((closed & (vol < 0)).sum())}
    neg = np.nonzero(closed & (vol < 0))[0][:12]
    if len(neg):
        cen = np.zeros((len(u), 3))
        np.add.at(cen, iinv, V[F].mean(1))
        cen /= np.bincount(iinv, minlength=len(u))[:, None]
        res["_negative"] = [(cen[i], float(vol[i]) * 1e6, int((iinv == i).sum())) for i in neg]
    # inner poking through: samples of the faces not in the outer surface, signed distance to
    # the nearest outer face of the same sheet along its normal (positive: in front of the
    # paint). Where one sheet ends on another (a flange on a panel, split at the junction),
    # its inner face lies in front of the other sheet by construction: counted apart.
    if n_outer < len(F):
        t_out = BVHTree.FromPolygons([tuple(x) for x in V], [tuple(int(i) for i in f) for f in F[:n_outer]])
        inner = np.arange(n_outer, len(F))
        if len(inner):
            rng = np.random.default_rng(11)
            pick = inner if len(inner) <= cap else np.sort(rng.choice(inner, cap, replace=False))
            pts = V[F[pick]].mean(1)
            worst, poke, other = 0.0, 0, 0
            bad = []
            for p, f in zip(pts, pick):
                hit = t_out.find_nearest(Vector(p))
                if hit[0] is None:
                    continue
                s = float(np.dot(np.array(p) - np.array(hit[0]), np.array(hit[1])))
                if s > 5e-5:
                    if iinv[hit[2]] != iinv[f]:
                        other += 1
                        continue
                    poke += 1
                    worst = max(worst, s)
                    bad.append((s, p))
            bad.sort(key=lambda x: -x[0])
            res["_pokes"] = [(p, s * 1e3) for s, p in bad[:6]]
            res["inner_poking"] = {"samples": int(len(pts)), "in_front": poke,
                                   "max_mm": round(worst * 1e3, 3), "in_front_of_another_sheet": other}
    return res
