"""Checks of the visual mesh against the FE surface it was made from (Blender, numpy)."""

import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

import blender_fe_visual_mesh as vm


def _stats(d):
    if len(d) == 0:
        return {"mean_mm": 0.0, "p99_mm": 0.0, "max_mm": 0.0}
    d = np.asarray(d) * 1e3
    return {"mean_mm": round(float(d.mean()), 3), "p99_mm": round(float(np.percentile(d, 99)), 3),
            "max_mm": round(float(d.max()), 3)}


def _samples(V, F, cap, rng):
    cen = V[F].mean(1)
    pts = np.concatenate([V, cen])
    if len(pts) > cap:
        pts = pts[rng.choice(len(pts), cap, replace=False)]
    return pts


def surface(ob, fe_ob, depsgraph, cap=40000, n_outer=None):
    """Distances reduced -> FE and FE -> reduced (vertices and face centroids), and the
    share of the reduced area whose normal agrees with the FE surface's oriented normal.
    `n_outer`: only the first n_outer faces of `ob` (a closed solid's outer face)."""
    rng = np.random.default_rng(7)
    V, F = vm.mesh_arrays(ob.data)
    nall = len(F)
    if n_outer is not None:
        F = F[:n_outer]
        V = V[:int(F.max()) + 1] if len(F) else V[:0]
    W, G = vm.mesh_arrays(fe_ob.data)
    t_fe = BVHTree.FromObject(fe_ob, depsgraph)
    t_re = BVHTree.FromPolygons([tuple(x) for x in V], [tuple(int(i) for i in f) for f in F])
    a = [t_fe.find_nearest(Vector(p))[3] for p in _samples(V, F, cap, rng)]
    b = [t_re.find_nearest(Vector(p))[3] for p in _samples(W, G, cap, rng)]
    n = vm.face_normals(ob.data)[:len(F)] if nall else np.zeros((0, 3))
    cen = V[F].mean(1)
    cr = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    area = 0.5 * np.linalg.norm(cr, axis=1)
    idx = rng.choice(len(F), min(len(F), cap), replace=False) if len(F) > cap else np.arange(len(F))
    agree, tot = 0.0, 0.0
    for i in idx:
        hit = t_fe.find_nearest(Vector(cen[i]))
        if hit[1] is None:
            continue
        s = float(np.dot(n[i], np.array(hit[1])))
        tot += area[i]
        agree += area[i] if s > 0 else 0.0
    return {"reduced_to_fe": _stats([x for x in a if x is not None]),
            "fe_to_reduced": _stats([x for x in b if x is not None]),
            "outward_share": round(agree / tot, 4) if tot else 1.0}


def p99_quick(ob, fe_ob, depsgraph, n_outer, cap=3000):
    """p99 distance (m) of the first n_outer faces' vertices and centroids to `fe_ob`."""
    rng = np.random.default_rng(5)
    V, F = vm.mesh_arrays(ob.data)
    F = F[:n_outer]
    t_fe = BVHTree.FromObject(fe_ob, depsgraph)
    d = [t_fe.find_nearest(Vector(p))[3] for p in _samples(V[:int(F.max()) + 1], F, cap, rng)]
    d = [x for x in d if x is not None]
    return float(np.percentile(d, 99)) if d else 0.0


def nearest_face(ob, fe_ob, depsgraph):
    """Per vertex of `ob`, the face of `fe_ob` nearest it (-1 if none)."""
    V, _ = vm.mesh_arrays(ob.data)
    tree = BVHTree.FromObject(fe_ob, depsgraph)
    out = np.full(len(V), -1, np.int64)
    for i, p in enumerate(V):
        hit = tree.find_nearest(Vector(p))
        if hit[2] is not None:
            out[i] = hit[2]
    return out


def nearest_points(fe_ob, pts, depsgraph):
    """The face of `fe_ob` nearest each point (-1 if none)."""
    tree = BVHTree.FromObject(fe_ob, depsgraph)
    out = []
    for p in pts:
        hit = tree.find_nearest(Vector(tuple(p)))
        out.append(hit[2] if hit[2] is not None else -1)
    return out


def coincident_remaining(obs):
    """Pairs of final outer triangles lying on each other (not neighbours), all meshes of a
    group. `obs`: (object, its outer face count)."""
    cen, nrm, area, mid, vid = [], [], [], [], []
    base = 0
    for k, (ob, n_outer) in enumerate(obs):
        V, F = vm.mesh_arrays(ob.data)
        F = F[:n_outer]
        if len(F) == 0:
            continue
        a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
        cr = np.cross(b - a, c - a)
        ln = np.linalg.norm(cr, axis=1)
        cen.append((a + b + c) / 3)
        nrm.append(cr / np.maximum(ln, 1e-20)[:, None])
        area.append(0.5 * ln)
        mid.append(np.full(len(F), k))
        vid.append(F + base)
        base += len(V)
    if not cen:
        return 0
    cen, nrm, area = np.concatenate(cen), np.concatenate(nrm), np.concatenate(area)
    mid, vid = np.concatenate(mid), np.concatenate(vid)

    def shared(i, j):
        s = np.zeros(len(i), bool)
        for x in range(3):
            for y in range(3):
                s |= vid[i, x] == vid[j, y]
        return s

    big = area > 1e-6
    keep = np.nonzero(big)[0]
    p = vm.coincident_pairs(cen[keep], nrm[keep], area[keep], mid[keep], dist=0.001,
                            same_part=True, shared=lambda i, j: shared(keep[i], keep[j]))
    return int(len(p))


def bbox(obs):
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for ob in obs:
        V, _ = vm.mesh_arrays(ob.data)
        if len(V) == 0:
            continue
        W = vm.from_blender(V + np.array(ob.location)[None, :])
        lo, hi = np.minimum(lo, W.min(0)), np.maximum(hi, W.max(0))
    return lo, hi
