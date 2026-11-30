"""Closing a render mesh's sheets into solids, spending by what is seen (rules section 8 V6).

A closed solid costs its outer face plus an inner face and a rim. Neither is seen from most
places, so each is spent where it shows:

* **Pinched borders.** A border vertex whose edge cannot be seen gets no thickness: the
  inner face meets the outer face there and no rim is spent on it. Unseen means *buried*
  (within `BURIED` of another sheet's outer face: where a flange is welded on a panel, where
  one sheet ends on another, at a seam between looks, at a T-junction split by `unpinch`)
  or *hidden* (the FE triangles there were seen in no visibility pass: the smoothed cut
  along hidden triangles, edges inside the body). A seen free edge (a shut line, a hem, a
  hole's rim) keeps its rim at the drawn thickness. The solid stays closed: its inner
  face's border is the outer face's border, shared where pinched, offset (with a rim) where
  not.
* **Coarse inner faces where the inside is unseen.** An inner face is seen only where the
  sheet's back was seen in a pass (a fender from the wheel well, a hood from below, a door
  card's back with the door off). A sheet whose back was seen on under `INNER_SEEN` of its
  vertices gets the coarsest inner face that still lies behind the outer (tried coarse to
  fine, each checked).

`prepare` splits the mesh into manifold sheets (`unpinch`); `buried` finds the buried border
vertices of all meshes at once; `close` builds each sheet's inner face and rim.
"""

import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

import blender_fe_visual_mesh as vm
import blender_fe_visual_solid as vs

BURIED = 0.0018       # m: the doubled-sheet distance (a flange lying on a panel)
INNER_SEEN = 0.05     # share of a sheet's vertices whose back was seen
HIDDEN_RATIO = 0.03   # inner face's first try where the back is unseen


def prepare(ob):
    """The mesh split into manifold sheets. Returns a dict: V (float64, Blender), F, orig
    (the mesh vertex of each new one), iinv (sheet of each face), border (vertex on an open
    edge), counts."""
    V0, F0 = vm.mesh_arrays(ob.data)
    F0 = F0.astype(np.int64)
    out = {"faces_turned": 0, "split_edges": 0}
    if len(F0) == 0:
        return dict(out, V=np.zeros((0, 3)), F=F0, orig=np.zeros(0, np.int64), iinv=np.zeros(0, np.int64),
                    border=np.zeros(0, bool))
    for _ in range(4):
        F, orig, out["split_edges"] = vs.unpinch(F0, V0.astype(np.float64))
        turn = vs._stray_faces(F0, F, len(V0))
        if not turn.any():
            break
        F0[turn] = F0[turn][:, ::-1]
        out["faces_turned"] += int(turn.sum())
    V = V0.astype(np.float64)[orig]
    _, iinv = np.unique(vs.face_islands(F, len(V)), return_inverse=True)
    _, _, _, od = vs.edge_census(F, len(V))
    border = np.zeros(len(V), bool)
    border[od.ravel()] = True
    return dict(out, V=V, F=F, orig=orig, iinv=iinv.ravel(), border=border)


def buried(preps, dist=BURIED):
    """Per prepared mesh, per vertex: a border vertex within `dist` of an outer face of
    another sheet (this mesh's or another's), or of its own sheet beyond the two rings of
    faces round it (a hem: the sheet folded back on itself)."""
    Vs, Fs, sheet = [], [], []
    base, sbase = 0, 0
    for p in preps:
        Vs.append(p["V"])
        Fs.append(p["F"] + base)
        sheet.append(p["iinv"] + sbase)
        base += len(p["V"])
        sbase += int(p["iinv"].max()) + 1 if len(p["iinv"]) else 0
    out = [np.zeros(len(p["V"]), bool) for p in preps]
    if not base:
        return out
    V, F, sheet = np.concatenate(Vs), np.concatenate(Fs), np.concatenate(sheet)
    tree = BVHTree.FromPolygons([tuple(x) for x in V], [tuple(int(i) for i in f) for f in F])
    sbase, fbase = 0, 0
    for k, p in enumerate(preps):
        if not len(p["F"]):
            continue
        Fl = p["F"]
        vsheet = np.full(len(p["V"]), -1)
        vsheet[Fl.ravel()] = np.repeat(p["iinv"], 3) + sbase
        # faces round each vertex (CSR), for the two rings of faces round a border vertex
        vf = np.argsort(Fl.ravel(), kind="stable") // 3
        st = np.searchsorted(np.sort(Fl.ravel()), np.arange(len(p["V"]) + 1))
        for v in np.nonzero(p["border"])[0]:
            ring = None
            for hit in tree.find_nearest_range(Vector(tuple(p["V"][v])), dist):
                if sheet[hit[2]] != vsheet[v]:
                    out[k][v] = True
                    break
                # its own sheet folded back on it (a hem): a face beyond its two rings
                if ring is None:
                    r1 = np.unique(Fl[vf[st[v]:st[v + 1]]])
                    ring = set((np.concatenate([vf[st[u]:st[u + 1]] for u in r1]) + fbase).tolist())
                if hit[2] not in ring:
                    out[k][v] = True
                    break
        sbase += int(p["iinv"].max()) + 1
        fbase += len(Fl)
    return out


def pinch_set(F, border, buried_v, seen_v):
    """Border vertices closed with no thickness (buried, or hidden), except where the inner
    copy would repeat the outer: a face with all three corners pinched, or an edge inside
    the sheet joining two pinched vertices (the inner face would have that edge too, and it
    would be in four faces): there one end keeps its thickness."""
    P = border & (buried_v | ~seen_v)
    inside = _inside_edges(F)
    for _ in range(50):
        bad = P[F].all(1)
        be = P[inside[:, 0]] & P[inside[:, 1]]
        if not bad.any() and not be.any():
            break
        P[np.unique(np.concatenate([F[bad].max(1), inside[be].max(1)]))] = False
    return P


def _inside_edges(F):
    """Undirected edges in two faces, (lo, hi)."""
    e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    u, cnt = np.unique(e, axis=0, return_counts=True)
    return u[cnt == 2]


def close(ob, prep, thick, pinch, back_seen, inner_ratio, collection, seen_any=None):
    """Make `ob` closed from its prepared sheets. `thick`, `pinch`, `back_seen`, `seen_any`:
    per prepared vertex (thickness m, 0 on FE solids; no thickness here; the sheet's back
    seen here; seen in some pass). A piece with no vertex seen in any pass is not drawn (the
    never-drawn rule, per piece: low-detail looks keep their hidden triangles), nor is a
    piece the fragment rule would drop (under 6 faces and 2 cm2 after decimation)."""
    V, F, iinv = prep["V"], prep["F"], prep["iinv"]
    dropped = (0, 0)
    if seen_any is not None and len(F):
        n0 = int(iinv.max()) + 1
        isl_seen = np.bincount(iinv, weights=seen_any[F].any(1), minlength=n0) > 0
        # and the fragment rule again after decimation: pieces of under 6 faces and 2 cm2
        ar = 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
        nf = np.bincount(iinv, minlength=n0)
        isl_seen &= ~((nf < 6) & (np.bincount(iinv, weights=ar, minlength=n0) < 2e-4))
        # and two faces back to back (decimation folds a strip onto itself): closed, no volume
        _, _, _, od = vs.edge_census(F, len(V))
        has_open = np.zeros(len(V), bool)
        has_open[od.ravel()] = True
        isl_seen &= ~((nf < 4) & (np.bincount(iinv, weights=has_open[F].any(1), minlength=n0) == 0))
        kf = isl_seen[iinv]
        if not kf.all():
            dropped = (int((~isl_seen).sum()), int((~kf).sum()))
            used = np.unique(F[kf])
            rm = np.full(len(V), -1)
            rm[used] = np.arange(len(used))
            V, F = V[used], rm[F[kf]]
            _, iinv = np.unique(iinv[kf], return_inverse=True)
            iinv = iinv.ravel()
            thick, pinch, back_seen = thick[used], pinch[used], back_seen[used]
            prep = dict(prep, border=prep["border"][used])
    out = {"outer_triangles": int(len(F)), "inner_triangles": 0, "wall_triangles": 0,
           "kept_solid_islands": 0, "inner_fallback_islands": 0, "split_edges": prep["split_edges"],
           "faces_turned": prep["faces_turned"], "inner_full_faces": 0, "small_islands": 0,
           "inner_hidden_islands": 0, "border_vertices": 0, "pinched_vertices": 0,
           "unseen_pieces_dropped": dropped[0], "unseen_faces_dropped": dropped[1], "small_island_faces": 0}
    if len(F) == 0:
        if dropped[1]:
            vs._replace(ob, np.zeros((0, 3)), np.zeros((0, 3), np.int64))
        return out
    nisl = int(iinv.max()) + 1
    cr = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    farea = 0.5 * np.linalg.norm(cr, axis=1)
    ft = thick[F].min(1)
    solid_isl = np.bincount(iinv, weights=farea * (ft <= 0), minlength=nisl) > 0.5 * np.bincount(
        iinv, weights=farea, minlength=nisl)
    # an FE solid's surface that is not closed is drawn as a sheet of the minimum thickness
    a_, b_, fi_ = vs._edges(F)
    k_ = np.minimum(a_, b_) * len(V) + np.maximum(a_, b_)
    _, inv_, cnt_ = np.unique(k_, return_inverse=True, return_counts=True)
    open_isl = np.bincount(iinv[fi_[cnt_[inv_.ravel()] == 1]], minlength=nisl) > 0
    from_solid = solid_isl.copy()
    # a piece that is closed already (an FE solid's surface, or a sheet part that closes on
    # itself: a spindle, a foam cover) is a solid as it is: an inner face would be a
    # cavity inside it
    solid_isl = ~open_isl
    out["kept_solid_islands"] = int(solid_isl.sum())
    # an FE solid's surface faces out by its signed volume (about its own centre: the
    # visibility vote can turn one, and one cut open is drawn as a sheet wound the same way)
    cnt = np.bincount(iinv, minlength=nisl)
    cen = np.stack([np.bincount(iinv, weights=V[F].mean(1)[:, k], minlength=nisl) for k in range(3)], 1) / np.maximum(cnt, 1)[:, None]
    X = V[F] - cen[iinv][:, None, :]
    vol = np.bincount(iinv, weights=np.einsum("ij,ij->i", X[:, 0], np.cross(X[:, 1], X[:, 2])), minlength=nisl)
    turn = (from_solid | solid_isl) & (vol < 0)
    if turn.any():
        F = F.copy()
        F[turn[iinv]] = F[turn[iinv]][:, ::-1]
        out["solid_islands_turned"] = int(turn.sum())
    sheet = ~solid_isl[iinv]
    t = thick.copy()
    pos = t[F[sheet]][t[F[sheet]] > 0]
    t[t <= 0] = pos.min() if len(pos) else 0.002
    sv = np.zeros(len(V), bool)
    sv[F[sheet].ravel()] = True
    pinch = pinch & sv
    out["border_vertices"] = int((prep["border"] & sv).sum())
    out["pinched_vertices"] = int(pinch.sum())
    n_out, even = vs.vertex_normals(V, F)
    ts = t[sv]
    if len(ts):
        out["thickness_mm"] = {"min": round(float(ts.min()) * 1e3, 2), "median": round(float(np.median(ts)) * 1e3, 2),
                               "max": round(float(ts.max()) * 1e3, 2)}
    out["clamped_vertices"] = vs._clamp(V, F, t, n_out, even, sheet)
    out["bend_clamped_vertices"] = _bend_clamp(V, F, t, n_out, even, sv)
    Vin, Fin, rims, gone = [], [], [], []
    base = len(V)
    fo = np.argsort(iinv, kind="stable")
    fstart = np.searchsorted(iinv[fo], np.arange(nisl + 1))
    remap = np.full(len(V), -1)
    for i in np.nonzero(~solid_isl)[0]:
        Fs = F[fo[fstart[i]:fstart[i + 1]]]
        used = np.unique(Fs)
        remap[used] = np.arange(len(used))
        _, _, _, open_dir = vs.edge_census(Fs, len(V))
        lock = np.unique(open_dir.ravel())
        hidden = back_seen[used].mean() < INNER_SEEN
        out["inner_hidden_islands"] += int(hidden)
        first = [HIDDEN_RATIO] if hidden else []
        ratios = [r for r in first + [inner_ratio, min(1.0, 2.5 * inner_ratio)] if r < 0.999] if len(Fs) >= 24 else []
        if not ratios:
            out["small_islands"] += 1
            out["small_island_faces"] += len(Fs)
        tree, base_front, got = None, None, None
        for ratio in ratios + [1.0]:
            if ratio < 1.0:
                r = vs._inner(ob, V, Fs, used, remap, lock, ratio, collection)
                if r is None or not vs._same_border(open_dir, r[2], r[1]):
                    out["inner_fallback_islands"] += 1
                    continue
                W, G, src = r
            else:
                W, G, src = V[used], remap[Fs], used.copy()
            Wi = vs._offset(W, G, src, V, used, t, n_out, even)
            got = _join(Wi, G, src, pinch, base)
            if ratio >= 1.0:
                break
            if tree is None:
                tree = BVHTree.FromPolygons([tuple(x) for x in V[used]], [tuple(int(j) for j in f) for f in remap[Fs]])
                full = vs._offset(V[used], remap[Fs], used.copy(), V, used, t, n_out, even)
                fj = _join(full, remap[Fs], used.copy(), pinch, base)
                base_front, _, base_max = _bad_faces(tree, V, fj, Fs, base)
            soft, hard, worst = _bad_faces(tree, V, got, Fs, base)
            if hard == 0 and soft <= base_front + max(1, 0.002 * len(G)) and worst <= max(base_max, 5e-4):
                break
            out["inner_refined_islands"] = out.get("inner_refined_islands", 0) + 1
        if ratio >= 1.0:
            out["inner_full_faces"] += len(Fs)
        Wk, Gk, inner_of = got
        if len(Wk):
            if tree is None:
                tree = BVHTree.FromPolygons([tuple(x) for x in V[used]], [tuple(int(j) for j in f) for f in remap[Fs]])
            out["inner_vertices_pulled"] = out.get("inner_vertices_pulled", 0) + _pull_behind(tree, Wk)
        rim = _rim(open_dir, inner_of)
        # a rim or inner face still in front of the outer face, where a seen border bends
        # tighter than the drawn thickness (window sashes, pillar trim): drawn thinner there,
        # half at a time, at most three times
        ti = t
        for _ in range(3):
            if tree is None:
                tree = BVHTree.FromPolygons([tuple(x) for x in V[used]], [tuple(int(j) for j in f) for f in remap[Fs]])
            src_v = _poking(tree, V, Wk, base, np.concatenate([Gk, rim]), inner_of)
            if not len(src_v):
                break
            ti = ti.copy()
            ti[src_v] *= 0.5
            Wi = vs._offset(W, G, src, V, used, ti, n_out, even)
            Wk, Gk, inner_of = _join(Wi, G, src, pinch, base)
            _pull_behind(tree, Wk)
            rim = _rim(open_dir, inner_of)
            out["poke_thinned_vertices"] = out.get("poke_thinned_vertices", 0) + int(len(src_v))
        # a piece curled tighter than its thickness can still close inside out: drawn again
        # on its own topology at half, then a quarter of its thickness
        for scale in (0.5, 0.25, 0.1):
            if _volume(V, Wk, base, np.concatenate([Fs, Gk[:, ::-1], rim])) >= 0:
                break
            Wi = vs._offset(V[used], remap[Fs], used.copy(), V, used, ti * scale, n_out, even)
            Wk, Gk, inner_of = _join(Wi, remap[Fs], used.copy(), pinch, base)
            rim = _rim(open_dir, inner_of)
            out["thinned_islands"] = out.get("thinned_islands", 0) + 1
        else:
            if _volume(V, Wk, base, np.concatenate([Fs, Gk[:, ::-1], rim])) < 0:
                # still inside out at a tenth of its thickness (a speck folded on itself):
                # not drawn
                gone.append(i)
                continue
        Vin.append(Wk)
        Fin.append(Gk[:, ::-1])
        rims.append(rim)
        base += len(Wk)
    if not Vin:
        if dropped[1] or out.get("solid_islands_turned"):
            vs._replace(ob, V, F)
        return out
    Gi, rim = np.concatenate(Fin), np.concatenate(rims)
    if gone:
        F = F[~np.isin(iinv, gone)]
        out["outer_triangles"] = int(len(F))
        out["inside_out_pieces_dropped"] = len(gone)
    vs._replace(ob, np.concatenate([V] + Vin), np.concatenate([F, Gi, rim]))
    out["inner_triangles"] = int(len(Gi))
    out["wall_triangles"] = int(len(rim))
    out["sheet_area_m2"] = round(float(farea[sheet].sum()), 5)
    out["clamped_share"] = round(out["clamped_vertices"] / max(int(sv.sum()), 1), 4)
    return out


def _bend_clamp(V, F, t, n, even, sv, k=0.6):
    """A sheet is never drawn thicker than its own bend allows: where the outer face curves
    away from its inner side (a hem's fold, a rolled edge) with radius R (an edge's length
    over the angle between its ends' normals), the offset t x even stays under k R, so the
    inner face does not fold through itself (inside out, or in front of the outer face).
    Returns the vertices cut."""
    e = np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1), axis=0)
    i, j = e[:, 0], e[:, 1]
    d = V[j] - V[i]
    L = np.linalg.norm(d, axis=1)
    ang = np.arccos(np.clip(np.einsum("ij,ij->i", n[i], n[j]), -1.0, 1.0))
    convex = np.einsum("ij,ij->i", n[j] - n[i], d) > 0
    lim = np.where(convex & (ang > 1e-3), k * L / np.maximum(ang, 1e-3), np.inf)
    cap = np.full(len(V), np.inf)
    np.minimum.at(cap, i, lim)
    np.minimum.at(cap, j, lim)
    cut = sv & (t * even > cap)
    t[cut] = cap[cut] / even[cut]
    return int(cut.sum())


def _rim(open_dir, inner_of):
    """Two triangles per border edge (outer a->b to its inner copy), one where an end is
    pinched (its inner copy is itself), none where both are."""
    a, b = open_dir[:, 0], open_dir[:, 1]
    a2, b2 = inner_of[a], inner_of[b]
    rim = np.concatenate([np.stack([b, a, a2], 1), np.stack([b, a2, b2], 1)])
    return rim[(rim[:, 0] != rim[:, 1]) & (rim[:, 1] != rim[:, 2]) & (rim[:, 0] != rim[:, 2])]


def _volume(V, Wk, base, G):
    """Signed volume of the closed piece G (global ids: outer vertices below len(V), its
    own inner ones from `base`)."""
    own = G < len(V)
    X = np.where(own[:, :, None], V[np.where(own, G, 0)], Wk[np.where(own, 0, G - base)] if len(Wk) else 0.0)
    X = X - X.reshape(-1, 3).mean(0)
    return float(np.einsum("ij,ij->i", X[:, 0], np.cross(X[:, 1], X[:, 2])).sum())


def _pull_behind(tree, W, gap=2e-4):
    """An inner vertex lying in front of its sheet's outer face (where the offset of a
    tight fold or a coarse inner face crosses it) is moved back along the nearest outer
    face's normal to `gap` behind it. Returns the vertices moved."""
    n = 0
    for i in range(len(W)):
        hit = tree.find_nearest(Vector(tuple(W[i])))
        if hit[0] is None:
            continue
        s = (Vector(tuple(W[i])) - hit[0]).dot(hit[1])
        if s > -gap:
            W[i] = np.array(W[i]) - np.array(hit[1]) * (s + gap)
            n += 1
    return n


def _poking(tree, V, Wk, base, G, inner_of, tol=5e-4):
    """The outer vertices (global ids) behind faces of G (an island's inner faces and rim)
    whose centroid lies more than `tol` in front of the island's outer face."""
    if not len(G):
        return np.zeros(0, np.int64)
    own = G < len(V)
    X = np.where(own[:, :, None], V[np.where(own, G, 0)], Wk[np.where(own, 0, G - base)] if len(Wk) else 0.0)
    bad = []
    for k, c in enumerate(X.mean(1)):
        hit = tree.find_nearest(Vector(c))
        if hit[0] is not None and (Vector(c) - hit[0]).dot(hit[1]) > tol:
            bad.append(k)
    if not bad:
        return np.zeros(0, np.int64)
    src_of = np.full(base + len(Wk), -1, np.int64)
    have = np.nonzero(inner_of >= 0)[0]
    src_of[inner_of[have]] = have
    g = G[bad].ravel()
    g = np.where(g < len(V), g, src_of[np.minimum(g, len(src_of) - 1)])
    return np.unique(g[g >= 0])


def _join(Wi, G, src, pinch, base):
    """The inner face's own vertices (a pinched border vertex is the outer one itself) and
    its faces in global ids. Returns (vertices kept, faces, inner_of: per global outer vertex
    its inner copy, -1 if none)."""
    have = src >= 0
    pin = np.zeros(len(Wi), bool)
    pin[have] = pinch[src[have]]
    idx = np.empty(len(Wi), np.int64)
    idx[pin] = src[pin]
    rest = ~pin
    idx[rest] = base + np.arange(int(rest.sum()))
    inner_of = np.full(len(pinch), -1, np.int64)
    inner_of[src[have]] = idx[have]
    return Wi[rest], idx[G], inner_of


def _bad_faces(tree, V, got, Fs, base):
    """(inner faces in front of the outer face; faces that cannot be: lying on it (all three
    corners pinched and the centroid less than 0.5 mm behind), repeating an outer face, or
    with an edge joining two pinched vertices inside the outer sheet)."""
    Wk, G, _ = got
    own = G < len(V)
    X = np.where(own[:, :, None], V[np.where(own, G, 0)], Wk[np.where(own, 0, G - base)] if len(Wk) else 0.0)
    cen = X.mean(1)
    allpin = own.all(1)
    n, hard, worst = 0, 0, 0.0
    for c, ap in zip(cen, allpin):
        hit = tree.find_nearest(Vector(c))
        if hit[0] is None:
            continue
        s = (Vector(c) - hit[0]).dot(hit[1])
        if s > 5e-5:
            n += 1
            worst = max(worst, s)
        elif ap and s > -5e-4:
            hard += 1
    if allpin.any():
        outer = {tuple(sorted(f)) for f in Fs.tolist()}
        hard += sum(1 for f in G[allpin].tolist() if tuple(sorted(f)) in outer)
    # an inner edge joining two pinched vertices along an edge inside the outer sheet
    e = np.sort(np.concatenate([G[:, [0, 1]], G[:, [1, 2]], G[:, [2, 0]]]), axis=1)
    e = e[(e < len(V)).all(1)]
    if len(e):
        ins = {tuple(x) for x in _inside_edges(Fs).tolist()}
        hard += sum(1 for x in np.unique(e, axis=0).tolist() if tuple(x) in ins)
    return n, hard, worst
