"""Preparing a render mesh's sheet for closing into solids (numpy, bmesh).

A closed solid costs about three triangles per open border edge (two in its rim, one in its
inner face's border strip), so the sheet's borders are kept as short as the look allows:

* `smooth_cut`: the cut where hidden triangles were dropped, smoothed (grown by two rings of
  hidden triangles, notches filled), so it is not a sawtooth of triangles touching at a
  corner, each of which would close into a solid of its own;
* `fragments`: pieces of fewer than 6 triangles and under 2 cm2 (what the doubled-sheet and
  hidden cuts leave of a flange, a speck seen through a gap) are not drawn;
* `simplify_borders`: after decimation, a border vertex is merged into its neighbour along
  the border where that moves the border less than the look's tolerance and turns no face
  (the decimation keeps borders a hundred times stiffer than the surface, so a border keeps
  vertices whose removal is far under the surface's own error).
"""

import bmesh
import numpy as np

import blender_fe_visual_mesh as vm

FRAG_TRIS, FRAG_M2 = 6, 2e-4


def _face_pairs(F):
    """Pairs of faces sharing an edge."""
    nf = len(F)
    e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    fi = np.tile(np.arange(nf), 3)
    k = e[:, 0] * (int(F.max()) + 1) + e[:, 1]
    order = np.argsort(k, kind="stable")
    ks = k[order]
    same = np.nonzero(ks[1:] == ks[:-1])[0]
    return fi[order[same]], fi[order[same + 1]]


def smooth_cut(P, T, cand, keep, rings=2):
    """The kept triangles among `cand` (FE triangle ids of one render mesh, doubled sheets
    already out), their cut along the hidden ones smoothed. What is added is hidden."""
    if len(cand) == 0:
        return cand
    m = keep[cand]
    if m.all() or not m.any():
        return cand[m]
    _, F, kept = vm.weld(P, T[cand])
    cand, m = cand[kept], m[kept]
    a, b = _face_pairs(F)
    for _ in range(rings):
        g = m.copy()
        g[a[m[b]]] = True
        g[b[m[a]]] = True
        m = g
    for _ in range(4):
        n = np.zeros(len(F), np.int64)
        np.add.at(n, a, m[b])
        np.add.at(n, b, m[a])
        add = ~m & (n >= 2)
        if not add.any():
            break
        m |= add
    return np.sort(cand[m])


def fragments(V, F, area, islands):
    """Faces of the pieces (connected over shared vertices) too small to draw."""
    lab = islands(F, len(V))
    _, inv = np.unique(lab, return_inverse=True)
    inv = inv.ravel()
    n = np.bincount(inv)
    a = np.bincount(inv, weights=area)
    return ((n < FRAG_TRIS) & (a < FRAG_M2))[inv]


def compact(V, F):
    used = np.unique(F)
    remap = np.full(len(V), -1)
    remap[used] = np.arange(len(used))
    return V[used], remap[F]


def simplify_borders(ob, locked, tol, passes=6, min_cos=0.94, hidden=None, hidden_tol=None):
    """Merge border vertices into a neighbour along the border where the border moves less
    than `tol` (m) and no face turns by more than acos(min_cos). `locked`: a set of positions
    (float32 bytes, Blender coordinates) never moved (seams with other meshes). `hidden`
    (per vertex of `ob`): a border no pass saw with the car whole (the smoothed cut along
    hidden triangles, edges inside the body), simplified to `hidden_tol` instead. Returns
    the vertices merged."""
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    lay = bm.verts.layers.float.new("tol")
    bm.verts.ensure_lookup_table()
    for v in bm.verts:
        v[lay] = hidden_tol if hidden is not None and hidden[v.index] else tol
    merged = 0
    carried = {}
    for _ in range(passes):
        bm.verts.ensure_lookup_table()
        bm.verts.index_update()
        bm.normal_update()
        verts = bm.verts[:]
        cands = []
        for v in bm.verts:
            if not v.is_boundary:
                continue
            be = [e for e in v.link_edges if e.is_boundary]
            if len(be) != 2 or len(v.link_faces) == 0:
                continue
            if np.asarray(v.co, np.float32).tobytes() in locked:
                continue
            a, b = be[0].other_vert(v), be[1].other_vert(v)
            # the border points merged away so far along v's two border edges stay within
            # tol of the new edge too (no creep over passes)
            pts = [v.co] + carried.get(frozenset((v, a)), []) + carried.get(frozenset((v, b)), [])
            d = max(_seg_dist(q, a.co, b.co) for q in pts)
            if d < v[lay]:
                cands.append((d / v[lay], v.index))
        cands.sort()
        touched = set()
        done = 0
        tmap = {}
        for d, i in cands:
            v = verts[i]
            if not v.is_valid or i in touched:
                continue
            be = [e for e in v.link_edges if e.is_boundary]
            if len(be) != 2:
                continue
            # into the nearer neighbour, if no face round v turns
            nb = sorted((e.other_vert(v) for e in be), key=lambda w: (w.co - v.co).length)
            target = None
            for w in nb:
                if w.index in touched:
                    continue
                if _turns(v, w, min_cos, v[lay]):
                    continue
                target = w
                break
            if target is None:
                continue
            for x in [target] + [e.other_vert(v) for e in v.link_edges] + [e.other_vert(target) for e in target.link_edges]:
                touched.add(x.index)
            touched.add(i)
            tmap[v] = target
            target[lay] = min(target[lay], v[lay])
            other = [e.other_vert(v) for e in be if e.other_vert(v) != target][0]
            carried[frozenset((target, other))] = ([v.co.copy()] + carried.pop(frozenset((v, target)), [])
                                                   + carried.pop(frozenset((v, other)), []))
            done += 1
        if tmap:
            bmesh.ops.weld_verts(bm, targetmap=tmap)
        merged += done
        if not done:
            break
    bm.to_mesh(ob.data)
    bm.free()
    ob.data.update()
    return merged


def _seg_dist(q, a, b):
    ab = b - a
    L2 = ab.dot(ab)
    t = 0.0 if L2 < 1e-18 else max(0.0, min(1.0, (q - a).dot(ab) / L2))
    return (q - (a + ab * t)).length


def _turns(v, w, min_cos, tol):
    """Would moving v onto w turn or collapse a face round v that does not hold w, or leave
    v's own point further than `tol` from that face's new plane (the surface moving, not
    only the border)."""
    for f in v.link_faces:
        if w in f.verts:
            continue
        co = [w.co if x == v else x.co for x in f.verts]
        n = (co[1] - co[0]).cross(co[2] - co[0])
        if n.length < 1e-12:
            return True
        n = n.normalized()
        if n.dot(f.normal) < min_cos or abs((v.co - co[0]).dot(n)) > tol:
            return True
    return False
