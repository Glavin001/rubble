"""Mesh operations for the visual mesh: weld, doubled sheets, orientation, decimation,
shading (the closed solids: blender_fe_visual_solid.py). numpy for the arrays, bmesh and
modifiers in Blender.

Coordinates here are Rubble's (+X left, +Y up, +Z forward); `to_blender` maps them to
Blender's (x, -z, y), which the glTF exporter's +Y-up conversion maps back.
"""

import math

import bmesh
import bpy
import numpy as np


def weld(P, T, tol=2e-4):
    """Merge vertices within `tol` (quantised), drop degenerate and repeated triangles.
    Returns (V, F, kept triangle index into T)."""
    used = np.unique(T)
    q = np.round(P[used] / tol).astype(np.int64)
    _, first, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
    remap = np.full(int(used.max()) + 1, -1, np.int64)
    remap[used] = inv.ravel()
    V = P[used][first]
    F = remap[T]
    ok = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])
    idx = np.nonzero(ok)[0]
    s = np.sort(F[idx], axis=1)
    _, keep = np.unique(s, axis=0, return_index=True)
    keep = np.sort(idx[keep])
    return V, F[keep], keep


def coincident_pairs(cen, nrm, area, part, cell=0.006, dist=0.0018, same_part=False, shared=None):
    """Pairs (i, j) of triangles lying on each other: centroids within `dist` of the other's
    plane and within about half an element in it, parallel (|n.n| > 0.94)."""
    pairs = []
    for off in (0.0, 0.5):
        key3 = np.floor(cen / cell + off).astype(np.int64)
        key = (key3[:, 0] * 73856093) ^ (key3[:, 1] * 19349663) ^ (key3[:, 2] * 83492791)
        order = np.argsort(key, kind="stable")
        ks = key[order]
        for s in range(1, 7):
            i, j = order[:-s], order[s:]
            m = ks[:-s] == ks[s:]
            i, j = i[m], j[m]
            if not same_part:
                m = part[i] != part[j]
                i, j = i[m], j[m]
            if len(i) == 0:
                continue
            d = cen[j] - cen[i]
            dn = np.abs(np.einsum("ij,ij->i", d, nrm[i]))
            par = np.abs(np.einsum("ij,ij->i", nrm[i], nrm[j])) > 0.94
            inplane = np.sqrt(np.maximum(np.einsum("ij,ij->i", d, d) - dn * dn, 0))
            size = np.sqrt(np.maximum(area[i], area[j]))
            m = par & (dn < dist) & (inplane < 0.6 * size + 0.0005)
            if shared is not None:
                m &= ~shared(i, j)
            pairs.append(np.stack([i[m], j[m]], 1))
    if not pairs:
        return np.zeros((0, 2), np.int64)
    p = np.concatenate(pairs)
    p = np.sort(p, axis=1)
    return np.unique(p, axis=0) if len(p) else p


def drop_doubled(pairs, prio):
    """Of each coincident pair, the lower-priority triangle (prio: a strict order)."""
    drop = np.zeros(len(prio), bool)
    if len(pairs) == 0:
        return drop
    i, j = pairs[:, 0], pairs[:, 1]
    lose = np.where(prio[i] < prio[j], i, j)
    drop[lose] = True
    return drop


def islands(F, nv):
    """Connected components of faces over edges shared by exactly two faces."""
    nf = len(F)
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    fi = np.tile(np.arange(nf), 3)
    k = np.minimum(e[:, 0], e[:, 1]) * nv + np.maximum(e[:, 0], e[:, 1])
    order = np.argsort(k, kind="stable")
    ks = k[order]
    starts = np.r_[True, ks[1:] != ks[:-1]]
    cnt = np.diff(np.r_[np.nonzero(starts)[0], len(ks)])
    first = np.nonzero(starts)[0]
    two = first[cnt == 2]
    a, b = fi[order[two]], fi[order[two + 1]]
    lab = np.arange(nf)
    for _ in range(200):
        m = np.minimum(lab[a], lab[b])
        old = lab.copy()
        np.minimum.at(lab, a, m)
        np.minimum.at(lab, b, m)
        lab = lab[lab]
        lab = lab[lab]
        if np.array_equal(lab, old):
            break
    return lab


def to_blender(V):
    return np.stack([V[:, 0], -V[:, 2], V[:, 1]], 1)


def from_blender(B):
    return np.stack([B[:, 0], B[:, 2], -B[:, 1]], 1)


def new_object(name, V, F, collection):
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(V))
    me.vertices.foreach_set("co", to_blender(V).astype(np.float32).ravel())
    me.loops.add(len(F) * 3)
    me.loops.foreach_set("vertex_index", F.astype(np.int32).ravel())
    me.polygons.add(len(F))
    me.polygons.foreach_set("loop_start", np.arange(0, len(F) * 3, 3, dtype=np.int32))
    me.update()
    ob = bpy.data.objects.new(name, me)
    collection.objects.link(ob)
    return ob


def face_normals(me):
    n = np.zeros(len(me.polygons) * 3, np.float32)
    me.polygons.foreach_get("normal", n)
    return n.reshape(-1, 3)


def mesh_arrays(me):
    v = np.zeros(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", v)
    lv = np.zeros(len(me.loops), np.int32)
    me.loops.foreach_get("vertex_index", lv)
    ls = np.zeros(len(me.polygons), np.int32)
    me.polygons.foreach_get("loop_start", ls)
    tot = np.zeros(len(me.polygons), np.int32)
    me.polygons.foreach_get("loop_total", tot)
    assert (tot == 3).all()
    return v.reshape(-1, 3), lv.reshape(-1, 3)


def orient(ob, votes):
    """Consistent winding (bmesh), then each island turned so the side the visibility passes
    saw faces out. `votes`: per face, positive when the face's current normal was seen.
    Returns the per-face outward sign after orientation (+1 agrees with the vote)."""
    me = ob.data
    n0 = face_normals(me)
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()
    me.update()
    n1 = face_normals(me)
    flip = np.einsum("ij,ij->i", n0, n1) < 0
    v = np.where(flip, -votes, votes)
    _, F = mesh_arrays(me)
    lab = islands(F.astype(np.int64), len(me.vertices))
    tot = np.bincount(lab, weights=v, minlength=len(lab))
    rev = tot[lab] < 0
    # faces whose own vote is strong and opposite to their island's (non-manifold seams)
    rev ^= (np.sign(v) * np.sign(tot[lab]) < 0) & (np.abs(v) > 2.0) & (np.abs(tot[lab]) < 4 * np.abs(v))
    if rev.any():
        bm = bmesh.new()
        bm.from_mesh(me)
        bm.faces.ensure_lookup_table()
        bmesh.ops.reverse_faces(bm, faces=[bm.faces[i] for i in np.nonzero(rev)[0]])
        bm.to_mesh(me)
        bm.free()
        me.update()
    v = np.where(rev, -v, v)
    return v


def decimate(ob, ratio, lock_verts, strength=1.0):
    """Collapse decimation to `ratio` with `lock_verts` (seams with other meshes) fixed: a
    locked vertex's edges cost `strength` x twice their length more (Blender's vertex-group
    factor, at most 1000)."""
    if ratio >= 0.999:
        return
    if len(lock_verts):
        vg = ob.vertex_groups.new(name="free")
        vg.add(list(range(len(ob.data.vertices))), 1.0, "REPLACE")
        vg.add([int(i) for i in lock_verts], 0.0, "REPLACE")
    m = ob.modifiers.new("dec", "DECIMATE")
    m.decimate_type = "COLLAPSE"
    m.ratio = max(ratio, 1e-4)
    m.use_collapse_triangulate = True
    if len(lock_verts):
        m.vertex_group = "free"
        m.vertex_group_factor = strength
    dg = bpy.context.evaluated_depsgraph_get()
    me2 = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
    ob.modifiers.clear()
    if len(lock_verts):
        ob.vertex_groups.clear()
    old = ob.data
    ob.data = me2
    me2.name = old.name
    bpy.data.meshes.remove(old)


def cluster_to(ob, target):
    """Vertex clustering on a grid, coarsened until the mesh has about `target` triangles:
    the fallback where collapse decimation stalls (solids' faces, non-manifold soups)."""
    V, F = mesh_arrays(ob.data)
    V = V.astype(np.float64)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1).sum()
    s = max(np.sqrt(area / max(target, 1)) * 0.8, 1e-3)
    for _ in range(12):
        q = np.floor(V / s).astype(np.int64)
        _, inv = np.unique(q, axis=0, return_inverse=True)
        inv = inv.ravel()
        n = inv.max() + 1
        W = np.zeros((n, 3))
        np.add.at(W, inv, V)
        W /= np.bincount(inv, minlength=n)[:, None]
        G = inv[F]
        ok = (G[:, 0] != G[:, 1]) & (G[:, 1] != G[:, 2]) & (G[:, 0] != G[:, 2])
        G = G[ok]
        _, k = np.unique(np.sort(G, axis=1), axis=0, return_index=True)
        G = G[np.sort(k)]
        if len(G) <= 1.2 * target:
            break
        s *= 1.35
    used = np.unique(G)
    remap = np.full(len(W), -1)
    remap[used] = np.arange(len(used))
    old = ob.data
    me = bpy.data.meshes.new(ob.name)
    me.vertices.add(len(used))
    me.vertices.foreach_set("co", W[used].astype(np.float32).ravel())
    me.loops.add(len(G) * 3)
    me.loops.foreach_set("vertex_index", remap[G].astype(np.int32).ravel())
    me.polygons.add(len(G))
    me.polygons.foreach_set("loop_start", np.arange(0, len(G) * 3, 3, dtype=np.int32))
    me.update()
    ob.data = me
    bpy.data.meshes.remove(old)
    return s


def remesh_to(ob, target):
    """Voxel remesh (a closed manifold surface) at a voxel size for about 3 x `target`
    triangles, then collapse decimation to `target`. Returns the voxel size (m)."""
    V, F = mesh_arrays(ob.data)
    V = V.astype(np.float64)
    area = 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1).sum()
    s = max(np.sqrt(area / max(3 * target, 1)) * 1.2, 2e-3)
    m = ob.modifiers.new("remesh", "REMESH")
    m.mode = "VOXEL"
    m.voxel_size = s
    m.adaptivity = 0.0
    m.use_smooth_shade = False
    dg = bpy.context.evaluated_depsgraph_get()
    me2 = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
    ob.modifiers.clear()
    old = ob.data
    ob.data = me2
    me2.name = old.name
    bpy.data.meshes.remove(old)
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    bmesh.ops.triangulate(bm, faces=bm.faces)
    bm.to_mesh(ob.data)
    bm.free()
    decimate(ob, target / max(len(ob.data.polygons), 1), [])
    return s


def border_edges(me):
    bm = bmesh.new()
    bm.from_mesh(me)
    n = sum(1 for e in bm.edges if e.is_boundary)
    bm.free()
    return n


def canonical(ob):
    """Rebuild the mesh with vertices and faces in an order fixed by the geometry alone
    (bmesh operators' output order is not stable between runs)."""
    V, F = mesh_arrays(ob.data)
    q = np.round(V.astype(np.float64) / 1e-6).astype(np.int64)
    vo = np.lexsort((q[:, 2], q[:, 1], q[:, 0]))
    rank = np.empty(len(V), np.int64)
    rank[vo] = np.arange(len(V))
    G = rank[F]
    r = np.argmin(G, axis=1)
    G = np.stack([G[np.arange(len(G)), (r + k) % 3] for k in range(3)], 1)
    fo = np.lexsort((G[:, 2], G[:, 1], G[:, 0]))
    G = G[fo]
    old = ob.data
    me = bpy.data.meshes.new(ob.name)
    me.vertices.add(len(V))
    me.vertices.foreach_set("co", V[vo].astype(np.float32).ravel())
    me.loops.add(len(G) * 3)
    me.loops.foreach_set("vertex_index", G.astype(np.int32).ravel())
    me.polygons.add(len(G))
    me.polygons.foreach_set("loop_start", np.arange(0, len(G) * 3, 3, dtype=np.int32))
    me.update()
    for m in old.materials:
        me.materials.append(m)
    ob.data = me
    bpy.data.meshes.remove(old)


def shade(ob, angle_deg=38.0):
    me = ob.data
    me.shade_smooth()
    try:
        me.set_sharp_from_angle(angle=math.radians(angle_deg))
    except AttributeError:
        me.use_auto_smooth = True
        me.auto_smooth_angle = math.radians(angle_deg)
