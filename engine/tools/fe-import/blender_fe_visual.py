"""Blender side of fe_visual.py: a neutral summary to a render mesh (GLB) and visual.json.

    Blender -b --factory-startup -P blender_fe_visual.py -- JOB.json

JOB.json (written by fe_visual.py): summary, out, name, budget, paint, groups {part id:
group}, mclass {part id: [class, reason]}. Steps: visibility passes, looks, doubled sheets,
render meshes (weld, orient, decimate with seams locked, edge walls, shading), wheels on the
summary's axles, materials, export, checks.
"""

import json
import os
import sys
import time

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import blender_fe_visual_check as vc  # noqa: E402
import blender_fe_visual_close as vcl  # noqa: E402
import blender_fe_visual_mat as vmat  # noqa: E402
import blender_fe_visual_mesh as vm  # noqa: E402
import blender_fe_visual_sheet as vsh  # noqa: E402
import blender_fe_visual_solid as vs  # noqa: E402
import blender_fe_visual_vis as vv  # noqa: E402
import fe_visual_classify as fc  # noqa: E402
import fe_visual_groups as fg  # noqa: E402

CLOSURES = ("door_", "hood", "trunk")
# paint's surface error the budget aims for (p99, m): the single-sheet meshes' doors
PAINT_P99 = 0.0008
# a border no pass saw with the car whole is simplified this much more coarsely (its
# outer face is hidden there, and closed with no rim): fewer border vertices, cheaper solids
HIDDEN_BORDER_TOL = 4.0


def log(*a):
    print("[fe_visual]", *a, flush=True)


def main(job_path):
    t0 = time.time()
    job = json.load(open(job_path))
    sd = job["summary"]
    model = json.load(open(os.path.join(sd, "model.json")))
    nodes = np.fromfile(os.path.join(sd, "nodes.f32"), np.float32).reshape(-1, 4)
    tris = np.fromfile(os.path.join(sd, "tris.u32"), np.uint32).reshape(-1, 3).astype(np.int64)
    P = nodes[:, :3].astype(np.float64)
    parts = model["parts"]
    groups = {int(k): v for k, v in job["groups"].items()}
    mclass = {int(k): tuple(v) for k, v in job["mclass"].items()}
    times = {}

    # ---- the drawable triangles
    sel, tpart = [], []
    for pi, p in enumerate(parts):
        c = mclass[p["id"]][0]
        if c in ("never", "interlayer") or groups.get(p["id"]) is None or p["tri_count"] == 0:
            continue
        sel.append(np.arange(p["tri_start"], p["tri_start"] + p["tri_count"]))
        tpart.append(np.full(p["tri_count"], pi))
    sel, tpart = np.concatenate(sel), np.concatenate(tpart)
    T = tris[sel]
    nparts = len(parts)
    grp_names = sorted({groups[parts[i]["id"]] for i in np.unique(tpart)})
    gidx = {g: i for i, g in enumerate(grp_names)}
    tgroup = np.array([gidx[groups[p["id"]]] if groups.get(p["id"]) else -1 for p in parts])[tpart]
    is_glass = np.array([mclass[p["id"]][0] == "glass" for p in parts])[tpart]
    closure = np.array([g.startswith(CLOSURES) for g in grp_names])[tgroup]
    _, _, _, maxedge = vv.tri_geometry(P, T)
    cell = float(np.clip(1.5 * np.median(maxedge), 0.006, 0.03))
    log("drawable triangles %d of %d, cell %.1f mm" % (len(T), len(tris), cell * 1e3))

    # ---- visibility
    t = time.time()
    vis = vv.Visibility(P, T, cell)
    votes = np.zeros(len(T), np.float32)
    dall = vv.directions("all")
    below = [v[1] > 0.25 for v in dall]
    everything = np.ones(len(T), bool)
    sides = np.zeros((len(T), 2), np.float32)
    a_up, a_down = vis.run(everything, dall, 3.0, votes, below=below, sides=sides)
    b = vis.run(~is_glass, vv.directions("upper"), 2.0, votes, sides=sides)
    c = vis.run(~is_glass & ~closure, vv.directions("upper"), 1.0, votes, sides=sides)
    d = np.zeros(len(T), np.float32)
    for gi in range(len(grp_names)):
        m = (tgroup == gi) & ~is_glass
        if m.any():
            np.maximum(d, vis.run(m, vv.directions("few"), 0.5, votes), out=d)
    times["visibility_s"] = round(time.time() - t, 1)
    log("visibility %.1f s (%d samples)" % (time.time() - t, len(vis.S)))
    shares = np.stack([vv.part_shares(x, tpart, vis.area, nparts) for x in (a_up, a_down, b, c, d)], 1)
    tri_seen = np.maximum.reduce([a_up, a_down, b, c, d])
    # seen with the car whole (outside, below, through the glass, closures open): where an
    # edge's thickness or a sheet's back shows (`sides` is of these passes); a part alone
    # (debris) keeps its faces but not its rims
    whole_seen = np.maximum.reduce([a_up, a_down, b, c])

    # ---- looks
    lo = P[np.unique(T)].min(0)
    hi = P[np.unique(T)].max(0)
    ext = {"z_front": float(hi[2]), "z_rear": float(lo[2])}
    look, why = {}, {}
    for pi in np.unique(tpart):
        p = parts[pi]
        lk, r = fc.final_look(p, mclass[p["id"]], tuple(float(x) for x in shares[pi]), ext,
                              groups[p["id"]])
        look[pi], why[pi] = lk, r
    tlook = np.array([look.get(pi) or "" for pi in range(nparts)], dtype=object)[tpart]
    # hidden triangles are dropped from the detailed looks; low-detail parts stay whole sheets
    # (their scraps decimate into shards)
    whole = np.isin(tlook, ["tyre", "rim", "paint_open", "structure", "underbody", "cast", "brake"])
    # FE solids (cast lumps, foam blocks) stay whole: their boundary is a closed surface
    whole |= np.array([p["kind"] == "solid" for p in parts])[tpart]
    keep = (tlook != "") & ((tri_seen > 0) | whole)

    # ---- doubled sheets (weld flanges, laminate layers), per group
    t = time.time()
    prio_part = shares[:, 0] * 4 + shares[:, 2] * 2 + shares.max(1)
    order = np.lexsort((-np.arange(len(T)), tri_seen, prio_part[tpart]))
    prio = np.empty(len(T), np.int64)
    prio[order] = np.arange(len(T))
    doubled = np.zeros(len(T), bool)
    for gi in range(len(grp_names)):
        ids = np.nonzero(keep & (tgroup == gi))[0]
        if len(ids) < 2:
            continue
        pairs = vm.coincident_pairs(vis.cen[ids], vis.nrm[ids], vis.area[ids], tpart[ids])
        doubled[ids[vm.drop_doubled(pairs, prio[ids])]] = True
    keep &= ~doubled
    times["doubled_s"] = round(time.time() - t, 1)
    log("doubled sheets: %d triangles dropped" % int(doubled.sum()))

    # ---- render meshes
    specs = {}
    for pi in sorted(look):
        lk = look[pi]
        if lk is None:
            continue
        p = parts[pi]
        g = groups[p["id"]]
        where = None
        if lk == "glass":
            where = "pane%d" % p["id"]
        elif lk in ("lamp_front", "lamp_rear"):
            where = fg.side_of(p["centroid_m"][0])
        specs.setdefault((g, lk, where), []).append(pi)
    # laminate layers and panes: glass parts whose boxes coincide are one pane
    for key in sorted([k for k in specs if k[1] == "glass"]):
        if key not in specs:
            continue
        for other in sorted([k for k in specs if k[1] == "glass" and k[0] == key[0] and k != key]):
            if other in specs and fc.boxes_coincide(parts[specs[key][0]], parts[specs[other][0]], 0.02):
                specs[key] += specs.pop(other)
    taken = set()
    meshes = []
    frag_drop = [0, 0.0]
    coll = bpy.data.collections.new("visual")
    bpy.context.scene.collection.children.link(coll)
    fecoll = bpy.data.collections.new("fe_reference")
    bpy.context.scene.collection.children.link(fecoll)
    for key in sorted(specs, key=lambda k: (k[0], k[1], str(k[2]))):
        g, lk, where = key
        pis = specs[key]
        ids = vsh.smooth_cut(P, T, np.nonzero(np.isin(tpart, pis) & ~doubled & (tlook != ""))[0], keep)
        if len(ids) == 0:
            continue
        if lk == "glass":
            cen = (vis.cen[ids] * vis.area[ids, None]).sum(0) / vis.area[ids].sum()
            where = "door_" + g[5:] if g.startswith("door_") else fg.glass_where(cen, 0, ext)
        name = fg.unique(fg.mesh_name(g, lk, where), taken)
        V, F, kept = vm.weld(P, T[ids])
        frag = vsh.fragments(V, F, vis.area[ids[kept]], vs.face_islands)
        if frag.any():
            frag_drop[0] += int(frag.sum())
            frag_drop[1] += float(vis.area[ids[kept]][frag].sum())
            kept = kept[~frag]
            V, F = vsh.compact(V, F[~frag])
        meshes.append({"name": name, "group": g, "look": lk, "parts": [parts[i]["id"] for i in pis],
                       "V": V, "F": F, "votes": votes[ids[kept]], "tri_area": vis.area[ids[kept]],
                       "seen": whole_seen[ids[kept]] > 0,
                       "fpart": np.array([parts[i]["id"] for i in tpart[ids[kept]]]), "seen_any": tri_seen[ids[kept]] > 0, "sides": sides[ids[kept]] > 0, "fe_nrm": vis.nrm[ids[kept]],
                       "area": float(vis.area[ids[kept]].sum()),
                       "gauge": gauges(parts, pis, lk, mclass)[tpart[ids[kept]]]})
    log("%d render meshes; fragments dropped: %d triangles, %.4f m2" % (len(meshes), frag_drop[0], frag_drop[1]))

    # seams: vertices another mesh also has (locked in decimation, so no gap opens)
    allq = np.concatenate([np.round(m["V"] / 1e-3).astype(np.int64) for m in meshes])
    mid = np.concatenate([np.full(len(m["V"]), k) for k, m in enumerate(meshes)])
    _, inv = np.unique(allq, axis=0, return_inverse=True)
    inv = inv.ravel()
    pair = np.unique(np.stack([inv, mid], 1), axis=0)
    multi = np.bincount(pair[:, 0]) > 1
    off = 0
    for m in meshes:
        n = len(m["V"])
        m["lock"] = np.nonzero(multi[inv[off:off + n]])[0]
        off += n

    # budget: by kept area and the look's importance; the closed solids' inner faces and rims
    # are estimated per attempt from each outer face's triangles and open borders
    budget = int(job["budget"])
    want = {k: fc.LOOK_WEIGHT[m["look"]] * m["area"] for k, m in enumerate(meshes)}
    cap = {k: len(m["F"]) for k, m in enumerate(meshes)}
    target = _water_fill(want, cap, int(budget * 0.6))

    t = time.time()
    mats = vmat.materials(job["paint"])
    objs = []
    for k, m in enumerate(meshes):
        ob = vm.new_object(m["name"], m["V"], m["F"], coll)
        sign = vm.orient(ob, m["votes"])
        # which of the face's sides is its back now (the FE triangle's normal against the
        # oriented face's): the back seen in some pass is where the inner face shows
        same = np.einsum("ij,ij->i", vm.from_blender(vm.face_normals(ob.data)), m["fe_nrm"]) > 0
        m["back_seen"] = np.where(same, m["sides"][:, 1], m["sides"][:, 0])
        m["fe_tris"] = len(m["F"])
        m["border_fe"] = vm.border_edges(ob.data)
        fe = ob.copy()
        fe.data = ob.data.copy()
        fe.name = "fe_" + m["name"]
        fecoll.objects.link(fe)
        m["fe_obj"], m["obj"] = fe, ob
        wa = m["tri_area"] * (sign != 0)
        m["outward_share"] = round(float((wa * (sign > 0)).sum() / max(wa.sum(), 1e-12)), 4)
        objs.append(ob)
    # decimate, then close each mesh into solids (inner face at the FE gauge, a rim on every
    # open border); if the result passes the budget, again with smaller targets
    dg = bpy.context.evaluated_depsgraph_get()
    t_solid = 0.0
    seam_pos = {x.tobytes() for m in meshes for x in vm.to_blender(m["V"][m["lock"]]).astype(np.float32)}
    for attempt in range(5):
        for k, m in enumerate(meshes):
            ob = m["obj"]
            if attempt:
                old = ob.data
                ob.data = m["fe_obj"].data.copy()
                bpy.data.meshes.remove(old)
            vm.decimate(ob, target[k] / max(len(m["F"]), 1), m["lock"])
            m["clustered_mm"] = m["remeshed_mm"] = None
            if len(ob.data.polygons) > 1.5 * target[k] + 50:
                if (m["gauge"] <= 0).mean() <= 0.5 and len(ob.data.polygons) <= 4 * target[k] + 200:
                    # a sheet where collapse stalls a little (pieces held by their seams) stays
                    # as collapse left it: clustering turns it into shards
                    m["stalled"] = len(ob.data.polygons)
                elif (m["gauge"] <= 0).mean() > 0.5:
                    # FE solids (seat foam) where collapse stalls: a voxel remesh is closed
                    # by construction, so it stays one solid instead of a soup of pieces
                    m["remeshed_mm"] = round(vm.remesh_to(ob, target[k]) * 1e3, 1)
                else:
                    m["clustered_mm"] = round(vm.cluster_to(ob, target[k]) * 1e3, 1)
            near = vc.nearest_face(ob, m["fe_obj"], dg)
            tol = fc.LOOK_BORDER_TOL[m["look"]]
            m["border_merged"] = vsh.simplify_borders(ob, seam_pos, tol, hidden=(near >= 0) & ~m["seen"][np.maximum(near, 0)],
                                                      hidden_tol=HIDDEN_BORDER_TOL * tol)
            m["border_after"] = vm.border_edges(ob.data)
        ts = time.time()
        preps = [vcl.prepare(m["obj"]) for m in meshes]
        bur = vcl.buried(preps)
        for k, m in enumerate(meshes):
            ob, p = m["obj"], preps[k]
            near = vc.nearest_face(ob, m["fe_obj"], dg)[p["orig"]]
            ok = near >= 0
            near = np.maximum(near, 0)
            th = np.where(ok, m["gauge"][near], 0.0)
            pinch = vcl.pinch_set(p["F"], p["border"], bur[k], ok & m["seen"][near])
            m["solid"] = vcl.close(ob, p, th, pinch, ok & m["back_seen"][near], fc.LOOK_INNER[m["look"]], coll,
                                   seen_any=ok & m["seen_any"][near])
        t_solid += time.time() - ts
        total = sum(len(o.data.polygons) for o in objs)
        outer = sum(m["solid"]["outer_triangles"] for m in meshes)
        log("attempt %d: %d triangles (%d outer)" % (attempt, total, outer))
        if attempt and 0.94 * budget <= total <= budget or (attempt == 4 and total <= budget):
            break
        _even_paint(meshes, want, dg)
        target = _refill(want, cap, target, meshes, objs, budget)
    times["decimate_s"] = round(time.time() - t - t_solid, 1)
    times["solid_s"] = round(t_solid, 1)
    log("decimated and closed: %d triangles in %.1f s" % (total, time.time() - t))

    # ---- checks (surface distances and coincident faces are of the outer faces)
    t = time.time()
    walls = 0
    for m in meshes:
        n = m["solid"]["outer_triangles"]
        m["surface"] = vc.surface(m["obj"], m["fe_obj"], dg, cap=20000, n_outer=n)
        m["solid"].update(vs.check_solid(m["obj"], n))
        if "_pokes" in m["solid"]:
            pk = m["solid"].pop("_pokes")
            near = vc.nearest_points(m["fe_obj"], [c for c, _ in pk], dg)
            m["solid"]["inner_poking"]["worst"] = [
                {"fe_part": int(m["fpart"][f]) if f >= 0 else None, "mm": round(d, 2),
                 "at": [round(float(x), 3) for x in vm.from_blender(np.array([c]))[0]]} for (c, d), f in zip(pk, near)]
        if "_negative" in m["solid"]:
            near = vc.nearest_points(m["fe_obj"], [c for c, _, _ in m["solid"]["_negative"]], dg)
            m["solid"]["negative_islands"] = [
                {"fe_part": int(m["fpart"][f]) if f >= 0 else None, "volume_cm3": round(v, 3), "faces": nf,
                 "at": [round(float(x), 3) for x in vm.from_blender(np.array([c]))[0]]}
                for (c, v, nf), f in zip(m["solid"].pop("_negative"), near)]
        m["walls"] = m["solid"]["wall_triangles"]
        walls += m["walls"]
    coincident = {g: vc.coincident_remaining([(m["obj"], m["solid"]["outer_triangles"]) for m in meshes
                                              if m["group"] == g]) for g in grp_names}
    times["checks_s"] = round(time.time() - t, 1)
    for m in meshes:
        vm.canonical(m["obj"])
        vm.shade(m["obj"])
        m["obj"].data.materials.append(mats[fc.LOOK_MATERIAL[m["look"]]])
        ob = m["obj"]
        ob["part"] = m["group"]
        ob["look"] = m["look"]
        ob["rigid"] = m["look"] in fc.RIGID_LOOKS
        ob["glass"] = m["look"] == "glass"
        ob["fe_parts"] = m["parts"]

    # ---- wheels on the summary's axles: origin at the wheel centre
    wheel_off = {}
    ws = fc.wheels(model)
    for k, (w, r) in enumerate(ws):
        wn = fc.wheel_name(model, k)
        mine = [m for m in meshes if m["look"] in ("tyre", "rim", "brake") and m["name"].endswith("_" + wn)]
        tyres = [m for m in mine if m["look"] == "tyre"]
        if not tyres:
            continue
        lo_w, hi_w = vc.bbox([m["obj"] for m in tyres])
        cen = 0.5 * (lo_w + hi_w)
        shift = np.array(w) - cen
        wheel_off[wn] = [round(float(x) * 1e3, 2) for x in shift]
        for m in mine:
            me = m["obj"].data
            V, _ = vm.mesh_arrays(me)
            loc = vm.to_blender(np.array([w]))[0]
            V = V + vm.to_blender(shift[None, :])[0] - loc
            me.vertices.foreach_set("co", V.astype(np.float32).ravel())
            me.update()
            m["obj"].location = loc
    lo_b, hi_b = vc.bbox(objs)

    # ---- export
    out = job["out"]
    os.makedirs(out, exist_ok=True)
    glb = os.path.join(out, job["name"] + ".glb")
    bpy.ops.object.select_all(action="DESELECT")
    for ob in objs:
        ob.select_set(True)
    bpy.ops.export_scene.gltf(filepath=glb, export_format="GLB", use_selection=True,
                              export_extras=True, export_yup=True, export_apply=True,
                              export_normals=True, export_texcoords=False, export_materials="EXPORT",
                              export_animations=False, export_skins=False, export_morph=False)
    times["total_s"] = round(time.time() - t0, 1)

    # ---- visual.json
    final = sum(len(o.data.polygons) for o in objs)
    by_look = {}
    for m in meshes:
        x = by_look.setdefault(m["look"], [0, 0, 0, 0, 0])
        x[0] += m["fe_tris"]
        x[1] += len(m["obj"].data.polygons)
        x[2] += m["solid"]["outer_triangles"]
        x[3] += m["solid"]["inner_triangles"]
        x[4] += m["solid"]["wall_triangles"]
    rep = {
        "format": 1, "name": job["name"], "glb": os.path.basename(glb),
        "axes": "Rubble's: +X left, +Y up, +Z forward, metres; glTF the same",
        "triangles": {"summary": int(len(tris)), "drawable": int(len(T)), "kept_fe": int(keep.sum()),
                      "budget": budget, "final": int(final), "edge_walls": int(walls),
                      "doubled_dropped": int(doubled.sum()), "fragments_dropped": frag_drop[0],
                      "fragments_dropped_m2": round(frag_drop[1], 5),
                      "outer": int(sum(m["solid"]["outer_triangles"] for m in meshes)),
                      "inner": int(sum(m["solid"]["inner_triangles"] for m in meshes))},
        "budget_split": {k: {"fe": v[0], "final": v[1], "outer": v[2], "inner": v[3], "rim": v[4]}
                         for k, v in sorted(by_look.items())},
        "cell_mm": round(cell * 1e3, 2), "times": times,
        "bbox": {"visual_lo": [round(float(x), 4) for x in lo_b], "visual_hi": [round(float(x), 4) for x in hi_b],
                 "fe_lo": [round(float(x), 4) for x in lo], "fe_hi": [round(float(x), 4) for x in hi],
                 "summary_lwh": [model.get("length_m"), model.get("width_m"), model.get("height_m")]},
        "wheel_shift_mm": wheel_off,
        "coincident_remaining": coincident,
        "groups": {g: sorted(m["name"] for m in meshes if m["group"] == g) for g in grp_names},
        "meshes": [{"name": m["name"], "part": m["group"], "look": m["look"],
                    "material": fc.LOOK_MATERIAL[m["look"]], "rigid": m["look"] in fc.RIGID_LOOKS,
                    "fe_parts": m["parts"], "triangles": len(m["obj"].data.polygons),
                    "vertices": len(m["obj"].data.vertices), "fe_triangles": m["fe_tris"],
                    "border_edges_fe": m["border_fe"], "border_edges_after": m["border_after"],
                    "edge_wall_triangles": m["walls"], "locked_seam_vertices": int(len(m["lock"])),
                    "border_vertices_merged": m["border_merged"],
                    "clustered_mm": m.get("clustered_mm"), "remeshed_mm": m.get("remeshed_mm"),
                    "surface": m["surface"], "outward_share": m["outward_share"], "solid": m["solid"],
                    "origin": [round(float(x), 4) for x in vm.from_blender(np.array([m["obj"].location]))[0]]}
                   for m in meshes],
        "parts": [{"id": parts[pi]["id"], "name": parts[pi]["name"], "group": groups.get(parts[pi]["id"]),
                   "class": mclass[parts[pi]["id"]][0], "look": look.get(pi),
                   "visible": {"outside": round(float(shares[pi, 0]), 3), "below": round(float(shares[pi, 1]), 3),
                               "through_glass": round(float(shares[pi, 2]), 3),
                               "closures_off": round(float(shares[pi, 3]), 3), "alone": round(float(shares[pi, 4]), 3)}
                   if pi in look else None,
                   "reason": why.get(pi, mclass[parts[pi]["id"]][1])} for pi in range(nparts)],
    }
    with open(os.path.join(out, "visual.json"), "w") as f:
        json.dump(rep, f, indent=1)
    log("wrote %s: %d triangles (%d edge walls), %.1f s" % (glb, final, walls, time.time() - t0))


def gauges(parts, pis, look, mclass):
    """Per part index: the drawn thickness (m) of its sheet, 0 for FE solids (already closed).
    A sheet at its gauge, at least the look's visible minimum; a glass pane at the sum of its
    layers and the interlayers lying on them."""
    lo = fc.LOOK_MIN_THICK[look]
    g = np.zeros(len(parts))
    if look == "glass":
        ids = {parts[i]["id"] for i in pis}
        t = sum(parts[i].get("thickness_m") or 0.0 for i in pis)
        for p in parts:
            c, why = mclass[p["id"]]
            if c == "interlayer" and any(("glass part %d" % k) in why for k in ids):
                t += p.get("thickness_m") or 0.0
        g[list(pis)] = max(t, lo)
        return g
    for i in pis:
        p = parts[i]
        g[i] = 0.0 if p["kind"] == "solid" else max(p.get("thickness_m") or 0.0, lo)
    return g


def _even_paint(meshes, want, dg):
    """Paint meshes' weights moved towards one surface error: each scaled by its outer face's
    p99 distance to the FE surface over the paint's area-weighted mean (decimation error
    goes as 1 / triangles), at most 3x a step and 4x in all either way."""
    paint = [(k, m) for k, m in enumerate(meshes) if m["look"] == "paint" and m["solid"]["outer_triangles"]]
    if len(paint) < 2:
        return
    err = {k: vc.p99_quick(m["obj"], m["fe_obj"], dg, m["solid"]["outer_triangles"]) for k, m in paint}
    # towards PAINT_P99 when the paint is all finer than that: the rest goes to the other looks
    ref = max(sum(err[k] * m["area"] for k, m in paint) / sum(m["area"] for _, m in paint), PAINT_P99)
    for k, m in paint:
        f = float(np.clip(err[k] / max(ref, 1e-6), 1 / 3, 3))
        g = float(np.clip(m.get("err_w", 1.0) * f, 0.25, 4.0))
        want[k] *= g / m.get("err_w", 1.0)
        m["err_w"] = g


def _refill(want, cap, target, meshes, objs, budget):
    """Outer targets for the next attempt: each mesh's total modelled from this attempt as
    a x outer (its outer and inner faces) + rim x sqrt(outer / outer now) (a border shrinks
    as the square root of the faces), the water-fill total found by bisection so the sum
    comes to 97 % of the budget."""
    model, eff = {}, {}
    for k, m in enumerate(meshes):
        s = m["solid"]
        o = max(s["outer_triangles"], 1)
        # a look's weight buys drawn triangles, closing included: a mesh that costs more to
        # close gets fewer outer triangles for the same weight; paint buys outer triangles
        eff[k] = want[k] if m["look"] == "paint" else want[k] * o / max(len(objs[k].data.polygons), o)
        e = o / max(target[k], 1)
        model[k] = (e * (o + s["inner_triangles"]) / o, s["wall_triangles"], o / e,
                    len(objs[k].data.polygons) - o - s["inner_triangles"] - s["wall_triangles"])

    def cost(T):
        fill = _water_fill(eff, cap, T)
        tot = 0.0
        for k, (a, rim, o, rest) in model.items():
            tot += a * fill[k] + rim * np.sqrt(fill[k] / o) + rest
        return tot, fill

    lo, hi = 0.0, float(sum(cap.values()))
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if cost(mid)[0] > 0.97 * budget:
            hi = mid
        else:
            lo = mid
    return cost(lo)[1]


def _water_fill(want, cap, total):
    """Split `total` in proportion to `want`, no mesh above its `cap`; at least 24 each."""
    out = {k: 0 for k in want}
    free = dict(want)
    left = total
    while free and left > 0:
        s = sum(free.values()) or 1.0
        done = []
        for k, w in free.items():
            share = left * w / s
            if share >= cap[k]:
                out[k] = cap[k]
                done.append(k)
        if not done:
            for k, w in free.items():
                out[k] = left * w / s
            break
        for k in done:
            free.pop(k)
        left = total - sum(out.values())
    return {k: int(min(cap[k], max(24, round(v)))) for k, v in out.items()}


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1])
