"""Stills that show the closed solids' thickness (Blender, EEVEE), run by
blender_fe_visual_stills.py after its studio shots, in its scene:

* door_edge: the front left door alone, close at its rear edge from behind (the outer skin's
  and the inner panel's rims, the hem);
* door_inside: the same door alone from inboard (its inner panel and trim);
* hood_below, hood_edge: the hood alone from below (orthographic), and close at its front
  corner from below;
* cabin: the whole car with the front left door removed, into the cabin from outside the
  opening (dash, seats, pillar trim, the far door's card);
* shut_line: the whole car, close at the gap between the front left door and the front
  fender at the belt line;
* grille: the whole car, close at the front bumper (and grille, where it is in that mesh);
* section, section_door, section_sill: the whole car cut across through the front doors
  (the front part removed, each solid's cut capped in red): every panel's cut shows its
  thickness, looked at along the car (orthographic: the whole cut, the door's belt line,
  the sill).
"""

import os

import bmesh
import bpy
from mathutils import Vector


def _bbox(obs):
    lo = Vector((1e9, 1e9, 1e9))
    hi = -lo
    for o in obs:
        for c in o.bound_box:
            w = o.matrix_world @ Vector(c)
            lo = Vector(map(min, lo, w))
            hi = Vector(map(max, hi, w))
    return lo, hi


def _look(cam, target, offset, lens):
    cam.data.type = "PERSP"
    cam.data.lens = lens
    cam.data.clip_start = 0.01
    cam.location = target + offset
    cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()


def _render(sc, out, name):
    sc.render.filepath = os.path.join(out, name + ".png")
    bpy.ops.render.render(write_still=True)
    print("[stills] wrote", sc.render.filepath, flush=True)


def _edge_point(obs, band=(0.35, 0.55)):
    """The rearmost vertex (Blender +Y) of `obs` in a band of their height, and the most
    outboard one near it: a point on the panel's rear edge."""
    best = None
    lo, hi = _bbox(obs)
    for o in obs:
        for v in o.data.vertices:
            w = o.matrix_world @ v.co
            f = (w.z - lo.z) / max(hi.z - lo.z, 1e-6)
            if band[0] <= f <= band[1] and (best is None or w.y + 0.2 * w.x > best.y + 0.2 * best.x):
                best = w.copy()
    return best


def _ortho(cam, target, direction, scale):
    cam.data.type = "ORTHO"
    cam.data.ortho_scale = scale
    cam.data.clip_start = 0.001
    cam.location = target - Vector(direction).normalized() * 3.0
    cam.rotation_euler = Vector(direction).to_track_quat("-Z", "Y").to_euler()


def _only(car, keep, ground):
    for o in car:
        o.hide_render = o not in keep
    ground.hide_render = True


def shots(sc, cam, car, part_of, ground, out):
    """Blender axes: +X the car's left, -Y forward, +Z up."""
    bpy.context.view_layer.update()
    door = [o for o in car if part_of.get(o.name) == "door_FL"]
    hood = [o for o in car if part_of.get(o.name) == "hood"]
    if door:
        lo, hi = _bbox(door)
        paint = [o for o in door if o.name == "door_FL"] or door
        tgt = _edge_point(paint)
        _only(car, door, ground)
        _look(cam, tgt, Vector((-0.30, 0.42, 0.22)), 35)
        _render(sc, out, "door_edge")
        _look(cam, Vector((0.5 * (lo.x + hi.x), 0.5 * (lo.y + hi.y), lo.z + 0.4 * (hi.z - lo.z))),
              Vector((-1.1, 0.25, 0.25)), 35)
        _render(sc, out, "door_inside")
    if hood:
        lo, hi = _bbox(hood)
        paint = [o for o in hood if o.name == "hood"] or hood
        lo, hi = _bbox(paint)
        _only(car, hood, ground)
        # orthographic, from below and behind, looking up and forward: the whole underside
        _ortho(cam, 0.5 * (lo + hi), (0.0, -0.55, 0.83), 1.15 * max(hi.x - lo.x, hi.y - lo.y))
        _render(sc, out, "hood_below")
        # and close at its front left corner: the rim between the outer skin and the inner panel
        xs = hi.x - 0.2
        tgt = min((o.matrix_world @ v.co for o in paint for v in o.data.vertices),
                  key=lambda w: w.y + 0.5 * abs(w.x - xs))
        _look(cam, tgt, Vector((0.08, 0.28, -0.22)), 50)
        _render(sc, out, "hood_edge")
    for o in car:
        o.hide_render = False
    ground.hide_render = False
    if door:
        # the cabin through the front left door's opening (the door removed): dash and seats
        lo, hi = _bbox(door)
        for o in door:
            o.hide_render = True
        _look(cam, Vector((0.0, lo.y + 0.15 * (hi.y - lo.y), lo.z + 0.55 * (hi.z - lo.z))),
              Vector((1.6, 0.75, 0.35)), 24)
        _render(sc, out, "cabin")
        for o in door:
            o.hide_render = False
    front = [o for o in car if o.name == "bumper_front"]
    if front:
        # the front bumper and grille close, from ahead and a little left and above
        lo, hi = _bbox(front)
        _look(cam, 0.5 * (lo + hi), Vector((0.45, -1.15, 0.25)), 40)
        _render(sc, out, "grille")
    if door:
        lo, hi = _bbox(door)
        tgt = Vector((hi.x - 0.02, lo.y + 0.005, lo.z + 0.62 * (hi.z - lo.z)))
        _look(cam, tgt, Vector((0.20, -0.16, 0.06)), 60)
        _render(sc, out, "shut_line")
        # the section: every mesh cut at the door's middle, the part in front removed
        y = 0.5 * (lo.y + hi.y)
        cut = []
        red = bpy.data.materials.new("section_cap")
        red.use_nodes = True
        red.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.8, 0.05, 0.03, 1)
        for o in car:
            olo, ohi = _bbox([o])
            if olo.y > y or ohi.y < y:
                if ohi.y < y:
                    o.hide_render = True
                continue
            c = o.copy()
            c.data = o.data.copy()
            sc.collection.objects.link(c)
            bm = bmesh.new()
            bm.from_mesh(c.data)
            bm.transform(c.matrix_world)
            # the GLB's vertices are split at sharp edges: weld them so only the cut is open
            bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
            geom = bm.verts[:] + bm.edges[:] + bm.faces[:]
            bmesh.ops.bisect_plane(bm, geom=geom, plane_co=(0, y, 0), plane_no=(0, -1, 0),
                                   clear_outer=True)
            rim = [e for e in bm.edges if e.is_boundary]
            if rim:
                caps = bmesh.ops.holes_fill(bm, edges=rim, sides=0)["faces"]
                for f in caps:
                    f.material_index = 1
            bm.transform(c.matrix_world.inverted())
            bm.to_mesh(c.data)
            bm.free()
            if len(c.data.materials) < 2:
                c.data.materials.append(red)
            o.hide_render = True
            cut.append(c)
        clo, chi = _bbox(car)
        _ortho(cam, Vector((0.5 * (clo.x + chi.x), y, 0.5 * (clo.z + chi.z))), (0, 1, 0), 1.15 * (chi.x - clo.x))
        _render(sc, out, "section")
        _ortho(cam, Vector((hi.x - 0.08, y, lo.z + 0.62 * (hi.z - lo.z))), (0, 1, 0), 0.22)
        _render(sc, out, "section_door")
        _ortho(cam, Vector((hi.x - 0.12, y, lo.z + 0.06)), (0, 1, 0), 0.30)
        _render(sc, out, "section_sill")
        for c in cut:
            bpy.data.objects.remove(c)
        for o in car:
            o.hide_render = False
