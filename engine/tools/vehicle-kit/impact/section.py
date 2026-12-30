"""Blender CPU inspection plates from full recorded triangles.

blender -b -t 8 --factory-startup --python-exit-code 1 -P section.py -- RUN 0 50 100
Only the camera tracks the vehicle. No part is repositioned. Exterior panels,
wheels, closures and glass are omitted so the internal construction is visible.
"""
import argparse
import json
from pathlib import Path
import re
import struct
import sys

import bpy
from mathutils import Vector
import numpy as np


def material(name, rgb, metal, roughness):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    shader = mat.node_tree.nodes.get("Principled BSDF")
    shader.inputs["Base Color"].default_value = (*rgb, 1)
    shader.inputs["Metallic"].default_value = metal
    shader.inputs["Roughness"].default_value = roughness
    return mat


def classify(piece):
    if re.match(r'glass_|roof_panel|body_side_outer|fender|handle|mirror|tail_lamp|headlamp|'
                r'bumper_cover|fuel_flap|hood_|trunk_|door_trim|door_.*_(inner|outer)|wheel_|rim_|hub_',piece):
        return -1
    if re.match(r'lump_(powertrain|battery|fuel|steering)',piece):
        return 2
    if re.match(r'crash_box|bumper_beam|front_rail|radiator_support|door_.*_beam|rail_root|rear_rail|upper_rail',piece):
        return 1
    if re.match(r'seat_|steering_wheel|dashboard',piece):
        return 3
    return 0


def assembly(scene,film):
    with (film/'mesh.bin').open('rb') as f:
        nv, nt = struct.unpack('<II',f.read(8))
        f.seek(nv*12,1)
        tri = np.fromfile(f,'<i4',nt*3).reshape(-1,3)
    ids = np.full(nv,-1,dtype='i4')
    for label,start,size in scene['pieces']:
        ids[start:start+size] = classify(label.split(':')[-1])
    index = ids[tri[:,0]]
    faces = tri[index>=0]
    colors = index[index>=0]
    if not np.all(ids[faces]==colors[:,None]):
        raise ValueError('A triangle spans multiple part materials')
    used, dense = np.unique(faces.ravel(), return_inverse=True)
    mesh = bpy.data.meshes.new("Section")
    mesh.vertices.add(len(used))
    mesh.loops.add(len(dense))
    mesh.loops.foreach_set("vertex_index",dense.astype('i4'))
    mesh.polygons.add(len(faces))
    mesh.polygons.foreach_set("loop_start",np.arange(0,len(dense),3,dtype='i4'))
    mesh.polygons.foreach_set("loop_total",np.full(len(faces),3,dtype='i4'))
    for mat in [material('Body',(.095,.30,.365),.52,.28),
                material('Rails',(.78,.108,.033),.46,.29),
                material('Powertrain',(.95,.455,.056),.48,.29),
                material('Interior',(.26,.285,.305),.02,.54)]:
        mesh.materials.append(mat)
    mesh.polygons.foreach_set("material_index",colors)
    mesh.polygons.foreach_set("use_smooth",np.ones(len(faces),dtype=bool))
    bpy.context.scene.collection.objects.link(bpy.data.objects.new('Cutaway',mesh))
    return mesh,used


def place(obj,loc,target):
    obj.location = Vector(loc)
    obj.rotation_euler = (Vector(target)-obj.location).to_track_quat('-Z','Y').to_euler()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('frames',nargs='+',type=int)
    parser.add_argument('--sequence',action='store_true')
    parser.add_argument('--width',type=int,default=1600)
    parser.add_argument('--samples',type=int,default=16)
    args = parser.parse_args(sys.argv[sys.argv.index('--')+1:])
    film = args.run/'film'
    out = args.run/('inside' if args.sequence else 'section')
    out.mkdir(exist_ok=True)
    data = json.loads((film/'scene.json').read_text())
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'
    sc.cycles.device = 'CPU'
    sc.cycles.samples = args.samples
    sc.cycles.max_bounces = 5
    sc.cycles.use_denoising = True
    sc.render.resolution_x = args.width
    sc.render.resolution_y = round(args.width*9/16)
    sc.render.resolution_percentage = 100
    sc.render.image_settings.color_mode = 'RGB'
    sc.view_settings.view_transform = 'AgX'
    sc.view_settings.look = 'AgX - Medium High Contrast'
    sc.world = bpy.data.worlds.new('Studio')
    sc.world.color = (.22,.265,.30)
    mesh, used = assembly(data,film)
    bpy.ops.mesh.primitive_plane_add(size=60,location=(0,0,-.24))
    bpy.context.object.data.materials.append(material("Stage",(.035,.053,.073),.09,.41))
    bpy.ops.object.camera_add()
    cam = sc.camera = bpy.context.object
    cam.data.type = 'ORTHO'
    cam.data.ortho_scale = 5.72
    lights = []
    for loc, dims, power, color in [
        ((3,-2,5),(5,2),660,(1,.96,.9)),
        ((-3,1.5,4),(4,1.5),830,(.65,.83,1)),
        ((1,4,3),(4,.42),480,(.8,.94,1)),
        ((1,-4,1),(2,2),175,(1,.82,.66))]:
        bpy.ops.object.light_add(type='AREA')
        obj = bpy.context.object
        obj.data.shape = 'RECTANGLE'
        obj.data.size, obj.data.size_y = dims
        obj.data.energy = power
        obj.data.color = color
        lights.append((obj,Vector(loc)))
    if args.sequence:
        # A common, smoothly moving target keeps scale and view axes fixed.
        nodes = np.memmap(film/'nodes.bin',mode='r',dtype='<f4',
                          shape=(data['frames'],data['node_count'],3))
        centers = nodes.mean(axis=1)[:,[0,2,1]]*[1,-1,1]
        centers[:,2] = .65
        cam.data.ortho_scale = 6.12
        direction = Vector((8,-4.2,5.0))
        place(cam,direction,Vector((0,0,0)))
        meta = dict(shot='inside',scale=cam.data.ortho_scale,centers=centers.tolist(),
                    quaternion=list(cam.rotation_euler.to_quaternion()))
        (out/'camera.json').write_text(json.dumps(meta))
        sc.render.use_persistent_data = True
    for k in args.frames:
        if args.sequence and (out/f'f{k:04d}.png').is_file():
            continue
        raw = np.fromfile(film/f'frame_{k:04d}.bin','<f4').reshape(-1,3)[used]
        xyz = np.stack([raw[:,0],-raw[:,2],raw[:,1]],1)
        center = Vector((xyz.max(0)+xyz.min(0))*.5)
        center.z = .56
        if args.sequence:
            center = Vector(centers[k])
        mesh.vertices.foreach_set("co",xyz.ravel())
        mesh.update()
        place(cam,center+Vector((8,-4.2,5.0)),center)
        for obj,delta in lights:
            place(obj,center+delta,center)
        sc.render.filepath = str((out/f'f{k:04d}.png').resolve())
        bpy.ops.render.render(write_still=True)


if __name__=='__main__':
    main()
