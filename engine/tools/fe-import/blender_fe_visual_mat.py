"""The visual mesh's fixed glTF PBR materials (names as the generated cars' where they have
one: `engine-vehiclegen` `export::material_json`)."""

import bpy

# name: (base colour RGBA, metallic, roughness, emission strength)
TABLE = {
    "paint": (None, 0.35, 0.32, 0.0),
    "chrome": ((0.92, 0.92, 0.94, 1.0), 1.0, 0.06, 0.0),
    "trim_black": ((0.018, 0.018, 0.02, 1.0), 0.0, 0.72, 0.0),
    "rubber": ((0.016, 0.016, 0.017, 1.0), 0.0, 0.78, 0.0),
    "glass": ((0.06, 0.075, 0.08, 0.22), 0.0, 0.02, 0.0),
    "lamp_lens": ((0.92, 0.92, 0.9, 0.55), 0.0, 0.03, 0.15),
    "lamp_lens_red": ((0.55, 0.02, 0.02, 0.7), 0.0, 0.05, 0.1),
    "interior_fabric": ((0.035, 0.035, 0.037, 1.0), 0.0, 0.9, 0.0),
    "interior_plastic": ((0.03, 0.03, 0.032, 1.0), 0.0, 0.55, 0.0),
    "metal_bare": ((0.30, 0.30, 0.31, 1.0), 1.0, 0.55, 0.0),
    "rim_metal": ((0.62, 0.63, 0.65, 1.0), 1.0, 0.28, 0.0),
    "metal_cast": ((0.20, 0.20, 0.21, 1.0), 0.8, 0.7, 0.0),
}


def materials(paint):
    out = {}
    for name, (col, met, rough, emit) in TABLE.items():
        if col is None:
            col = (paint[0], paint[1], paint[2], 1.0)
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        bsdf = m.node_tree.nodes.get("Principled BSDF")
        bsdf.inputs["Base Color"].default_value = col
        bsdf.inputs["Metallic"].default_value = met
        bsdf.inputs["Roughness"].default_value = rough
        if col[3] < 1.0:
            bsdf.inputs["Alpha"].default_value = col[3]
            m.blend_method = "BLEND"
        if emit:
            bsdf.inputs["Emission Color"].default_value = col
            bsdf.inputs["Emission Strength"].default_value = emit
        m.use_backface_culling = False
        out[name] = m
    return out
