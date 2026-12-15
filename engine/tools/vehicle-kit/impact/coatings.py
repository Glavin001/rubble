"""Optical details only. Both textures stick to original panel coordinates as the rig moves."""
import math

import bpy
import numpy as np


def planar(mesh, name, uv):
    coord = mesh.attributes.new(name, "FLOAT_VECTOR", "POINT")
    coords = np.zeros((len(uv), 3), dtype="f4")
    coords[:,:2] = uv
    coord.data.foreach_set("vector", coords.ravel())


def decal(mat, attr, rgba):
    tree = mat.node_tree
    new, wire = tree.nodes.new, tree.links.new
    bsdf = tree.nodes["Principled BSDF"].inputs
    coords = new("ShaderNodeAttribute")
    coords.attribute_name = attr
    tex = new("ShaderNodeTexImage")
    tex.image = bpy.data.images.new(attr, width=rgba.shape[1], height=rgba.shape[0], alpha=True)
    tex.image.colorspace_settings.name = 'Non-Color'
    tex.image.pixels.foreach_set(rgba.ravel())
    tex.image.update()
    tex.extension = "CLIP"
    wire(coords.outputs["Vector"], tex.inputs["Vector"])
    factor = new("ShaderNodeMath")
    factor.operation = "MULTIPLY"
    factor.inputs[1].default_value = 1.
    wire(tex.outputs["Alpha"], factor.inputs[0])
    mix = new("ShaderNodeMixRGB")
    mix.inputs[1].default_value = bsdf["Base Color"].default_value
    wire(tex.outputs["Color"], mix.inputs[2])
    wire(factor.outputs[0], mix.inputs[0])
    wire(mix.outputs[0], bsdf["Base Color"])
    # Matte markings on clearcoat.
    for field, value in [("Metallic", 0.), ("Roughness", .46), ("Coat Weight", .05)]:
        m = new("ShaderNodeMapRange")
        m.inputs["To Min"].default_value = bsdf[field].default_value
        m.inputs["To Max"].default_value = value
        wire(factor.outputs[0], m.inputs[0])
        wire(m.outputs[0], bsdf[field])
    return factor.inputs[1]


def targets(mesh, mat, pos, ranges):
    """Fixed tracking marks positioned from wheel centres, on the sides of the test vehicle."""
    if "wheel_FL" not in ranges or "wheel_RL" not in ranges:
        return
    front = pos[ranges["wheel_FL"], 1].mean()
    rear = pos[ranges["wheel_RL"], 1].mean()
    length = rear-front
    if length < 1:
        return
    uv = np.stack([(pos[:,1] - front)/length*.7+.15, pos[:,2]],1)
    uv[np.abs(pos[:,0]-pos[:,0].mean()) < .67] = -1
    planar(mesh, "Fiducial", uv)
    # A small optical tracking strip with two rows of 48 mm checks.
    img = np.zeros((800, 3200, 4), dtype="f4")
    dark = (.008,.009,.01,1)
    light = (.90,.90,.85,1)
    for i in range(32):
        for j in range(2):
            x = 974 + 38*i
            y = 335 + 38*j
            img[y:y+38,x:x+38] = dark if (i+j)%2 else light
    dy, dx = np.ogrid[-52:52,-52:52]
    r = dx*dx+dy*dy
    for x, y in [(480,659), (905,569), (1670,569), (1910,569), (2670,679)]:
        patch = img[y-52:y+52,x-52:x+52]
        patch[r<=51**2] = light
        patch[r<=46**2] = dark
        patch[(r<=42**2)&(dy*dx>0)] = (1.,.55,.006,1)
    decal(mat, "Fiducial", img)


def laminated(mesh, mat, pos, ranges):
    """Use a repeatable branching texture once the laminated pane's damage unit triggers.

    This is a material cue. It makes no prediction about individual crack paths.
    """
    name = "glass_windshield_c"
    if name not in ranges:
        return None
    pane = pos[ranges[name], :2]
    low = pane.min(0)
    size = np.ptp(pane, axis=0)
    planar(mesh, "Pane", (pos[:,:2] - low) / np.maximum(size, .001))
    w, h = 2100, 1250
    img = np.zeros((h,w,4), "f4")
    img[:,:,:3] = (.58,.71,.76)
    rng = np.random.default_rng(477)
    # Start at both flanges. Break up each long radial line with short jagged branches.
    def path(x, y, theta, length, depth):
        while length > 0 and -35 < x < w+35 and -35 < y < h+35:
            step = min(length, rng.integers(8,27))
            theta += rng.normal(0, .145 if depth else .23)
            a, b = step*math.cos(theta), step*math.sin(theta)
            t = np.linspace(0,1,2*step+1)
            ix = (x+t*a).astype(int)
            iy = (y+t*b).astype(int)
            inside = (ix>2)&(iy>2)&(ix<w-3)&(iy<h-3)
            for off in range(-depth, depth+1):
                img[iy[inside]+off, ix[inside], 3] = .92 if depth else .56
                img[iy[inside], ix[inside]+off, 3] = .92 if depth else .56
            x, y = x+a, y+b
            length -= step
            if depth and rng.random() < .14:
                path(x,y,theta+rng.choice([-1,1])*rng.uniform(.5,1.3),
                     rng.integers(45,115*depth),depth-1)
    for x,y,t,n in [(w*.94,h*.85,math.pi,23), (w*.035,h*.18,0,13)]:
        for a in rng.uniform(-1.75,1.75,n):
            path(x,y,t+a,rng.integers(150,1450),1)
        for a in rng.uniform(-math.pi,math.pi,140):
            path(x,y,t+a,rng.integers(40,305),0)
    return decal(mat, "Pane", img)
