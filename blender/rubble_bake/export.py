"""Read a Blender scene's rigid body world into a plain description Rubble can step.

Blender is the source of truth, as for Blender's own bake: the Rigid Body World (frame
range, substeps, iterations, gravity), each object's rigid body settings (type, kinematic,
mass, friction, bounce, collision shape) and the rigid body constraints (type, objects,
breaking). Nothing is read from custom properties.

Units: Blender's (1 unit = 1 m, Z up). Rubble's frame (Y up) is the importer's business.

Breaking: Blender's `breaking_threshold` is an impulse a Bullet substep may apply
(N·s). It becomes a force at the world's substep rate:
`break_force = threshold * fps * substeps_per_frame` (N), the same rule for the torque
(N·m), since Bullet compares the sum over all of a constraint's rows.
"""

import json
import math

import bpy

SHAPES = {"BOX", "SPHERE", "CAPSULE", "CYLINDER", "CONE", "CONVEX_HULL", "MESH", "COMPOUND"}


def _matrix(m):
    return [list(row) for row in m]


def _fps(scene):
    return scene.render.fps / scene.render.fps_base


def _body(o, scene, frames):
    rb = o.rigid_body
    d = {
        "name": o.name,
        "type": rb.type,  # ACTIVE or PASSIVE
        "kinematic": bool(rb.kinematic),
        "shape": rb.collision_shape,
        "mass": rb.mass,
        "friction": rb.friction,
        "restitution": rb.restitution,
        "margin": rb.collision_margin if rb.use_margin else 0.0,
        "linear_damping": rb.linear_damping,
        "angular_damping": rb.angular_damping,
        "deactivation": bool(rb.use_deactivation),
        "start_deactivated": bool(rb.use_start_deactivated),
        "matrix": _matrix(o.matrix_world),
        "dimensions": list(o.dimensions),
    }
    if rb.collision_shape in ("CONVEX_HULL", "MESH"):
        # Local vertices with the object's scale applied (Rubble bodies are unscaled).
        sx, sy, sz = o.matrix_world.to_scale()
        d["vertices"] = [[v.co.x * sx, v.co.y * sy, v.co.z * sz] for v in o.data.vertices]
        if rb.collision_shape == "MESH":
            d["triangles"] = [list(p.vertices) for p in o.data.polygons]
    elif rb.collision_shape == "SPHERE":
        d["radius"] = max(o.dimensions) / 2
    return d


def _sample_kinematic(scene, kinematic, frames):
    """Each kinematic body's world matrix at every frame (Blender's own evaluation)."""
    paths = {o.name: [] for o in kinematic}
    world = scene.rigidbody_world
    # With the world enabled, frame_set would also step Blender's own simulation.
    enabled, world.enabled = world.enabled, False
    try:
        for f in frames:
            scene.frame_set(f)
            for o in kinematic:
                paths[o.name].append(_matrix(o.matrix_world))
    finally:
        world.enabled = enabled
        scene.frame_set(frames[0])
    return paths


def export(scene=None):
    scene = scene or bpy.context.scene
    world = scene.rigidbody_world
    if world is None:
        raise RuntimeError("The scene has no rigid body world")
    cache = world.point_cache
    frames = list(range(cache.frame_start, cache.frame_end + 1))
    scene.frame_set(frames[0])
    objects = sorted(world.collection.all_objects, key=lambda o: o.name)
    bodies = [_body(o, scene, frames) for o in objects if o.rigid_body]
    for b in bodies:
        if b["shape"] not in SHAPES:
            raise RuntimeError(f"{b['name']}: collision shape {b['shape']} is not supported")
    kinematic = [o for o in objects if o.rigid_body and o.rigid_body.kinematic]
    rate = _fps(scene) * world.substeps_per_frame
    joints = []
    if world.constraints:
        for o in sorted(world.constraints.all_objects, key=lambda o: o.name):
            c = o.rigid_body_constraint
            if c is None or not c.enabled or c.object1 is None or c.object2 is None:
                continue
            j = {
                "name": o.name,
                "type": c.type,
                "a": c.object1.name,
                "b": c.object2.name,
                "matrix": _matrix(o.matrix_world),
                "collide": not c.disable_collisions,
                "breakable": bool(c.use_breaking),
                "threshold": c.breaking_threshold if c.use_breaking else None,
                "break_force": c.breaking_threshold * rate if c.use_breaking else math.inf,
            }
            joints.append(j)
    gravity = list(scene.gravity) if scene.use_gravity else [0.0, 0.0, 0.0]
    return {
        "format": "rubble-blender-scene",
        "version": 1,
        "fps": _fps(scene),
        "frames": [frames[0], frames[-1]],
        "substeps_per_frame": world.substeps_per_frame,
        "solver_iterations": world.solver_iterations,
        "time_scale": world.time_scale,
        "gravity": gravity,
        "bodies": bodies,
        "joints": joints,
        "kinematic_paths": _sample_kinematic(scene, kinematic, frames),
    }


def write(path, scene=None):
    data = export(scene)
    with open(path, "w") as f:
        json.dump(data, f, allow_nan=True)
    return data
