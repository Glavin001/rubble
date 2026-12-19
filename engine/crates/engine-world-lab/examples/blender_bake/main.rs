//! Bake a Blender rigid body world with Rubble: the scene `blender/rubble_bake/export.py`
//! writes in, every frame's pose of every body out.
//!
//! ```sh
//! cd engine
//! cargo run --release -p engine-world-lab --example blender_bake -- SCENE.json OUT_DIR \
//!   [--frames N] [--steps-per-frame N] [--iterations N] [--model welds|blast_gpu|...]
//! ```
//!
//! `--model welds` (the default) makes each constraint a breakable rigid weld between two
//! bodies, as Blender does. A stress model (`blast_gpu`, `load_path`, `threshold`,
//! `impact_local`) makes the bonded bodies one destructible instead (`stress.rs`).
//!
//! What it reads from the scene, as Blender's own bake does: the frame range, fps,
//! substeps per frame (Rubble steps at `fps * substeps`), solver iterations, gravity; each
//! body's type (active, passive, kinematic), mass, friction, bounce, damping, collision shape
//! (box, sphere, convex hull); each FIXED constraint's objects, frame, `disable_collisions`
//! and breaking (`break_force` in the export: the impulse threshold over a substep). A
//! kinematic body follows Blender's own evaluation of its animation, sampled every frame and
//! interpolated between frames. Anything else in the scene is an error, never skipped.
//!
//! Frames: Blender's Z up, Rubble's Y up: (x, y, z) -> (x, z, -y), a proper rotation, so a
//! quaternion's vector part maps the same way.
//!
//! Writes OUT_DIR/poses.bin (little-endian f32, frame-major: every body's Blender location
//! xyz and quaternion wxyz, the scene's body order) and OUT_DIR/bake.json (bodies, frames,
//! breaks per frame, timings).

use anyhow::{bail, ensure, Context, Result};
use glam::{Mat3, Quat, Vec3};
use rubble::*;
use serde_json::Value;
use std::collections::HashMap;
use std::time::Instant;

mod stress;

fn to_rubble(v: Vec3) -> Vec3 {
    Vec3::new(v.x, v.z, -v.y)
}

fn to_blender(v: Vec3) -> Vec3 {
    Vec3::new(v.x, -v.z, v.y)
}

fn q_to_rubble(q: Quat) -> Quat {
    Quat::from_xyzw(q.x, q.z, -q.y, q.w)
}

fn q_to_blender(q: Quat) -> Quat {
    Quat::from_xyzw(q.x, -q.z, q.y, q.w)
}

/// A Blender world matrix (rows) as a Rubble pose, its scale dropped.
fn pose(m: &Value) -> Result<(Vec3, Quat)> {
    let r = |i: usize, j: usize| -> Result<f32> {
        Ok(m[i][j].as_f64().with_context(|| format!("matrix[{i}][{j}]"))? as f32)
    };
    let t = Vec3::new(r(0, 3)?, r(1, 3)?, r(2, 3)?);
    let cols = [0, 1, 2].map(|j| Vec3::new(r(0, j).unwrap(), r(1, j).unwrap(), r(2, j).unwrap()));
    let rot = Mat3::from_cols(cols[0].normalize(), cols[1].normalize(), cols[2].normalize());
    let q = Quat::from_mat3(&rot).normalize();
    Ok((to_rubble(t), q_to_rubble(q)))
}

fn f(v: &Value, k: &str) -> Result<f32> {
    Ok(v[k].as_f64().with_context(|| format!("no {k}"))? as f32)
}

fn tf(p: Vec3, q: Quat) -> Transform {
    Transform::new(p.to_array(), q.to_array())
}

/// Every FIXED constraint as a rigid weld between its two bodies, at the constraint's frame.
/// Returns how many may break.
fn add_joints(
    world: &mut World,
    joints: &[Value],
    ids: &[BodyId],
    by_name: &HashMap<&str, usize>,
    poses: &[(Vec3, Quat)],
) -> Result<usize> {
    let mut breakable = 0;
    for j in joints {
        let name = j["name"].as_str().unwrap_or("?");
        ensure!(j["type"] == "FIXED", "{name}: constraint type {} is not supported yet", j["type"]);
        let a = *by_name.get(j["a"].as_str().unwrap()).with_context(|| format!("{name}: object1 not in the world"))?;
        let b = *by_name.get(j["b"].as_str().unwrap()).with_context(|| format!("{name}: object2 not in the world"))?;
        let (jp, jq) = pose(&j["matrix"])?;
        let local = |k: usize| {
            let (p, q) = poses[k];
            let inv = q.inverse();
            Transform::new((inv * (jp - p)).to_array(), (inv * jq).normalize().to_array())
        };
        let mut base = JointBase::new(ids[a], ids[b]);
        base.local_frame_a = local(a);
        base.local_frame_b = local(b);
        base.collide_connected = j["collide"].as_bool() == Some(true);
        if j["breakable"].as_bool() == Some(true) {
            let force = f(j, "break_force")?;
            base.break_force = force;
            base.break_torque = force;
            breakable += 1;
        }
        world.create_joint(&JointDef::Weld(WeldJointDef { base, ..WeldJointDef::default() }))?;
    }
    Ok(breakable)
}

/// Each kinematic body's pose at every frame, in Rubble's frame.
fn kinematic_paths(scene: &Value, bodies: &[Value], kinematic: &[usize]) -> Result<Vec<Vec<(Vec3, Quat)>>> {
    kinematic
        .iter()
        .map(|&i| {
            let name = bodies[i]["name"].as_str().unwrap();
            scene["kinematic_paths"][name].as_array().context("path").and_then(|ms| ms.iter().map(pose).collect())
        })
        .collect()
}

/// Each body's collision shape, and Blender's mass on every dynamic body (the shape's
/// inertia scaled to it). Returns how many are dynamic.
fn add_shapes(world: &mut World, bodies: &[Value], ids: &[BodyId], defs: &[BodyDef]) -> Result<usize> {
    let mut dynamic = 0;
    for (i, b) in bodies.iter().enumerate() {
        let name = b["name"].as_str().unwrap();
        let shape = ShapeDef {
            material: SurfaceMaterial {
                friction: f(b, "friction")?,
                restitution: f(b, "restitution")?,
                ..SurfaceMaterial::default()
            },
            density: 1.0,
            ..ShapeDef::default()
        };
        let mass = f(b, "mass")?;
        match b["shape"].as_str() {
            Some("BOX") => {
                let d = b["dimensions"].as_array().context("dimensions")?;
                let d = [0, 1, 2].map(|k| d[k].as_f64().unwrap() as f32);
                // Blender dimensions are along the object's own axes: x, y, z -> x, z, y.
                world.create_box_shape(ids[i], &shape, [0.5 * d[0], 0.5 * d[2], 0.5 * d[1]])?;
            }
            Some("SPHERE") => {
                world.create_sphere_shape(ids[i], &shape, [0.0; 3], f(b, "radius")?)?;
            }
            Some("CONVEX_HULL") => {
                let pts: Vec<Vec3> = b["vertices"]
                    .as_array()
                    .context("vertices")?
                    .iter()
                    .map(|v| to_rubble(Vec3::new(v[0].as_f64().unwrap() as f32, v[1].as_f64().unwrap() as f32, v[2].as_f64().unwrap() as f32)))
                    .collect();
                let hull = ConvexHull::from_points(&pts).map_err(|e| anyhow::anyhow!("{name}: hull: {e:?}"))?;
                world.create_hull_shape(ids[i], &shape, &hull)?;
            }
            s => bail!("{name}: collision shape {s:?} is not supported yet"),
        }
        if defs[i].body_type == BodyType::Dynamic {
            dynamic += 1;
            // Blender's mass, Rubble's distribution: the shape's inertia scaled to it.
            let m = world.body_mass_data(ids[i])?.context("mass data")?;
            let k = mass / m.mass;
            let mut scaled = m;
            scaled.mass = mass;
            scaled.rotational_inertia = m.rotational_inertia.map(|r| r.map(|x| x * k));
            world.body_set_mass_data(ids[i], scaled)?;
        }
    }
    Ok(dynamic)
}

fn write_bake(out: &std::path::Path, record: &[f32], report: &Value) -> Result<()> {
    std::fs::write(out.join("poses.bin"), bytemuck::cast_slice(record))?;
    std::fs::write(out.join("bake.json"), serde_json::to_vec_pretty(report)?)?;
    Ok(())
}

/// Each body's definition, pose (Rubble's frame), name lookup, and the kinematic ones.
#[allow(clippy::type_complexity)]
fn body_defs(bodies: &[Value]) -> Result<(Vec<BodyDef>, Vec<(Vec3, Quat)>, HashMap<&str, usize>, Vec<usize>)> {
    let mut by_name: HashMap<&str, usize> = HashMap::new();
    let mut kinematic = Vec::new();
    let mut poses = Vec::with_capacity(bodies.len());
    let mut defs = Vec::with_capacity(bodies.len());
    for (i, b) in bodies.iter().enumerate() {
        let name = b["name"].as_str().context("name")?;
        let (p, q) = pose(&b["matrix"])?;
        let kin = b["kinematic"].as_bool() == Some(true);
        let body_type = match (b["type"].as_str(), kin) {
            (_, true) => BodyType::Kinematic,
            (Some("ACTIVE"), false) => BodyType::Dynamic,
            (Some("PASSIVE"), false) => BodyType::Static,
            (t, _) => bail!("{name}: rigid body type {t:?}"),
        };
        if kin {
            kinematic.push(i);
        }
        by_name.insert(name, i);
        poses.push((p, q));
        defs.push(BodyDef {
            body_type,
            position: p.to_array(),
            rotation: q.to_array(),
            linear_damping: f(b, "linear_damping")?,
            angular_damping: f(b, "angular_damping")?,
            user_data: i as u64,
            ..BodyDef::default()
        });
    }
    Ok((defs, poses, by_name, kinematic))
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let scene_path = args.next().context("usage: blender_bake SCENE.json OUT_DIR")?;
    let out = std::path::PathBuf::from(args.next().context("no OUT_DIR")?);
    let (mut frames_cap, mut spf_arg, mut iters_arg, mut model) = (None, None, None, None);
    while let Some(a) = args.next() {
        let mut num = || -> Result<u32> { Ok(args.next().context("a number")?.parse()?) };
        match a.as_str() {
            "--frames" => frames_cap = Some(num()?),
            "--steps-per-frame" => spf_arg = Some(num()?),
            "--iterations" => iters_arg = Some(num()?),
            "--model" => {
                let m = args.next().context("a model")?;
                model = match m.as_str() {
                    "welds" => None,
                    _ => Some(StrengthModel::parse(&m).filter(|m| m.is_stress()).with_context(|| format!("unknown model {m}"))?),
                };
            }
            _ => bail!("unknown argument {a}"),
        }
    }
    std::fs::create_dir_all(&out)?;
    let t0 = Instant::now();
    let scene: Value = serde_json::from_slice(&std::fs::read(&scene_path)?)?;
    ensure!(scene["format"] == "rubble-blender-scene", "not a rubble-blender-scene");
    let fps = f(&scene, "fps")?;
    let first = scene["frames"][0].as_i64().context("frames")?;
    let mut last = scene["frames"][1].as_i64().context("frames")?;
    if let Some(n) = frames_cap {
        last = last.min(first + n as i64 - 1);
    }
    let spf = spf_arg.unwrap_or(scene["substeps_per_frame"].as_u64().context("substeps")? as u32);
    let iterations = iters_arg.unwrap_or(scene["solver_iterations"].as_u64().context("iterations")? as u32);
    let time_scale = f(&scene, "time_scale")?;
    let g = scene["gravity"].as_array().context("gravity")?;
    let gravity = to_rubble(Vec3::new(g[0].as_f64().unwrap() as f32, g[1].as_f64().unwrap() as f32, g[2].as_f64().unwrap() as f32));
    ensure!(gravity.x.abs() < 1e-6 && gravity.z.abs() < 1e-6, "Rubble takes gravity along Blender's Z only");
    let dt = time_scale / (fps * spf as f32);

    let bodies = scene["bodies"].as_array().context("bodies")?;
    let joints = scene["joints"].as_array().context("joints")?;
    let sleep = bodies.iter().any(|b| b["deactivation"].as_bool() == Some(true));

    let (defs, poses, by_name, kinematic) = body_defs(bodies)?;
    let mut def = WorldDef::default();
    def.capacity = WorldCapacity::default();
    def.gravity = [0.0, gravity.y, 0.0];
    def.enable_sleep = sleep;
    def.solver.dt = dt;
    def.solver.iterations = iterations;
    // Under a stress model the bonded bodies are one destructible; the rest are bodies.
    let structure = model.map(|_| stress::structure(bodies, joints, &by_name, &poses)).transpose()?;
    let mut member = vec![false; bodies.len()];
    for &i in structure.iter().flat_map(|s| &s.members) {
        member[i] = true;
    }
    let keep: Vec<usize> = (0..bodies.len()).filter(|&i| !member[i]).collect();
    // Under a stress model a bonded cluster that reaches a support is one static body, and
    // Rubble makes no contacts between kinematic and static bodies, nor takes a kinematic body
    // as a projectile (strike prediction needs a dynamic one): a kinematic body would pass
    // through the structure without loading it. Refuse rather than bake that.
    if let (Some(m), Some(&k)) = (model, kinematic.first()) {
        bail!(
            "{}: a kinematic body cannot load a {} structure yet (no kinematic-static contact, no kinematic projectile); bake with --model welds",
            bodies[k]["name"].as_str().unwrap_or("?"),
            m.name()
        );
    }
    let asset = match (model, &structure) {
        (Some(m), Some(st)) => Some(stress::prepare(m, st, &mut def, keep.len())?),
        _ => None,
    };
    let mut world = World::new(GpuContext::Default, &def)?;
    let kept_bodies: Vec<Value> = keep.iter().map(|&i| bodies[i].clone()).collect();
    let kept_defs: Vec<BodyDef> = keep.iter().map(|&i| defs[i].clone()).collect();
    let kept_ids = world.create_bodies(&kept_defs)?;
    let mut ids: Vec<Option<BodyId>> = vec![None; bodies.len()];
    for (k, &i) in keep.iter().enumerate() {
        ids[i] = Some(kept_ids[k]);
    }
    let mut dynamic = add_shapes(&mut world, &kept_bodies, &kept_ids, &kept_defs)?;
    let (placed, breakable) = match (model, structure, &asset) {
        (Some(m), Some(st), Some(asset)) => {
            eprintln!("structure: {} bodies, {} bonds ({} without a touching face)", st.members.len(), joints.len(), st.untouching);
            dynamic += st.members.iter().filter(|&&i| bodies[i]["type"] == "ACTIVE").count();
            (Some(stress::place(&mut world, m, st, asset, &poses)?), joints.len())
        }
        _ => {
            let ids: Vec<BodyId> = ids.iter().map(|x| x.unwrap()).collect();
            (None, add_joints(&mut world, joints, &ids, &by_name, &poses)?)
        }
    };
    let built = t0.elapsed().as_secs_f64();
    eprintln!(
        "scene: {} bodies ({dynamic} dynamic, {} kinematic), {} joints ({breakable} breakable); \
         {fps} fps, {spf} steps a frame (dt {dt:.5} s), {iterations} iterations; built in {built:.1} s",
        bodies.len(),
        kinematic.len(),
        joints.len()
    );

    let paths = kinematic_paths(&scene, bodies, &kinematic)?;
    let target = |path: &Vec<(Vec3, Quat)>, frame: f64| {
        let k = (frame - first as f64).clamp(0.0, (path.len() - 1) as f64);
        let (i0, s) = (k.floor() as usize, (k - k.floor()) as f32);
        let i1 = (i0 + 1).min(path.len() - 1);
        let (a, b) = (path[i0], path[i1]);
        tf(a.0.lerp(b.0, s), a.1.slerp(b.1, s))
    };

    // Step: `spf` steps a frame; record every body's pose at each frame boundary.
    let frames = (last - first + 1) as usize;
    let mut current: Vec<Transform> = poses.iter().map(|&(p, q)| tf(p, q)).collect();
    let mut record = Vec::<f32>::with_capacity(frames * bodies.len() * 7);
    let push = |record: &mut Vec<f32>, current: &[Transform]| {
        for t in current {
            let p = to_blender(Vec3::from(t.position));
            let q = q_to_blender(Quat::from_array(t.rotation));
            record.extend_from_slice(&[p.x, p.y, p.z, q.w, q.x, q.y, q.z]);
        }
    };
    push(&mut record, &current);
    let mut breaks_per_frame = vec![0u32; frames];
    let total_steps = (frames as u64 - 1) * spf as u64;
    let apply = |fr: &Frame, current: &mut Vec<Transform>, breaks: &mut [u32]| {
        for m in &fr.body_events.moves {
            current[m.user_data as usize] = m.transform;
        }
        let frame = (fr.step / spf as u64 + 1) as usize;
        for e in &fr.destruction_events {
            match e {
                DestructionEvent::JointBroke { .. } => breaks[frame.min(breaks.len() - 1)] += 1,
                DestructionEvent::BondsBroken { bonds, .. } => breaks[frame.min(breaks.len() - 1)] += bonds.len() as u32,
                _ => {}
            }
        }
    };
    let t1 = Instant::now();
    let mut last_report = Instant::now();
    for s in 0..total_steps {
        let time_frames = (s + 1) as f64 / spf as f64;
        for (k, &i) in kinematic.iter().enumerate() {
            world.body_set_target_transform(ids[i].unwrap(), target(&paths[k], first as f64 + time_frames))?;
        }
        world.step()?;
        // Frame boundaries wait for their step (poses must be that step's).
        let boundary = (s + 1) % spf as u64 == 0;
        let ready = if boundary { world.poll_blocking()? } else { world.poll()? };
        for fr in &ready {
            apply(fr, &mut current, &mut breaks_per_frame);
        }
        if boundary {
            if let Some(p) = &placed {
                p.update(&world, &mut current)?;
            }
            push(&mut record, &current);
            if last_report.elapsed().as_secs_f64() > 5.0 {
                last_report = Instant::now();
                let done = (s + 1) / spf as u64;
                eprintln!(
                    "PROGRESS {done} {} ({:.1} s, {} breaks)",
                    frames - 1,
                    t1.elapsed().as_secs_f64(),
                    breaks_per_frame.iter().sum::<u32>()
                );
            }
        }
    }
    let stepped = t1.elapsed().as_secs_f64();
    let breaks: u32 = breaks_per_frame.iter().sum();
    let names: Vec<&str> = bodies.iter().map(|b| b["name"].as_str().unwrap()).collect();
    let report = serde_json::json!({
        "format": "rubble-blender-bake", "version": 1, "frames": [first, last], "bodies": names,
        "layout": "frame-major; per body: location xyz, quaternion wxyz (Blender frame)",
        "model": model.map_or("welds", |m| m.name()), "steps": total_steps, "dt": dt, "iterations": iterations, "breaks": breaks,
        "breaks_per_frame": breaks_per_frame, "timings": { "build": built, "engine": stepped },
    });
    write_bake(&out, &record, &report)?;
    eprintln!("DONE {} frames, {total_steps} steps in {stepped:.1} s, {breaks} breaks", frames);
    Ok(())
}
