//! Films a rigged design on the CPU reference: runs a scene and writes, per
//! frame, every car's skinned render mesh (the `.rskin` weights evaluated on
//! the nodes, `authoring::skin::deform`) for `tools/vehicle-gen/render_film.py`
//! (Blender) to render. No GPU in the simulation; the clip shows what the
//! reference solver does, frame-locked.
//!
//! ```bash
//! cargo run --release -p engine-softbody-lab --example vehicle_film -- <scene> <out dir> [design]
//! ```
//! Scenes: `drive` (raycast wheels: away, then a turn), `wall` (56 km/h into a
//! rigid wall), `pole` (32 km/h sideways on a carrier into a 254 mm pole at
//! the front seat), `c2c` (two cars head on, 50 km/h each). Crash scenes are sampled
//! every 4 ms (7.5× slow motion at 30 fps) and end with the car at rest.
//! `FILM_KMH` sets `c2c`'s speed (each car), `FILM_OFFSET` its sideways offset (m),
//! `FILM_FRAMES` the frame count, and `FILM_CONTINUOUS=1` turns on continuous contact with
//! edge contact (`DAT_SOFT=N`: its non-rigid impact zones, `explicit_contact::ccd`).
//! `FILM_LOOK=1` draws what broke as the renderer does (its beams part the skin, panes shatter:
//! NaN) and writes how it looks beside it: `look.bin` (a vertex's material and damage unit) and per
//! frame `look_NNNN.bin` (its normal and tear, i16, and then the units, 1 where broken).
//! `FILM_LATE=0.3,0.02`: after 0.3 s a frame every 0.02 s. `FILM_REVERSE=2.8`: from then on the
//! drivers reverse at full throttle. `scene.json` has every frame's time.
//! Writes `mesh.bin` (vertex and triangle counts, colours, triangles),
//! `frame_NNNN.bin` (positions, f32, Rubble's frame: +Y up, +Z forward) and
//! `scene.json` (the static obstacles, the frame interval, the camera's hint).

use engine_softbody_authoring::authoring::skin::{
    deform, deform_beams, unit_states, vertex_tears, BeamState, ShowcaseVisual,
};
use engine_softbody::desc::SoftVehicleDesc;
use engine_softbody::explicit_beams::{ExplicitBeams, StaticBox, StaticShape};
use engine_softbody::explicit_contact::ExplicitBeamsWorld;
use engine_softbody::explicit_drive::DriveInput;
use engine_softbody_authoring::vehicle_compare::settings;
use glam::Vec3;
use serde_json::json;
use std::io::Write;
use std::path::Path;

mod stock;
use stock::{load,visual};

fn spawn(desc: &SoftVehicleDesc, at: Vec3, vel: Vec3) -> Result<ExplicitBeams, String> {
    // The lowest point: a node, or a raycast wheel's tyre (it has no nodes).
    let low = desc.nodes.iter().map(|n| n.position[1]).fold(f32::MAX, f32::min);
    let low = desc.wheels.iter().fold(low, |m, w| {
        let y = |i: u32| desc.nodes[i as usize].position[1];
        m.min(0.5 * (y(w.node1) + y(w.node2)) - w.radius)
    });
    let lift = 0.02 - low;
    let (mut s, _) = ExplicitBeams::from_desc_jbeam_raycast(
        desc,
        at + Vec3::Y * lift,
        vel,
        settings(),
    )?;
    s.surface_contact = true;
    s.finish();
    Ok(s)
}

fn turned(desc: &SoftVehicleDesc, quarter: i32) -> SoftVehicleDesc {
    let mut d = desc.clone();
    for n in &mut d.nodes {
        let [x, y, z] = n.position;
        n.position = match quarter.rem_euclid(4) {
            1 => [z, y, -x],
            2 => [-x, y, -z],
            3 => [-z, y, x],
            _ => [x, y, z],
        };
    }
    d
}

fn write_frame(dir: &Path, k: usize, w: &ExplicitBeamsWorld, vis: &[ShowcaseVisual]) -> std::io::Result<()> {
    let mut buf: Vec<u8> = Vec::new();
    for (s, v) in w.vehicles.iter().zip(vis) {
        let now: Vec<Vec3> = s.nodes.iter().map(|n| n.pos).collect();
        let (p, _) = deform(v, &now);
        for q in p {
            let q = q + s.origin;
            for c in [q.x, q.y, q.z] {
                buf.extend_from_slice(&c.to_le_bytes());
            }
        }
    }
    std::fs::write(dir.join(format!("frame_{k:04}.bin")), buf)
}

/// As [`write_frame`], parted and shattered where beams broke, with how it looks.
fn write_look(dir: &Path, k: usize, w: &ExplicitBeamsWorld, vis: &[ShowcaseVisual]) -> std::io::Result<()> {
    let (mut at, mut look, mut broken) = (Vec::new(), Vec::new(), Vec::new());
    for (s, v) in w.vehicles.iter().zip(vis) {
        let now: Vec<Vec3> = s.nodes.iter().map(|n| n.pos).collect();
        let beams: Vec<BeamState> = s.beams.iter().map(|b| BeamState { broken: b.broken, rest: b.rest }).collect();
        let units = unit_states(v, &beams);
        let (p, n) = deform_beams(v, &now, Some(&units), Some(&beams));
        for q in &p {
            at.extend((*q + s.origin).to_array().iter().flat_map(|c| c.to_le_bytes()));
        }
        for (n, tear) in n.iter().zip(vertex_tears(v, &now, Some(&beams), &p)) {
            let all = n.extend(tear.clamp(0.0, 1.0)).to_array();
            look.extend(all.iter().flat_map(|c| ((c * 32767.0) as i16).to_le_bytes()));
        }
        broken.extend(units.iter().map(|u| u.broken as u8));
    }
    look.extend(broken);
    std::fs::write(dir.join(format!("frame_{k:04}.bin")), at)?;
    std::fs::write(dir.join(format!("look_{k:04}.bin")), look)
}

/// Every vertex's material, and then the damage unit it is of among those of all cars.
fn write_looks(dir: &Path, vis: &[ShowcaseVisual]) -> std::io::Result<()> {
    let mut all: Vec<u8> = vis.iter().flat_map(|v| v.material.iter().copied()).collect();
    let mut first = 0;
    for v in vis {
        for i in 0..v.positions.len() {
            let u = v.unit.get(i).copied().filter(|u| *u != u32::MAX);
            all.extend(u.map_or(u32::MAX, |u| u + first).to_le_bytes());
        }
        first += v.units.len() as u32;
    }
    std::fs::write(dir.join("look.bin"), all)
}

fn write_mesh(dir: &Path, vis: &[ShowcaseVisual]) -> std::io::Result<()> {
    let nv: usize = vis.iter().map(|v| v.positions.len()).sum();
    let nt: usize = vis.iter().map(|v| v.indices.len() / 3).sum();
    let mut f = std::fs::File::create(dir.join("mesh.bin"))?;
    f.write_all(&(nv as u32).to_le_bytes())?;
    f.write_all(&(nt as u32).to_le_bytes())?;
    for v in vis {
        for c in &v.colors {
            for x in c {
                f.write_all(&x.to_le_bytes())?;
            }
        }
    }
    let mut base = 0u32;
    for v in vis {
        for i in &v.indices {
            f.write_all(&(i + base).to_le_bytes())?;
        }
        base += v.positions.len() as u32;
    }
    Ok(())
}

fn main() -> Result<(), String> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let scene = a.first().cloned().unwrap_or_else(|| "wall".into());
    let out = std::path::PathBuf::from(a.get(1).cloned().unwrap_or_else(|| format!("out/film/{scene}")));
    let design = a.get(2).cloned().unwrap_or_else(|| "kit_midsize".into());
    std::fs::create_dir_all(&out).map_err(|e| e.to_string())?;
    let l = load(&design)?;
    let d = &l.desc;
    let zs: Vec<f32> = d.nodes.iter().map(|n| n.position[2]).collect();
    let xs: Vec<f32> = d.nodes.iter().map(|n| n.position[0]).collect();
    let zmax = zs.iter().cloned().fold(f32::MIN, f32::max);
    let half_w = xs.iter().cloned().fold(0.0f32, |m, x| m.max(x.abs()));
    let mut obstacles = Vec::new();
    let mut sims = Vec::new();
    let (dt, frames, camera): (f32, usize, &str) = match scene.as_str() {
        "drive" => {
            sims.push(spawn(d, Vec3::ZERO, Vec3::ZERO)?);
            (1.0 / 30.0, 240, "chase")
        }
        "wall" => {
            let v = std::env::var("FILM_KMH").ok().and_then(|x| x.parse::<f32>().ok()).unwrap_or(56.0) / 3.6;
            let mut s = spawn(d, Vec3::ZERO, Vec3::Z * v)?;
            let wall_z = zmax + 0.05;
            s.boxes.push(StaticBox::centered(Vec3::new(0.0, 1.0, wall_z + 0.5), Vec3::new(2.0, 1.0, 0.5)));
            obstacles.push(json!({"box": {"centre": [0.0, 1.0, wall_z + 0.5], "half": [2.0, 1.0, 0.5]}}));
            sims.push(s);
            (0.004, 160, "side")
        }
        "polefront" => {
            // Frontal, a 254 mm pole on the centre line, 50 km/h.
            let v = 50.0 / 3.6;
            let mut s = spawn(d, Vec3::ZERO, Vec3::Z * v)?;
            let centre = Vec3::new(0.0, 1.0, zmax + 0.05 + 0.127);
            s.shapes.push(StaticShape::cylinder(centre, 0.127, 2.0));
            obstacles.push(json!({"cylinder": {"centre": centre.to_array(), "radius": 0.127, "half_height": 2.0}}));
            sims.push(s);
            (0.004, 110, "side")
        }
        "offset" => {
            // A rigid barrier over 40 % of the car's width (the driver's
            // side, +x), 64 km/h.
            let v = 64.0 / 3.6;
            let mut s = spawn(d, Vec3::ZERO, Vec3::Z * v)?;
            let wall_z = zmax + 0.05;
            let edge = half_w - 0.4 * 2.0 * half_w;
            let (c, h) = (Vec3::new(edge + 1.0, 1.0, wall_z + 0.5), Vec3::new(1.0, 1.0, 0.5));
            s.boxes.push(StaticBox::centered(c, h));
            obstacles.push(json!({"box": {"centre": c.to_array(), "half": h.to_array()}}));
            sims.push(s);
            (0.004, 110, "side")
        }
        "pole" => {
            // Sideways: the car turned a quarter so its left side leads along +Z.
            let t = turned(d, 1);
            let v = 32.0 / 3.6;
            let mut s = spawn(&t, Vec3::ZERO, Vec3::Z * v)?;
            // On a carrier, as the real test: its tyres do not stop it.
            engine_softbody::crash_rigs::on_carrier(&mut s);
            // The front seat's H-point: about 1.4 m behind the front axle.
            let side = t.nodes.iter().map(|n| n.position[2]).fold(f32::MIN, f32::max);
            let centre = Vec3::new(-1.4, 1.0, side + 0.05 + 0.127);
            s.shapes.push(StaticShape::cylinder(centre, 0.127, 2.0));
            obstacles.push(json!({"cylinder": {"centre": centre.to_array(), "radius": 0.127, "half_height": 2.0}}));
            sims.push(s);
            (0.004, 160, "side")
        }
        "c2c" => {
            let env = |k: &str, d: f32| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
            let (v, off) = (env("FILM_KMH", 50.0) / 3.6, env("FILM_OFFSET", 0.0));
            sims.push(spawn(d, Vec3::new(0.0, 0.0, -0.025 - zmax), Vec3::Z * v)?);
            let t = turned(d, 2);
            sims.push(spawn(&t, Vec3::new(off, 0.0, 0.025 + zmax), -Vec3::Z * v)?);
            (0.004, 160, "side")
        }
        _ => return Err(format!("unknown scene {scene}")),
    };
    let _ = half_w;
    let frames: usize = std::env::var("FILM_FRAMES").ok().and_then(|v| v.parse().ok()).unwrap_or(frames);
    // (FILM_CONTINUOUS=strict: strict contact.)
    let how = std::env::var("FILM_CONTINUOUS").unwrap_or_default();
    let continuous = how == "1" || how == "strict";
    // (FILM_EDGE=1: edge contact without continuous contact, its discrete comparison.)
    if continuous || std::env::var("FILM_EDGE").is_ok_and(|v| v == "1") {
        for s in &mut sims {
            s.edge_contact = true;
            s.finish();
        }
    }
    // Bound on a spawn at the desc's own positions (the loader matches the
    // skin's nodes by position); the same node order as the scene's spawn.
    // Packed weights are keyed by unrotated model coordinates. All spawns
    // preserve node order, including the opposing and sideways cars.
    let (probe, _) = ExplicitBeams::from_desc_jbeam_raycast(d, Vec3::ZERO, Vec3::ZERO, settings())?;
    let vis = vec![visual(&l, d, &probe)?; sims.len()];
    write_mesh(&out, &vis).map_err(|e| e.to_string())?;
    // Each car's length along its travel (z) at the start: its crush is how much it loses.
    let length = |s: &ExplicitBeams| s.nodes.iter().map(|n| n.pos.z).fold((f32::MAX, f32::MIN), |(a, b), z| (a.min(z), b.max(z)));
    let len0: Vec<f32> = sims.iter().map(|s| { let (a, b) = length(s); b - a }).collect();
    let mut w = ExplicitBeamsWorld::new(sims);
    if continuous {
        let mut dat = engine_softbody::explicit_contact::Dat::new(0.08, 0.85);
        if how == "strict" {
            (dat.velocity, dat.require_deformable) = (true, true);
        }
        w.continuous = Some(dat);
    }
    let look = std::env::var("FILM_LOOK").is_ok_and(|v| v == "1");
    if look {
        write_looks(&out, &vis).map_err(|e| e.to_string())?;
    }
    let seconds = |k: &str| -> Vec<f32> {
        let given = std::env::var(k).unwrap_or_default();
        given.split(',').filter_map(|v| v.parse().ok()).collect()
    };
    let (late, reverse) = (seconds("FILM_LATE"), seconds("FILM_REVERSE"));
    let steps = |s: f32| (s / 0.0005).round() as usize;
    let (mut step, mut times) = (0, Vec::new());
    for k in 0..frames {
        if scene == "drive" {
            let t = k as f32 * dt;
            let input = DriveInput {
                forward: 1.0,
                steer: if t > 4.0 { 0.35 } else { 0.0 },
                ..Default::default()
            };
            w.vehicles[0].set_drive_input(input);
        }
        if look { write_look(&out, k, &w, &vis) } else { write_frame(&out, k, &w, &vis) }.map_err(|e| e.to_string())?;
        times.push(step as f32 * 0.0005);
        let every = match late[..] {
            [from, every] if step >= steps(from) => every,
            _ => dt,
        };
        for _ in 0..steps(every) {
            if reverse.first().is_some_and(|s| step == steps(*s)) {
                for s in &mut w.vehicles {
                    s.set_drive_input(DriveInput { forward: -1.0, ..Default::default() });
                }
            }
            w.step();
            step += 1;
        }
    }
    let broken: Vec<usize> = w.vehicles.iter().map(|s| s.beams.iter().filter(|b| b.broken).count()).collect();
    // Where the crash went: kinetic energy left, beams bent for good (rest length changed
    // by over 1 mm) and by how much in all, and what continuous contact removed.
    let ke: f64 = w.vehicles.iter().flat_map(|s| s.nodes.iter()).map(|n| 0.5 * n.mass as f64 * n.vel.length_squared() as f64).sum();
    let bent: usize = w.vehicles.iter().flat_map(|s| s.beams.iter()).filter(|b| !b.broken && (b.rest - b.rest0).abs() > 1e-3).count();
    let set: f32 = w.vehicles.iter().flat_map(|s| s.beams.iter()).filter(|b| !b.broken).map(|b| (b.rest - b.rest0).abs()).sum();
    let removed = w.continuous.as_ref().map_or(0.0, |d| -d.total.ccd.ke);
    // Per car: crush (length lost, m), permanent set (m), beams bent and broken, speed now.
    for (k, s) in w.vehicles.iter().enumerate() {
        let (a, b) = length(s);
        let set: f32 = s.beams.iter().filter(|b| !b.broken).map(|b| (b.rest - b.rest0).abs()).sum();
        let bent = s.beams.iter().filter(|b| !b.broken && (b.rest - b.rest0).abs() > 1e-3).count();
        let m: f32 = s.nodes.iter().map(|n| n.mass).sum();
        let v = (s.nodes.iter().map(|n| n.vel * n.mass).sum::<Vec3>() / m).length();
        println!("CAR {k}: crush {:.3} m (length {:.3} -> {:.3}), permanent set {set:.2} m, bent {bent}, broken {}, speed {v:.2} m/s", len0[k] - (b - a), len0[k], b - a, s.beams.iter().filter(|b| b.broken).count());
    }
    println!("SUMMARY kinetic left {:.1} kJ, broken {broken:?}, bent {bent} (set {set:.2} m), contact response removed {:.1} kJ", ke * 1e-3, removed * 1e-3);
    let speed: Vec<f32> = w
        .vehicles
        .iter()
        .map(|s| {
            let m: f32 = s.nodes.iter().map(|n| n.mass).sum();
            (s.nodes.iter().map(|n| n.vel * n.mass).sum::<Vec3>() / m).length()
        })
        .collect();
    std::fs::write(
        out.join("scene.json"),
        serde_json::to_string_pretty(&json!({
            "scene": scene, "design": design, "continuous": continuous, "dt": dt, "frames": frames, "times": times, "camera": camera,
            "obstacles": obstacles, "broken": broken, "final_speed": speed,
            "paint": engine_softbody_authoring::glb::paint_of(&l.glb),
        }))
        .unwrap(),
    )
    .map_err(|e| e.to_string())?;
    println!("{scene}: {frames} frames every {dt} s → {}; broken beams {broken:?}, final speed {speed:?} m/s", out.display());
    Ok(())
}
