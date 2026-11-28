//! The scenes rubble's stress pipeline is benchmarked and viewed on (`stress_bench`,
//! `destruction-view`), in the real-time configuration both run them in.

use std::path::{Path, PathBuf};

use stress_ref::scene::{Methods, Scene, SolveMode};

/// A12's real-time configuration: adaptive, established methods, the certified true
/// step, contact safety 0.35 and stress safety 0.5; `seconds` of simulated time.
pub fn realtime(mut s: Scene, seconds: f64) -> Scene {
    s.sim.methods = Methods::established();
    s.sim.methods.true_step = true;
    s.sim.courant_safety = 0.35;
    s.sim.stress_courant_safety = Some(0.5);
    s.sim.solve_mode = SolveMode::Adaptive;
    s.sim.duration = seconds;
    s
}

/// The oracle's packs (`engine/stress-oracle/packs`).
pub fn packs_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../packs")
}

/// A free concrete wall (10 x 2 x 11 chunks of 0.1 m, no gravity) hit by a 200 kg steel
/// ram at 40 m/s.
pub fn wall_ram() -> Scene {
    use stress_ref::builders::*;
    use stress_ref::math::Vec3;
    use stress_ref::scene::*;
    let mut s = new_scene("wall_ram", "free concrete wall hit by a steel ram");
    s.gravity = [0.0; 3];
    s.materials.insert("concrete".into(), oracle_concrete(None));
    s.materials.insert("steel".into(), elastic_steel());
    let chunks = grid(Vec3::new(-0.5, 0.0, -0.1), [10, 2, 11], Vec3::splat(0.1), "concrete");
    let bonds = auto_bonds(&chunks, |_, _| "concrete".into());
    s.bodies.push(body("wall", chunks, bonds));
    s.impactors.push(ImpactorDesc {
        name: "ram".into(),
        shape: ImpactorShape::Box { half_extents: [0.1, 0.1, 0.1] },
        mass: 200.0,
        position: [0.0, -0.15, 0.5],
        orientation: [1.0, 0.0, 0.0, 0.0],
        velocity: [0.0, 40.0, 0.0],
        angular_velocity: [0.0; 3],
        material: "steel".into(),
        crush: None,
    });
    s
}

/// `wall_ram` with the ram 1.1 m further back: it strikes in the second frame (the first a
/// resident frame can take, `GpuWorld::fast_qs_conditions`).
pub fn wall_ram_late() -> Scene {
    let mut s = wall_ram();
    s.name = "wall_ram_late".into();
    s.impactors[0].position[1] -= 1.1;
    s
}

/// `n` free walls of `wall_ram`'s, 0.1 m apart along the ram's path (the wall row of
/// findings/rewind-scaling.md, `wall_row(n, 40, 0.1)`), with `wall_ram_late`'s ram: it
/// strikes in the second frame.
pub fn wall_row_late(n: usize) -> Scene {
    use stress_ref::builders::*;
    use stress_ref::math::Vec3;
    let mut s = wall_ram_late();
    s.name = format!("wall_row{n}_late");
    s.bodies.clear();
    for k in 0..n {
        let y = k as f64 * (0.2 + 0.1);
        let chunks = grid(Vec3::new(-0.5, y, -0.1), [10, 2, 11], Vec3::splat(0.1), "concrete");
        let bonds = auto_bonds(&chunks, |_, _| "concrete".into());
        s.bodies.push(body(&format!("wall{k}"), chunks, bonds));
    }
    s
}

/// `scene` with its impactors `frames` frames (of 1/60 s) further back along their
/// velocity: they strike that many frames later (a GPU check at the end of a resident frame
/// then sees the strike coming).
pub fn later(mut s: Scene, frames: usize) -> Scene {
    s.name = format!("{}{}", s.name, frames);
    for imp in &mut s.impactors {
        for a in 0..3 {
            imp.position[a] -= imp.velocity[a] * frames as f64 / 60.0;
        }
    }
    s
}

/// The house-1story pack.
pub fn house() -> Scene {
    stress_ref::scene_pack::import(&packs_dir().join("house-1story.json"), "house-1story", "structure").expect("house-1story pack")
}

/// A concrete wall for shots (the fracture world's models: `stress_bench` `wall_shot`,
/// tests/fracture_models.rs): 1 m wide (10 chunks of 0.1 m along x), `layers` chunks thick
/// along +y from y = 0, 1.1 m tall (11), under gravity; its bottom row fixed when
/// `anchored`. No impactor: shots are launched ([`shot_at`]).
pub fn shot_wall(layers: usize, anchored: bool) -> Scene {
    shot_row(1, layers, anchored)
}

/// `n` walls of [`shot_wall`]'s, 0.3 m apart along +y.
pub fn shot_row(n: usize, layers: usize, anchored: bool) -> Scene {
    use stress_ref::builders::*;
    use stress_ref::math::Vec3;
    use stress_ref::scene::Support;
    let mut s = new_scene(&format!("shot_row{n}x{layers}"), "concrete walls for launched shots");
    s.materials.insert("concrete".into(), oracle_concrete(None));
    s.materials.insert("projectile".into(), elastic_steel());
    let counts = [10, layers, 11];
    for k in 0..n {
        let y = k as f64 * (0.1 * layers as f64 + 0.3);
        let mut chunks = grid(Vec3::new(-0.5, y, 0.0), counts, Vec3::splat(0.1), "concrete");
        if anchored {
            for i in 0..counts[0] {
                for j in 0..counts[1] {
                    chunks[grid_index(counts, i, j, 0)].support = Support::Fixed;
                }
            }
        }
        let bonds = auto_bonds(&chunks, |_, _| "concrete".into());
        s.bodies.push(body(&format!("wall{k}"), chunks, bonds));
    }
    s
}

/// A concrete cantilever plate under gravity: `len` chunks of 0.1 m along +x (the first
/// column fixed), 3 wide along y, one thick.
pub fn cantilever_plate(len: usize) -> Scene {
    use stress_ref::builders::*;
    use stress_ref::math::Vec3;
    use stress_ref::scene::Support;
    let mut s = new_scene(&format!("cantilever_plate{len}"), "concrete cantilever plate under gravity");
    s.materials.insert("concrete".into(), oracle_concrete(None));
    s.materials.insert("projectile".into(), elastic_steel());
    let counts = [len, 3, 1];
    let mut chunks = grid(Vec3::new(0.0, -0.15, 1.0), counts, Vec3::splat(0.1), "concrete");
    for j in 0..3 {
        chunks[grid_index(counts, 0, j, 0)].support = Support::Fixed;
    }
    let bonds = auto_bonds(&chunks, |_, _| "concrete".into());
    s.bodies.push(body("plate", chunks, bonds));
    s
}

/// A steel shot of `radius` and `mass` at `position`, moving at `velocity` (the scene's
/// "projectile" material).
pub fn shot_at(radius: f64, mass: f64, position: [f64; 3], velocity: [f64; 3]) -> stress_ref::scene::ImpactorDesc {
    stress_ref::scene::ImpactorDesc {
        name: "shot".into(),
        shape: stress_ref::scene::ImpactorShape::Sphere { radius },
        mass,
        position,
        orientation: [1.0, 0.0, 0.0, 0.0],
        velocity,
        angular_velocity: [0.0; 3],
        material: "projectile".into(),
        crush: None,
    }
}

/// The shots set (the fracture world's models; `--solver fracture-gpu` and the oracle):
/// a 4.1 kg steel ball (radius 0.05 m) into a 0.2 m anchored concrete wall above and below
/// its ballistic limit (about 151 m/s, stress-ref impact_local.rs) and into a row of two,
/// a 250 kg ball set on a cantilever plate's tip, and the idle house. Each shot starts more
/// than a frame's travel away (the fracture world predicts a strike at the end of a frame).
pub fn shots(seconds: f64) -> Vec<(&'static str, Scene)> {
    let ball = |mut s: Scene, speed: f64| {
        let dt = s.sim.frame_dt;
        let r = 0.05;
        let mass = 7850.0 * 4.0 / 3.0 * std::f64::consts::PI * r * r * r;
        let mut shot = shot_at(r, mass, [0.05, -(1.5 * speed * dt + 0.2), 0.55], [0.0, speed, 0.0]);
        shot.name = "ram".into();
        s.impactors.push(shot);
        realtime(s, seconds)
    };
    let mut plate = cantilever_plate(8);
    let mut weight = shot_at(0.15, 250.0, [0.72, 0.0, 1.1 + 0.15 + 5e-4], [0.0; 3]);
    weight.name = "ram".into();
    plate.impactors.push(weight);
    let mut idle = realtime(house(), seconds);
    idle.name = "house_idle".into();
    idle.materials.entry("projectile".into()).or_insert_with(stress_ref::builders::elastic_steel);
    vec![
        ("wall_shot_spall", ball(shot_wall(2, true), 100.0)),
        ("wall_shot_perforate", ball(shot_wall(2, true), 250.0)),
        ("wall_row_shot", ball(shot_row(2, 2, true), 250.0)),
        ("plate_weight", realtime(plate, seconds)),
        ("house_idle", idle),
    ]
}

/// [`cantilever_plate`]'s plate (0.8 m along +x, 0.3 m wide, 0.1 m thick, its top at
/// z = 1.1, the first 0.1 m of it fixed) cut into cubes of `cell` m (0.1 is
/// `cantilever_plate(8)`'s chunks; `cell` must divide 0.1). The same body at another chunk
/// size: beam theory gives the same root stress at every `cell`.
pub fn cantilever_plate_cells(cell: f64) -> Scene {
    use stress_ref::builders::*;
    use stress_ref::math::Vec3;
    use stress_ref::scene::Support;
    let per = (0.1 / cell).round() as usize;
    assert!(per >= 1 && (per as f64 * cell - 0.1).abs() < 1e-12, "cantilever_plate_cells: {cell} m does not divide 0.1 m");
    let mut s = new_scene(&format!("cantilever_plate_cells{cell}"), "concrete cantilever plate under gravity, at a chunk size");
    s.materials.insert("concrete".into(), oracle_concrete(None));
    s.materials.insert("projectile".into(), elastic_steel());
    let counts = [8 * per, 3 * per, per];
    let mut chunks = grid(Vec3::new(0.0, -0.15, 1.0), counts, Vec3::splat(cell), "concrete");
    for k in 0..counts[2] {
        for j in 0..counts[1] {
            for i in 0..per {
                chunks[grid_index(counts, i, j, k)].support = Support::Fixed;
            }
        }
    }
    let bonds = auto_bonds(&chunks, |_, _| "concrete".into());
    s.bodies.push(body("plate", chunks, bonds));
    s
}

/// The standing set (`stress_bench --set standing`, and the oracle on it for the reference;
/// the destruction scorecard runs it with `--seconds 1`): standing loads the fracture world
/// can express (no scene loads, no scheduled events):
/// - the cantilever plate at 0.1 m and 0.05 m chunks, with the shots set's 250 kg ball on its
///   tip (`plate_weight_a10`, `_a05`) and under gravity alone (`plate_idle_a10`, `_a05`);
/// - the thin and the thick overhang (stress-ref `s_overhang_thin`, `s_overhang_thick`: a
///   slab on a neck at 97 % and 40 % of its bending strength);
/// - the masonry arch under its own weight (`s_arch`);
/// - a slab dropped 1 m onto a corner-supported slab (`s_floor_drop`).
pub fn standing(seconds: f64) -> Vec<(&'static str, Scene)> {
    let named = |n: &str| stress_ref::showcases::catalog().into_iter().find(|s| s.name == n).unwrap_or_else(|| panic!("no scene {n}"));
    let plate = |cell: f64, weight: bool| {
        let mut s = cantilever_plate_cells(cell);
        if weight {
            let mut w = shot_at(0.15, 250.0, [0.72, 0.0, 1.1 + 0.15 + 5e-4], [0.0; 3]);
            w.name = "ram".into();
            s.impactors.push(w);
        }
        realtime(s, seconds)
    };
    let mut out = vec![("plate_weight_a10", plate(0.1, true)), ("plate_weight_a05", plate(0.05, true)), ("plate_idle_a10", plate(0.1, false)), ("plate_idle_a05", plate(0.05, false))];
    for (label, n) in [("overhang_thin", "s_overhang_thin"), ("overhang_thick", "s_overhang_thick"), ("arch", "s_arch"), ("floor_drop_1m", "s_floor_drop")] {
        let mut s = realtime(named(n), seconds);
        s.name = label.into();
        out.push((label, s));
    }
    for (label, s) in &mut out {
        s.name = label.to_string();
    }
    out
}

/// The scale scene of the portable fracture fixtures: `nx` by `ny` anchored walls of
/// [`shot_wall`]'s (2 layers: 220 chunks each), 1.5 m apart along x and 0.5 m along +y,
/// and a 4.1 kg steel ball at `speed` into each wall of the front row, the ball into column
/// `i` starting `2 i` frames further back (the strikes spread over the frames).
pub fn shot_grid(nx: usize, ny: usize, speed: f64, seconds: f64) -> Scene {
    use stress_ref::builders::*;
    use stress_ref::math::Vec3;
    use stress_ref::scene::Support;
    let layers = 2;
    let mut s = new_scene(&format!("shot_grid{nx}x{ny}"), "a grid of anchored concrete walls, a shot into each of the front row");
    s.materials.insert("concrete".into(), oracle_concrete(None));
    s.materials.insert("projectile".into(), elastic_steel());
    let counts = [10, layers, 11];
    for i in 0..nx {
        for j in 0..ny {
            let origin = Vec3::new(-0.5 + 1.5 * i as f64, j as f64 * (0.1 * layers as f64 + 0.3), 0.0);
            let mut chunks = grid(origin, counts, Vec3::splat(0.1), "concrete");
            for a in 0..counts[0] {
                for b in 0..counts[1] {
                    chunks[grid_index(counts, a, b, 0)].support = Support::Fixed;
                }
            }
            let bonds = auto_bonds(&chunks, |_, _| "concrete".into());
            s.bodies.push(body(&format!("wall{i}_{j}"), chunks, bonds));
        }
    }
    let dt = s.sim.frame_dt;
    let r = 0.05;
    let mass = 7850.0 * 4.0 / 3.0 * std::f64::consts::PI * r * r * r;
    for i in 0..nx {
        let back = (1.5 + 2.0 * i as f64) * speed * dt + 0.2;
        let mut shot = shot_at(r, mass, [0.05 + 1.5 * i as f64, -back, 0.55], [0.0, speed, 0.0]);
        shot.name = format!("ram{i}");
        s.impactors.push(shot);
    }
    realtime(s, seconds)
}

/// The punch-through wall of the crush tests (`engine-webgpu/fracture/packs/crush-wall.json`,
/// ScenePack v3 with crush parameters) under `profile`, and its pack's ball (0.45 m, 4800 kg,
/// 35 m/s into the wall's middle) as its impactor (stress-rubble tests/threshold_crush.rs).
pub fn crush_wall(profile: stress_ref::capability::Profile) -> Scene {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../crates/engine-webgpu/fracture/packs/crush-wall.json");
    let json: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&path).expect("crush-wall pack")).expect("crush-wall json");
    let (scene, _) = stress_ref::scene_pack::import_value_with(&json, "crush-wall", "structure", "crush-wall", profile.import_options()).expect("crush-wall import");
    scene.validate().expect("crush-wall scene");
    let mut scene = scene.with_derived();
    scene.sim.methods = Methods::established();
    profile.apply_scene(&mut scene);
    scene.materials.entry("projectile".into()).or_insert_with(stress_ref::builders::elastic_steel);
    // The pack is Y-up; the stress frame Z-up: (x, y, z) -> (x, -z, y).
    scene.impactors = vec![stress_ref::scene::ImpactorDesc { name: "ball".into(), velocity: [-35.0, 0.0, 0.0], ..shot_at(0.45, 4800.0, [4.0, -0.2, 1.8], [0.0; 3]) }];
    scene
}
