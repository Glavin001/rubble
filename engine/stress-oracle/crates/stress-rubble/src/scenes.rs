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

/// A pack's JSON, in a page whose server has the file too.
fn pack_json(path: &Path) -> serde_json::Value {
    let bytes = engine_gpu_wait::read_file(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_slice(&bytes).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// The house-1story pack.
pub fn house() -> Scene {
    let json = pack_json(&packs_dir().join("house-1story.json"));
    let options = stress_ref::scene_pack::ImportOptions::default();
    let (mut scene, notes) = stress_ref::scene_pack::import_value_with(&json, "house-1story", "structure", "house-1story.json", options).expect("house-1story pack");
    for note in notes {
        scene.description = format!("{} ({note})", scene.description);
    }
    scene
}

/// A Wrecking Yard structure (`stress_ref::wrecking`) as the lab's stress modes load it
/// (stress-web `load`): its scene pack under the profile's import options, the GPU's
/// methods and the profile's scene switches, `seconds` of simulated time.
pub fn wrecking_yard(key: &str, profile: stress_ref::capability::Profile, seconds: f64) -> Scene {
    let pack = stress_ref::wrecking::pack(key).unwrap_or_else(|| panic!("no Wrecking Yard structure {key}"));
    let (mut s, _) = stress_ref::scene_pack::import_value_with(&pack, key, "structure", key, profile.import_options()).unwrap_or_else(|e| panic!("{key}: {e}"));
    s.sim.duration = seconds;
    s.validate().unwrap_or_else(|e| panic!("{key}: {e}"));
    let mut s = s.with_derived();
    s.sim.methods = Methods::established();
    profile.apply_scene(&mut s);
    s.materials.entry("projectile".into()).or_insert_with(stress_ref::builders::elastic_steel);
    s
}

/// Any scene pack as the lab's stress modes load it (stress-web `load`, as
/// [`wrecking_yard`] loads a built-in one), named `key`, `seconds` of simulated time.
pub fn pack_scene(pack: &serde_json::Value, key: &str, profile: stress_ref::capability::Profile, seconds: f64) -> Scene {
    let (mut s, _) = stress_ref::scene_pack::import_value_with(pack, key, "structure", key, profile.import_options()).unwrap_or_else(|e| panic!("{key}: {e}"));
    s.sim.duration = seconds;
    s.validate().unwrap_or_else(|e| panic!("{key}: {e}"));
    let mut s = s.with_derived();
    s.sim.methods = Methods::established();
    profile.apply_scene(&mut s);
    s.materials.entry("projectile".into()).or_insert_with(stress_ref::builders::elastic_steel);
    s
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

/// A chunk at its starting place: its centre in the world, its unit axes (body orientation
/// times chunk orientation, as columns), half extents, its hull's bounding radius when it has
/// a hull, and its hull's or compound parts' points from the centre in the world frame.
pub type ChunkFrame = ([f64; 3], [[f64; 3]; 3], [f64; 3], Option<f64>, Option<Vec<[f64; 3]>>);

/// Each scene chunk's [`ChunkFrame`], structure by structure.
pub fn chunk_frames(scene: &Scene) -> Vec<Vec<ChunkFrame>> {
    use stress_ref::math::{Quat, Vec3};
    scene
        .bodies
        .iter()
        .map(|b| {
            let q = Quat::from_wxyz(b.orientation);
            let p = Vec3::from_array(b.position);
            b.chunks
                .iter()
                .map(|c| {
                    let centre = p + q.rotate(Vec3::from_array(c.center));
                    let qc = q * Quat::from_wxyz(c.orientation);
                    let r = qc.to_mat3();
                    let axes = [r.col(0).to_array(), r.col(1).to_array(), r.col(2).to_array()];
                    let hull = c.hull.as_ref().map(|h| h.iter().map(|v| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()).fold(0.0, f64::max));
                    let local: Option<Vec<[f64; 3]>> = c.hull.clone().or_else(|| c.compound.as_ref().map(|parts| parts.iter().flat_map(|p| p.points.iter().copied()).collect()));
                    let points = local.map(|ps| ps.iter().map(|v| qc.rotate(Vec3::from_array(*v)).to_array()).collect());
                    (centre.to_array(), axes, c.half_extents, hull, points)
                })
                .collect()
        })
        .collect()
}

/// The structures' near side along unit `d`: the least `x . d` over every chunk at its
/// starting place (a box chunk by its faces; a hull or compound chunk by its points).
pub fn near_side(scene: &Scene, d: [f64; 3]) -> f64 {
    let dot = |a: [f64; 3]| a[0] * d[0] + a[1] * d[1] + a[2] * d[2];
    let mut near = f64::INFINITY;
    for (centre, axes, h, _, points) in chunk_frames(scene).into_iter().flatten() {
        let reach = match points {
            Some(ps) => ps.iter().map(|v| -dot(*v)).fold(f64::NEG_INFINITY, f64::max),
            None => (0..3).map(|k| dot(axes[k]).abs() * h[k]).sum(),
        };
        near = near.min(dot(centre) - reach);
    }
    near
}

/// A steel sphere ("projectile", `radius`, `mass`, named "ram") moving at `velocity` on the
/// line through `target`, started as the shots set starts its balls: its front
/// `1.5 |v| dt + 0.15` m before the structures' near side along its path ([`near_side`];
/// the shots set's 0.05 m ball starts with its centre `1.5 |v| dt + 0.2` m before the
/// wall's face, the same gap). More than a frame's travel, so a strike predicted at the end
/// of the frame before it sees it coming. Gravity bends the path slightly before
/// contact (at most about 1 cm here); the reference and every real-time row start the same.
pub fn aimed_ball(scene: &Scene, radius: f64, mass: f64, target: [f64; 3], velocity: [f64; 3]) -> stress_ref::scene::ImpactorDesc {
    let speed = (velocity[0] * velocity[0] + velocity[1] * velocity[1] + velocity[2] * velocity[2]).sqrt();
    let d = [velocity[0] / speed, velocity[1] / speed, velocity[2] / speed];
    let gap = 1.5 * speed * scene.sim.frame_dt + 0.15;
    let along = target[0] * d[0] + target[1] * d[1] + target[2] * d[2];
    let s = near_side(scene, d) - gap - radius - along;
    let mut shot = shot_at(radius, mass, [target[0] + d[0] * s, target[1] + d[1] * s, target[2] + d[2] * s], velocity);
    shot.name = "ram".into();
    shot
}

/// A steel sphere's mass (7850 kg/m^3).
pub fn steel_ball_mass(radius: f64) -> f64 {
    7850.0 * 4.0 / 3.0 * std::f64::consts::PI * radius.powi(3)
}

/// b5's wall (stress-ref `wall_impact`: 2 m wide, 0.2 m thick, on a fixed foundation
/// course, 0.1 m chunks) `height` m tall above the foundation, with no impactor. At 2 m
/// it is b5's wall; at 6 m a three-storey wall.
pub fn anchored_wall(height_chunks: usize, name: &str) -> Scene {
    use stress_ref::builders::*;
    use stress_ref::math::Vec3;
    use stress_ref::scene::Support;
    let mut s = new_scene(name, "concrete wall on a fixed foundation course");
    s.materials.insert("concrete".into(), oracle_concrete(None));
    s.materials.insert("projectile".into(), elastic_steel());
    let counts = [20, 2, height_chunks + 1];
    let mut chunks = grid(Vec3::new(-1.0, 0.0, -0.1), counts, Vec3::splat(0.1), "concrete");
    for i in 0..counts[0] {
        for j in 0..counts[1] {
            let c = &mut chunks[grid_index(counts, i, j, 0)];
            c.support = Support::Fixed;
            c.groups.push("foundation".into());
        }
    }
    let bonds = auto_bonds(&chunks, |_, _| "concrete".into());
    s.bodies.push(body("wall", chunks, bonds));
    s
}

/// The impact set (`stress_bench --set impacts`, and the oracle on it for the reference;
/// the destruction scorecard's impact scenes besides the shots set's balls). Every
/// striker is a steel sphere ("projectile"), the fracture world's only shot shape, started
/// by [`aimed_ball`]'s rule, so the reference and each real-time row run the same scene.
/// - Like for like with the accuracy set's box rams (the same mass, a sphere of the box's
///   smallest half extent, the shape the fracture world launched them as): `wall_ball_ram`
///   (`wall_ram`'s free wall, no gravity, 200 kg, r 0.1 m, 40 m/s; `wall_ram` and
///   `wall_ram_late` differ only in where the ram starts, so with the start rule they are
///   this one scene), `wall_row2_ball` (`wall_row2_late`'s two free walls), `b5_ball_v10` to
///   `_v40` (b5's anchored wall, 1000 kg, r 0.2 m, at mid-height; b5's metrics kept, so
///   the reference also reports its own `failure_mode`), `house_ball_ram` (the house's
///   400 kg ram, r 0.15 m, 12 m/s, into the middle of its -x face).
/// - At a city's scale and kind: `house_ball_v60` (a 30 kg ball, r 0.0977 m, at 60 m/s into
///   the house), `house_heavy_ram_v5` (a 2000 kg sphere, r 0.4 m, at 5 m/s), a 30 kg ball
///   at 25 and 75 m/s into a three-storey (6 m) anchored wall at 1.5 m (`tall_wall_ball_v25`,
///   `_v75`), and the 30 kg ball at 60 m/s into b5's wall at 45 degrees from its normal
///   (`wall_glance45_v60`).
pub fn impacts(seconds: f64) -> Vec<(&'static str, Scene)> {
    let free_wall = |mut s: Scene, name: &str| {
        s.name = name.into();
        s.impactors.clear();
        s.materials.insert("projectile".into(), stress_ref::builders::elastic_steel());
        let shot = aimed_ball(&s, 0.1, 200.0, [0.0, 0.0, 0.5], [0.0, 40.0, 0.0]);
        s.impactors.push(shot);
        realtime(s, seconds)
    };
    let b5 = |v: f64, name: &str| {
        let mut s = stress_ref::builders::wall_impact(v, name);
        s.impactors.clear();
        s.materials.insert("projectile".into(), stress_ref::builders::elastic_steel());
        let shot = aimed_ball(&s, 0.2, 1000.0, [0.0, 0.0, 1.0], [0.0, v, 0.0]);
        s.impactors.push(shot);
        realtime(s, seconds)
    };
    let house_hit = |radius: f64, mass: f64, speed: f64, name: &str| {
        let mut s = house();
        s.name = name.into();
        s.materials.insert("projectile".into(), stress_ref::builders::elastic_steel());
        let (lo, hi) = stress_ref::scenes::bounds(&s);
        let mid = (lo + hi) * 0.5;
        let shot = aimed_ball(&s, radius, mass, [0.0, mid.y, mid.z], [speed, 0.0, 0.0]);
        s.impactors.push(shot);
        realtime(s, seconds)
    };
    let ball = 0.0977; // 30.7 kg of steel
    let wall_ball = |mut s: Scene, target: [f64; 3], v: [f64; 3]| {
        let shot = aimed_ball(&s, ball, steel_ball_mass(ball), target, v);
        s.impactors.push(shot);
        realtime(s, seconds)
    };
    let mut glance = anchored_wall(20, "wall_glance45_v60");
    glance.materials.insert("projectile".into(), stress_ref::builders::elastic_steel());
    let g = 60.0 * std::f64::consts::FRAC_1_SQRT_2;
    let mut out = vec![
        ("wall_ball_ram", free_wall(wall_ram(), "wall_ball_ram")),
        ("wall_row2_ball", free_wall(wall_row_late(2), "wall_row2_ball")),
        ("b5_ball_v10", b5(10.0, "b5_ball_v10")),
        ("b5_ball_v15", b5(15.0, "b5_ball_v15")),
        ("b5_ball_v20", b5(20.0, "b5_ball_v20")),
        ("b5_ball_v30", b5(30.0, "b5_ball_v30")),
        ("b5_ball_v40", b5(40.0, "b5_ball_v40")),
        ("house_ball_ram", house_hit(0.15, 400.0, 12.0, "house_ball_ram")),
        ("house_ball_v60", house_hit(ball, steel_ball_mass(ball), 60.0, "house_ball_v60")),
        ("house_heavy_ram_v5", house_hit(0.4, 2000.0, 5.0, "house_heavy_ram_v5")),
        ("tall_wall_ball_v25", wall_ball(anchored_wall(60, "tall_wall_ball_v25"), [0.0, 0.0, 1.5], [0.0, 25.0, 0.0])),
        ("tall_wall_ball_v75", wall_ball(anchored_wall(60, "tall_wall_ball_v75"), [0.0, 0.0, 1.5], [0.0, 75.0, 0.0])),
        ("wall_glance45_v60", wall_ball(glance, [0.0, 0.05, 1.0], [g, g, 0.0])),
    ];
    for (label, s) in &mut out {
        s.name = label.to_string();
    }
    out
}

/// The hits rubble's own `World` is held to end to end (engine-world tests/strike_through.rs;
/// `examples/world_hits.rs` writes the reference's side): a steel sphere and one or two concrete
/// walls, each hit one the reference agrees with itself on as its step is halved.
/// - `through_free`: `wall_ball_ram` (200 kg at 40 m/s into a free wall, no gravity: a closed
///   system, its momentum is the ball's);
/// - `through_standing`: `b5_ball_v20` (1000 kg at 20 m/s into a standing wall, gravity);
/// - `two_in_a_step`: `wall_row2_ball` (two free walls 0.1 m apart: the ball reaches both within
///   a step, 0.67 m of travel);
/// - `two_apart`: the same two walls 1.5 m apart, reached some steps apart;
/// - `light_through`, `light_two`: `wall_shot_perforate` and `wall_row_shot` (4.1 kg at 250 m/s
///   into one standing wall and into two, reached within a step);
/// - `held_tap`: 30 kg at 1 m/s into the standing wall, which stops it;
/// - `held_lean`: 1000 kg at 0.2 m/s against the standing wall, slower than any hit that can
///   break it by itself (a load);
/// - `box_free`, `box_two`: `through_free`'s and `two_in_a_step`'s hits by a box of the ball's
///   mass, 0.4 by 0.6 by 0.3 m, its face to the wall;
/// - `box_corner`: `box_free`'s turned 30 degrees about the vertical, an edge first;
/// - `box_standing`: 1000 kg, 0.7 by 1.2 by 0.5 m (a small vehicle's body), at 15 m/s into the
///   standing wall;
/// - `box_tap`: a 0.2 m, 63 kg steel cube at 0.5 m/s against the standing wall, which stops it;
/// - `block_free`: a piece of another building, 0.3 m of the wall's own concrete in 27 chunks
///   (65 kg), at 40 m/s into `through_free`'s wall, off its grid. It breaks as the wall does. No
///   impactor: the last body is the striker;
/// - `block_two`: the same into `two_in_a_step`'s walls.
pub fn world_hits(seconds: f64) -> Vec<(&'static str, Scene)> {
    let impact = |name: &str| impacts(seconds).into_iter().find(|(n, _)| *n == name).expect("an impact scene").1;
    // A 4.1 kg ball at 250 m/s: contacts left over from before the break weigh most on it.
    let shot = |name: &str| shots(seconds).into_iter().find(|(n, _)| *n == name).expect("a shot").1;
    let standing = |radius: f64, mass: f64, speed: f64| {
        let mut s = anchored_wall(20, "standing");
        s.materials.insert("projectile".into(), stress_ref::builders::elastic_steel());
        let mut shot = aimed_ball(&s, radius, mass, [0.0, 0.0, 1.0], [0.0, speed, 0.0]);
        // A slow ball falls on its way: it starts almost touching, half a step off.
        shot.position[1] = -(radius + 0.5 * speed * s.sim.frame_dt);
        s.impactors.push(shot);
        realtime(s, seconds)
    };
    // The scene's ball as a box of its mass, turned about the vertical, its front where the
    // ball's was.
    let boxed = |mut s: Scene, half: [f64; 3], degrees: f64| {
        let shot = &mut s.impactors[0];
        let stress_ref::scene::ImpactorShape::Sphere { radius } = shot.shape else { panic!("a ball") };
        let (sin, cos) = degrees.to_radians().sin_cos();
        shot.position[1] -= half[0] * sin + half[1] * cos - radius;
        let (hs, hc) = (0.5 * degrees.to_radians()).sin_cos();
        shot.orientation = [hc, 0.0, 0.0, hs]; // w first
        shot.shape = stress_ref::scene::ImpactorShape::Box { half_extents: half };
        s
    };
    // The scene's ball as a block of the wall's concrete, its front where the ball's was.
    let block = |mut s: Scene| {
        use stress_ref::builders::{auto_bonds, body, grid};
        let shot = s.impactors.pop().expect("a ball");
        let stress_ref::scene::ImpactorShape::Sphere { radius } = shot.shape else { panic!("a ball") };
        let [x, y, z] = shot.position;
        let chunks = grid(stress_ref::math::Vec3::new(x - 0.12, y + radius - 0.3, z - 0.11), [3; 3], stress_ref::math::Vec3::splat(0.1), "concrete");
        let bonds = auto_bonds(&chunks, |_, _| "concrete".into());
        s.bodies.push(stress_ref::scene::BodyDesc { linear_velocity: shot.velocity, ..body("block", chunks, bonds) });
        s
    };
    let mut apart = impact("wall_row2_ball");
    apart.bodies[1].position[1] += 1.4;
    // `aimed_ball` starts 1.5 steps and 0.15 m off: nearer, so that it touches as its second
    // step begins and has 0.63 m of it left.
    let mut both = impact("wall_row2_ball");
    both.impactors[0].position[1] += 0.45 * 40.0 / 60.0 + 0.15;
    let mut out = vec![
        ("through_free", impact("wall_ball_ram")),
        ("through_standing", impact("b5_ball_v20")),
        ("two_in_a_step", both),
        ("two_apart", apart),
        ("light_through", shot("wall_shot_perforate")),
        ("light_two", shot("wall_row_shot")),
        ("held_tap", standing(0.0977, steel_ball_mass(0.0977), 1.0)),
        ("held_lean", standing(0.2, 1000.0, 0.2)),
        ("box_free", boxed(impact("wall_ball_ram"), [0.2, 0.3, 0.15], 0.0)),
        ("box_two", {
            let mut s = impact("wall_row2_ball");
            s.impactors[0].position[1] += 0.45 * 40.0 / 60.0 + 0.15;
            boxed(s, [0.2, 0.3, 0.15], 0.0)
        }),
        ("box_corner", boxed(impact("wall_ball_ram"), [0.2, 0.3, 0.15], 30.0)),
        ("box_standing", boxed(standing(0.25, 1000.0, 15.0), [0.35, 0.6, 0.25], 0.0)),
        ("box_tap", boxed(standing(0.1, 7850.0 * 0.008, 0.5), [0.1; 3], 0.0)),
        ("block_free", block(impact("wall_ball_ram"))),
        ("block_two", {
            let mut s = impact("wall_row2_ball");
            s.impactors[0].position[1] += 0.45 * 40.0 / 60.0 + 0.15;
            block(s)
        }),
    ];
    for (label, s) in &mut out {
        s.name = label.to_string();
    }
    out
}

/// The held-out hits of the load-based destruction work (`stress_bench --set holdouts` and the
/// oracle on it): other speeds, masses, angles and walls than the scorecard's shots and impacts
/// sets. Chosen on 2026-12-30, before the impact model they judge was written: score a finished
/// model on them, never tune one on them (`engine/docs/load-based-destruction.md`). Every
/// striker is a steel-surfaced sphere started by [`aimed_ball`]'s rule.
/// - `ho_panel_shot_v90`, `ho_thick_shot_v300`: the shots set's 4.1 kg ball into a 0.1 m and a
///   0.3 m wall;
/// - `ho_tall_ball_v45`, `_v110`: the 30 kg ball into the three-storey wall;
/// - `ho_glance30_v45`, `ho_glance60_v80`: 30 and 60 degrees from b5's wall's normal;
/// - `ho_b5_heavy_v6` (2500 kg, r 0.3 m), `ho_b5_ball_v25` (500 kg, r 0.15 m),
///   `ho_b5_corner_v50` (the 30 kg ball by the free top corner);
/// - `ho_house_ball_v100` (30 kg), `ho_house_ram_v20` (400 kg), `ho_house_heavy_v12` (2000 kg);
/// - `ho_brick_ball_v20`, `_v60`: a 30 kg, r 0.15 m ball into a running-bond brick wall in
///   mortar (benchmark 7's).
pub fn holdouts(seconds: f64) -> Vec<(&'static str, Scene)> {
    let hit = |mut s: Scene, radius: f64, mass: f64, target: [f64; 3], v: [f64; 3]| {
        s.impactors.clear();
        s.probes.clear(); // they may watch the striker taken away
        s.materials.entry("projectile".into()).or_insert_with(stress_ref::builders::elastic_steel);
        let shot = aimed_ball(&s, radius, mass, target, v);
        s.impactors.push(shot);
        realtime(s, seconds)
    };
    let house_hit = |radius: f64, mass: f64, speed: f64| {
        let s = house();
        let (lo, hi) = stress_ref::scenes::bounds(&s);
        let mid = (lo + hi) * 0.5;
        hit(s, radius, mass, [0.0, mid.y, mid.z], [speed, 0.0, 0.0])
    };
    let at = |speed: f64, degrees: f64| [speed * degrees.to_radians().sin(), speed * degrees.to_radians().cos(), 0.0];
    let (shot, ball) = (0.05, 0.0977);
    let (shot_kg, ball_kg) = (steel_ball_mass(shot), steel_ball_mass(ball));
    let b5 = || anchored_wall(20, "b5");
    let brick = |speed: f64| hit(stress_ref::builders::masonry_wall(speed, "brick"), 0.15, 30.0, [0.0, 0.0, 0.75], [0.0, speed, 0.0]);
    let mut out = vec![
        ("ho_panel_shot_v90", hit(shot_wall(1, true), shot, shot_kg, [0.05, 0.0, 0.55], at(90.0, 0.0))),
        ("ho_thick_shot_v300", hit(shot_wall(3, true), shot, shot_kg, [0.05, 0.0, 0.55], at(300.0, 0.0))),
        ("ho_tall_ball_v45", hit(anchored_wall(60, "tall"), ball, ball_kg, [0.0, 0.0, 2.6], at(45.0, 0.0))),
        ("ho_tall_ball_v110", hit(anchored_wall(60, "tall"), ball, ball_kg, [0.0, 0.0, 2.6], at(110.0, 0.0))),
        ("ho_glance30_v45", hit(b5(), ball, ball_kg, [0.0, 0.0, 1.0], at(45.0, 30.0))),
        ("ho_glance60_v80", hit(b5(), ball, ball_kg, [0.0, 0.0, 1.0], at(80.0, 60.0))),
        ("ho_b5_heavy_v6", hit(b5(), 0.3, 2500.0, [0.0, 0.0, 1.2], at(6.0, 0.0))),
        ("ho_b5_ball_v25", hit(b5(), 0.15, 500.0, [0.3, 0.0, 1.3], at(25.0, 0.0))),
        ("ho_b5_corner_v50", hit(b5(), ball, ball_kg, [0.85, 0.0, 1.85], at(50.0, 0.0))),
        ("ho_house_ball_v100", house_hit(ball, ball_kg, 100.0)),
        ("ho_house_ram_v20", house_hit(0.15, 400.0, 20.0)),
        ("ho_house_heavy_v12", house_hit(0.4, 2000.0, 12.0)),
        ("ho_brick_ball_v20", brick(20.0)),
        ("ho_brick_ball_v60", brick(60.0)),
    ];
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
    let json = pack_json(&path);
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
