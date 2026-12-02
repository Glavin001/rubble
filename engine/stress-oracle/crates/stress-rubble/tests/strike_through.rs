//! A shot through the fracture lab's cuboid house wall, forward only: with strike
//! prediction on, the wall's breaks are made at the end of the frame before the shot
//! reaches it and the wall splits before the engine steps, so the shot meets the pieces
//! and carries on through; off, the engine's contact meets the whole wall first and the
//! shot rebounds off it, however many bonds break after (what PhysX's internal correction
//! pass re-simulates, done here without re-simulating).
//!
//! The lab's scene and ball: the cuboid house as stress-web imports it, its 500 kg ball
//! (radius 0.4 m) at the lab's default 18 m/s, fired level at the middle of a wall. Each
//! mode with prediction on and off:
//! - `blast_parity` on the resident `GpuWorld` (the lab's "Stress solver"), with
//!   `GpuWorld::set_strike_prediction` (`threshold_predict`);
//! - the fracture world's `threshold` and `load_path`, with
//!   `ThresholdWorld::set_strike_prediction`;
//! - `impact_local`: on, at 18 m/s (below its ballistic limit for this wall) the ball comes
//!   to rest against the wall, and at 36 m/s it goes through.
//!
//! Through: the ball gets clear past the wall before it ever turns back. Rebounded: it
//! turns back before that.
//!
//! The pairs run at the lab's default speed. Much faster (36 m/s: 0.6 m a frame) the ball
//! gets through even with prediction off: the engine steps once a frame with no swept
//! collision, so within one step the ball sinks past the wall's middle and the contact
//! pushes it out on the far side (the engine's, not a fracture).
//!
//!   cargo test --release -p stress-rubble --features gpu --test strike_through
#![cfg(feature = "gpu")]

use stress_gpu::gpu::Gpu;
use stress_gpu::world::GpuWorld;
use stress_ref::capability::Profile;
use stress_ref::math::Vec3;
use stress_ref::scene::{ImpactorDesc, ImpactorShape, Methods, Scene};
use stress_rubble::threshold::ThresholdWorld;

const RADIUS: f64 = 0.4;
const MASS: f64 = 500.0;
const FRAMES: usize = 90;

/// The lab's cuboid house as stress-web loads it, under `profile`.
fn house(profile: Profile) -> Scene {
    let (_lab, json) = engine_fracture::samples::cuboid_stress_scene(None).expect("cuboid house");
    let scene = stress_ref::shardwright::import_value_with(&json, "cuboid_houses", true).expect("import");
    scene.validate().expect("valid scene");
    let mut scene = scene.with_derived();
    scene.sim.methods = Methods::established();
    profile.apply_scene(&mut scene);
    scene.materials.entry("projectile".into()).or_insert_with(stress_ref::builders::elastic_steel);
    scene
}

/// The ball, level along +x at the middle of the house's -x wall, 1.5 m short of it; and
/// the wall's chunk centres' x (its near side).
fn ball(scene: &Scene, speed: f64) -> (ImpactorDesc, f64) {
    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for c in scene.bodies.iter().flat_map(|b| &b.chunks) {
        for k in 0..3 {
            lo[k] = lo[k].min(c.center[k]);
            hi[k] = hi[k].max(c.center[k]);
        }
    }
    let desc = ImpactorDesc {
        name: "shot".into(),
        shape: ImpactorShape::Sphere { radius: RADIUS },
        mass: MASS,
        position: [lo[0] - 1.5 - RADIUS, 0.5 * (lo[1] + hi[1]), 1.2],
        orientation: [1.0, 0.0, 0.0, 0.0],
        velocity: [speed, 0.0, 0.0],
        angular_velocity: [0.0; 3],
        material: "projectile".into(),
        crush: None,
    };
    (desc, lo[0])
}

/// The ball's path against the struck wall (its chunks' centres at `wall_x`): how far
/// along +x it got before it first turned back (or by the end), whether it turned back,
/// and its slowest velocity along +x.
#[derive(Debug, Default)]
struct Path {
    wall_x: f64,
    reached_x: f64,
    turned_back: bool,
    min_vx: f64,
}

impl Path {
    fn new(wall_x: f64) -> Path {
        Path { wall_x, reached_x: f64::NEG_INFINITY, turned_back: false, min_vx: f64::INFINITY }
    }

    fn record(&mut self, x: f64, vx: f64) {
        self.min_vx = self.min_vx.min(vx);
        if vx < -0.5 {
            self.turned_back = true;
        }
        if !self.turned_back {
            self.reached_x = self.reached_x.max(x);
        }
    }

    /// Through the wall: clear of it (its centre a metre past the wall's chunks' centres,
    /// more than the wall and the ball's radius) before it ever turned back.
    fn through(&self) -> bool {
        self.reached_x > self.wall_x + 1.0
    }

    /// Rebounded off it: turned back before getting clear of it.
    fn bounced(&self) -> bool {
        self.turned_back && !self.through()
    }
}

fn gpu_world(gpu: &Gpu, profile: Profile, predict: bool, speed: f64) -> Path {
    let scene = house(profile);
    let (desc, wall_x) = ball(&scene, speed);
    let mut e = stress_rubble::RubbleEngine::with_device_capacity(Vec3::from_array(scene.gravity), gpu.adapter_info.clone(), gpu.device.clone(), gpu.queue.clone(), stress_rubble::capacity_for(&scene)).expect("rubble engine");
    let (iterations, substeps) = profile.engine_policy();
    e.set_policy(iterations, substeps);
    let mut w = GpuWorld::with_resident_engine(gpu, &scene, e).expect("resident world");
    // As stress-web sets it up for the lab.
    w.redo_fractured_frames = false;
    w.set_impact_islands(true);
    w.apply_profile(profile);
    w.set_strike_prediction(predict).expect("strike prediction");
    w.add_impactor(gpu, stress_ref::world::Impactor::from_desc(&desc, &scene)).expect("shot");
    let mut path = Path::new(wall_x);
    for _ in 0..FRAMES {
        w.step_frame(gpu).expect("frame");
        w.sync(gpu);
        let i = &w.solver.impactors[0];
        path.record(i.pose.position.x, i.velocity.x);
    }
    path
}

fn fracture_world(gpu: &Gpu, profile: Profile, predict: bool, speed: f64) -> Path {
    let scene = house(profile);
    let (desc, wall_x) = ball(&scene, speed);
    // The end-of-frame strike prediction alone (the in-step contact fracture off: its own
    // tests are tests/contact_fracture.rs).
    let mut w = ThresholdWorld::with_contact_fracture(gpu, &scene, RADIUS, MASS, profile, Some(false)).expect("fracture world");
    w.set_strike_prediction(gpu, predict).expect("strike prediction");
    assert!(w.launch(gpu, &desc));
    let mut path = Path::new(wall_x);
    for _ in 0..FRAMES {
        w.step_frame(gpu).expect("frame");
        let (p, v, _) = w.shot_states(gpu)[0];
        path.record(p[0], v[0]);
    }
    path
}

fn check(name: &str, off: Path, on: Path) {
    println!("{name}: off {off:?}; on {on:?}");
    assert!(off.bounced(), "{name}, strike prediction off: the ball rebounds off the whole wall ({off:?})");
    assert!(on.through(), "{name}, strike prediction on: the ball carries on through the broken wall ({on:?})");
}

#[test]
fn blast_parity_ball_goes_through_only_with_strike_prediction() {
    let gpu = Gpu::new().expect("GPU");
    check("blast_parity (GpuWorld)", gpu_world(&gpu, Profile::BlastParity, false, 18.0), gpu_world(&gpu, Profile::BlastParity, true, 18.0));
}

#[test]
fn threshold_ball_goes_through_only_with_strike_prediction() {
    let gpu = Gpu::new().expect("GPU");
    check("threshold", fracture_world(&gpu, Profile::Threshold, false, 18.0), fracture_world(&gpu, Profile::Threshold, true, 18.0));
}

#[test]
fn load_path_ball_goes_through_only_with_strike_prediction() {
    let gpu = Gpu::new().expect("GPU");
    check("load_path", fracture_world(&gpu, Profile::LoadPath, false, 18.0), fracture_world(&gpu, Profile::LoadPath, true, 18.0));
}

/// The analytic strike decides by the wall's ballistic limit. At 18 m/s (below it) the
/// ball comes to rest against the wall, never rebounding (off: it rebounds); at 36 m/s
/// (above it) it goes through.
#[test]
fn impact_local_ball_goes_through_above_its_limit_and_never_rebounds() {
    let gpu = Gpu::new().expect("GPU");
    let off = fracture_world(&gpu, Profile::ImpactLocal, false, 18.0);
    let below = fracture_world(&gpu, Profile::ImpactLocal, true, 18.0);
    let above = fracture_world(&gpu, Profile::ImpactLocal, true, 36.0);
    println!("impact_local: 18 m/s off {off:?}; on {below:?}; 36 m/s on {above:?}");
    assert!(off.bounced(), "strike prediction off: the ball rebounds off the whole wall ({off:?})");
    assert!(!below.turned_back && !below.through() && below.min_vx > -0.05, "below the limit the ball stops at the wall, no rebound ({below:?})");
    assert!(above.through(), "above the limit the ball goes through ({above:?})");
}

/// The ball's path on the fracture world's threshold with strike prediction off and
/// time-of-impact CCD on or off.
fn fast_path(gpu: &Gpu, speed: f64, toi: bool) -> Path {
    let scene = house(Profile::Threshold);
    let (desc, wall_x) = ball(&scene, speed);
    let options = stress_rubble::threshold::FractureOptions { contact: Some(false), toi_ccd: Some(toi), ..Default::default() };
    let mut w = ThresholdWorld::with_options(gpu, &scene, RADIUS, MASS, Profile::Threshold, options).expect("fracture world");
    w.set_strike_prediction(gpu, false).expect("strike prediction");
    assert!(w.launch(gpu, &desc));
    let mut path = Path::new(wall_x);
    for _ in 0..FRAMES {
        w.step_frame(gpu).expect("frame");
        let (p, v, _) = w.shot_states(gpu)[0];
        path.record(p[0], v[0]);
    }
    path
}

/// A ball faster than its diameter a step (72 m/s, 1.2 m a 60 Hz step, 0.8 m across) with
/// strike prediction off: without CCD it crosses the wall between two steps at full speed,
/// the wall untouched (a crossing); with time-of-impact CCD (`FractureOptions::toi_ccd`,
/// the lab's CCD balls on the separate engine) it never gets clear through.
///
/// Known (2026-12-02): against this intact brick wall the CCD pass catches the ball a
/// step late (its centre 0.2 m past the wall's chunk centres at full speed, then stopped
/// and backed out at 1 m/s; `house_ball_trace` with `BALL_SCENE=cuboid`), where against
/// the veneer house's wall it catches it in the step it reaches the wall.
#[test]
fn threshold_fast_ball_does_not_cross_the_wall_with_toi_ccd() {
    let gpu = Gpu::new().expect("GPU");
    let off = fast_path(&gpu, 72.0, false);
    let on = fast_path(&gpu, 72.0, true);
    println!("72 m/s, strike prediction off: without CCD {off:?}; with TOI CCD {on:?}");
    assert!(off.through(), "the control: without CCD the ball crosses the wall ({off:?})");
    assert!(!on.through(), "with TOI CCD the ball never gets clear through the wall ({on:?})");
}

/// Diagnostic (ignored; prints, asserts nothing): the lab take `lab_house_threshold`'s shot
/// on the separate engine's simple threshold (stress-web's `stress-threshold`): the veneer
/// house at level 1 as stress-web imports it, the scene's ball at the take's 32x mass and
/// 4x speed, level along +x into the middle of the -x wall. Per frame: the ball's x past
/// the wall's chunk centres, its velocity along +x, the chunks' momentum along +x and how
/// many move, and bonds broken.
///
/// `BALL_TOI=0|1` (default: the page's, off unless in-step contact fracture is on),
/// `BALL_CONTACT=0|1` (in-step contact fracture, default the profile's), `BALL_STRIKE=0|1`,
/// `BALL_MASS_X` (32), `BALL_SPEED_X` (4), `BALL_Z` (aim height above the chunks' lowest
/// centre; default 0.4 of their height), `BALL_HZ` (frame steps a second; default the
/// scene's).
///
///   cargo test --release -p stress-rubble --features gpu --test strike_through house_ball_trace -- --ignored --nocapture
#[test]
#[ignore]
fn house_ball_trace() {
    let var = |k: &str| std::env::var(k).ok().filter(|v| !v.is_empty());
    let num = |k: &str, d: f64| var(k).and_then(|v| v.parse::<f64>().ok()).unwrap_or(d);
    let profile = Profile::Threshold;
    // `BALL_SCENE=cuboid`: the cuboid house and its own ball (500 kg, r 0.4 m, 18 m/s).
    let (mut scene, radius, mass0, speed0) = if var("BALL_SCENE").as_deref() == Some("cuboid") {
        (house(profile), RADIUS, MASS, 18.0)
    } else {
        let bytes = std::fs::read("../../../crates/engine-webgpu/fracture/assets/veneer-house.glb").expect("veneer-house.glb");
        let asset = engine_fracture::parse_fracture_glb(&bytes).expect("fracture GLB");
        let lab = engine_fracture::build_scene(&asset, 1, None).expect("level 1");
        let json = engine_fracture::stress_export::shardwright_stress_json(&asset, 1);
        let scene = stress_ref::shardwright::import_value_with(&json, &asset.physics.name, true).expect("import");
        scene.validate().expect("valid scene");
        let mut scene = scene.with_derived();
        scene.sim.methods = Methods::established();
        profile.apply_scene(&mut scene);
        scene.materials.entry("projectile".into()).or_insert_with(stress_ref::builders::elastic_steel);
        (scene, lab.projectile_radius, lab.projectile_mass, engine_fracture::plan::default_shot_speed(lab.extent, lab.projectile_speed))
    };
    if let Some(hz) = var("BALL_HZ").and_then(|v| v.parse::<f64>().ok()) {
        scene.sim.frame_dt = 1.0 / hz;
    }
    let mass = mass0 * num("BALL_MASS_X", 32.0);
    let speed = speed0 * num("BALL_SPEED_X", 4.0);
    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for c in scene.bodies.iter().flat_map(|b| &b.chunks) {
        for k in 0..3 {
            lo[k] = lo[k].min(c.center[k]);
            hi[k] = hi[k].max(c.center[k]);
        }
    }
    let aim = [0.5 * (lo[1] + hi[1]), lo[2] + num("BALL_Z", 0.4 * (hi[2] - lo[2]))];
    // The chunks on the ball's line within a metre of the wall: the wall in its way.
    let on_line: Vec<(f64, f64)> = scene
        .bodies
        .iter()
        .flat_map(|b| &b.chunks)
        .filter(|c| c.center[0] < lo[0] + 1.0 && (c.center[1] - aim[0]).hypot(c.center[2] - aim[1]) < radius + 0.3)
        .map(|c| (c.center[0], c.half_extents.iter().product::<f64>() * 8.0))
        .collect();
    let desc = ImpactorDesc {
        name: "shot".into(),
        shape: ImpactorShape::Sphere { radius },
        mass,
        position: [lo[0] - 3.0 - radius, aim[0], aim[1]],
        orientation: [1.0, 0.0, 0.0, 0.0],
        velocity: [speed, 0.0, 0.0],
        angular_velocity: [0.0; 3],
        material: "projectile".into(),
        crush: None,
    };
    let options = stress_rubble::threshold::FractureOptions {
        contact: var("BALL_CONTACT").map(|v| v == "1"),
        toi_ccd: var("BALL_TOI").map(|v| v == "1"),
        crush: false,
        strike_prediction: None,
        strike: None,
        impact_response: None,
    };
    let gpu = Gpu::new().expect("GPU");
    let mut w = ThresholdWorld::with_options(&gpu, &scene, radius, mass, profile, options).expect("fracture world");
    if let Some(s) = var("BALL_STRIKE") {
        w.set_strike_prediction(&gpu, s == "1").expect("strike prediction");
    }
    println!(
        "ball {mass:.0} kg r {radius:.2} m at {speed:.1} m/s ({:.2} m a frame at {:.0} Hz); toi {:?}; wall's near chunk centres x {:.2}; {} chunks on the line ({:.2} m³ of boxes), x {:.2}..{:.2}",
        speed * scene.sim.frame_dt,
        1.0 / scene.sim.frame_dt,
        var("BALL_TOI"),
        lo[0],
        on_line.len(),
        on_line.iter().map(|c| c.1).sum::<f64>(),
        on_line.iter().map(|c| c.0).fold(f64::INFINITY, f64::min),
        on_line.iter().map(|c| c.0).fold(f64::NEG_INFINITY, f64::max),
    );
    assert!(w.launch(&gpu, &desc));
    // Chunk masses in the fracture tables' order (the scene's bodies' chunks in turn).
    let chunk_mass: Vec<f64> = w.mirror.structures.iter().flat_map(|s| &s.chunks).map(|c| c.mass).collect();
    let mut prev: Option<Vec<([f64; 3], f64)>> = None;
    let reach = (3.0 + radius + 2.0) / (speed * scene.sim.frame_dt);
    let frames = (reach as usize + 40).min(240);
    for f in 0..frames {
        w.step_frame(&gpu).expect("frame");
        let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
        let (p, v, _) = w.shot_states(&gpu)[0];
        let c = w.chunk_centres(&gpu);
        let (mut px, mut moving, mut moving_kg) = (0.0, 0, 0.0);
        if let Some(prev) = &prev {
            for ((a, b), m) in c.iter().zip(prev).zip(&chunk_mass) {
                let vx = (a.0[0] - b.0[0]) / scene.sim.frame_dt;
                let sp = ((a.0[0] - b.0[0]).hypot(a.0[1] - b.0[1]).hypot(a.0[2] - b.0[2])) / scene.sim.frame_dt;
                px += m * vx;
                if sp > 1.0 {
                    moving += 1;
                    moving_kg += m;
                }
            }
        }
        prev = Some(c);
        let stats = w.poll(&gpu);
        if f % 2 == 0 || (p[0] - lo[0]).abs() < 3.0 {
            println!(
                "f{f:3} ball {:+.2} m past the wall's centres, v {:6.1} m/s (p {:7.0} kg·m/s); pieces p {:7.0} kg·m/s, {moving} moving ({moving_kg:.0} kg); broken {}",
                p[0] - lo[0],
                v[0],
                mass * v[0],
                px,
                stats.broken
            );
        }
    }
}
