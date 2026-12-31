//! Destruction benchmark: the same regimes through each stress pipeline, every frame
//! timed end to end, the outcome recorded. One JSON line per (solver, regime) on stdout.
//!
//! Solvers:
//!   oracle       the stress-ref standalone world (CPU f64, its own rigid bodies)
//!   rubble-gpu   rubble's integrated pipeline: rubble's AVBD engine and stress-gpu on
//!                one device, impact islands routed before the step, no frame rewind
//!   rubble-gpu-redo   the same with the reference's verify-and-redo
//!   rubble-gpu-2dev   rubble on its own device, with redo (the first coupling)
//!   fracture-gpu the GPU-resident fracture world (`stress_rubble::threshold`) under
//!                `--config threshold|load_path|impact_local`; the scene's first impactor
//!                launched as its shot (a sphere), the others ignored
//! (PhysX GPU, the same coupled frame with PhysX, is `realtime_peak` in the PhysX
//! repository; `regimes` here are its scenes, so the outcomes compare one to one.)
//!
//! Regimes (the A12 `realtime_peak` set plus the anchored wall):
//!   house_idle  house-1story, fresh and intact
//!   wall_ram    200 kg ram at 40 m/s through a free concrete wall
//!   house_ram   house-1story struck by a 400 kg box at 12 m/s
//!   b5_v20      b5's wall anchored at its base, 1000 kg ram at 20 m/s (punch-through)
//! all adaptive, established methods, the certified true step, contact safety 0.35 and
//! stress safety 0.5 (A12's real-time configuration).
//!
//!   cargo run --release -p stress-rubble --features gpu --example stress_bench -- \
//!       [--solver oracle|rubble-gpu] [--only REGIME] [--seconds 0.25] [--repeats 1]
//!       [--pack PATH ...]   (any scene packs, idle and rammed, as the packs set)
//!       [--set shots]       (the fracture world's regimes: shots into anchored walls, a
//!                           weight on a cantilever plate, the idle house; run the oracle on
//!                           them with `--config realtime` for the reference)
//!       fracture-gpu only, the fracture world's options (`threshold::FractureOptions`;
//!       unset: the profile's own):
//!       [--contact-fracture on|off] [--strike hertz|analytic|analytic-no-work|radial:MM]
//!       [--strike-prediction on|off] [--impact-response off|static|dynamic|split|pulse|energy]
//!       [--toi-ccd on|off] [--crush on|off]; `--config blast_gpu` runs vibe-land's GPU
//!       stress solver deciding the bonds, and with it [--section-bending on|off] (a
//!       measurement, off by default: the solver's bending from each bond's own section,
//!       `BlastSettings::section_bending`, instead of its capped gain)
//!       [--set standing]    (standing loads in the fracture world: cantilever plates at two
//!                           chunk sizes with and without a weight, the overhangs, the arch,
//!                           the floor drop; run with `--seconds 1`)
//!       [--set impacts]     (sphere strikers started more than a frame's travel away:
//!                           the box rams' like-for-like balls, a house, a three-storey wall,
//!                           a glancing hit; `scenes::impacts`)
//!       [--only A,B,...]    (those regimes of the set)
//!       [--safety F]        (the reference's step fractions times F: its own spread)
//!       [--nudge]           (repeat k starts with every impactor's velocity and gravity k
//!                           last bits (f32) higher: the scene's own spread, what
//!                           scripts/platform_agreement.py allows between platforms)
//!       Every line with a striker carries `damage`: held / holed / toppled per structure
//!       (`bench_sets::damage`, the same function for the reference and the fracture world)
//!       [--set lost_supports] (scheduled removals of chunks and supports, scene loads: b4, b8,
//!                           the arch without its keystone, supports one by one, the house's
//!                           settlement and its roof load under a strike; each scene at its
//!                           own duration; `lost_supports::lost_supports`)
//!       fracture-gpu applies a scene's loads and scheduled events through the fracture
//!       world's host events (`stress_rubble::host_events::SceneEvents`; a scene with neither
//!       runs exactly as before) and records when it stands a box impactor in as a sphere

use web_time::Instant;

use stress_ref::scene::{Scene, SolveMode};

use stress_rubble::bench_sets::{accuracy, digest, metrics, prepare, regimes, shots};
use stress_rubble::scenes::{house, realtime as configure};

/// The town set: copies of house-1story on a grid, intact (idle) or with one rammed —
/// how cost grows with buildings that are quiet.
pub fn towns(seconds: f64) -> Vec<(&'static str, Scene)> {
    let mut out = Vec::new();
    for (label, n, rams) in [("town16_idle", 16, 0), ("town64_idle", 64, 0), ("town16_one_ram", 16, 1)] {
        let town = stress_ref::scenes::pack_town(&house(), n, 2.0);
        let mut s = configure(if rams > 0 { stress_ref::scenes::bombarded(town, rams) } else { town }, seconds);
        s.name = label.into();
        out.push((label, s));
    }
    out
}

/// The x of a pack's -x surface (hull extents, not chunk centres: `scenes::rammed` places
/// the ram 0.2 m from the leftmost centre, inside packs whose chunks are wider than that).
fn surface_lo_x(scene: &Scene) -> f64 {
    scene
        .bodies
        .iter()
        .flat_map(|b| b.chunks.iter())
        .map(|c| c.center[0] + c.hull.as_ref().map_or(-c.half_extents[0], |h| h.iter().map(|v| v[0]).fold(f64::INFINITY, f64::min)))
        .fold(f64::INFINITY, f64::min)
}

/// The Blast packs both solvers load, each intact (idle) and rammed: `scenes::rammed`'s
/// 400 kg box at 12 m/s into the middle of the -x face, its front 0.2 m from the surface
/// (`blast_ladder_bench bench PACK ram` fires its ball from the same surface).
pub fn packs(seconds: f64) -> Vec<(String, Scene)> {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../packs");
    let paths: Vec<_> = ["house-1story", "house-2story", "villa-savoye", "brick-building", "rig-portal", "rig-toppled", "comp-wall-bay"].iter().map(|n| dir.join(format!("{n}.json"))).collect();
    packs_at(&paths, seconds)
}

/// `--authored`: packs import with their own (game) bond strengths.
static AUTHORED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static AUTHORED_FATAL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static PACK_MASSES: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// `--config PROFILE`: a capability profile (`stress_ref::capability`), set before the
/// scenes load.
static PROFILE: std::sync::OnceLock<stress_ref::capability::Profile> = std::sync::OnceLock::new();
/// The fracture world's options (`--solver fracture-gpu`): `--contact-fracture`,
/// `--strike`, `--strike-prediction`, `--impact-response`, `--toi-ccd`, `--crush` (each
/// `None` / off unless given: the profile's own, `threshold::FractureOptions`).
#[cfg(feature = "gpu")]
static FRACTURE_OPTIONS: std::sync::Mutex<stress_rubble::threshold::FractureOptions> = std::sync::Mutex::new(stress_rubble::threshold::FractureOptions { contact: None, toi_ccd: None, crush: false, strike_prediction: None, strike: None, impact_response: None });

/// `on` / `off` (a fracture-gpu switch).
#[cfg(feature = "gpu")]
fn on_off(flag: &str, v: &str) -> bool {
    match v {
        "on" => true,
        "off" => false,
        _ => panic!("{flag} {v}: on or off"),
    }
}

/// A fracture-gpu option flag and its value, set into `FRACTURE_OPTIONS`; false when
/// `flag` is not one.
#[cfg(feature = "gpu")]
fn fracture_flag(flag: &str, v: &str) -> bool {
    use stress_ref::capability::{ImpactResponse, PulseModel, StrikeModel};
    let mut o = FRACTURE_OPTIONS.lock().unwrap();
    match flag {
        "--contact-fracture" => o.contact = Some(on_off(flag, v)),
        "--strike-prediction" => o.strike_prediction = Some(on_off(flag, v)),
        "--toi-ccd" => o.toi_ccd = Some(on_off(flag, v)),
        "--crush" => o.crush = on_off(flag, v),
        "--strike" => {
            o.strike = Some(match v {
                "hertz" => StrikeModel::Hertz,
                "analytic" => StrikeModel::Analytic { fracture_work: true },
                "analytic-no-work" => StrikeModel::Analytic { fracture_work: false },
                r if r.starts_with("radial:") => StrikeModel::Radial { radius_mm: r["radial:".len()..].parse().unwrap_or_else(|_| panic!("--strike {v}: radial:MILLIMETRES")) },
                _ => panic!("--strike {v}: hertz, analytic, analytic-no-work or radial:MM"),
            })
        }
        "--impact-response" => {
            o.impact_response = match v {
                "off" => None,
                "static" => Some(ImpactResponse { pulse: PulseModel::Static, ..ImpactResponse::default() }),
                "dynamic" => Some(ImpactResponse { pulse: PulseModel::Dynamic, ..ImpactResponse::default() }),
                "split" => Some(ImpactResponse { pulse: PulseModel::Split, ..ImpactResponse::default() }),
                "pulse" => Some(ImpactResponse { pulse: PulseModel::Pulse, ..ImpactResponse::default() }),
                "energy" => Some(ImpactResponse { pulse: PulseModel::Energy, ..ImpactResponse::default() }),
                "pulse_line" => Some(ImpactResponse { pulse: PulseModel::PulseLine, ..ImpactResponse::default() }),
                "pulse_plug" => Some(ImpactResponse { pulse: PulseModel::PulsePlug, ..ImpactResponse::default() }),
                "window" => Some(ImpactResponse { pulse: PulseModel::Window, ..ImpactResponse::default() }),
                _ => panic!("--impact-response {v}: off, static, dynamic, split, pulse, energy, pulse_line, pulse_plug or window"),
            }
        }
        _ => return false,
    }
    true
}

/// Any scene packs (`--pack PATH`, repeatable), each intact (idle) and rammed, as `packs`.
pub fn packs_at(paths: &[std::path::PathBuf], seconds: f64) -> Vec<(String, Scene)> {
    let mut out = Vec::new();
    for path in paths {
        let name = path.file_stem().expect("pack file name").to_string_lossy().to_string();
        let name = name.as_str();
        let options = stress_ref::scene_pack::ImportOptions { authored_strengths: AUTHORED.load(std::sync::atomic::Ordering::Relaxed), authored_fatal: AUTHORED_FATAL.load(std::sync::atomic::Ordering::Relaxed), pack_masses: PACK_MASSES.load(std::sync::atomic::Ordering::Relaxed), pack_modulus: PACK_MASSES.load(std::sync::atomic::Ordering::Relaxed), blast_authoring: false };
        let options = PROFILE.get().map_or(options, |p| p.import_options());
        let scene = stress_ref::scene_pack::import_with(path, name, "structure", options).unwrap_or_else(|e| panic!("{name} pack: {e}"));
        let mut idle = configure(scene.clone(), seconds);
        idle.name = format!("{name}_idle");
        let (mut lo, hi) = stress_ref::scenes::bounds(&scene);
        lo.x = surface_lo_x(&scene);
        let mut ram = configure(stress_ref::scenes::ram_at(scene.clone(), "ram", lo, hi), seconds);
        ram.name = format!("{name}_ram");
        let mut bombard = idle.clone();
        bombard.name = format!("{name}_bombard");
        out.push((idle.name.clone(), idle));
        out.push((ram.name.clone(), ram));
        out.push((bombard.name.clone(), bombard));
        // vibe-land's perf-suite town bombard, exactly (`suite_shots`), when the pack has
        // its city layout beside it (`<pack>.meta.json`): 30 settle frames, then the
        // standard tier's 90 frames or the quick tier's 60 (its first two events).
        let meta = path.with_extension("meta.json");
        if let Ok(text) = std::fs::read_to_string(&meta) {
            let meta: serde_json::Value = serde_json::from_str(&text).unwrap_or_else(|e| panic!("{}: {e}", meta.display()));
            for (tier, frames, events) in [("suite_bombard", 90, 5), ("suite_quick", 60, 2)] {
                let mut s = configure(scene.clone(), (SUITE_SETTLE + frames) as f64 / 60.0);
                s.name = format!("{name}_{tier}");
                let shots = suite_shots(&meta, &SUITE_BOMBARD[..events], -s.gravity[2]);
                SUITE_SHOTS.lock().unwrap().insert(s.name.clone(), shots);
                out.push((s.name.clone(), s));
            }
            // A barrage (a demonstration, not vibe-land's suite): 36 of the suite's shots, one
            // every 15 frames (0.25 s), cannonballs and meteors in turn, spread over every
            // building the layout names, for 10 s after the settle.
            let buildings: Vec<String> = meta["places"].as_array().expect("meta places").iter().filter(|p| p["pavement"].is_array() && p["min"].is_array() && p["max"].is_array()).filter_map(|p| p["id"].as_str()).filter(|id| !id.starts_with("car-")).map(String::from).collect();
            if !buildings.is_empty() {
                let count = 36;
                let events: Vec<(usize, &str, &str, f64)> = (0..count)
                    .map(|k| {
                        let place = buildings[(k * buildings.len() / count + (k * 7) % 3) % buildings.len()].as_str();
                        let meteor = k % 2 == 1;
                        (15 * k, if meteor { "meteor" } else { "cannonball" }, place, if meteor { 2.0 } else { 1.5 })
                    })
                    .collect();
                let mut s = configure(scene.clone(), (SUITE_SETTLE + 600) as f64 / 60.0);
                s.name = format!("{name}_barrage");
                let shots = suite_shots(&meta, &events, -s.gravity[2]);
                SUITE_SHOTS.lock().unwrap().insert(s.name.clone(), shots);
                out.push((s.name.clone(), s));
            }
        }
    }
    out
}

/// Frames the town settles before vibe-land's bombard starts (its suite's `settle` phase).
const SUITE_SETTLE: usize = 30;

/// vibe-land `scripts/perf/suite.json` `town-bombard`: (tick, kind, place, height).
const SUITE_BOMBARD: [(usize, &str, &str, f64); 5] = [
    (0, "cannonball", "elm-park/house-16", 1.5),
    (10, "meteor", "elm-park/house-18", 2.0),
    (20, "cannonball", "elm-park/house-23", 1.5),
    (30, "meteor", "market-quarter/cinema-1", 2.0),
    (40, "cannonball", "elm-park/house-25", 1.5),
];

/// The suite scenes' shots, by scene name.
static SUITE_SHOTS: std::sync::Mutex<std::collections::BTreeMap<String, Vec<(usize, stress_ref::scene::ImpactorDesc)>>> = std::sync::Mutex::new(std::collections::BTreeMap::new());

/// The suite's shots as vibe-land fires them (`scripts/perf/suite.py` `shot_from_place`,
/// `server/src/perf_suite.rs` `Rig::fire`), in the pack's Y-up world mapped to the
/// scene's Z-up one (`scene_pack`: `(x, y, z) -> (x, -z, y)`):
/// - target: the place's pavement x, `height` up, on its street-side face;
/// - from the street: 30 m at slope 0.02 (cannonball), 140 m at slope 0.3 (meteor);
/// - aimed with a gravity lead over the flight time at 60 m/s (cannonball) or 140 m/s;
/// - cannonball 10,650 kg of 7,850 kg/m^3 steel (`city.rs`); meteor radius 2 m at
///   3,300 kg/m^3 (`meteor.rs`).
/// Each fires before its tick, after the settle frames. `(frame, impactor)`.
fn suite_shots(meta: &serde_json::Value, events: &[(usize, &str, &str, f64)], g: f64) -> Vec<(usize, stress_ref::scene::ImpactorDesc)> {
    use stress_ref::scene::{ImpactorDesc, ImpactorShape};
    let v3 = |v: &serde_json::Value| [v[0].as_f64().unwrap(), v[1].as_f64().unwrap(), v[2].as_f64().unwrap()];
    let zup = |p: [f64; 3]| [p[0], -p[2], p[1]];
    let places = meta["places"].as_array().expect("meta places");
    events
        .iter()
        .enumerate()
        .map(|(k, &(tick, kind, place, height))| {
            let p = places.iter().find(|p| p["id"] == place).unwrap_or_else(|| panic!("no place {place} in the pack's meta"));
            let (lo, hi, pave) = (v3(&p["min"]), v3(&p["max"]), v3(&p["pavement"]));
            let from_south = pave[2] < lo[2];
            let target = [pave[0], height, if from_south { lo[2] } else { hi[2] }];
            let meteor = kind == "meteor";
            let (bearing, slope, distance): (f64, f64, f64) = (if from_south { 180f64 } else { 0.0 }.to_radians(), if meteor { 0.3 } else { 0.02 }, if meteor { 140.0 } else { 30.0 });
            let origin = [target[0] + bearing.sin() * distance, target[1] + slope * distance, target[2] + bearing.cos() * distance];
            let speed = if meteor { 140.0 } else { 60.0 };
            let d = [target[0] - origin[0], target[1] - origin[1], target[2] - origin[2]];
            let tt = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt() / speed;
            let velocity = [d[0] / tt, d[1] / tt + 0.5 * g * tt, d[2] / tt];
            let (radius, mass) = if meteor { (2.0, 3300.0 * 4.0 / 3.0 * std::f64::consts::PI * 8.0) } else { ((10650.0 / 7850.0 * 3.0 / (4.0 * std::f64::consts::PI)).cbrt(), 10650.0) };
            (
                SUITE_SETTLE + tick,
                ImpactorDesc {
                    name: format!("{kind}{k}"),
                    shape: ImpactorShape::Sphere { radius },
                    mass,
                    position: zup(origin),
                    orientation: [1.0, 0.0, 0.0, 0.0],
                    velocity: zup(velocity),
                    angular_velocity: [0.0; 3],
                    material: "projectile".into(),
                    crush: None,
                },
            )
        })
        .collect()
}

/// vibe-land's `town-bombard` (scripts/perf/suite.json), as close as a pack allows:
/// cannonballs (10,650 kg steel, 60 m/s) and meteors (2 m, 3,300 kg/m^3, 140 m/s) into
/// four houses and the cinema, one every 10 frames, aimed `height` above each building's
/// base from 20 m off its -x side. The suite's places are its city layout's names; the
/// pack's buildings (`nodeGroups`) stand in for them. `(frame, impactor)`.
fn bombard_shots(scene: &Scene) -> Vec<(usize, stress_ref::scene::ImpactorDesc)> {
    use stress_ref::scene::{ImpactorDesc, ImpactorShape};
    let plan = [("house@house-14", "cannonball", 1.5), ("house@house-18", "meteor", 2.0), ("house@house-25", "cannonball", 1.5), ("cinema@cinema-150", "meteor", 2.0), ("house@house-32", "cannonball", 1.5)];
    let mut shots = Vec::new();
    for (k, (group, kind, height)) in plan.iter().enumerate() {
        let chunks: Vec<&stress_ref::scene::ChunkDesc> = scene.bodies.iter().flat_map(|b| &b.chunks).filter(|c| c.groups.iter().any(|g| g == group)).collect();
        if chunks.is_empty() {
            continue;
        }
        let n = chunks.len() as f64;
        let (cx, cy) = (chunks.iter().map(|c| c.center[0]).sum::<f64>() / n, chunks.iter().map(|c| c.center[1]).sum::<f64>() / n);
        let base = chunks.iter().map(|c| c.center[2]).fold(f64::INFINITY, f64::min);
        let lo_x = chunks.iter().map(|c| c.center[0]).fold(f64::INFINITY, f64::min);
        let target = [lo_x, cy, base + height];
        let _ = cx;
        let (speed, radius, mass) = if *kind == "meteor" { (140.0, 2.0, 3300.0 * 4.0 / 3.0 * std::f64::consts::PI * 8.0) } else { (60.0, (10650.0 / 7850.0 * 3.0 / (4.0 * std::f64::consts::PI)).cbrt(), 10650.0) };
        let origin = [target[0] - 20.0, target[1], target[2] + 6.0];
        let d = [target[0] - origin[0], target[1] - origin[1], target[2] - origin[2]];
        let dist = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        let t = dist / speed;
        let g = -scene.gravity[2];
        let velocity = [d[0] / t, d[1] / t, d[2] / t + 0.5 * g * t];
        shots.push((
            10 * k,
            ImpactorDesc {
                name: format!("{kind}{k}"),
                shape: ImpactorShape::Sphere { radius },
                mass,
                position: origin,
                orientation: [1.0, 0.0, 0.0, 0.0],
                velocity,
                angular_velocity: [0.0; 3],
                material: "projectile".into(),
                crush: None,
            },
        ));
    }
    shots
}

/// The scale set: 256 copies of house-1story, intact or with four of them rammed (the
/// target of hundreds of houses).
pub fn scale(seconds: f64) -> Vec<(&'static str, Scene)> {
    let mut out = Vec::new();
    for (label, n, rams) in [("town256_idle", 256, 0), ("town256_four_rams", 256, 4)] {
        let town = stress_ref::scenes::pack_town(&house(), n, 2.0);
        let mut s = configure(if rams > 0 { stress_ref::scenes::bombarded_exact(town, rams) } else { town }, seconds);
        s.name = label.into();
        out.push((label, s));
    }
    out
}

/// `STRESS_BENCH_VIDEO`: the bench run rendered on the GPU and encoded by ffmpeg
/// (`STRESS_VIDEO_CODEC=videotoolbox`: the hardware encoder), from a copy of the world's
/// state (`GpuWorld::view_state`, reads), so the run steps as a plain one: its digest is
/// the plain run's. The reads move host work a plain run defers, so the overlay shows a
/// plain run's frame times (`STRESS_BENCH_VIDEO_TIMES`: its JSON line). Camera: `STRESS_BENCH_VIDEO_CAMERA=x,y,z,distance,yaw,pitch`
/// (degrees; default the scene's bounds from the south-east).
struct BenchVideo {
    renderer: Option<(stress_rubble::render::Renderer, usize)>,
    sink: stress_rubble::render::FfmpegSink,
    cam: stress_rubble::render::CameraPose,
    times: Vec<f64>,
    title: String,
    width: u32,
    height: u32,
    clusters0: usize,
    ids0: std::collections::HashSet<u64>,
    /// `STRESS_BENCH_VIDEO_FOLLOW`: each shot's first impact, and its last velocity.
    impacts: Vec<Option<stress_ref::math::Vec3>>,
    last_v: Vec<Option<stress_ref::math::Vec3>>,
    last_impact: Option<stress_ref::math::Vec3>,
}

impl BenchVideo {
    fn new(gpu: &stress_gpu::gpu::Gpu, w: &stress_gpu::world::GpuWorld, out: &std::path::Path, name: &str) -> BenchVideo {
        let (width, height) = (1920, 1080);
        if let Some(dir) = out.parent() {
            std::fs::create_dir_all(dir).ok();
        }
        let m = &w.solver.mirror;
        let (mut lo, mut hi) = (stress_ref::math::Vec3::splat(f64::INFINITY), stress_ref::math::Vec3::splat(f64::NEG_INFINITY));
        for (s, st) in m.structures.iter().enumerate() {
            for c in 0..st.chunks.len() {
                let p = m.chunk_position(s, c);
                lo = lo.component_min(p);
                hi = hi.component_max(p);
            }
        }
        let mut cam = stress_rubble::render::CameraPose { target: (lo + hi) * 0.5, distance: 0.9 * (hi - lo).norm(), yaw: (-55f64).to_radians(), pitch: 30f64.to_radians(), fov: 40f64.to_radians() };
        if let Ok(v) = std::env::var("STRESS_BENCH_VIDEO_CAMERA") {
            let x: Vec<f64> = v.split(',').map(|t| t.trim().parse().expect("STRESS_BENCH_VIDEO_CAMERA=x,y,z,distance,yaw,pitch")).collect();
            cam = stress_rubble::render::CameraPose { target: stress_ref::math::Vec3::new(x[0], x[1], x[2]), distance: x[3], yaw: x[4].to_radians(), pitch: x[5].to_radians(), fov: 40f64.to_radians() };
        }
        let times = std::env::var("STRESS_BENCH_VIDEO_TIMES")
            .ok()
            .map(|p| {
                let text = std::fs::read_to_string(&p).expect("STRESS_BENCH_VIDEO_TIMES file");
                let line = text.lines().find(|l| l.starts_with('{')).unwrap_or(&text);
                let v: serde_json::Value = serde_json::from_str(line).expect("bench JSON");
                v["frame_ms"].as_array().expect("frame_ms").iter().map(|x| x.as_f64().unwrap()).collect()
            })
            .unwrap_or_default();
        let profile = PROFILE.get().map_or("default".to_string(), |p| p.name().to_string());
        let title = format!("RUBBLE GPU RIGIDS + GPU STRESS SOLVER ({}), {}, PROFILE {}", gpu.device_line().to_uppercase(), name.to_uppercase(), profile.to_uppercase());
        BenchVideo { renderer: None, sink: stress_rubble::render::FfmpegSink::new(out, width, height, 60).expect("ffmpeg"), cam, times, title, width, height, clusters0: w.solver.mirror.clusters.len(), ids0: w.solver.mirror.clusters.iter().map(|c| c.id).collect(), impacts: Vec::new(), last_v: Vec::new(), last_impact: None }
    }

    fn frame(&mut self, gpu: &stress_gpu::gpu::Gpu, w: &mut stress_gpu::world::GpuWorld, f: usize, n: usize) {
        use stress_rubble::render::{Overlay, Renderer};
        let (view, view_imps) = w.view_state(gpu);
        // The damage the shots do: clusters made after the settle (vibe-land's 30 frames).
        if f == 29 {
            self.ids0 = view.clusters.iter().map(|c| c.id).collect();
        }
        let imps = view_imps.len();
        // The renderer's meshes include the impactors: made again when a shot is added.
        if self.renderer.as_ref().is_none_or(|(_, k)| *k != imps) {
            let mut r = Renderer::new(gpu, &view, &view_imps, self.width, self.height);
            r.ground = w.scene.ground.is_some();
            self.renderer = Some((r, imps));
        }
        // `STRESS_BENCH_VIDEO_FOLLOW=1`: the camera follows the action: it eases towards the
        // newest shot (its position, as it flies in and strikes) at a close distance, slowly
        // orbiting; before the first shot it holds the overview.
        if std::env::var("STRESS_BENCH_VIDEO_FOLLOW").is_ok_and(|v| v == "1") {
            // Each shot's first impact: where its velocity first changes by more than 15 %
            // between frames (it struck); the camera holds there once a shot struck.
            self.impacts.resize(view_imps.len(), None);
            self.last_v.resize(view_imps.len(), None);
            for (k, imp) in view_imps.iter().enumerate() {
                if let Some(prev) = self.last_v[k] {
                    if self.impacts[k].is_none() && (imp.velocity - prev).norm() > 0.15 * prev.norm().max(1.0) {
                        self.impacts[k] = Some(imp.pose.position);
                        self.last_impact = Some(imp.pose.position);
                    }
                }
                self.last_v[k] = Some(imp.velocity);
            }
            if let Some(newest) = view_imps.last() {
                let ease = 0.06;
                // The latest strike anywhere (a shot still in flight is not followed); before
                // the first one, the newest shot.
                let p = self.last_impact.unwrap_or(newest.pose.position);
                let goal = stress_ref::math::Vec3::new(p.x, p.y, p.z.max(2.0));
                self.cam.target = self.cam.target + (goal - self.cam.target) * ease;
                self.cam.distance += (35.0 - self.cam.distance) * ease;
                self.cam.pitch += (25f64.to_radians() - self.cam.pitch) * ease;
            }
            self.cam.yaw += 0.25f64.to_radians();
        }
        let (r, _) = self.renderer.as_ref().expect("renderer");
        let mut rgba = r.render(gpu, &view, &view_imps, &self.cam);
        let m = &view;
        let broken = m.events.iter().filter(|e| matches!(e, stress_ref::solver::SolverEvent::Broken { .. })).count();
        let pieces = m.clusters.len().saturating_sub(self.clusters0);
        // Where pieces broke off (chunks of clusters made after the settle): printed at the
        // end, to aim a close-up camera.
        if f + 1 == n {
            let pts: Vec<stress_ref::math::Vec3> = m.clusters.iter().filter(|cl| !self.ids0.contains(&cl.id)).flat_map(|cl| cl.chunks.iter().map(move |&c| (cl.structure, c))).map(|(s, c)| m.chunk_position(s, c)).collect();
            if !pts.is_empty() {
                let c = pts.iter().fold(stress_ref::math::Vec3::ZERO, |a, &p| a + p) * (1.0 / pts.len() as f64);
                let (lo, hi) = pts.iter().fold((stress_ref::math::Vec3::splat(f64::INFINITY), stress_ref::math::Vec3::splat(f64::NEG_INFINITY)), |(l, h), &p| (l.component_min(p), h.component_max(p)));
                eprintln!("video: {} chunks broken off, centred at {:?}, bounds {:?} to {:?}", pts.len(), c.to_array(), lo.to_array(), hi.to_array());
            }
        }
        let mut o = Overlay { rgba: &mut rgba, width: self.width, height: self.height };
        let s = 3;
        let tick = self.times.get(f).map_or(String::new(), |ms| format!("   TICK {ms:5.1} MS"));
        // The FPS the simulation sustains: this frame's (1000 / its tick) and the last
        // second's (60 frames) average, from the plain run's ticks.
        let fps = self.times.get(f).map_or(String::new(), |ms| {
            let from = (f + 1).saturating_sub(60);
            let window: f64 = self.times[from..=f.min(self.times.len() - 1)].iter().sum();
            let avg = (f + 1 - from) as f64 * 1000.0 / window.max(1e-9);
            format!("SIM FPS {:4.0}   1 S AVERAGE {avg:4.0}", 1000.0 / ms.max(1e-9))
        });
        let lines = [
            self.title.clone(),
            format!("FRAME {:3}/{n}{tick}   (FIRST 30: SETTLE)   REAL TIME, 60 FPS PLAYBACK", f + 1),
            fps,
            format!("BONDS BROKEN {broken}   PIECES BROKEN OFF {pieces}   SHOTS {imps}"),
        ];
        let wmax = lines.iter().map(|l| Overlay::text_width(l, s)).max().unwrap_or(0);
        o.rect(12, 12, wmax + 24, lines.len() as i32 * 10 * s + 18, [10, 12, 16], 0.6);
        for (i, l) in lines.iter().enumerate() {
            o.text(24, 24 + i as i32 * 10 * s, s, [245, 245, 245], l);
        }
        // The tick-time strip: a bar per frame so far, the 16.7 ms (60 Hz) line.
        if !self.times.is_empty() {
            let (x0, y1, hpx) = (24, self.height as i32 - 24, 160);
            let bw = ((self.width as i32 - 48) / self.times.len() as i32).max(1);
            let scale = hpx as f64 / 50.0;
            o.rect(x0 - 8, y1 - hpx - 40, bw * self.times.len() as i32 + 16, hpx + 48, [10, 12, 16], 0.6);
            for (k, &ms) in self.times.iter().enumerate().take(f + 1) {
                let bh = ((ms * scale) as i32).min(hpx).max(1);
                let col = if k < 30 { [130, 130, 130] } else if ms <= 1000.0 / 60.0 { [90, 220, 120] } else { [240, 170, 60] };
                o.rect(x0 + k as i32 * bw, y1 - bh, (bw - 1).max(1), bh, col, 1.0);
            }
            let ly = y1 - (1000.0 / 60.0 * scale) as i32;
            o.rect(x0, ly, bw * self.times.len() as i32, 2, [255, 255, 255], 0.85);
            let after: Vec<f64> = self.times.iter().copied().skip(30).take((f + 1).saturating_sub(30)).collect();
            let worst = after.iter().copied().fold(0.0, f64::max);
            o.text(x0, y1 - hpx - 32, 2, [245, 245, 245], &format!("TICK TIME PER FRAME (0-50 MS; LINE 16.7 MS = 60 HZ)   WORST SO FAR AFTER SETTLE {worst:.1} MS"));
        }
        self.sink.write(&rgba).expect("ffmpeg frame");
    }

    fn finish(self) {
        self.sink.finish().expect("ffmpeg");
    }
}

struct Run {
    frames: Vec<f64>,
    /// Per frame, the time spent waiting on the GPU in reads (the rest is the host's).
    waits: Vec<f64>,
    ram: f64,
    /// The first shot's velocity and position at the end (the scorecard's outcome class).
    shot_v: Option<[f64; 3]>,
    shot_p: Option<[f64; 3]>,
    fragments: f64,
    broken: f64,
    redone: u64,
    unverified: u64,
    profile: serde_json::Value,
    /// The scene's own metrics (b5: failure mode hole / push_over, hole area, speed lost).
    metrics: serde_json::Value,
    /// FNV-1a of the end state (cluster motion and membership, chunk hidden states,
    /// impactors), so a lossless change is checked bit for bit.
    digest: String,
    /// The damage class (`bench_sets::damage`, the same function on both sides).
    damage: Option<serde_json::Value>,
    /// The lost-support record (`--set lost_supports`).
    lost: Option<serde_json::Value>,
}

/// The GPU-resident fracture world (`stress_rubble::threshold::ThresholdWorld`) under the
/// `--config` profile (`threshold` without one): the scene's first impactor launched at the
/// start as its shot. Each frame waited for (its GPU time in the frame's).
#[cfg(feature = "gpu")]
/// One frame of `STRESS_BENCH_TRACE`: the shot's speed along its path, the bonds broken,
/// the dynamic pieces' mass and momentum along the path (bodies that own chunks and move:
/// not the anchored structure, the engine's static body), those within 0.5 m of the shot,
/// and the momentum along the path the static bodies took this frame (the change of the
/// shot's and the pieces' momentum: no other force acts along a level path). Returns that
/// total momentum.
fn trace_frame(gpu: &stress_gpu::gpu::Gpu, w: &stress_rubble::threshold::ThresholdWorld, shot: &stress_ref::scene::ImpactorDesc, frame: usize, last: Option<f64>) -> f64 {
    // engine_schema::BodyState, 28 words: position 0..3, inv_mass 3, linear_vel 12..15.
    let bodies: Vec<[f32; 28]> = gpu.read_range(w.engine.sim.body_buffer(), 0, w.tables.body_count() as usize);
    let z = |v: &[f32]| [v[0] as f64, -v[2] as f64, v[1] as f64];
    let u = { let v = shot.velocity; let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt(); [v[0] / n, v[1] / n, v[2] / n] };
    let dot = |a: [f64; 3]| a[0] * u[0] + a[1] * u[1] + a[2] * u[2];
    let sb = &bodies[w.shot_body(0) as usize];
    let (sp, sv) = (z(&sb[0..3]), z(&sb[12..15]));
    let owners: std::collections::BTreeSet<u32> = w.fracture.chunk_bodies(gpu).into_iter().collect();
    let (mut mass, mut p, mut near_mass, mut near_p, mut count, mut near_count) = (0.0, 0.0, 0.0, 0.0, 0, 0);
    // The shot's and the pieces' translational kinetic energy (rotation not included).
    let n2 = |v: [f64; 3]| v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    let mut ke = 0.5 * shot.mass * n2(sv);
    for &b in &owners {
        let s = &bodies[b as usize];
        if !(s[3] > 0.0) {
            continue;
        }
        let m = 1.0 / s[3] as f64;
        let (bp, bv) = (z(&s[0..3]), z(&s[12..15]));
        mass += m;
        p += m * dot(bv);
        ke += 0.5 * m * n2(bv);
        count += 1;
        let d = [bp[0] - sp[0], bp[1] - sp[1], bp[2] - sp[2]];
        if (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt() < 0.5 {
            near_mass += m;
            near_p += m * dot(bv);
            near_count += 1;
        }
    }
    let total = shot.mass * dot(sv) + p;
    // All of the motion (spin included) and the weight's: what no step may add to.
    let spin = |s: &[f32; 28]| {
        let q = stress_ref::math::Quat { x: s[4] as f64, y: s[5] as f64, z: s[6] as f64, w: s[7] as f64 };
        let l = q.conjugate().rotate(stress_ref::math::Vec3::new(s[16] as f64, s[17] as f64, s[18] as f64)).to_array();
        (0..3).filter(|&i| s[8 + i] > 0.0).map(|i| 0.5 * l[i] * l[i] / s[8 + i] as f64).sum::<f64>()
    };
    let g = -w.scene.gravity[2];
    let mut energy = ke + spin(sb) + shot.mass * g * sp[2];
    energy += owners.iter().map(|&b| &bodies[b as usize]).filter(|s| s[3] > 0.0).map(spin).sum::<f64>();
    energy += w.chunk_centres(gpu).iter().zip(&w.tables.chunks).map(|((c, _), row)| row[0][3] as f64 * g * c[2]).sum::<f64>();
    // The last substep's contact rows (engine_schema::Contact, 32 words: colliders 0, 1,
    // alive 3, normal 4..7, lambda_n 15): the shot's rows by the other body (static or
    // not), and every row between a moving piece and a static body, each as its normal
    // force along the path (`lambda_n` is a force; over the substep it is that force
    // times its dt).
    let mut rows = String::new();
    if let Ok(contacts) = w.engine.sim.last_contacts() {
        let words: Vec<[u32; 32]> = contacts.iter().map(|c| bytemuck::cast::<_, [u32; 32]>(*c)).collect();
        let colliders = words.iter().map(|c| c[0].max(c[1]) as usize + 1).max().unwrap_or(0);
        let col: Vec<[u32; 16]> = gpu.read_range(w.engine.sim.collider_buffer(), 0, colliders);
        let shot_body = w.shot_body(0);
        let (mut shot_static, mut shot_moving, mut piece_static, mut n_ss, mut n_sm, mut n_ps) = (0.0, 0.0, 0.0, 0, 0, 0);
        for c in &words {
            if c[3] == 0 {
                continue;
            }
            let (a, b) = (col[c[0] as usize][0], col[c[1] as usize][0]);
            let lam = f32::from_bits(c[15]) as f64;
            let nrm = z(&[f32::from_bits(c[4]), f32::from_bits(c[5]), f32::from_bits(c[6])]);
            let along = lam * dot(nrm).abs();
            let is_static = |x: u32| !(bodies[x as usize][3] > 0.0);
            if a == shot_body || b == shot_body {
                if std::env::var("STRESS_BENCH_ROWS").is_ok() {
                    let o = if a == shot_body { b } else { a };
                    let f = |i: usize| f32::from_bits(c[i]);
                    eprintln!("row f{frame} other {o} (static {}) n [{:.3} {:.3} {:.3}] pen {:.5} c0 {:.5} mu {:.2} la {:.3e} side {}", !(bodies[o as usize][3] > 0.0), f(4), -f(6), f(5), f(7), f(11), f(15), lam, a == shot_body);
                }
                let o = if a == shot_body { b } else { a };
                if is_static(o) {
                    shot_static += along;
                    n_ss += 1;
                } else {
                    shot_moving += along;
                    n_sm += 1;
                }
            } else if owners.contains(&a) && owners.contains(&b) && is_static(a) != is_static(b) {
                piece_static += along;
                n_ps += 1;
            }
        }
        rows = format!(", \"rows\": {{\"shot_static\": [{n_ss}, {shot_static:.4e}], \"shot_pieces\": [{n_sm}, {shot_moving:.4e}], \"pieces_static\": [{n_ps}, {piece_static:.4e}]}}");
    }
    // The moving chunks where they started: along the path from the shot's start, and off it.
    if frame <= 2 {
        let owner = w.fracture.chunk_bodies(gpu);
        let mut freed = Vec::new();
        for (k, &(s, c)) in w.chunk_of.iter().enumerate() {
            if bodies[owner[k] as usize][3] > 0.0 && owner[k] != w.shot_body(0) {
                let p = w.mirror.structures[s].chunks[c].center;
                let d = [p.x - shot.position[0], p.y - shot.position[1], p.z - shot.position[2]];
                let a = dot(d);
                let off = ((d[0] - a * u[0]).powi(2) + (d[1] - a * u[1]).powi(2) + (d[2] - a * u[2]).powi(2)).sqrt();
                if off < 0.6 {
                    freed.push(format!("[{a:.3}, {off:.3}]"));
                }
            }
        }
        rows += &format!(", \"freed_near_path\": [{}]", freed.join(", "));
    }
    let c = w.fracture.counters(gpu);
    if c.contact_strikes > 0 && w.tables.window.is_some() {
        // The strike window's head: its substep, first touch, end; its pieces and strikers.
        let head: Vec<[f32; 4]> = gpu.read_range(&w.fracture.window, 0, 2);
        if std::env::var("STRESS_BENCH_ROWS").is_ok() {
            let m: Vec<[f32; 4]> = gpu.read_range(&w.fracture.window, 2 + 4 * 128, 14);
            eprintln!("row f{frame} head {:?} striker from {:.4?} v {:.3?} to u {:.4?} v {:.3?}", head, &m[0][..3], &m[3][..3], &m[8][..3], &m[10][..3]);
            let p: Vec<[f32; 4]> = gpu.read_range(&w.fracture.window, 2 + 18 * 128, 16);
            if head[1][0].to_bits() < 20 {
                eprintln!("row f{frame} piece 0 (chunk {}, {} joints) at {:.4?} box {:.3?} u0 {:.4?} to u {:.4?} v {:.3?} w {:.3?} slack {:.4}", p[5][3].to_bits(), p[4][3].to_bits(), &p[0][..3], p[3], &p[14][..3], &p[6][..3], &p[8][..3], &p[9][..3], p[14][3]);
            }
        }
        rows += &format!(", \"window\": [{:.4e}, {:.4e}, {:.4e}, {}, {}, {}]", head[0][0], head[0][1], head[0][2], head[1][0].to_bits(), head[1][1].to_bits(), c.contact_breaks);
    }
    eprintln!(
        "{{\"trace\": {frame}, \"shot_v\": {:.4}, \"shot_x\": {:.4}, \"broken\": {}, \"pieces\": {count}, \"pieces_mass\": {mass:.3}, \"pieces_p\": {p:.3}, \"near_pieces\": {near_count}, \"near_mass\": {near_mass:.3}, \"near_p\": {near_p:.3}, \"static_impulse\": {:.3}, \"ke\": {ke:.1}, \"energy\": {energy:.1}{rows}}}",
        dot(sv), dot(sp), c.broken, last.map_or(0.0, |l| total - l)
    );
    total
}

fn run_fracture_gpu(gpu: &stress_gpu::gpu::Gpu, scene: &Scene, sampled: bool) -> Run {
    let profile = PROFILE.get().copied().unwrap_or(stress_ref::capability::Profile::Threshold);
    // A scene's loads and scheduled events (support or chunk removal) through the host's
    // events; a scene with neither makes the world without them, as before.
    let host = !(scene.loads.is_empty() && scene.events.is_empty());
    let shot = scene.impactors.first();
    let box_shot = shot.is_some_and(|i| matches!(i.shape, stress_ref::scene::ImpactorShape::Box { .. }));
    let (radius, mass) = shot.map_or((0.1, 1.0), |i| {
        let r = match i.shape {
            stress_ref::scene::ImpactorShape::Sphere { radius } => radius,
            stress_ref::scene::ImpactorShape::Box { half_extents } => half_extents.iter().copied().fold(f64::INFINITY, f64::min),
        };
        (r, i.mass)
    });
    let mut s = scene.clone();
    s.materials.entry("projectile".into()).or_insert_with(stress_ref::builders::elastic_steel);
    let options = *FRACTURE_OPTIONS.lock().unwrap();
    let mut w = stress_rubble::threshold::ThresholdWorld::with_options_host(gpu, &s, radius, mass, profile, options, host.then(Default::default)).unwrap_or_else(|e| panic!("fracture world: {e}"));
    if let Some(i) = shot {
        w.launch(gpu, i);
    }
    let mut events = host.then(|| stress_rubble::host_events::SceneEvents::new(&w).unwrap_or_else(|e| panic!("scene events: {e}")));
    if let Some(e) = events.as_mut() {
        e.start(gpu, &mut w).unwrap_or_else(|e| panic!("scene loads: {e}"));
    }
    // The lost-support record (`--set lost_supports`): each chunk's height after each frame,
    // read after the frame's time is taken.
    let heights = |w: &stress_rubble::threshold::ThresholdWorld, removed: &std::collections::HashSet<u32>| -> Vec<Option<f64>> {
        w.chunk_centres(gpu).iter().enumerate().map(|(k, c)| (!removed.contains(&(k as u32))).then_some(c.0[2])).collect()
    };
    let none = std::collections::HashSet::new();
    let mut sampler = sampled.then(|| {
        let mass = w.tables.chunks.iter().map(|c| c[0][3] as f64).collect();
        stress_rubble::lost_supports::Sampler::new(heights(&w, &none).iter().map(|h| h.unwrap_or(0.0)).collect(), mass)
    });
    let n = (scene.sim.duration / scene.sim.frame_dt).round() as usize;
    let mut frames = Vec::with_capacity(n);
    // STRESS_BENCH_TRACE=1: each frame's shot and pieces on stderr (a diagnostic read after
    // the frame, off by default: engine/stress-oracle/findings/strike-force-from-structure-response.md).
    let trace = std::env::var("STRESS_BENCH_TRACE").is_ok_and(|v| v == "1");
    let mut last_p: Option<f64> = None;
    for f in 0..n {
        // The host's events before the frame (outside its time: a removal's replacement loads
        // read the bonds back once).
        if let Some(e) = events.as_mut() {
            e.before_frame(gpu, &mut w, f).unwrap_or_else(|e| panic!("scene events: {e}"));
        }
        let t = Instant::now();
        w.step_frame(gpu).unwrap_or_else(|e| panic!("frame: {e}"));
        let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
        frames.push(t.elapsed().as_secs_f64() * 1e3);
        if trace {
            if let Some(i) = shot {
                last_p = Some(trace_frame(gpu, &w, i, f, last_p));
            }
        }
        if let Some(s) = sampler.as_mut() {
            let broken = w.fracture.counters(gpu).broken as f64 - w.fracture.host_counts(gpu).2 as f64;
            let removed = events.as_ref().map_or(&none, |e| e.removed());
            s.sample((f + 1) as f64 * scene.sim.frame_dt, broken, &heights(&w, removed));
        }
    }
    let c = w.fracture.counters(gpu);
    let bodies = w.fracture.chunk_bodies(gpu);
    let (parked, host_error, cut) = w.fracture.host_counts(gpu);
    let fragments = bodies.iter().collect::<std::collections::HashSet<_>>().len() as f64;
    let shot = w.shot_states(gpu).first().map(|(p, v, _)| (*p, *v));
    let (shot_p, shot_v) = (shot.map(|s| s.0), shot.map(|s| s.1));
    let ram = shot_v.map_or(0.0, |v| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt());
    // FNV-1a of the bonds' states and the chunks' bodies.
    let mut h: u64 = 0xcbf29ce484222325;
    for b in w.fracture.bonds_intact(gpu).iter().map(|&b| b as u32).chain(bodies.iter().copied()) {
        for x in b.to_le_bytes() {
            h = (h ^ x as u64).wrapping_mul(0x100000001b3);
        }
    }
    let wall = w.tables.chunk_body.first().map_or(0, |&b| b as usize);
    let record = w.fracture.strike_records(gpu).get(wall).copied().unwrap_or_default();
    let fracture = serde_json::json!({
        "profile": profile.name(), "options": format!("{options:?}"), "error": c.error, "pieces": c.pieces,
        "strikes": {"bounce": c.bounces, "crater": c.craters, "spall": c.spalls, "perforate": c.perforations},
        // What ran, read from the fracture and its counters: contacts taken as strikes inside a
        // step, and the joints they broke in it.
        "in_step": {"on": w.tables.contact_sweeps > 0, "window_substeps": w.tables.window.map_or(0, |t| t.steps), "strikes": c.contact_strikes, "joints": c.contact_breaks},
        "peak_utilization": c.peak_utilization,
        "last_strike": {"thickness": record.thickness, "ballistic_speed": record.ballistic_speed, "residual_speed": record.residual_speed, "outcome": record.outcome},
        "section_bending": std::env::var("STRESS_BLAST_SECTION_BENDING").is_ok_and(|v| v == "1"),
        // The shot as launched: a sphere of this radius and mass (a box impactor stands in
        // as the sphere of its smallest half extent).
        "shot": {"radius": radius, "mass": mass, "box_as_sphere": box_shot},
    });
    let mut fracture = fracture;
    if let Some(e) = &events {
        // The host's events: what the scheduler did, the chunks parked, the bonds the removals
        // cut (in the broken count, as the fracture counts them: `broken_bonds` below is
        // without them, as the reference counts its bonds), the error bits.
        fracture["host_events"] = serde_json::json!({"log": e.log, "parked": parked, "bonds_cut": cut, "error": host_error});
    }
    // Each scene chunk's body (the fracture world's chunks are the scene's, structure by
    // structure: `tables.chunk_count` of them), for the damage class.
    let mut fragment = Vec::with_capacity(scene.bodies.len());
    let mut k = 0usize;
    for b in &scene.bodies {
        fragment.push(bodies.get(k..k + b.chunks.len()).map(|f| f.iter().map(|&x| x as i64).collect::<Vec<_>>()).unwrap_or_default());
        k += b.chunks.len();
    }
    if let Some(e) = &events {
        // A removed chunk is no fragment (the reference's -1).
        let mut k = 0;
        for f in fragment.iter_mut() {
            for x in f.iter_mut() {
                if e.removed().contains(&(k as u32)) {
                    *x = -1;
                }
                k += 1;
            }
        }
    }
    let damage = if k == bodies.len() { stress_rubble::bench_sets::damage(scene, &fragment) } else { None };
    let lost = sampler.map(|s| s.finish(scene));
    Run { frames, waits: Vec::new(), ram, shot_v, shot_p, fragments, broken: c.broken as f64 - cut as f64, redone: 0, unverified: 0, profile: fracture, metrics: serde_json::Value::Null, digest: format!("{h:016x}"), damage, lost }
}

#[cfg(feature = "gpu")]
fn run_rubble_gpu(gpu: &stress_gpu::gpu::Gpu, scene: &Scene, two_devices: bool, no_redo: bool, islands: bool) -> Run {
    // STRESS_BENCH_WRITE_SCENE=path: the scene as run, as JSON (for `stress-ref run`).
    if let Ok(path) = std::env::var("STRESS_BENCH_WRITE_SCENE") {
        std::fs::write(&path, serde_json::to_string_pretty(scene).expect("scene JSON")).expect("scene file");
    }
    use stress_ref::math::Vec3;
    // One device for both (`rubble-gpu`), or rubble on its own device (`rubble-gpu-2dev`).
    let engine: Box<dyn stress_ref::engine::RigidEngine> = if two_devices {
        stress_rubble::RubbleEngine::boxed(Vec3::from_array(scene.gravity)).expect("rubble engine")
    } else {
        Box::new(stress_rubble::RubbleEngine::with_device_capacity(Vec3::from_array(scene.gravity), gpu.adapter_info.clone(), gpu.device.clone(), gpu.queue.clone(), stress_rubble::capacity_for(scene)).expect("rubble engine"))
    };
    // STRESS_RESIDENT=1: the resident quasi-static frame (engine and stress loads on the
    // GPU without read-backs; one device).
    let profile = PROFILE.get().copied();
    let mut w = if (std::env::var("STRESS_RESIDENT").is_ok_and(|v| v == "1") || profile.is_some_and(|p| p.resident())) && !two_devices {
        drop(engine);
        let mut e = stress_rubble::RubbleEngine::with_device_capacity(Vec3::from_array(scene.gravity), gpu.adapter_info.clone(), gpu.device.clone(), gpu.queue.clone(), stress_rubble::capacity_for(scene)).expect("rubble engine");
        if let Some(p) = profile {
            let (iterations, substeps) = p.engine_policy();
            e.set_policy(iterations, substeps);
        }
        stress_gpu::world::GpuWorld::with_resident_engine(gpu, scene, e).expect("GPU coupled world")
    } else {
        stress_gpu::world::GpuWorld::with_engine(gpu, scene, engine).expect("GPU coupled world")
    };
    // rubble's integrated pipeline: routing before the step, no frame rewind.
    w.redo_fractured_frames = !no_redo;
    // STRESS_BENCH_ORACLE_STEP=1: the oracle's own certified step instead of the GPU
    // world's sharper dashpot certificate (`own_dashpot_step`), for comparison.
    if std::env::var("STRESS_BENCH_ORACLE_STEP").is_ok_and(|v| v == "1") {
        w.own_dashpot_step = false;
    }
    w.set_impact_islands(islands);
    if let Some(p) = profile {
        w.apply_profile(p);
    }
    // STRESS_BENCH_STRICT_STEP=s: strict mode, fail when a structure's certified step is below s.
    if let Some(min) = std::env::var("STRESS_BENCH_STRICT_STEP").ok().and_then(|v| v.parse().ok()) {
        if let Err(e) = w.set_min_stress_step(min) {
            panic!("{e}");
        }
    }
    // STRESS_QS_UNCONVERGED=restore|keep|commit: what an unconverged static solve leaves
    // (Blast: commit). STRESS_QS_PASSES=n: the frame's cascade passes at most (Blast: 2).
    match std::env::var("STRESS_QS_UNCONVERGED").as_deref() {
        Ok("keep") => w.solver.mirror.config.static_unconverged = stress_ref::solver::UnconvergedSolve::KeepIterate,
        Ok("commit") => w.solver.mirror.config.static_unconverged = stress_ref::solver::UnconvergedSolve::CommitIterate,
        Ok("restore") | Err(_) => {}
        Ok(other) => panic!("STRESS_QS_UNCONVERGED={other}: restore, keep or commit"),
    }
    if let Some(n) = std::env::var("STRESS_QS_PASSES").ok().and_then(|v| v.parse().ok()) {
        w.solver.mirror.config.static_passes = Some(n);
    }
    // STRESS_QS_BUDGET=newton,cg: quasi-static solves within a budget after setup.
    if let Some((n, cg)) = std::env::var("STRESS_QS_BUDGET").ok().and_then(|v| v.split_once(',').and_then(|(a, b)| Some((a.parse().ok()?, b.parse().ok()?)))) {
        w.solver.mirror.config.static_budget = Some((n, cg));
    }
    // Quasi-static with impact islands: the tiered coupling (`--config tiered`).
    if islands && scene.sim.solve_mode == SolveMode::QuasiStatic {
        w.set_tiered(true).expect("tiered coupling");
        // STRESS_TIERED_BUDGET=newton,cg: the static solves' budget after setup.
        if let Some((n, cg)) = std::env::var("STRESS_TIERED_BUDGET").ok().and_then(|v| v.split_once(',').and_then(|(a, b)| Some((a.parse().ok()?, b.parse().ok()?)))) {
            w.solver.mirror.config.static_budget = Some((n, cg));
        }
    }
    let n = (scene.sim.duration / scene.sim.frame_dt).round() as usize;
    let mut frames = Vec::with_capacity(n);
    // Per frame: the time it waited on the GPU in reads (gpu.rs `WAIT_NS`).
    let mut waits = Vec::with_capacity(n);
    let trace = std::env::var("STRESS_BENCH_TRACE").is_ok();
    if trace {
        w.solver.sync(gpu);
        eprintln!("setup digest {}", digest(&w.solver.mirror, &w.solver.impactors));
        let mut r = stress_ref::solver::ReferenceSolver::new(scene);
        eprintln!("fresh digest {}", digest(&r, &[]));
        r.gravity_prestress();
        eprintln!("cpu prestress digest {}", digest(&r, &[]));
    }
    // STRESS_BENCH_FRAMES=1: each frame's profile deltas on stderr.
    let per_frame = std::env::var("STRESS_BENCH_FRAMES").is_ok();
    let suite = SUITE_SHOTS.lock().unwrap().get(&scene.name).cloned();
    let shots = match suite {
        Some(shots) => shots,
        None if scene.name.ends_with("_bombard") => bombard_shots(scene),
        None => Vec::new(),
    };
    if !shots.is_empty() {
        w.scene.materials.entry("projectile".into()).or_insert_with(stress_ref::builders::elastic_steel);
    }
    // STRESS_BENCH_VIDEO=out.mp4: the run rendered on the GPU (`stress_rubble::render`), one
    // video frame per simulated frame at 60 fps (real time), outside the timed frames.
    let mut video = std::env::var("STRESS_BENCH_VIDEO").ok().map(|out| BenchVideo::new(gpu, &w, std::path::Path::new(&out), &scene.name));
    for f in 0..n {
        for (_, desc) in shots.iter().filter(|(at, _)| *at == f) {
            let imp = stress_ref::world::Impactor::from_desc(desc, &w.scene);
            w.add_impactor(gpu, imp).expect("projectile");
        }
        let before = w.solver.profile.clone();
        let (splits, replans, tail) = (w.solver.host_splits, w.solver.replans, w.tail_seconds);
        let (prep, refresh, back, seg) = (w.prepare_seconds, w.refresh_seconds, w.write_back_seconds, w.segment_setup_seconds);
        let t = Instant::now();
        let w0 = stress_gpu::gpu::WAIT_NS.load(std::sync::atomic::Ordering::Relaxed);
        w.step_frame(gpu).expect("frame");
        frames.push(t.elapsed().as_secs_f64() * 1e3);
        waits.push((stress_gpu::gpu::WAIT_NS.load(std::sync::atomic::Ordering::Relaxed) - w0) as f64 * 1e-6);
        if let Some(v) = video.as_mut() {
            v.frame(gpu, &mut w, f, n);
        }
        if per_frame {
            let p = &w.solver.profile;
            let ms = |a: f64, b: f64| (a - b) * 1e3;
            eprintln!(
                "frame {f}: {:.1} ms; prepare {:.1}, refresh {:.1}, write-back {:.1}, segment setup {:.1}, tail {:.1}, gpu {:.1}, encode {:.1}, readback {:.1}, download {:.1}, split {:.1}, build {:.1}; {} substeps, {} batches ({} of {} rounds used), {} host splits, {} replans; clusters {} ({} in islands), ram {:.2} m/s",
                frames[f],
                ms(w.prepare_seconds, prep),
                ms(w.refresh_seconds, refresh),
                ms(w.write_back_seconds, back),
                ms(w.segment_setup_seconds, seg),
                ms(w.tail_seconds, tail),
                ms(p.gpu, before.gpu),
                ms(p.encode, before.encode),
                ms(p.readback, before.readback),
                ms(p.download, before.download),
                ms(p.split, before.split),
                ms(p.build, before.build),
                p.substeps - before.substeps,
                p.batches - before.batches,
                p.rounds_used - before.rounds_used,
                p.rounds_encoded - before.rounds_encoded,
                w.solver.host_splits - splits,
                w.solver.replans - replans,
                w.solver.mirror.clusters.len(),
                w.solver.mirror.clusters.iter().filter(|c| !c.driven).count(),
                w.solver.impactors.first().map_or(0.0, |i| i.velocity.norm())
            );
        }
        if trace {
            w.sync(gpu);
            eprintln!("frame {f} digest {}", digest(&w.solver.mirror, &w.solver.impactors));
        }
    }
    if let Some(v) = video.take() {
        v.finish();
    }
    w.sync(gpu);
    let o = w.observation();
    let ram = w.solver.impactors.first().map_or(0.0, |i| i.velocity.norm());
    let shot_v = w.solver.impactors.first().map(|i| i.velocity.to_array());
    let shot_p = w.solver.impactors.first().map(|i| i.pose.position.to_array());
    let p = &w.solver.profile;
    let profile = serde_json::json!({"build_s": p.build, "gpu_s": p.gpu, "readback_s": p.readback, "download_s": p.download, "split_s": p.split, "encode_s": p.encode,
        "batches": p.batches, "substeps": p.substeps, "resident_frames": w.resident_frames, "coupled_frames": w.coupled_frames, "quiet_clusters": w.solver.quiet_count(), "host_splits": w.solver.host_splits, "replans": w.solver.replans, "resumed_halts": w.solver.resumed_halts, "tail_s": w.tail_seconds, "segment_retries": w.segment_retries, "plan_check": format!("{:?}", w.solver.plan_check), "split_check": format!("{:?}", w.solver.split_check), "spawn_check": format!("{:?}", w.solver.spawn_check), "layout_check": format!("{:?}", w.solver.split_layout_check), "collider_check": format!("{:?}", w.solver.collider_check), "island_check": format!("{:?}", w.solver.island_check),
        "kernels": stress_gpu::solver::KERNEL_NAMES.iter().zip(p.kernels.iter().zip(p.kernel_dispatches.iter())).filter(|(_, (t, _))| **t > 0.0).map(|(n, (t, c))| serde_json::json!([n, t, c])).collect::<Vec<_>>()});
    let digest = digest(&w.solver.mirror, &w.solver.impactors);
    // STRESS_BENCH_DUMP=path: the end state (chunk displacements, cluster and impactor
    // positions) as JSON, for comparing runs beyond their digests.
    if let Ok(path) = std::env::var("STRESS_BENCH_DUMP") {
        let m = &w.solver.mirror;
        let u: Vec<[f64; 3]> = m.chunks.iter().flatten().map(|st| st.u.to_array()).collect();
        let clusters: Vec<[f64; 3]> = m.clusters.iter().map(|c| c.pose.position.to_array()).collect();
        let imps: Vec<[f64; 3]> = w.solver.impactors.iter().map(|i| i.pose.position.to_array()).collect();
        let th: Vec<[f64; 3]> = m.chunks.iter().flatten().map(|st| st.th.to_array()).collect();
        let v: Vec<[f64; 3]> = m.chunks.iter().flatten().map(|st| st.v.to_array()).collect();
        let wv: Vec<[f64; 3]> = m.chunks.iter().flatten().map(|st| st.w.to_array()).collect();
        let cv: Vec<[f64; 3]> = m.clusters.iter().map(|c| c.velocity.to_array()).collect();
        let cw: Vec<[f64; 3]> = m.clusters.iter().map(|c| c.angular_velocity.to_array()).collect();
        let cr: Vec<[f64; 3]> = m.clusters.iter().map(|c| [c.pose.rotation.x, c.pose.rotation.y, c.pose.rotation.z]).collect();
        let iv: Vec<[f64; 3]> = w.solver.impactors.iter().map(|i| i.velocity.to_array()).collect();
        let iw: Vec<[f64; 3]> = w.solver.impactors.iter().map(|i| i.angular_velocity.to_array()).collect();
        std::fs::write(path, serde_json::json!({"u": u, "th": th, "v": v, "w": wv, "clusters": clusters, "cluster_v": cv, "cluster_w": cw, "cluster_rot": cr, "impactors": imps, "imp_v": iv, "imp_w": iw}).to_string()).expect("dump");
    }
    let metrics = metrics(scene, &o);
    let damage = stress_rubble::bench_sets::oracle_fragments(scene, &o).and_then(|f| stress_rubble::bench_sets::damage(scene, &f));
    Run { frames, waits, ram, shot_v, shot_p, fragments: o.values["fragments"], broken: o.values["broken_bonds"], redone: w.redone_frames(), unverified: w.unverified_fractures, profile, metrics, digest, damage, lost: None }
}

pub fn main() {
    let mut solver = "rubble-gpu".to_string();
    let mut only: Option<String> = None;
    let mut seconds = 0.25;
    let mut repeats = 1usize;
    let mut nudge = false;
    let mut safety = 1.0f64;
    let mut set = "realtime".to_string();
    let mut pack_paths: Vec<std::path::PathBuf> = Vec::new();
    let mut config = "realtime".to_string();
    let mut overrides: Vec<(String, bool)> = Vec::new();
    let mut methods: Vec<(String, bool)> = Vec::new();
    #[cfg(feature = "gpu")]
    let mut section_bending: Option<bool> = None;
    let mut args = engine_gpu_wait::args().into_iter();
    while let Some(a) = args.next() {
        match a.as_str() {
            "--solver" => solver = args.next().expect("--solver NAME"),
            "--only" => only = args.next(),
            "--set" => set = args.next().expect("--set realtime|accuracy|towns|scale|packs|shots|standing|impacts"),
            "--config" => config = args.next().expect("--config LADDER-RUNG"),
            // A model feature on or off on top of the configuration (e.g. crushing=off).
            "--feature" => {
                let v = args.next().expect("--feature NAME=on|off");
                let (n, on) = v.split_once('=').expect("--feature NAME=on|off");
                overrides.push((n.to_string(), on == "on"));
            }
            // A method switch on top of the configuration (e.g. blast_stiffness=on).
            "--method" => {
                let v = args.next().expect("--method NAME=on|off");
                let (n, on) = v.split_once('=').expect("--method NAME=on|off");
                methods.push((n.to_string(), on == "on"));
            }
            "--authored" => AUTHORED.store(true, std::sync::atomic::Ordering::Relaxed),
            // The pack's fatal limits as strengths (Blast breaks there; `--authored` uses
            // the elastic ones).
            // The pack's node masses and mass-0 supports (Blast's inputs).
            "--pack-masses" => PACK_MASSES.store(true, std::sync::atomic::Ordering::Relaxed),
            "--authored-fatal" => {
                AUTHORED.store(true, std::sync::atomic::Ordering::Relaxed);
                AUTHORED_FATAL.store(true, std::sync::atomic::Ordering::Relaxed);
            }
            "--pack" => {
                pack_paths.push(args.next().expect("--pack PATH").into());
                set = "packs".into();
            }
            "--seconds" => seconds = args.next().and_then(|v| v.parse().ok()).expect("--seconds S"),
            "--safety" => safety = args.next().and_then(|v| v.parse().ok()).expect("--safety F"),
            "--repeats" => repeats = args.next().and_then(|v| v.parse().ok()).expect("--repeats N"),
            "--nudge" => nudge = true,
            // The fracture world's options (`--solver fracture-gpu`; FRACTURE_OPTIONS).
            #[cfg(feature = "gpu")]
            flag @ ("--contact-fracture" | "--strike" | "--strike-prediction" | "--impact-response" | "--toi-ccd" | "--crush") => {
                let v = args.next().unwrap_or_else(|| panic!("{flag} VALUE"));
                fracture_flag(flag, &v);
            }
            // `blast_gpu`'s section bending (a measurement; `threshold::blast_settings` reads
            // it when the world is made).
            #[cfg(feature = "gpu")]
            "--section-bending" => {
                let v = args.next().expect("--section-bending on|off");
                section_bending = Some(on_off("--section-bending", &v));
            }
            other => panic!("unknown argument {other}"),
        }
    }
    if let Some(p) = stress_ref::capability::Profile::parse(&config) {
        let _ = PROFILE.set(p);
    }
    #[cfg(feature = "gpu")]
    if let Some(on) = section_bending {
        assert!(solver == "fracture-gpu" && config == "blast_gpu", "--section-bending: --solver fracture-gpu --config blast_gpu only (it is that solver's setting)");
        // Set before any thread starts and before the world is made.
        std::env::set_var("STRESS_BLAST_SECTION_BENDING", if on { "1" } else { "0" });
    }
    #[cfg(feature = "gpu")]
    let gpu = (solver != "oracle").then(|| stress_gpu::gpu::Gpu::new().expect("GPU"));
    // What it ran on, in every line (`RUBBLE_GPU` refuses anything but what it names).
    let adapter = gpu.as_ref().map(|g| g.device_line());
    let named = |l: Vec<(&'static str, Scene)>| l.into_iter().map(|(n, s)| (n.to_string(), s)).collect::<Vec<_>>();
    let list = match set.as_str() {
        "accuracy" => named(accuracy(seconds)),
        "towns" => named(towns(seconds)),
        "scale" => named(scale(seconds)),
        "shots" => named(shots(seconds)),
        "standing" => named(stress_rubble::scenes::standing(seconds)),
        "impacts" => named(stress_rubble::scenes::impacts(seconds)),
        "holdouts" => named(stress_rubble::scenes::holdouts(seconds)),
        // Each scene at its own duration (`--seconds` does not apply).
        "lost_supports" => named(stress_rubble::lost_supports::lost_supports()),
        "packs" if !pack_paths.is_empty() => packs_at(&pack_paths, seconds),
        "packs" => packs(seconds),
        _ => named(regimes(seconds)),
    };
    for (name, scene) in list {
        if only.as_ref().is_some_and(|o| !o.split(',').any(|o| o == name)) {
            continue;
        }
        let (mut scene, islands) = prepare(scene, &config, &overrides, &methods);
        if safety != 1.0 {
            scene.sim.scale_safety(safety);
        }
        let _ = islands;
        let sampled = set == "lost_supports";
        let exact = scene.clone();
        for repeat in 0..repeats.max(1) {
            if nudge {
                let by = 1.0 + repeat as f64 * f64::from(f32::EPSILON);
                scene.gravity = exact.gravity.map(|x| x * by);
                for (i, from) in scene.impactors.iter_mut().zip(&exact.impactors) {
                    i.velocity = from.velocity.map(|x| x * by);
                }
            }
            // A run that panics (an engine failure) is reported as failed and the next
            // scene runs, so one failing rung still reports the others.
            let run = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| match solver.as_str() {
                "oracle" => {
                    let r = stress_rubble::bench_sets::run_oracle_sampled(&scene, sampled);
                    Run { frames: r.frames, waits: Vec::new(), ram: r.ram, shot_v: r.shot_v, shot_p: r.shot_p, fragments: r.fragments, broken: r.broken, redone: r.redone, unverified: 0, profile: serde_json::Value::Null, metrics: r.metrics, digest: r.digest, damage: r.damage, lost: r.lost }
                }
                #[cfg(feature = "gpu")]
                "rubble-gpu" => run_rubble_gpu(gpu.as_ref().unwrap(), &scene, false, true, islands),
                #[cfg(feature = "gpu")]
                "rubble-gpu-redo" => run_rubble_gpu(gpu.as_ref().unwrap(), &scene, false, false, islands),
                #[cfg(feature = "gpu")]
                "rubble-gpu-2dev" => run_rubble_gpu(gpu.as_ref().unwrap(), &scene, true, false, islands),
                #[cfg(feature = "gpu")]
                "fracture-gpu" => run_fracture_gpu(gpu.as_ref().unwrap(), &scene, sampled),
                other => panic!("unknown solver {other} (rubble-gpu needs --features gpu)"),
            }));
            let run = match run {
                Ok(run) => run,
                Err(e) => {
                    let why = e.downcast_ref::<String>().cloned().or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default();
                    println!("{}", serde_json::json!({"adapter": adapter, "solver": solver, "config": config, "regime": name, "repeat": repeat, "failed": why}));
                    continue;
                }
            };
            let mut line = serde_json::json!({"adapter": adapter, "nudge": nudge, "solver": solver, "config": config, "features": overrides.iter().map(|(n, on)| format!("{n}={}", if *on { "on" } else { "off" })).collect::<Vec<_>>(), "regime": name, "repeat": repeat, "seconds": seconds, "frame_dt": scene.sim.frame_dt,
                    "frame_ms": run.frames, "frame_wait_ms": run.waits, "engine_ms": stress_rubble::profile::take(), "ram": run.ram, "shot_v0": stress_rubble::bench_sets::shot_v0(&scene), "shot_v": run.shot_v, "shot_depth": run.shot_p.and_then(|p| stress_rubble::bench_sets::shot_depth(&scene, p)), "fragments": run.fragments, "broken_bonds": run.broken, "redone_frames": run.redone, "unverified_fractures": run.unverified, "profile": run.profile, "metrics": run.metrics, "damage": run.damage, "digest": run.digest});
            // The lost-support record only on its set's lines (every other line as before).
            if let Some(lost) = run.lost {
                line["lost"] = lost;
            }
            println!("{line}");
        }
    }
}
