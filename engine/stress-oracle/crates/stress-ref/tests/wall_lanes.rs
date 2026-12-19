//! Full-height B2 control. The wall is one continuous grid. Nothing in
//! its geometry, joints or material depends on the incident lane.
#[path = "wall_lanes/volume.rs"]
mod volume;
use serde_json::{json, Value};
use stress_ref::{
    builders::*,
    contact::OBox,
    material::Material,
    math::{Mat3, Vec3},
    scene::{GroundDesc, RebarSpec, Support},
    snapshot::{BondStatus, ChunkView},
    world::World,
};

// Both lanes swept against every chunk including the ram. The
// independent reader instead tests the entire swept volume at once.
fn sweep(chunks: &[ChunkView], x: f64) -> Vec<[usize; 2]> {
    let probe = OBox {
        center: Vec3::new(x, -0.4, 0.92),
        half: Vec3::new(0.3, 0.3, 0.9),
        rotation: Mat3::IDENTITY,
        hull: None,
        parts: None,
    };
    chunks
        .iter()
        .filter_map(|b| {
            let obstacle = OBox {
                center: Vec3::from_array(b.center),
                half: Vec3::from_array(b.half_extents),
                rotation: Mat3 { m: b.rotation },
                hull: None,
                parts: None,
            };
            probe
                .translation_interval(Vec3::Y * 0.8, &obstacle)
                .unwrap()
                .map(|_| [b.body, b.chunk])
        })
        .collect()
}

fn shot(lane: i32, speed: f64, braced: bool) -> Value {
    record(lane, speed, braced, None, false)
}

fn wall_scene(
    lane: i32,
    speed: f64,
    braced: bool,
    height: f64,
    lintel: bool,
) -> (stress_ref::scene::Scene, Vec<[usize; 2]>, f64) {
    let mut s = new_scene("wall lanes", "connected two-bay concrete wall");
    s.sim.frame_dt = 0.001;
    s.materials.insert("wall".into(), oracle_concrete(None));
    s.materials.insert("steel".into(), elastic_steel());
    s.ground = Some(GroundDesc {
        height: 0.,
        friction: 0.6,
        material: "wall".into(),
    });
    let mut chunks = grid(
        Vec3::new(-1.2, -0.1, -height),
        [6, 1, 7],
        Vec3::new(0.4, 0.2, height),
        "wall",
    );
    for c in &mut chunks[..6] {
        c.support = Support::Fixed;
    }
    if braced {
        // Fixed jambs outside the test width. No interior seam.
        for x in [-1.4, 1.4] {
            for z in 0..6 {
                let mut block = chunk(
                    Vec3::new(x, 0., height * (0.5 + z as f64)),
                    Vec3::new(0.2, 0.1, height / 2.),
                    "wall",
                );
                block.support = Support::Fixed;
                chunks.push(block);
            }
        }
    }
    let mut bonds = auto_bonds(&chunks, |_, _| "wall".into());
    assert_eq!(bonds.len(), if braced { 93 } else { 71 });
    // Four 20 mm bars run horizontally through the entire top course,
    // including the joints at both jambs. The remaining concrete, base,
    // exposed block faces, contact laws and ram are identical. Modelled as
    // finite joint ties, not extra mass or a constraint on the blocks.
    let mut ties = Vec::new();
    if lintel {
        assert!(braced);
        s.materials.insert("bar".into(), Material::steel());
        for b in &mut bonds {
            if b.normal[0].abs() > 0.99 && b.centroid[2] > 5. * height {
                b.rebar = Some(RebarSpec {
                    material: "bar".into(),
                    area: 4. * std::f64::consts::PI * 0.01_f64.powi(2),
                });
                ties.push([b.a, b.b]);
            }
        }
        assert_eq!(ties.len(), 7);
    }
    s.bodies.push(body("wall", chunks, bonds));
    // Match the reference wall benchmark's one-tonne ram. A full
    // 0.4 m deep solid steel block is over six tonnes on just one lane.
    let hx = if lane == 0 { 1.16 } else { 0.48 };
    let hy = if lane == 0 {
        0.2
    } else {
        1000. / (8. * hx * s.materials["steel"].density)
    };
    let tool = chunk(
        Vec3::new(0.6 * lane as f64, -0.101 - hy, 1.2),
        Vec3::new(hx, hy, 1.0),
        "steel",
    );
    let mut source = body("ram", vec![tool], vec![]);
    source.linear_velocity = [0., speed, 0.];
    s.bodies.push(source);
    assert_eq!(s.materials["wall"].density, 2400.);
    assert_eq!(s.materials["steel"].density, 7850.);
    (s, ties, hy)
}

fn record(lane: i32, speed: f64, braced: bool, course: Option<f64>, lintel: bool) -> Value {
    record_to(
        lane,
        speed,
        braced,
        course,
        lintel,
        if course.is_some() { 3000 } else { 400 },
    )
}

fn record_to(
    lane: i32,
    speed: f64,
    braced: bool,
    course: Option<f64>,
    lintel: bool,
    end_ms: usize,
) -> Value {
    let walk = course.is_some();
    let height = course.unwrap_or(0.4);
    let (s, ties, hy) = wall_scene(lane, speed, braced, height, lintel);
    let mut w = World::new(&s);
    let mut frames = vec![];
    let mut previous = Vec::<ChunkView>::new();
    let started = std::time::Instant::now();
    for step in 0..=end_ms {
        if step > 0 {
            w.step_frame();
        }
        if walk && step > 0 && (step % 400 == 0 || step == 3000) {
            println!(
                "lane {lane}, course {height} m, lintel {lintel}, {step} ms simulated in {:.1} s",
                started.elapsed().as_secs_f64()
            );
        }
        let start = if step <= 800 { 400 } else { 2600 };
        if (step <= 400 && step % 5 != 0) || (step > 800 && step < 2600 && step % 50 != 0) {
            continue;
        }
        let snap = w.snapshot();
        assert_eq!(snap.chunks.len(), if braced { 55 } else { 43 });
        assert_eq!(snap.bonds.len(), if braced { 93 } else { 71 });
        assert!(snap.energy.mechanical.is_finite());
        if step == 0 || speed == 0.1 || (step as f64) * 0.001 * speed < 0.001 {
            assert!(snap.bonds.iter().all(|b| b.status != BondStatus::Broken));
        }
        let chunks: Vec<_> = snap
            .chunks
            .iter()
            .map(|c| {
                json!({"id":[c.body,c.chunk], "center":c.center, "rotation":c.rotation,
                   "half":c.half_extents, "anchored":c.anchored})
            })
            .collect();
        let breaks: Vec<_> = snap
            .bonds
            .iter()
            .filter(|b| b.status == BondStatus::Broken)
            .map(|b| [b.a, b.b])
            .collect();
        let hits = [-0.6, 0.6].map(|x| sweep(&snap.chunks, x));
        if speed == 0.1 || step == 0 {
            assert!(hits.iter().all(|lane| lane.iter().any(|id| id[0] == 0)));
        }
        let transit = if walk && step > start {
            let probe = OBox {
                center: Vec3::new(
                    0.6 * lane as f64,
                    -0.4 + 0.002 * (step - start - 1) as f64,
                    0.92,
                ),
                half: Vec3::new(0.3, 0.3, 0.9),
                rotation: Mat3::IDENTITY,
                hull: None,
                parts: None,
            };
            let as_box = |b: &ChunkView| OBox {
                center: Vec3::from_array(b.center),
                half: Vec3::from_array(b.half_extents),
                rotation: Mat3 { m: b.rotation },
                hull: None,
                parts: None,
            };
            let mut uncertain = vec![];
            assert_eq!(previous.len(), snap.chunks.len());
            for (a, b) in previous.iter().zip(&snap.chunks) {
                assert_eq!((a.body, a.chunk), (b.body, b.chunk));
                if !probe
                    .clear_during_motion(Vec3::Y * 0.002, &as_box(a), &as_box(b))
                    .unwrap()
                {
                    uncertain.push([a.body, a.chunk]);
                }
            }
            Some(uncertain)
        } else {
            None
        };
        if walk && step >= start {
            previous = snap.chunks.clone();
        }
        frames.push(
            json!({"step":step,"boxes":chunks,"breaks":breaks,"energy":snap.energy,"hits":hits,"transit":transit}),
        );
        if step == 0 {
            let ram = snap.chunks.iter().find(|c| c.body == 1).unwrap();
            assert_eq!(ram.velocity, [0., speed, 0.]);
        }
        if step == 400 {
            let r = snap.chunks.iter().find(|c| c.body == 1).unwrap();
            if speed == 0.1 {
                assert!(r.center[1] < -0.101 - hy && r.velocity[1] <= 0.);
            } else {
                assert!(!breaks.is_empty());
            }
            println!(
                "Contact dissipation {} J · bonds {} J",
                snap.energy.contact_dissipation, snap.energy.bond_dissipation
            );
            println!(
                "lane {lane} speed {speed} ram {:?}, anchored {}, breaks {}",
                r.center,
                snap.chunks
                    .iter()
                    .filter(|c| c.anchored && (6..42).contains(&c.chunk))
                    .count(),
                breaks.len()
            );
        }
    }
    json!({"ties":ties,"height":height,"braced":braced,"lane":lane,"speed":speed,"frames":frames})
}

#[test]
fn wall_lanes() {
    let mut shots: Vec<_> = [(-1, 0.1), (1, 0.1), (-1, 12.), (1, 12.), (0, 12.)]
        .into_iter()
        .map(|(l, v)| shot(l, v, true))
        .collect();
    // The unbraced cantilever can lose support even when the other
    // lane still looks upright. Preserve this counterexample.
    shots.push(shot(-1, 12., false));
    // Retain the obstructed strike. Test four times its kinetic energy
    // on the identical wall and tool in both lanes.
    for lane in [-1, 1] {
        shots.push(shot(lane, 24., true));
    }
    if let Some(dir) = std::env::var_os("RUBBLE_LAB_OUT") {
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            std::path::Path::new(&dir).join("lanes.json"),
            json!(shots).to_string(),
        )
        .unwrap();
    }
}

#[test]
#[ignore = "long B2 passage trial, run with tools/acceptance/roadmap.py B2"]
fn walk_through_breach() {
    let runs = std::thread::scope(|scope| {
        // Keep the original two plain walls, including the failed routes.
        // At 440 mm the ram just misses the top row. At 460 mm its top
        // clears the bottom of the lintel by 100 mm. Only the joints
        // across that row change in the reinforced wall.
        let jobs = [(0.4, false), (0.44, false), (0.44, true), (0.46, true)]
            .into_iter()
            .flat_map(|(h, lintel)| {
                [-1, 1].map(|l| scope.spawn(move || record(l, 24., true, Some(h), lintel)))
            })
            .collect::<Vec<_>>();
        jobs.into_iter()
            .map(|job| job.join().unwrap())
            .collect::<Vec<_>>()
    });
    if let Some(dir) = std::env::var_os("RUBBLE_LAB_OUT") {
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            std::path::Path::new(&dir).join("walk.json"),
            serde_json::to_vec(&runs).unwrap(),
        )
        .unwrap();
    }
    for r in runs {
        let steps: Vec<_> = r["frames"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|f| !f["transit"].is_null())
            .collect();
        assert_eq!(steps.len(), 800);
        let missed = steps
            .iter()
            .filter(|f| !f["transit"].as_array().unwrap().is_empty())
            .count();
        println!(
            "lane {} course {} ties {} uncertain {missed}",
            r["lane"],
            r["height"],
            r["ties"].as_array().unwrap().len()
        );
        // A nonempty list is a conservative query result. The roadmap
        // reader also tests each player pose to distinguish actual blockage
        // from rotational uncertainty. Keep every run for the comparison.
        if r["height"] == 0.4 {
            assert_eq!(missed, 0, "reference crossing");
        }
    }
}

/// Record the held-out geometry alone. A complete trace does not
/// imply route clearance or separated debris. Grade with debris.py.
#[test]
#[ignore = "long diagnostic for compressed joints after wall failure"]
fn loaded_lintel_trace() {
    lintel_trace(-1, "lintel.json");
}

/// Run only this mirror when the left trace is already available. A
/// `loaded_lintel_` filter with two test threads records both lanes.
#[test]
#[ignore = "long diagnostic for compressed joints after wall failure"]
fn loaded_lintel_mirror() {
    lintel_trace(1, "lintel-right.json");
}

fn lintel_trace(lane: i32, name: &str) {
    let dir =
        std::path::PathBuf::from(std::env::var_os("RUBBLE_LAB_OUT").expect("output directory"));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(name);
    assert!(!path.exists(), "existing trace at {}", path.display());
    let shot = record(lane, 24., true, Some(0.46), true);
    let file = std::fs::File::create_new(path).unwrap();
    serde_json::to_writer(file, &shot).unwrap();
    volume::report(&shot);
}

/// Read saved traces without re-running either expensive shot.
#[test]
#[ignore = "set RUBBLE_LAB_OUT to the directory containing at least one lintel trace"]
fn measure_recorded_lintel() {
    let dir =
        std::path::PathBuf::from(std::env::var_os("RUBBLE_LAB_OUT").expect("output directory"));
    let mut found = false;
    for name in ["lintel.json", "lintel-right.json"] {
        let path = dir.join(name);
        if path.exists() {
            let data = std::fs::read(path).unwrap();
            volume::report(&serde_json::from_slice(&data).unwrap());
            found = true;
        }
    }
    assert!(found, "missing traces at {}", dir.display());
}

/// The first crossing alone cannot qualify either the repeat crossing
/// or long-term settlement. Preserve distinct filenames for this prefix.
/// Use STRESS_METHODS=finite_volume_crush and RUBBLE_LAB_OUT=<new dir>.
#[test]
#[ignore = "diagnose the first crossing on the held-out wall"]
fn first_bearing_left() {
    first_bearing(-1, "first-left.json");
}
#[test]
#[ignore = "mirror of first_bearing_left"]
fn first_bearing_right() {
    first_bearing(1, "first-right.json");
}

fn first_bearing(lane: i32, name: &str) {
    let dir =
        std::path::PathBuf::from(std::env::var_os("RUBBLE_LAB_OUT").expect("output directory"));
    std::fs::create_dir_all(&dir).unwrap();
    let shot = record_to(lane, 24., true, Some(0.46), true, 800);
    let file = std::fs::File::create_new(dir.join(name)).unwrap();
    serde_json::to_writer(file, &shot).unwrap();
}

#[test]
#[ignore = "full-size impact through first 100 ms, use --release"]
fn loaded_bearing_early() {
    check_bearing(
        &["finite_surface_crush", "finite_volume_crush"],
        false,
        false,
    );
}

#[test]
#[ignore = "spatial pressure on both full-height wall lanes, use --release"]
fn spatial_bearing_early() {
    check_bearing(&["spatial_bearing"], false, false);
}

#[test]
#[ignore = "candidate must exercise the same loaded joint as the control"]
fn bearing_onset_early() {
    check_bearing(&["spatial_bearing"], true, false);
}

#[test]
#[ignore = "same held-out joint with renewed contact on the damaged material"]
fn bearing_memory_early() {
    check_bearing(&["spatial_bearing"], true, true);
}

fn check_bearing(methods: &[&str], onset: bool, memory: bool) {
    for lane in [-1, 1] {
        // The prior contact law is diagnostic. Never require it to stay wrong.
        for &method in methods {
            let (mut scene, _, _) = wall_scene(lane, 24., true, 0.46, true);
            scene.sim.methods = stress_ref::scene::Methods::proven();
            scene.sim.methods.set(method, true).unwrap();
            scene.sim.methods.bearing_onset = onset;
            scene.sim.methods.bearing_memory = memory;
            let mut w = World::new(&scene);
            let mut worst = f64::NEG_INFINITY;
            let mut loaded = 0;
            for ms in 1..=100 {
                w.step_frame();
                if ms <= 80 {
                    continue;
                }
                let (minimum, depth) =
                    volume::bearing(&w, &w.snapshot(), lane, method == "spatial_bearing");
                assert!(minimum.is_finite() && w.contact.stored.is_finite());
                // Stored work elsewhere in the wall cannot pay for this joint.
                let lower = if lane < 0 { 21 } else { 20 };
                let energy = w.bearing_energy(0, lower, lower + 6).unwrap_or(0.);
                assert!(energy.is_finite() && energy >= 0. && energy <= w.contact.stored);
                worst = worst.max(minimum - energy);
                if minimum > 0. {
                    loaded += 1;
                }
                if ms == 100 {
                    println!(
                        "{method} lane {lane} · closure at least {depth:.5} mm · joint storage {:.6} J · \
                         maximum deficit {:.6} J · {loaded} samples beyond stroke",
                        energy, worst.max(0.)
                    );
                }
            }
            if matches!(method, "finite_volume_crush" | "spatial_bearing") {
                assert!(
                    worst <= 0.,
                    "joint exceeds available contact energy by {worst} J"
                );
                assert!(loaded > 0, "the shot must exercise bulk bearing");
            }
        }
    }
}

/// Re-read either fresh prefixes or the same window in archived 3 s runs.
#[test]
#[ignore = "set RUBBLE_LAB_OUT to a directory with left and right traces"]
fn measure_first_crossings() {
    let dir =
        std::path::PathBuf::from(std::env::var_os("RUBBLE_LAB_OUT").expect("output directory"));
    for (lane, short, long) in [
        (-1, "first-left.json", "lintel.json"),
        (1, "first-right.json", "lintel-right.json"),
    ] {
        let path = if dir.join(short).exists() {
            dir.join(short)
        } else {
            dir.join(long)
        };
        println!("Reading {}", path.display());
        let shot: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        assert_eq!(shot["lane"], lane);
        assert_eq!(shot["speed"], 24.);
        assert_eq!(shot["height"], 0.46);
        assert_eq!(shot["ties"].as_array().unwrap().len(), 7);
        let i = usize::from(lane > 0);
        let window = shot["frames"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|f| (400..=800).contains(&f["step"].as_u64().unwrap()));
        let mut samples = 0;
        for frame in window {
            assert_eq!(frame["step"], 400 + samples);
            assert_eq!(frame["boxes"].as_array().unwrap().len(), 55);
            assert!(frame["hits"][i].as_array().unwrap().is_empty());
            assert!(!frame["hits"][1 - i].as_array().unwrap().is_empty());
            if samples > 0 {
                assert_eq!(frame["transit"], json!([]));
            }
            for k in 36..42 {
                assert_eq!(frame["boxes"][k]["id"], json!([0, k]));
                assert_eq!(frame["boxes"][k]["anchored"], true);
            }
            if samples == 400 {
                let a = 21 - i;
                let depth = volume::course_closure_mm(frame, a);
                let lost = frame["energy"]["contact_dissipation"].as_f64().unwrap();
                println!("lane {lane} · {a}/{} · 800 ms closure {depth:.6} mm · contact dissipation {lost:.3} J",a+6);
            }
            samples += 1;
        }
        assert_eq!(samples, 401);
    }
}

// A 5 ms sample skips several rounds of joint failure. Inspect the two
// launches at the actual frame rate before investigating late obstructions.
// Report the first divergence without requiring a chaotic debris path to
// remain identical, or baking the current asymmetry into a regression.
#[test]
#[ignore = "short spatial-bearing diagnostic for B2-4"]
fn mirrored_release() {
    use std::collections::BTreeSet;
    let reflected = |i: usize| match i {
        0..=41 => i / 6 * 6 + 5 - i % 6,
        42..=47 => i + 6,
        48..=53 => i - 6,
        _ => panic!("unexpected wall chunk {i}"),
    };
    let [mut left, mut right] = [-1, 1].map(|side| {
        let (mut scene, _, _) = wall_scene(side, 24., true, 0.46, true);
        scene.sim.methods = stress_ref::scene::Methods::proven();
        scene.sim.methods.set("spatial_bearing", true).unwrap();
        scene.sim.methods.bearing_onset = stress_ref::scene::Methods::default().bearing_onset;
        World::new(&scene)
    });
    for ms in 0..=10 {
        if ms > 0 {
            left.step_frame();
            right.step_frame();
        }
        let (a, b) = (left.snapshot(), right.snapshot());
        assert_eq!((a.chunks.len(), b.chunks.len()), (55, 55));
        let mut worst = (-1_f64, 0, 0);
        for l in &a.chunks {
            let j = if l.body == 0 {
                reflected(l.chunk)
            } else {
                l.chunk
            };
            let r = b
                .chunks
                .iter()
                .find(|r| (r.body, r.chunk) == (l.body, j))
                .unwrap();
            let [x, y, z] = r.center;
            let delta = (Vec3::from_array(l.center) - Vec3::new(-x, y, z)).norm();
            assert!(delta.is_finite());
            if delta > worst.0 {
                worst = (delta, l.body, l.chunk);
            }
            if ms == 0 {
                assert_eq!(l.half_extents, r.half_extents);
                assert_eq!(l.anchored, r.anchored);
                assert!(delta < 1e-12);
            }
        }
        let [lhs, rhs] = [(&a, false), (&b, true)].map(|(state, flip)| {
            let mut all = BTreeSet::new();
            let mut broken = BTreeSet::new();
            for bond in &state.bonds {
                let mut key = [bond.a, bond.b];
                if flip {
                    key = key.map(reflected);
                }
                key.sort();
                assert!(all.insert(key));
                if bond.status == BondStatus::Broken {
                    broken.insert(key);
                }
            }
            (all, broken)
        });
        assert_eq!(lhs.0, rhs.0);
        assert_eq!(lhs.0.len(), 93);
        println!(
            "{ms} ms · max centre difference {:.3e} m at {}.{} · broken {} / {} · only left {:?} · only right {:?}",
            worst.0, worst.1, worst.2, lhs.1.len(), rhs.1.len(), &lhs.1 - &rhs.1, &rhs.1 - &lhs.1
        );
    }
}

/// The named joint in bearing_onset_early can unload as debris shifts.
/// Keep that original control. Also scan *all* detached regular block
/// pairs with an original bed or head joint. Demand storage in the
/// same pair, on both sides of the wall, including the late window.
/// A missing bearing cannot pay for a positive geometric lower bound.
#[test]
#[ignore = "all released bearings, both 2.76 m lanes"]
fn released_bearings() {
    audit_bearings(false)
}

#[test]
#[ignore = "all released bearings with same-face memory"]
fn reseating_bearings() {
    audit_bearings(true)
}

fn audit_bearings(memory: bool) {
    for lane in [-1, 1] {
        let (mut scene, _, _) = wall_scene(lane, 24., true, 0.46, true);
        scene.sim.methods = stress_ref::scene::Methods::proven();
        scene.sim.methods.set("spatial_bearing", true).unwrap();
        scene.sim.methods.bearing_onset = true;
        scene.sim.methods.bearing_memory = memory;
        let mut w = World::new(&scene);
        let mut load = std::collections::BTreeMap::new();
        let mut late = 0;
        let mut total = 0;
        let mut fresh = 0;
        for ms in 1..=100 {
            w.step_frame();
            let mut required = 0.;
            let s = w.snapshot();
            let loose = |k: usize| {
                !s.chunks[k].anchored
                    && s.chunks
                        .iter()
                        .filter(|p| p.body == 0 && p.cluster == s.chunks[k].cluster)
                        .count()
                        == 1
            };
            for j in &s.bonds {
                let (a, b) = (j.a.min(j.b), j.a.max(j.b));
                if j.status != BondStatus::Broken || a < 6 || b >= 42 || !loose(a) || !loose(b) {
                    continue;
                }
                let Some((bound, mm)) = volume::joint(&w, &s, a, b, true) else {
                    continue;
                };
                let e = w.pair_normal_energy(0, a, b).unwrap_or(0.);
                assert!(
                    bound.is_finite() && e.is_finite() && e >= bound && e <= w.contact.stored,
                    "lane {lane} {a}-{b} at {ms} ms: {mm:.5} mm, {e:.8} J vs {bound:.8} J required"
                );
                if bound > 0. {
                    required += bound;
                    total += 1;
                    fresh += usize::from(w.bearing_energy(0, a, b).is_none());
                    if ms > 80 {
                        late += 1;
                    }
                    *load.entry((a, b)).or_insert(0_usize) += 1;
                }
            }
            // A shared total repeated for each pair cannot pay several bills.
            assert!(
                required <= w.contact.stored,
                "lane {lane} at {ms} ms requires {required:.8} J"
            );
        }
        println!("lane {lane} · {total} loaded pair samples, {fresh} without split history, {late} at 81–100 ms · {load:?}");
        assert!(
            late > 0 && late < total,
            "both windows must exercise bearing"
        );
    }
}

/// Angular impulse about the ram centre. Gravity adds no pitch moment.
/// The force ledger and the observed twist are independent check paths.
#[test]
#[ignore = "both 2.76 m impact lanes through crossing start"]
fn ram_pitch_impulse() {
    use stress_ref::world::LearnedFrameBins;
    for lane in [-1, 1] {
        let (mut s, _, hy) = wall_scene(lane, 24., true, 0.46, true);
        s.sim.methods = stress_ref::scene::Methods::proven();
        s.sim.methods.spatial_bearing = true;
        s.sim.methods.bearing_onset = true;
        let mut w = World::new(&s);
        let mut bins = LearnedFrameBins::new(&w.solver, 1, 0., 0.4);
        bins.layer_pairs = Some(Vec::new());
        w.learned_bins = Some(bins);
        let mut rows = [0_f64; 8];
        for step in 1..=400 {
            w.step_frame();
            let bins = w.learned_bins.as_mut().unwrap();
            for ([(body, i), partner], j) in bins.layer_pairs.as_mut().unwrap().drain(..) {
                if partner == (1, 0) {
                    assert_eq!(body, 0);
                    rows[(i / 6).min(7)] += j.y;
                }
            }
            let (v, spin) = w.solver.chunk_velocity(1, 0);
            let q = Mat3 {
                m: w.snapshot().chunks.last().unwrap().rotation,
            };
            let omega = q.transpose() * spin;
            let local = Vec3::new(
                (1. + hy * hy) * omega.x,
                (1. + 0.48 * 0.48) * omega.y,
                (hy * hy + 0.48 * 0.48) * omega.z,
            ) * (1000. / 3.);
            let bins = w.learned_bins.as_ref().unwrap();
            let j = bins.impulse_force[0][1][0].y;
            let torque = bins.impulse_torque[0][1][0];
            let error = (q * local - torque).norm();
            if step <= 10 || step % 25 == 0 {
                println!("{lane} {step} ms · J={j:.4} Ns, pitch={:.6} Nms, ωx={:.6}, equivalent offset {:.4} mm, error {error:e}",torque.x,spin.x,-1000.*torque.x/j);
            }
            assert!((1000. * (v.y - 24.) - j).abs() < 1e-7 && error < 1e-7);
        }
        let bins = w.learned_bins.as_ref().unwrap();
        println!("reaction by course + jambs, Ns: {rows:?}");
        assert!(rows[1..6].iter().all(|x| *x > 0.) && bins.impulse_force[0][1][0].y < 0.);
    }
}
