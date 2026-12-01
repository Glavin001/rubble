//! The generated sedan head on into itself on the CPU reference (`continuous_backs_apart`'s
//! crash), with and without the rigger's detach conditions (`RIG_TRI_DETACH=0`), stepped in
//! lockstep: when the two runs first differ, and when a detach condition first killed a
//! triangle (`docs/measurements/ghost-triangles.md`). Then each run's centres and separating
//! speed after the reverse, the broken beams, the dead triangles and the longest live edge.
//!
//! ```bash
//! cargo run --profile fast -p engine-softbody-lab --example ghost_headon -- [KMH] [CRASH_S] [REVERSE_S] [OFFSET_M]
//! ```
use engine_softbody::explicit_beams::ExplicitBeams;
use engine_softbody::explicit_contact::ExplicitBeamsWorld;
use engine_softbody::explicit_drive::DriveInput;
use engine_softbody_authoring::authoring::rig;
use engine_softbody_authoring::vehicle_compare::settings;
use glam::Vec3;

fn world(detach: bool, kmh: f32, offset: f32) -> ExplicitBeamsWorld {
    // (The rigger reads RIG_TRI_DETACH as it writes the files.)
    if detach {
        std::env::remove_var("RIG_TRI_DETACH");
    } else {
        std::env::set_var("RIG_TRI_DETACH", "0");
    }
    let built = rig::rig_vehicle("sedan", None, None).expect("the generated sedan");
    let files = rig::mod_files(&built);
    let refs: Vec<(String, String)> = files
        .iter()
        .filter(|(p, _)| p.ends_with(".jbeam"))
        .map(|(p, b)| (p.clone(), String::from_utf8_lossy(b).into_owned()))
        .collect();
    let pc = files
        .iter()
        .find(|(p, _)| p.ends_with(".pc"))
        .map(|(_, b)| String::from_utf8_lossy(b).into_owned());
    let r: Vec<(&str, &str)> = refs.iter().map(|(a, b)| (a.as_str(), b.as_str())).collect();
    let d = engine_softbody::jbeam::load_jbeam(&r, pc.as_deref()).expect("the sedan's jbeam");
    let zmax = d
        .nodes
        .iter()
        .map(|n| n.position[2])
        .fold(f32::MIN, f32::max);
    let mut tb = d.clone();
    for n in &mut tb.nodes {
        n.position = [-n.position[0], n.position[1], -n.position[2]];
    }
    let spawn = |desc: &engine_softbody::desc::SoftVehicleDesc, at: Vec3, vel: Vec3| {
        let lift = 0.02
            - desc
                .nodes
                .iter()
                .map(|n| n.position[1])
                .fold(f32::MAX, f32::min);
        let (mut s, _) =
            ExplicitBeams::from_desc_jbeam_raycast(desc, at + Vec3::Y * lift, vel, settings())
                .expect("spawn");
        s.surface_contact = true;
        s.edge_contact = true;
        s
    };
    let v = kmh / 3.6;
    let sa = spawn(&d, Vec3::new(0.0, 0.0, -0.025 - zmax), Vec3::Z * v);
    let sb = spawn(&tb, Vec3::new(offset, 0.0, 0.025 + zmax), -Vec3::Z * v);
    let mut w = ExplicitBeamsWorld::new(vec![sa, sb]);
    // (`GHOST_CONTINUOUS=1`: continuous contact as `continuous_backs_apart`, with its
    // `DAT_RESPONSE` from the environment.)
    if std::env::var("GHOST_CONTINUOUS").is_ok() {
        w.continuous = Some(engine_softbody::explicit_contact::Dat::new(0.08, 0.85));
    }
    w
}

/// Beam `j` is a detach watcher (§18.5: zero force, on one node).
fn watcher(s: &ExplicitBeams, j: u32) -> bool {
    let b = &s.beams[j as usize];
    b.k == 0.0 && b.a == b.b
}

fn hash(w: &ExplicitBeamsWorld) -> u64 {
    w.vehicles
        .iter()
        .flat_map(|s| s.nodes.iter())
        .fold(0u64, |h, n| {
            h.rotate_left(7)
                ^ u64::from(n.pos.x.to_bits())
                ^ u64::from(n.pos.y.to_bits()).rotate_left(21)
                ^ u64::from(n.vel.z.to_bits()).rotate_left(42)
        })
}

fn report(label: &str, w: &ExplicitBeamsWorld) {
    let com = |s: &ExplicitBeams| {
        let m: f32 = s.nodes.iter().map(|n| n.mass).sum();
        (
            s.origin + s.nodes.iter().map(|n| n.pos * n.mass).sum::<Vec3>() / m,
            s.nodes.iter().map(|n| n.vel * n.mass).sum::<Vec3>() / m,
        )
    };
    let ((ca, va), (cb, vb)) = (com(&w.vehicles[0]), com(&w.vehicles[1]));
    let d = cb - ca;
    let sep = (vb - va).dot(d.normalize_or_zero());
    let mut longest = 0.0f32;
    let (mut dead, mut broken) = (0, 0);
    for s in &w.vehicles {
        broken += s.beams.iter().filter(|b| b.broken).count();
        for (t, tri) in s.triangles.iter().enumerate() {
            if s.tri_dead.get(t).copied().unwrap_or(false) {
                dead += 1;
                continue;
            }
            let q = tri.nodes.map(|i| s.nodes[i as usize].pos);
            longest = longest.max(
                (q[0] - q[1])
                    .length()
                    .max((q[1] - q[2]).length())
                    .max((q[2] - q[0]).length()),
            );
        }
    }
    println!(
        "| {label} | centres {:.2} m apart, separating at {sep:.2} m/s | broken beams {broken} | dead triangles {dead} | longest live edge {longest:.2} m |",
        d.length()
    );
}

fn main() {
    let a: Vec<f32> = std::env::args()
        .skip(1)
        .filter_map(|x| x.parse().ok())
        .collect();
    let (kmh, crash, reverse, offset) = (
        a.first().copied().unwrap_or(100.0),
        a.get(1).copied().unwrap_or(0.6),
        a.get(2).copied().unwrap_or(1.0),
        a.get(3).copied().unwrap_or(0.0),
    );
    let mut old = world(false, kmh, offset);
    let mut new = world(true, kmh, offset);
    let step = engine_softbody::explicit_beams::STEP * engine_softbody::STEP_DIV as f32;
    let (n_crash, n_rev) = (
        (crash / step).round() as usize,
        (reverse / step).round() as usize,
    );
    let mut first_diff = None;
    let mut first_detach = None;
    for k in 0..n_crash + n_rev {
        if k == n_crash {
            for w in [&mut old, &mut new] {
                for s in &mut w.vehicles {
                    s.set_drive_input(DriveInput {
                        forward: -1.0,
                        ..Default::default()
                    });
                }
            }
        }
        old.step();
        new.step();
        if first_detach.is_none() {
            let killed = new.vehicles.iter().any(|s| {
                (0..s.triangles.len()).any(|t| {
                    s.tri_dead.get(t).copied().unwrap_or(false)
                        && !s.tri_breaks[t]
                            .iter()
                            .any(|&j| j != u32::MAX && s.beams[j as usize].broken && !watcher(s, j))
                })
            });
            if killed {
                first_detach = Some(k);
            }
        }
        if first_diff.is_none() && hash(&old) != hash(&new) {
            first_diff = Some(k);
        }
    }
    let t = |k: Option<usize>| {
        k.map_or("never".to_string(), |k| {
            format!("step {k} ({:.4} s)", (k + 1) as f32 * step)
        })
    };
    println!(
        "head on {kmh} + {kmh} km/h, offset {offset} m, {crash} s then {reverse} s of reverse"
    );
    println!("first difference between the runs: {}", t(first_diff));
    println!(
        "first triangle a detach condition alone killed: {}",
        t(first_detach)
    );
    report("before (no conditions)", &old);
    report("after (rubbleDetach)", &new);
    // Which triangles a condition killed, and which condition held (its beams' nodes).
    for (v, s) in new.vehicles.iter().enumerate() {
        for t in 0..s.triangles.len() {
            let by_list = s.tri_breaks[t]
                .iter()
                .any(|&j| j != u32::MAX && s.beams[j as usize].broken && !watcher(s, j));
            if !s.tri_dead.get(t).copied().unwrap_or(false) || by_list {
                continue;
            }
            let held: Vec<String> = s.tri_detach[t]
                .iter()
                .filter(|c| c.iter().all(|&j| s.beams[j as usize].broken))
                .map(|c| {
                    format!(
                        "{} beams, first {}-{}",
                        c.len(),
                        s.beams[c[0] as usize].a,
                        s.beams[c[0] as usize].b
                    )
                })
                .collect();
            println!(
                "  car {v} tri {t} {:?}: held {held:?}",
                s.triangles[t].nodes
            );
        }
    }
}
