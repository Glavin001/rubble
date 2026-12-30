//! No high-speed incident energy in this control. Approach under wheel
//! power, settle under preload and fork *the entire world* before asking
//! either driver to change input. The other two tests retain the crashes.
use super::*;
use serde_json::{json, Value};
use std::io::{BufWriter, Write};

const PRELOAD: usize = 2500;
const STEPS: usize = 1000;
const RESOLUTION: f64 = 0.001; // m, twice the solver's minimum gap
const DT: f64 = 0.0005;

#[derive(Default)]
struct Trial {
    frames: Vec<Value>,
    hold: Vec<(f64, f64, f32)>,
    samples: Vec<Value>,
    min_gap: f64,
    work: [f64; 2],
    reverse_work: [f64; 2],
    contact: f64,
    travel: [f64; 2],
    gap: f64,
    quiet_speed: f64,
    min_load: f32,
}

// A common separating axis for every node, including any released
// parts. Two positive endpoint bounds also certify linear motion between
// samples. This sufficient condition is specific to square-on withdrawal.
fn state(s: &ExplicitBeams, sign: f64) -> [f64; 3] {
    let (mut mass, mut z, mut vz, mut nose) = (0., 0., 0., f64::NEG_INFINITY);
    for n in &s.nodes {
        let m = n.mass as f64;
        mass += m;
        z += m * n.pos.z as f64;
        vz += m * n.vel.z as f64;
        nose = nose.max(sign * n.pos.z as f64);
    }
    [
        z / mass + s.origin.z as f64,
        vz / mass,
        nose + sign * s.origin.z as f64,
    ]
}

fn observe(w: &ExplicitBeamsWorld) -> [[f64; 3]; 2] {
    [state(&w.vehicles[0], 1.), state(&w.vehicles[1], -1.)]
}

// Stream the full collision vertices, independently of the 50 Hz
// replay. Include both copies of the fork so a reader can verify them.
type Trace = BufWriter<std::fs::File>;
fn trial(
    w: &mut ExplicitBeamsWorld,
    steps: usize,
    input: f32,
    record: bool,
    mut skin: Option<&mut Trace>,
) -> Trial {
    let settling = skin.is_some() && input > 0.;
    let mut held = 0;
    let mut t = Trial {
        min_gap: f64::INFINITY,
        min_load: f32::INFINITY,
        ..Default::default()
    };
    let start = observe(w);
    let baseline = w.continuous.as_ref().unwrap().total.contact_work;
    let mut spin: Vec<Vec<f32>> = w
        .vehicles
        .iter()
        .map(|s| {
            s.drive
                .as_ref()
                .unwrap()
                .wheels
                .iter()
                .map(|r| r.omega)
                .collect()
        })
        .collect();
    for s in &mut w.vehicles {
        assert!(s.edge_contact && s.surface_contact);
        s.set_drive_input(DriveInput {
            forward: input,
            ..Default::default()
        });
    }
    for i in 0..=steps {
        if i > 0 {
            w.step();
            for (k, s) in w.vehicles.iter().enumerate() {
                for (last, r) in spin[k].iter_mut().zip(&s.drive.as_ref().unwrap().wheels) {
                    // Actual applied motor torque times the trapezoidal
                    // spin increment. Do not difference wrapped angles.
                    let work = DT * r.motor_torque as f64 * 0.5 * (*last as f64 + r.omega as f64);
                    t.work[k] += work;
                    if r.motor_torque < 0. && r.contact && r.load > 0. {
                        t.reverse_work[k] += work;
                    }
                    *last = r.omega;
                }
            }
        }
        let d = w.continuous.as_ref().unwrap();
        let a = observe(w);
        t.travel = [start[0][0] - a[0][0], a[1][0] - start[1][0]];
        t.gap = -a[0][2] - a[1][2];
        assert!(a.iter().flatten().all(|x| x.is_finite()));
        t.min_gap = t.min_gap.min(t.gap);
        t.contact = d.total.contact_work - baseline;
        let load = d.retained_impulse_between(0, 1);
        if let Some(writer) = skin.as_mut() {
            for car in &w.vehicles {
                assert!((0..car.triangles.len()).all(|i| !car.tri_torn(i)));
                for p in engine_softbody::explicit_contact::contact_surface_positions(car) {
                    for x in (p + car.origin).to_array() {
                        writer.write_all(&x.to_le_bytes()).unwrap();
                    }
                }
            }
        }
        if settling && i > 0 {
            t.hold.push((a[0][1], a[1][1], load));
            if a[0][1].abs().max(a[1][1].abs()) < 0.005 && load > 0. {
                held += 1;
            } else {
                held = 0;
            }
            if held == 200 {
                for &(a, b, j) in &t.hold[t.hold.len() - held..] {
                    t.quiet_speed = t.quiet_speed.max(a.abs()).max(b.abs());
                    t.min_load = t.min_load.min(j);
                }
                break;
            }
        }
        if !settling && i + 200 > steps {
            t.quiet_speed = t.quiet_speed.max(a[0][1].abs()).max(a[1][1].abs());
            t.min_load = t.min_load.min(load);
        }
        if record {
            let wheels: Vec<_> = w
                .vehicles
                .iter()
                .map(|s| {
                    s.drive
                        .as_ref()
                        .unwrap()
                        .wheels
                        .iter()
                        .map(|r| (r.omega, r.motor_torque, if r.contact { r.load } else { 0. }))
                        .collect::<Vec<_>>()
                })
                .collect();
            t.samples.push(json!([i, t.gap, wheels, t.contact]));
        }
        if record && i % 40 == 0 {
            let cars: Vec<_> = w
                .vehicles
                .iter()
                .map(|s| {
                    s.nodes
                        .iter()
                        .map(|n| (n.pos + s.origin).to_array())
                        .collect::<Vec<_>>()
                })
                .collect();
            let surface: Vec<_> = w
                .vehicles
                .iter()
                .map(|car| {
                    engine_softbody::explicit_contact::contact_surface_positions(car)
                        .into_iter()
                        .map(|p| (car.origin + p).to_array())
                        .collect::<Vec<_>>()
                })
                .collect();
            t.frames.push(json!({"surface":surface,"step":i,"cars":cars,"gap":t.gap,"travel":t.travel,"work":t.work,"reverse":t.reverse_work,"contact":t.contact,"load":load}));
        }
    }
    let d = w.continuous.as_ref().unwrap();
    assert!(d.velocity && d.self_contact);
    assert!((w.ledger.as_ref().unwrap().w_continuous - d.total.contact_work).abs() < 0.01);
    println!("input {input} travel {:?} gap {} min {} motors {:?} reverse {:?} contact {} J end quiet {} load {}", t.travel,t.gap,t.min_gap,t.work,t.reverse_work,t.contact,t.quiet_speed,t.min_load);
    t
}

#[test]
#[ignore = "Run with the independent swept-surface grader in tools/acceptance/cpu.py"]
fn loaded_bumpers() {
    execute(true, pair(0., true, 0.));
}

/// The gap between the two noses' outermost contact surfaces along the cars' axis (m).
fn paint_gap(w: &ExplicitBeamsWorld) -> f32 {
    let nose = |s: &ExplicitBeams, sign: f32| {
        let p = engine_softbody::explicit_contact::contact_surface_positions(s);
        let skin = s.triangles.iter().flat_map(|t| t.nodes);
        skin.map(|i| sign * (p[i as usize].z + s.origin.z)).fold(f32::NEG_INFINITY, f32::max)
    };
    -nose(&w.vehicles[0], 1.) - nose(&w.vehicles[1], -1.)
}

/// Press the cars together until they rest under load, at most 3 s. Their paint must be what
/// touches, and full reverse must then part them further than letting go does.
pub(super) fn paint_holds(mut w: ExplicitBeamsWorld) {
    // The noses are curved and may pass each other's outermost points a little. Ordinary velocity
    // contact comes to rest 44 mm in, at the bare nodes.
    const NOSES: f32 = 0.005;
    let before = paint_gap(&w);
    assert!(before > 0.);
    for s in &mut w.vehicles {
        s.set_drive_input(DriveInput { forward: 0.08, ..Default::default() });
    }
    let mut held = 0;
    for _ in 0..6000 {
        w.step();
        let a = observe(&w);
        assert!(-a[0][2] - a[1][2] > 0., "lost separating axis");
        let quiet = a[0][1].abs().max(a[1][1].abs()) < 0.005;
        let loaded = w.continuous.as_ref().unwrap().retained_impulse_between(0, 1) > 0.;
        held = if quiet && loaded { held + 1 } else { 0 };
        if held == 200 {
            break;
        }
    }
    let gap = paint_gap(&w);
    println!("pressed: noses {gap} m apart, from {before}");
    assert_eq!(held, 200, "the cars never came to rest against each other");
    assert!(gap.abs() < NOSES, "the noses rest {gap} m apart");
    let mut coast = w.clone();
    let powered = trial(&mut w, STEPS, -1., false, None);
    let idle = trial(&mut coast, STEPS, 0., false, None);
    for car in w.vehicles.iter().chain(&coast.vehicles) {
        assert!(!car.tri_dead.iter().any(|dead| *dead));
    }
    assert!(powered.min_gap.min(idle.min_gap) > 0., "lost separating axis");
    assert!(powered.gap > idle.gap + RESOLUTION);
    for k in 0..2 {
        assert!(powered.travel[k] > idle.travel[k].max(0.) + RESOLUTION);
        assert!(powered.reverse_work[k] > 0. && idle.reverse_work[k] == 0.);
        assert!(powered.work[k] > idle.work[k].max(0.));
    }
}

pub(super) fn run(w: ExplicitBeamsWorld) {
    execute(false, w);
}

fn execute(skin: bool, mut w: ExplicitBeamsWorld) {
    assert_eq!(engine_softbody::STEP_DIV, 1);
    assert_eq!(engine_softbody::explicit_beams::STEP, DT as f32);
    let out = std::env::var_os("RUBBLE_LAB_OUT").map(std::path::PathBuf::from);
    let mut trace = skin.then(|| {
        let dat = w.continuous.as_mut().unwrap();
        dat.paint = true;
        dat.pressure = true;
        let dir = out
            .as_ref()
            .expect("RUBBLE_LAB_OUT required for swept proof");
        std::fs::create_dir_all(dir).unwrap();
        BufWriter::new(std::fs::File::create(dir.join("skin.f32")).unwrap())
    });
    // Keep the original fixed-duration control. In the contact-skin
    // variant, fork on the first 100 ms of quiet sustained reaction,
    // with a hard 3 s timeout. Never wait for a favourable withdrawal.
    let approach = trial(
        &mut w,
        if skin { 6000 } else { PRELOAD },
        0.08,
        false,
        trace.as_mut(),
    );
    assert!(w
        .vehicles
        .iter()
        .all(|s| !s.tri_dead.iter().any(|dead| *dead)));
    let mut coast = w.clone();
    let powered = trial(&mut w, STEPS, -1., out.is_some(), trace.as_mut());
    let idle = trial(&mut coast, STEPS, 0., out.is_some(), trace.as_mut());
    if let Some(mut writer) = trace {
        writer.flush().unwrap();
    }
    if let Some(path) = out {
        std::fs::create_dir_all(&path).unwrap();
        let faces: Vec<_> = w
            .vehicles
            .iter()
            .map(|s| s.triangles.iter().map(|t| t.nodes).collect::<Vec<_>>())
            .collect();
        let masses: Vec<_> = w
            .vehicles
            .iter()
            .map(|s| s.nodes.iter().map(|n| n.mass).collect::<Vec<_>>())
            .collect();
        let outer: Vec<_> = w
            .vehicles
            .iter()
            .map(|car| {
                (0..car.triangles.len())
                    .filter(|&i| {
                        !car.tri_anti_only(i) && car.tri_outer.get(i).copied().unwrap_or(true)
                    })
                    .collect::<Vec<_>>()
            })
            .collect();
        let live: Vec<_> = w
            .vehicles
            .iter()
            .map(|car| {
                (0..car.triangles.len())
                    .filter(|&i| !car.tri_anti_only(i) && !car.tri_torn(i))
                    .collect::<Vec<_>>()
            })
            .collect();
        let data = json!({"live":live,"hold":approach.hold,"outer":outer,"mass":masses,"samples":[powered.samples,idle.samples],"faces":faces,"powered":powered.frames,"coast":idle.frames,"preload":approach.contact,"min_gap":[approach.min_gap,powered.min_gap,idle.min_gap]});
        std::fs::write(path.join("withdrawal.json"), data.to_string()).unwrap();
    }
    for trial in [&w, &coast] {
        assert!(trial
            .vehicles
            .iter()
            .all(|s| !s.tri_dead.iter().any(|dead| *dead)));
    }
    // At rest to 0.5 mm per 100 ms window, still carrying real
    // inter-car impulses. Neither a fly-by nor a missed contact qualifies.
    if skin {
        let n = approach.hold.len();
        assert!(
            n >= 200
                && approach.hold[n - 200..]
                    .iter()
                    .all(|(a, b, j)| a.abs().max(b.abs()) < 0.005 && *j > 0.)
        );
        println!("surface preload settled at step {n}");
        // Fork proximity is checked against the actual triangles in
        // bumper_sweep.py. Structural nodes still need a separating axis.
    } else {
        assert!(
            approach.quiet_speed < 0.005 && approach.min_load > 0. && approach.gap <= RESOLUTION
        );
    }
    for t in [&approach, &powered, &idle] {
        assert!(t.min_gap > 0., "lost separating axis");
    }
    assert!(powered.gap > idle.gap + RESOLUTION);
    for k in 0..2 {
        assert!(powered.travel[k] > idle.travel[k].max(0.) + RESOLUTION);
        assert!(powered.reverse_work[k] > 0. && idle.reverse_work[k] == 0.);
        assert!(powered.work[k] > idle.work[k].max(0.));
    }
}
