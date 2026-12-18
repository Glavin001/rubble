//! V5 split axle dynamometer. One lateral impulse, then drive, coast and
//! brake from identical post-impact states. Apply the impulse over one step
//! at a hub to isolate damage from the curb's detailed shape and contact.
//! The two shafts are also real springs. Only the solver can sever them.
mod invariants_common;
use engine_softbody::explicit_beams::{ExplicitBeams, STEP};
use engine_softbody::explicit_drive::{Drive, DriveConfig, DriveInput, DriveWheel};
use glam::Vec3;
use invariants_common::{jplain, node, system};
use serde_json::{json, Value};
const INF: f32 = f32::INFINITY;
const M: f32 = 50.;
const R: f32 = 0.3;
const J: f32 = 1.;
const K: f32 = 200000.;
const STRENGTH: f32 = 1000.;
// First-step compression from a lateral impulse I is approximately
// (I/M) * cos(theta) * (c + STEP*k) = 7.21 I N. The 10 and 200 N s
// pulses therefore straddle the 1000 N shaft rating. The residual
// suspension impulse is below 1 N s over this step.
const STEPS: usize = 300;

fn axle() -> ExplicitBeams {
    let nodes: Vec<_> = [
        (0.75, 0.29, 0.),
        (-0.75, 0.29, 0.),
        (0.75, 0.29, -1.5),
        (-0.75, 0.29, -1.5),
        (0., 0.65, 0.),
        (0., 0.65, -1.5),
    ]
    .map(|(x, y, z)| {
        let mut n = node(Vec3::new(x, y, z), M, 0);
        n.vel.z = 5.;
        n
    })
    .to_vec();
    let mut beams = Vec::new();
    // Only the first two beams transmit drive. The independently braced
    // frame stays connected after a shaft breaks.
    for (a, b) in [
        (4, 0),
        (4, 1),
        (4, 2),
        (4, 3),
        (4, 5),
        (5, 0),
        (5, 1),
        (5, 2),
        (5, 3),
        (0, 1),
        (0, 2),
        (0, 3),
        (1, 2),
        (1, 3),
        (2, 3),
        // Parallel lower control arms keep each wheel located when its
        // shaft fails. Mechanical support is not a motor torque path.
        (4, 0),
        (4, 1),
    ] {
        let length = nodes[a].pos.distance(nodes[b].pos);
        let shaft = beams.len() < 2;
        beams.push(jplain(
            a as u32,
            b as u32,
            if shaft { K } else { 600000. },
            if shaft { 300. } else { 2500. },
            length,
            INF,
            if shaft { STRENGTH } else { INF },
        ));
    }
    let mut s = system(nodes, beams);
    s.ground = 0.;
    let wheels = (0..4)
        .map(|i| DriveWheel {
            node1: i,
            node2: i,
            radius: R,
            width: 0.2,
            rim: None,
            inertia: J,
            angular_damping: 0.,
            susp_min: 0.05,
            susp_max: 0.21,
            rest_len: 0.2,
            k: 37500.,
            c: 2400.,
            bump_k: 0.,
            bump_c: 0.,
            max_steer: 0.,
            driven: i < 2,
            handbrake: false,
            drive_mult: 1.,
            brake_max: 80.,
            handbrake_max: 0.,
            rolling: 0.,
            long_curve: vec![],
            lat_curve: vec![],
            long_scale: 1.,
            lat_scale: 1.,
            peak_kappa: 0.1,
            peak_alpha: 8.,
            tan_peak_alpha: 0.14,
            side: if i % 2 == 0 { 1. } else { -1. },
            axle_rest: [0., 0., 1.],
        })
        .collect();
    let mut d = Drive::new(DriveConfig {
        wheels,
        refs: [1, 3, 0],
        max_torque: 100.,
        top_speed: 60.,
        steer_rate: 0.,
        ackermann: 0.,
        wheelbase: 1.5,
        track: 1.5,
        speed_curve: vec![],
        throttle_rate: 2000.,
        brake_rate: 2000.,
        handbrake_rate: 2000.,
        reverse_brake: false,
        traction_control: false,
        tc_alpha: 0.,
        max_slope_cos: 0.85,
        surface: 1.,
        anti_roll: vec![],
        hub_axles: false,
        see_bodies: false,
    });
    d.roll(5.);
    s.drive = Some(Box::new(d));
    s
}
fn snapshot(s: &ExplicitBeams) -> Value {
    let d = s.drive.as_ref().unwrap();
    let motion: Vec<_> = s.nodes.iter().map(|n| n.pos.to_array()).collect();
    let hubs = [0, 1].map(|i| {
        let w = d.wheels[i];
        json!({
            "omega":w.omega, "motor":w.motor_torque, "load":w.load, "contact":w.contact,
            "axle":w.axle.to_array(), "up":w.up.to_array(),
            "velocity":s.nodes[i].vel.to_array(), "force":s.force_now(i).to_array()
        })
    });
    let shafts: Vec<_> = s.beams[..2]
        .iter()
        .map(|b| (b.a, b.b, b.force, b.broken))
        .collect();
    json!({"p":motion,"hubs":hubs,"shafts":shafts,"speed":s.nodes.iter().map(|n|n.vel.z).sum::<f32>()/6.})
}
fn trial(impulse: f32, hit: usize) -> Value {
    let mut s = axle();
    s.bind_drive_paths(4, &[(0, &[0]), (1, &[1])]).unwrap();
    let initial = snapshot(&s);
    s.nodes[hit].force.x += if hit == 0 {
        -impulse / STEP
    } else {
        impulse / STEP
    };
    s.step();
    println!(
        "impulse {impulse} hub {hit} {:?} {:?}",
        s.beams[0].force, s.beams[1].force
    );
    let severed = [0, 1].map(|i| i == hit && impulse == 200.);
    assert_eq!([s.beams[0].broken, s.beams[1].broken], severed);
    assert!((s.beams[hit].force - 7.21 * impulse).abs() < 5.);
    let mut forks = Vec::new();
    let mut speeds = Vec::new();
    for (drive, brake) in [(0., 0.), (1., 0.), (0., 1.)] {
        let mut b = s.clone();
        b.set_drive_input(DriveInput {
            forward: drive,
            brake,
            ..Default::default()
        });
        let mut frames = vec![snapshot(&b)];
        for _ in 0..STEPS {
            b.step();
            let d = b.drive.as_ref().unwrap();
            for (i, &cut) in severed.iter().enumerate() {
                let w = d.wheels[i];
                assert!(w.contact && w.load > 0. && w.omega > 0.);
                assert_eq!(b.beams[i].broken, cut);
                assert_eq!(w.motor_torque, if cut { 0. } else { drive * 100. });
            }
            assert!(b.beams[2..].iter().all(|beam| !beam.broken));
            frames.push(snapshot(&b));
        }
        speeds.push(frames.last().unwrap()["speed"].as_f64().unwrap());
        forks.push(frames);
    }
    assert!(speeds[1] > speeds[0] && speeds[0] > speeds[2]);
    json!({"impulse":impulse,"hit":hit,"initial":initial,"forks":forks})
}

#[test]
fn shaft_path_validation() {
    let mut s = axle();
    assert!(!s.drive.as_ref().unwrap().has_drive_paths());
    // Unbound rigs retain default direct drive after the same link fails.
    let mut direct = s.clone();
    direct.beams[0].broken = true;
    direct.set_drive_input(DriveInput {
        forward: 1.,
        ..Default::default()
    });
    direct.step();
    assert_eq!(direct.drive.as_ref().unwrap().wheels[0].motor_torque, 100.);
    assert!(s.bind_drive_paths(4, &[(0, &[0])]).is_err());
    assert!(s.bind_drive_paths(4, &[(0, &[0]), (1, &[0])]).is_err());
    assert!(s
        .bind_drive_paths(4, &[(0, &[0]), (1, &[usize::MAX])])
        .is_err());
    assert!(s
        .bind_drive_paths(4, &[(0, &[0, 0, 0]), (1, &[1])])
        .is_err());
    assert!(!s.drive.as_ref().unwrap().has_drive_paths());
    // A shared upstream segment must interrupt both hubs. An unrelated
    // suspension break must leave both powered. These are graph controls.
    s.bind_drive_paths(5, &[(0, &[4, 0]), (1, &[4, 1])])
        .unwrap();
    s.set_drive_input(DriveInput {
        forward: 1.,
        ..Default::default()
    });
    s.beams[2].broken = true;
    s.step();
    assert!(s.drive.as_ref().unwrap().wheels[..2]
        .iter()
        .all(|w| w.motor_torque == 100.));
    s.beams[4].broken = true;
    s.step();
    assert!(s.drive.as_ref().unwrap().wheels[..2]
        .iter()
        .all(|w| w.motor_torque == 0.));
}

#[test]
fn hub_drive() {
    let runs = [trial(10., 0), trial(200., 0), trial(200., 1)];
    if let Some(dir) = std::env::var_os("RUBBLE_LAB_OUT") {
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            std::path::Path::new(&dir).join("hub.json"),
            serde_json::to_vec(&runs).unwrap(),
        )
        .unwrap();
    }
}
