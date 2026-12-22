//! Shared four-wheel dynamometer. The first two beams are the shafts.
use crate::invariants_common::{jplain, node, system};
use engine_softbody::explicit_beams::ExplicitBeams;
use engine_softbody::explicit_drive::{Drive, DriveConfig, DriveWheel};
use glam::Vec3;
const INF: f32 = f32::INFINITY;
const M: f32 = 50.;
const R: f32 = 0.3;
const J: f32 = 1.;
const K: f32 = 200000.;
const STRENGTH: f32 = 1000.;
pub fn axle() -> ExplicitBeams {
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
