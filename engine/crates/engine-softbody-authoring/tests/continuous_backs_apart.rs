//! Cars never fuse (owner, 2026-11-28): after a head-on crash both drivers reverse at full
//! throttle and the cars must back apart. Generated sedan, 100 + 100 km/h, full overlap, edge
//! contact on, CPU. Measured with `vehicle_c2c_overlap sedan 100 0.6` and `REVERSE=2.0`
//! (`docs/continuous-contact-design.md`, "Do the cars back apart?"): the default contact fuses
//! (3.7 m apart, 0.01 m/s after 2 s), velocity contact backs apart (42 m, 26 m/s).
//!
//! Set velocity contact directly on each world, without mutating the
//! process environment while another test may be constructing its pair.

use engine_softbody::explicit_beams::ExplicitBeams;
use engine_softbody::explicit_contact::{Dat, ExplicitBeamsWorld};
use engine_softbody::explicit_drive::DriveInput;
use engine_softbody_authoring::authoring::rig;
use engine_softbody_authoring::vehicle_compare::settings;
use glam::Vec3;

#[path = "continuous_backs_apart/withdrawal.rs"]
mod withdrawal;
#[path = "continuous_backs_apart/work.rs"]
mod work;

#[test]
fn powered_withdrawal_beats_coast() {
    withdrawal::run();
}

fn pair(kmh: f32, continuous: bool, offset: f32) -> ExplicitBeamsWorld {
    let built = rig::rig_vehicle("sedan", None, None).expect("the generated sedan");
    let files = rig::mod_files(&built);
    let refs: Vec<(String, String)> = files.iter().filter(|(p, _)| p.ends_with(".jbeam")).map(|(p, b)| (p.clone(), String::from_utf8_lossy(b).into_owned())).collect();
    let pc = files.iter().find(|(p, _)| p.ends_with(".pc")).map(|(_, b)| String::from_utf8_lossy(b).into_owned());
    let r: Vec<(&str, &str)> = refs.iter().map(|(a, b)| (a.as_str(), b.as_str())).collect();
    let d = engine_softbody::jbeam::load_jbeam(&r, pc.as_deref()).expect("the sedan's jbeam");
    let zmax = d.nodes.iter().map(|n| n.position[2]).fold(f32::MIN, f32::max);
    let mut tb = d.clone();
    for n in &mut tb.nodes {
        n.position = [-n.position[0], n.position[1], -n.position[2]];
    }
    let spawn = |desc: &engine_softbody::desc::SoftVehicleDesc, at: Vec3, vel: Vec3| {
        let lift = 0.02 - desc.nodes.iter().map(|n| n.position[1]).fold(f32::MAX, f32::min);
        let (mut s, _) = ExplicitBeams::from_desc_jbeam_raycast(desc, at + Vec3::Y * lift, vel, settings()).expect("spawn");
        s.surface_contact = true;
        s.edge_contact = std::env::var("EDGE_CONTACT").map_or(true, |v| v != "0");
        s
    };
    let v = kmh / 3.6;
    let sa = spawn(&d, Vec3::new(0.0, 0.0, -0.025 - zmax), Vec3::Z * v);
    let sb = spawn(&tb, Vec3::new(offset, 0.0, 0.025 + zmax), -Vec3::Z * v);
    let mut w = ExplicitBeamsWorld::new(vec![sa, sb]);
    if continuous {
        let mut dat = Dat::new(0.08, 0.85);
        dat.measure_energy = true;
        dat.paint = std::env::var("DAT_SURFACE").as_deref() == Ok("paint");
        dat.velocity = true;
        dat.certify_offset_clearance = std::env::var("DAT_CERTIFY_CLEARANCE").as_deref() == Ok("1");
        w.continuous = Some(dat);
        w.enable_ledger();
    }
    w
}

/// The two cars' centre distance (m) and separating speed (m/s) after `reverse` s of full
/// reverse following a `crash` s head-on at `kmh` each, the second car `offset` m to the side.
fn crash_then_reverse(kmh: f32, crash: f32, reverse: f32, continuous: bool, offset: f32) -> (f32, f32) {
    let mut w = pair(kmh, continuous, offset);
    let incident = w.ledger.as_ref().map_or(0., |e| e.kinetic);
    let step = engine_softbody::explicit_beams::STEP * engine_softbody::STEP_DIV as f32;
    let mut audit = work::Audit::new(&w, kmh);
    for _ in 0..(crash / step).round() as usize {
        w.step();
        audit.sample(&w);
    }
    audit.finish(incident, kmh, offset);
    // End the impact window before either motor is commanded. The acceptance
    // runner compares signed work to the initial kinetic energy of both cars.
    if let Some(dat) = &w.continuous {
        let energy = w.ledger.as_ref().unwrap();
        let work = dat.total.contact_work;
        assert!((work - energy.w_continuous).abs() < 0.01, "contact meters disagree");
        println!("crash before reverse · incident_j={} signed_contact_j={work}", incident);
    }
    for s in &mut w.vehicles {
        s.set_drive_input(DriveInput { forward: -1.0, ..Default::default() });
    }
    for _ in 0..(reverse / step).round() as usize {
        w.step();
    }
    if let Some(dat) = &w.continuous {
        let work = dat.total.contact_work;
        println!("continuous contact · signed work {work:.5} J including withdrawal");
        let ledger = w.ledger.as_ref().unwrap().w_continuous;
        assert!((work - ledger).abs() < 0.01, "continuous contact work disagrees with ledger {ledger} J");
    }
    let com = |s: &ExplicitBeams| {
        let m: f32 = s.nodes.iter().map(|n| n.mass).sum();
        (s.origin + s.nodes.iter().map(|n| n.pos * n.mass).sum::<Vec3>() / m, s.nodes.iter().map(|n| n.vel * n.mass).sum::<Vec3>() / m)
    };
    let ((ca, va), (cb, vb)) = (com(&w.vehicles[0]), com(&w.vehicles[1]));
    let axis = (cb - ca).normalize_or_zero();
    println!("| relative | B − A {:?} m, velocity {:?} m/s |", cb - ca, vb - va);
    ((cb - ca).length(), (vb - va).dot(axis))
}

fn backs_apart(continuous: bool) {
    backs_apart_at(100.0, 0.0, continuous);
}

fn backs_apart_at(kmh: f32, offset: f32, continuous: bool) {
    let (gap, speed) = crash_then_reverse(kmh, 0.6, 1.0, continuous, offset);
    println!("| backs apart | {kmh} + {kmh} km/h, offset {offset} m, then 1 s of full reverse | centres {gap:.2} m apart, separating at {speed:.2} m/s |");
    // After the crash the centres are about 3.7 m apart; fused cars stay there (0.01 m/s). Two
    // touching sedans (4.7 m long) are at most about 4.7 m apart, so beyond 6 m they are free.
    // (Not the separating speed: an offset crash can deflect the cars past each other, and
    // then full reverse brings them back toward each other, 2026-11-28.)
    assert!(gap > 6.0, "fused: centres {gap:.2} m apart, separating at {speed:.2} m/s after 1 s of full reverse");
}

/// Velocity contact (`DAT_RESPONSE=vel`): the cars back apart.
#[test]
fn backs_apart_velocity_contact() {
    backs_apart(true);
}

/// Velocity contact, an offset head-on (60 + 60 km/h, the second car 0.9 m to the side, about
/// half overlap: corners and a side meet, the crash that twists the cars into each other).
#[test]
fn backs_apart_offset_velocity_contact() {
    backs_apart_at(60.0, 0.9, true);
}

/// The default contact, a control (run alone; `EDGE_CONTACT=0` turns edge contact off). Measured
/// 2026-11-28: without edge contact it FAILS (fused: 3.57 m, −0.01 m/s); with edge contact it
/// backed apart here (10.1 m, 5.1 m/s) but fused in `vehicle_c2c_overlap` (3.63 m after 2 s), so
/// whether edge contact alone avoids the lock depends on small differences. Velocity contact
/// backed apart in both (here 20.8 m, 17.0 m/s).
#[test]
#[ignore]
fn backs_apart_default() {
    backs_apart(false);
}
