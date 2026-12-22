//! Stock kit midsize. Keep both head-on and offset impacts, followed
//! by full reverse. Use the same physical clearance as the V2/V8 launches.
#[path = "stock_kit/launch.rs"]
mod launch;
mod stock_kit;

use engine_softbody::explicit_beams::ExplicitBeams;
use engine_softbody::explicit_contact::{Dat, ExplicitBeamsWorld};
use engine_softbody::explicit_drive::DriveInput;
use glam::Vec3;

#[path = "continuous_backs_apart/withdrawal.rs"]
mod withdrawal;
#[path = "continuous_backs_apart/work.rs"]
mod work;

#[test]
#[ignore = "V1 stock kit approach fails the quiet preload check"]
fn powered_withdrawal_beats_coast() {
    withdrawal::run(pair(0., true, 0.));
}

fn pair(kmh: f32, continuous: bool, offset: f32) -> ExplicitBeamsWorld {
    let t = stock_kit::template();
    let spawn = launch::launcher(&t, kmh, false);
    let sa = spawn(1.).0;
    let mut sb = spawn(-1.).0;
    sb.origin.x += offset;
    world(sa, sb, continuous)
}

fn world(mut sa: ExplicitBeams, mut sb: ExplicitBeams, continuous: bool) -> ExplicitBeamsWorld {
    if std::env::var("EDGE_CONTACT").as_deref() == Ok("0") {
        sa.edge_contact = false;
        sb.edge_contact = false;
    }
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
fn crash_then_reverse(
    kmh: f32,
    crash: f32,
    reverse: f32,
    mut w: ExplicitBeamsWorld,
    offset: f32,
) -> (f32, f32) {
    let incident = w.ledger.as_ref().map_or(0., |e| e.kinetic);
    let step = engine_softbody::explicit_beams::STEP * engine_softbody::STEP_DIV as f32;
    let mut audit = work::Audit::new(&w, kmh);
    for _ in 0..(crash / step).round() as usize {
        w.step();
        audit.sample(&w);
    }
    audit.finish(incident, kmh, offset);
    uncrossed(&w, "in the crash");
    // End the impact window before either motor is commanded. The acceptance
    // runner compares signed work to the initial kinetic energy of both cars.
    if let Some(dat) = &w.continuous {
        let energy = w.ledger.as_ref().unwrap();
        let work = dat.total.contact_work;
        assert!(
            (work - energy.w_continuous).abs() < 0.01,
            "contact meters disagree"
        );
        println!(
            "crash before reverse · incident_j={} signed_contact_j={work}",
            incident
        );
    }
    for s in &mut w.vehicles {
        s.set_drive_input(DriveInput {
            forward: -1.0,
            ..Default::default()
        });
    }
    for _ in 0..(reverse / step).round() as usize {
        w.step();
    }
    uncrossed(&w, "in reverse");
    if let Some(dat) = &w.continuous {
        let work = dat.total.contact_work;
        println!("continuous contact · signed work {work:.5} J including withdrawal");
        let ledger = w.ledger.as_ref().unwrap().w_continuous;
        assert!(
            (work - ledger).abs() < 0.01,
            "continuous contact work disagrees with ledger {ledger} J"
        );
    }
    let com = |s: &ExplicitBeams| {
        let m: f32 = s.nodes.iter().map(|n| n.mass).sum();
        (
            s.origin + s.nodes.iter().map(|n| n.pos * n.mass).sum::<Vec3>() / m,
            s.nodes.iter().map(|n| n.vel * n.mass).sum::<Vec3>() / m,
        )
    };
    let ((ca, va), (cb, vb)) = (com(&w.vehicles[0]), com(&w.vehicles[1]));
    let axis = (cb - ca).normalize_or_zero();
    println!(
        "| relative | B − A {:?} m, velocity {:?} m/s |",
        cb - ca,
        vb - va
    );
    ((cb - ca).length(), (vb - va).dot(axis))
}

/// Continuous contact lets no skin through another. A hooked pair keeps its crossings, so the end
/// of each phase shows them.
fn uncrossed(w: &ExplicitBeamsWorld, when: &str) {
    if w.continuous.is_some() {
        assert_eq!(w.mesh_crossings(), 0, "edges through the other car's skin {when}");
    }
}

fn backs_apart(continuous: bool) {
    backs_apart_at(100.0, 0.0, continuous);
}

fn backs_apart_at(kmh: f32, offset: f32, continuous: bool) {
    reverse_check(kmh, offset, pair(kmh, continuous, offset));
}

fn reverse_check(kmh: f32, offset: f32, w: ExplicitBeamsWorld) {
    let (gap, speed) = crash_then_reverse(kmh, 0.6, 1.0, w, offset);
    println!("| backs apart | {kmh} + {kmh} km/h, offset {offset} m, then 1 s of full reverse | centres {gap:.2} m apart, separating at {speed:.2} m/s |");
    // After the crash the centres are about 3.7 m apart; fused cars stay there (0.01 m/s). Two
    // touching sedans (4.7 m long) are at most about 4.7 m apart, so beyond 6 m they are free.
    // (Not the separating speed: an offset crash can deflect the cars past each other, and
    // then full reverse brings them back toward each other, 2026-11-28.)
    assert!(
        gap > 6.0,
        "fused: centres {gap:.2} m apart, separating at {speed:.2} m/s after 1 s of full reverse"
    );
}

/// Velocity contact (`DAT_RESPONSE=vel`): the cars back apart.
#[test]
fn backs_apart_velocity_contact() {
    backs_apart(true);
}

/// Velocity contact, an offset head-on (60 + 60 km/h, the second car 0.9 m to the side, about
/// half overlap: corners and a side meet, the crash that twists the cars into each other).
#[test]
#[ignore = "V1 stock kit offset withdrawal fails the 6 m gate"]
fn backs_apart_offset_velocity_contact() {
    backs_apart_at(60.0, 0.9, true);
}

/// Strict contact, the second car 1 mm to the side. Two hood edges held at their gap turned through
/// each other in one step, and the cars stayed hooked. The same crash has a pair of near-parallel
/// edges that needs more than 16 rounds to settle.
#[test]
fn strict_kit_one_millimetre_over() {
    let mut w = pair(100., true, 0.001);
    w.continuous.as_mut().unwrap().require_deformable = true;
    reverse_check(100., 0.001, w);
}

/// Discrete control, outside the continuous acceptance suite.
#[test]
#[ignore]
fn backs_apart_default() {
    backs_apart(false);
}

#[path = "continuous_backs_apart/legacy.rs"]
mod legacy;
