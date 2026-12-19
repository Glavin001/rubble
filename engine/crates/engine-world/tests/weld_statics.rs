//! Rigid welds hold any mass: statics with exact answers.
//!
//! A body welded rigidly to a static body, under gravity, has one solution: it does not
//! move, and the weld carries exactly its weight, m·g. A chain of welded bodies the same:
//! nothing moves, and the weld nearest the support carries the whole chain. Neither depends
//! on the mass, the step or the iteration count; only the force scales with the mass. So:
//!
//! - every body stays where it was built (sag and tilt within a tight tolerance), for
//!   masses from 1 kg to 10 t, at 60 Hz and at 240 Hz;
//! - a weld that may break at 1.5 × its static load never breaks (the solver's force is the
//!   load, not an overshoot of it), and one that breaks at 0.5 × its load breaks.
//!
//! No reference engine: the expected values are the statics. (Blender scenes of concrete
//! structures weld pieces of tonnes at 240 Hz; `blender/README.md`.)

use glam::{Quat, Vec3};
use rubble::*;

const G: f32 = 9.81;
/// The most a welded body may sag or drift (m) and turn (rad) in a second of standing.
const SAG: f32 = 1e-3;
const TILT: f32 = 1e-3;

fn world(dt: f32, iterations: u32) -> World {
    let mut def = WorldDef {
        gravity: [0.0, -G, 0.0],
        enable_sleep: false,
        ..WorldDef::default()
    };
    def.solver.dt = dt;
    def.solver.iterations = iterations;
    // A static body does not wake a sleeping one; sleep off so every step is solved.
    World::new(GpuContext::Default, &def).expect("world")
}

/// `n` unit cubes of `mass` each, hung one under the other from a static anchor at y = 10,
/// each welded at the face it shares with the one above. Returns the cubes and the welds,
/// top first. `break_at`: each weld's break force as a multiple of the weight it carries.
fn chain(w: &mut World, n: usize, mass: f32, break_at: Option<f32>) -> (Vec<BodyId>, Vec<JointId>) {
    let anchor = w.create_body(&BodyDef { position: [0.0, 10.5, 0.0], ..BodyDef::default() }).unwrap();
    let shape = ShapeDef { density: mass, ..ShapeDef::default() }; // a 1 m³ cube
    let (mut bodies, mut joints) = (Vec::new(), Vec::new());
    let mut above = anchor;
    for i in 0..n {
        let y = 9.5 - i as f32;
        let b = w.create_body(&BodyDef::dynamic([0.0, y, 0.0])).unwrap();
        w.create_box_shape(b, &ShapeDef { ..shape.clone() }, [0.5; 3]).unwrap();
        // The shared face: 0.5 above this cube's centre, 0.5 below the one above.
        let mut base = JointBase::at(above, [0.0, -0.5, 0.0], b, [0.0, 0.5, 0.0]);
        if let Some(k) = break_at {
            let carried = (n - i) as f32 * mass * G;
            // The load is a force: the true torque at each weld is zero, so only the
            // force may break it here.
            base.break_force = k * carried;
        }
        joints.push(w.create_joint(&JointDef::Weld(WeldJointDef { base, ..WeldJointDef::default() })).unwrap());
        bodies.push(b);
        above = b;
    }
    (bodies, joints)
}

struct Run {
    sag: f32,
    tilt: f32,
    broke: usize,
}

fn stand(dt: f32, iterations: u32, n: usize, mass: f32, break_at: Option<f32>) -> Run {
    let mut w = world(dt, iterations);
    let (bodies, _) = chain(&mut w, n, mass, break_at);
    let start: Vec<Vec3> = (0..n).map(|i| Vec3::new(0.0, 9.5 - i as f32, 0.0)).collect();
    let steps = (1.0 / dt).round() as u32;
    let mut broke = 0;
    for _ in 0..steps {
        w.step().unwrap();
        for f in w.poll().unwrap() {
            broke += f.destruction_events.iter().filter(|e| matches!(e, DestructionEvent::JointBroke { .. })).count();
        }
    }
    for f in w.poll_blocking().unwrap() {
        broke += f.destruction_events.iter().filter(|e| matches!(e, DestructionEvent::JointBroke { .. })).count();
    }
    let (mut sag, mut tilt) = (0.0f32, 0.0f32);
    for (b, p0) in bodies.iter().zip(&start) {
        let t = w.read_body_state(*b).unwrap().transform;
        sag = sag.max((Vec3::from(t.position) - *p0).length());
        tilt = tilt.max(Quat::from_array(t.rotation).angle_between(Quat::IDENTITY));
    }
    Run { sag, tilt, broke }
}

const MASSES: [f32; 4] = [1.0, 100.0, 2_500.0, 10_000.0];
const RATES: [(f32, u32); 2] = [(1.0 / 60.0, 10), (1.0 / 240.0, 15)];

#[test]
fn a_welded_body_does_not_move_whatever_its_mass() {
    let mut failures = Vec::new();
    for (dt, iterations) in RATES {
        for n in [1, 3] {
            for mass in MASSES {
                let r = stand(dt, iterations, n, mass, None);
                let ok = r.sag <= SAG && r.tilt <= TILT;
                eprintln!(
                    "{:>4.0} Hz, {iterations:>2} it, {n} cube(s) of {mass:>6} kg: sag {:.2e} m, tilt {:.2e} rad {}",
                    1.0 / dt,
                    r.sag,
                    r.tilt,
                    if ok { "" } else { "FAIL" }
                );
                if !ok {
                    failures.push(format!("{:.0} Hz, {n} x {mass} kg: sag {:.3} m", 1.0 / dt, r.sag));
                }
            }
        }
    }
    assert!(failures.is_empty(), "welds that let their bodies move:\n{}", failures.join("\n"));
}

#[test]
fn a_weld_carries_its_load_and_no_more() {
    let mut failures = Vec::new();
    for (dt, iterations) in RATES {
        for mass in MASSES {
            let strong = stand(dt, iterations, 3, mass, Some(1.5));
            let weak = stand(dt, iterations, 3, mass, Some(0.5));
            eprintln!(
                "{:>4.0} Hz, 3 cubes of {mass:>6} kg: breaks at 1.5x load {}, at 0.5x load {}",
                1.0 / dt,
                strong.broke,
                weak.broke
            );
            if strong.broke != 0 {
                failures.push(format!("{:.0} Hz, {mass} kg: {} welds broke under 1.5x their load", 1.0 / dt, strong.broke));
            }
            if weak.broke == 0 {
                failures.push(format!("{:.0} Hz, {mass} kg: no weld broke under 0.5x its load", 1.0 / dt));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
