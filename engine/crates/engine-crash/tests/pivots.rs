//! Things left on one spot of a sheet: the sheet round it has to bend for them to turn.

use engine_crash::model::{Body, Tie};
use engine_crash::{Material, Model, Sim};
use glam::DVec3;

const DT: f64 = 1.0 / 8000.0;
const GAUGE: f64 = 0.8e-3;

/// A sheet of 1.2 m by 1.2 m, `clamped` round its rim or free, and a thing without a surface on
/// its middle: `kg`, as hard to turn whichever way, its weight `off` to the side.
fn stage(clamped: bool, kg: f64, inertia: f64, off: f64) -> Model {
    let mut m = Model::default();
    let (steel, panel) = (m.material(Material::mild()), m.part("panel"));
    let (n, wide) = (4, 1.2);
    let ids = m.sheet(
        [-0.5 * wide, -0.5 * wide, 0.0],
        [wide, 0.0, 0.0],
        [0.0, wide, 0.0],
        n,
        n,
        GAUGE,
        steel,
        panel,
    );
    if clamped {
        let rim = |i: &u32| {
            let p = m.points[*i as usize];
            p[0].abs().max(p[1].abs()) > 0.49 * wide
        };
        m.fixed = ids.iter().copied().filter(rim).collect();
    }
    let hub = |i: &&u32| DVec3::from(m.points[**i as usize]).length() < 1e-9;
    let point = *ids.iter().find(hub).unwrap();
    let body = m.bodies.len() as u32;
    m.bodies.push(Body {
        at: [off, 0.0, 0.0],
        mass: kg,
        inertia: [inertia, inertia, inertia, 0.0, 0.0, 0.0],
        ..Default::default()
    });
    m.ties.push(Tie::new(point, body));
    m
}

/// What the spot holds, from its law: 21·m₀·a, with a nugget of 5√t.
fn holds() -> f64 {
    let m0 = 0.25 * Material::mild().folding() * GAUGE * GAUGE;
    21.0 * m0 * 2.5e-3 * (GAUGE * 1e3).sqrt()
}

/// It goes round only until bending the sheet has used up its motion: ½Iω² over the couple.
#[test]
fn what_hangs_on_a_spot_stops_turning() {
    let (inertia, spin) = (0.007, 40.0);
    for axis in [DVec3::X, DVec3::Z, DVec3::new(0.6, 0.0, 0.8)] {
        let mut m = stage(true, 2.2, inertia, 0.0);
        m.bodies[0].spin = (axis * spin).to_array();
        let mut s = Sim::new(&m);
        let mut turned = 0.0;
        while s.time < 0.5 {
            s.step(DT);
            turned += s.frames.all[0].spin.dot(axis) * DT;
        }
        let should = 0.5 * inertia * spin * spin / holds();
        // What is left is the sheet's springing: at most (couple)²/2k, 1 % here.
        let left = (s.ledger.kinetic + s.ledger.elastic) / s.ledger.start;
        println!(
            "turned {turned:.2} rad, should {should:.2}; {left:.4} left; {:?}",
            s.ledger
        );
        assert!((turned / should - 1.0).abs() < 0.1, "{turned} {should}");
        assert!(left < 0.015, "{left}");
        assert!(s.ledger.gap().abs() < 0.01 * s.ledger.start);
    }
}

/// With nothing else about, the sheet gets all the spin that the piece loses.
#[test]
fn a_spot_passes_the_spin_on() {
    let mut m = stage(false, 2.2, 0.007, 0.0);
    m.bodies[0].spin = [20.0, 10.0, 30.0];
    m.bodies[0].velocity = [1.0, 2.0, 3.0];
    let mut s = Sim::new(&m);
    let (p0, l0) = s.momentum();
    while s.time < 0.3 {
        s.step(DT);
    }
    let (p, l) = s.momentum();
    let off = [
        (p - p0).length() / p0.length(),
        (l - l0).length() / l0.length(),
    ];
    let gap = s.ledger.gap() / s.ledger.start;
    println!(
        "momentum off by {:.1e}, spin by {:.1e}, energy by {gap:.1e}; {:?}",
        off[0], off[1], s.ledger
    );
    assert!(off[0] < 1e-6 && off[1] < 1e-6, "{off:?}");
    assert!(gap.abs() < 0.01 && s.ledger.plastic > 0.3 * s.ledger.start);
}

/// Less than the spot holds it carries, bent a little; more than that swings down and hangs.
#[test]
fn a_spot_holds_up_what_it_can() {
    for (share, stays) in [(0.5, true), (2.0, false)] {
        let (kg, off) = (0.5, share * holds() / (0.5 * 10.0));
        let mut s = Sim::new(&stage(true, kg, 0.01, off));
        s.gravity = DVec3::new(0.0, 0.0, -10.0);
        while s.time < 2.0 {
            s.step(DT);
        }
        let way = s.frames.all[0].turn * DVec3::X;
        let speed = s.frames.all[0].spin.length();
        println!(
            "{share} of what it holds: leans {:.1}°, {speed:.3} rad/s",
            (-way.z).asin().to_degrees()
        );
        assert_eq!(way.z.abs() < 0.2, stays, "{way}");
        assert!(speed < 0.5, "{speed}");
    }
}
