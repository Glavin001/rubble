//! Tyres: how they stand, roll, bounce and squash.

use engine_crash::model::{Anchor, Body, Mount};
use engine_crash::{Model, Sim};
use engine_crash_lab::shapes::slab;
use engine_crash_lab::tyre::{turn, tyre, Tyre};
use glam::DVec3;
use std::f64::consts::TAU;

const DT: f64 = 1.0 / 16000.0;
const LOAD: f64 = 4.2e3;
const R: f64 = 0.336;

/// A wheel that carries a quarter of a car on its axle and cannot tip. Going at `v`.
fn wheel(v: f64) -> Model {
    let mut m = Model::default();
    let part = m.part("wheel");
    let at = DVec3::new(0.0, R, 0.0);
    let t = Tyre {
        r: R,
        wide: 0.21,
        kg: 6.0,
        load: LOAD,
    };
    m.bodies.push(Body {
        at: at.into(),
        mass: LOAD / 9.81 - 6.0,
        // About its axle, a wheel's own.
        inertia: [0.6, 1e4, 1e4, 0.0, 0.0, 0.0],
        ..Default::default()
    });
    tyre(&mut m, 0, at, DVec3::X, &t, part);
    m.drive([0.0, 0.0, v]);
    turn(&mut m, 0, DVec3::X * (v / R));
    m
}
/// The same, but it carries that on a strut, as cars do: 1.3 Hz with 0.3 of critical damping. A tyre
/// alone hardly stops a car from bouncing.
fn sprung(v: f64) -> Model {
    let mut m = wheel(v);
    let (hub, all) = (25.0, LOAD / 9.81);
    (m.bodies[0].mass, m.bodies[0].inertia) = (hub, [0.6, 0.4, 0.4, 0.0, 0.0, 0.0]);
    let kg = all - 6.0 - hub;
    let at = m.bodies[0].at;
    m.bodies.push(Body {
        at,
        mass: kg,
        inertia: [1e5, 1e5, 1e5, 0.0, 0.0, 0.0],
        velocity: [0.0, 0.0, v],
        ..Default::default()
    });
    let (rate, f) = (kg * (TAU * 1.3).powi(2), Mount::FIRM);
    m.mounts.push(Mount {
        stiff: [f, rate, f, 0.0, f, f],
        drag: [0.0, 2.0 * 0.3 * (rate * kg).sqrt(), 0.0, 0.0, 0.0, 0.0],
        slack: [0.0, -kg * 9.81 / rate, 0.0, 0.0, 0.0, 0.0],
        ..Mount::rubber([Anchor::Body(1), Anchor::Body(0)], at, f, f, f)
    });
    m
}
fn road(m: &mut Model) {
    let low = [0.0, -0.1 - 1e-4, 40.0];
    slab(m, "ground", low, [4.0, 0.2, 100.0]);
}
fn run(m: &Model) -> Sim {
    let mut s = Sim::new(m);
    s.gravity.y = -9.81;
    s
}

fn axis(s: &Sim, a: [f64; 3]) -> DVec3 {
    s.frames.all[0].stands * DVec3::from(a)
}

/// It stands as it is built, and rolls on at speed: the axle hardly shakes and it slows little.
#[test]
fn it_stands_and_rolls() {
    for v in [0.0, 15.5] {
        let mut m = sprung(v);
        road(&mut m);
        let mut s = run(&m);
        let (mut low, mut high, mut push) = (f64::MAX, f64::MIN, 0.0f64);
        while s.time < 0.5 {
            s.step(DT);
            let y = s.frames.all[0].x.y;
            (low, high) = (low.min(y), high.max(y));
            // What the axle feels.
            let pull = (s.mounts.iter())
                .filter(|h| h.what.ends.iter().any(|e| matches!(e, Anchor::Point(_))))
                .map(|h| h.load()[1] * axis(&s, h.what.axes[1]).y);
            push = push.max(pull.sum());
        }
        let f = &s.frames.all[0];
        println!(
            "at {v} m/s: axle {:.1} to {:.1} mm off, road pushes at most {push:.0} N, goes {:.2} m/s, turns {:.1} rad/s; {:?}",
            (low - R) * 1e3,
            (high - R) * 1e3,
            f.v.z,
            f.spin.x,
            s.ledger
        );
        assert!((low - R).abs() < 0.012 && (high - R).abs() < 0.012);
        assert!(push < 1.5 * LOAD);
        assert!((f.v.z - v).abs() < 0.03 * v.max(1.0));
        assert!(s.ledger.gap().abs() < 1e-3 * s.ledger.start.max(100.0));
    }
}

/// It rolls easily. The classes that tyres are sold in in Europe go from 6.5 N/kN and less to 10.6 and
/// more. This one takes half as much again, and more the faster it goes, 25 at 56 km/h, because its
/// sixteen staves drum on the road.
#[test]
fn it_rolls_easily() {
    for v in [4.0, 8.0] {
        let mut m = sprung(v);
        road(&mut m);
        let mut s = run(&m);
        let mut at = [0.0; 2];
        let now = |s: &Sim| {
            let l = s.ledger;
            [s.frames.all[0].x.z, l.damping + l.friction]
        };
        while s.time < 2.0 {
            s.step(DT);
            if s.time < 1.0 {
                at = now(&s);
            }
        }
        let [far, heat] = now(&s);
        let resists = (heat - at[1]) / (far - at[0]) / LOAD;
        println!("at {v} m/s: resists with {:.1} N/kN", resists * 1e3);
        assert!((6.5e-3..18e-3).contains(&resists));
    }
}

/// Dropped, it comes back up at the share of its speed that tyres do.
#[test]
fn it_bounces() {
    let mut m = wheel(0.0).placed(0.0, [0.0, 0.03, 0.0]);
    m.drive([0.0, -2.0, 0.0]);
    road(&mut m);
    let mut s = run(&m);
    let (mut fell, mut rose) = (0.0f64, 0.0f64);
    while s.time < 0.25 {
        s.step(DT);
        fell = fell.min(s.frames.all[0].v.y);
        if fell < -2.0 {
            rose = rose.max(s.frames.all[0].v.y);
        }
    }
    println!(
        "fell at {fell:.2} m/s and rose at {rose:.2}: {:.2}; {:?}",
        -rose / fell,
        s.ledger
    );
    assert!((0.6..0.95).contains(&(-rose / fell)));
}

/// Squeezed between two walls it gives like a tyre, until its rim takes the load.
#[test]
fn it_squashes() {
    let mut m = wheel(0.0);
    m.drive([0.0, 0.0, 7.0]);
    slab(&mut m, "wall", [0.0, 0.5, 1.0], [4.0, 3.0, 1.2]);
    let mut s = Sim::new(&m);
    let mut far: Vec<(f64, f64)> = Vec::new();
    let (mut was, mut most) = (0.0, 0.0f64);
    while s.time < 0.06 {
        s.step(DT);
        let f = &s.frames.all[0];
        let gone = f.x.z + R * 1.01 - 0.4;
        let push: f64 = s.contact.pressed(DT).iter().map(|p| p.2).sum();
        most = most.max(gone);
        if gone > was && f.v.z > 0.0 {
            far.push((gone, push));
            was = gone + 0.01;
        }
    }
    for (x, f) in &far {
        println!("{:4.0} mm: {:6.1} kN", x * 1e3, f / 1e3);
    }
    println!("deepest {:.0} mm; {:?}", most * 1e3, s.ledger);
}
