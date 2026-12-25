//! Members against the textbook: droop, pitch, twist, buckling, the plastic hinge, and tumbling
//! free.

use engine_crash::model::{Body, Section, Spot, Tie, Weld};
use engine_crash::{Material, Model, Sim};
use glam::DVec3;

const E: f64 = 210e9;
const G: f64 = E / 2.6;

/// A box 50 mm wide and 80 mm deep of 2 mm steel, `n` lengths long along x.
struct Bar {
    m: Model,
    bodies: Vec<u32>,
    length: f64,
}
const B: f64 = 0.05;
const H: f64 = 0.08;
const T: f64 = 2e-3;
/// Area, second moments for bending in z and in y, torsion constant, area of webs.
fn numbers() -> [f64; 5] {
    [
        2.0 * (B + H) * T,
        T * H.powi(3) / 6.0 + B * T * H * H / 2.0,
        T * B.powi(3) / 6.0 + H * T * B * B / 2.0,
        2.0 * T * (B * H).powi(2) / (B + H),
        2.0 * H * T,
    ]
}

fn bar(steel: Material, length: f64, n: usize) -> Bar {
    let mut m = Model::default();
    let (steel, part) = (m.material(steel), m.part("bar"));
    let section = m.section(Section::boxed(B, H, T));
    let path: Vec<[f64; 3]> = (0..=n)
        .map(|i| [length * i as f64 / n as f64, 0.0, 0.0])
        .collect();
    let (bodies, _) = m.member(&path, [0.0, 1.0, 0.0], section, steel, part);
    Bar { m, bodies, length }
}

fn elastic() -> Material {
    Material {
        flow: engine_crash::material::Flow::elastic(),
        ..Material::mild()
    }
}

/// How far it hangs, by how far it swings past rest when let go: twice as far.
#[test]
fn a_cantilever_droops_by_bending_and_shear() {
    let [area, i, _, _, web] = numbers();
    for (length, n) in [(0.2, 1), (0.2, 4), (1.0, 4)] {
        let mut b = bar(elastic(), length, n);
        b.m.bodies[0].fixed = true;
        let tip = *b.bodies.last().unwrap() as usize;
        // A small droop; the bar's own weight adds as three eighths of it would at the tip.
        let heavy = 1000.0 * (0.2f64 / length).powi(2);
        b.m.bodies[tip].mass = heavy;
        let mut s = Sim::new(&b.m);
        s.damping = 0.0;
        s.gravity = DVec3::new(0.0, 0.0, -9.81);
        let dt = 0.9 * s.stable_step();
        let (mut low, mut start) = (0.0f64, s.frames.all[tip].x);
        start.x = 0.0;
        let load = heavy + 0.375 * 7850.0 * area * length;
        let droop = load * 9.81 * (length.powi(3) / (3.0 * E * i) + length / (G * web));
        let period = 2.0 * std::f64::consts::PI * (droop / 9.81).sqrt();
        while s.time < 0.6 * period {
            s.step(dt);
            low = low.min(s.frames.all[tip].x.z - start.z);
        }
        let got = -0.5 * low;
        println!("{length} m in {n}: {got:.3e} against {droop:.3e} m");
        assert!((got / droop - 1.0).abs() < 0.02, "{got} {droop}");
    }
}

/// A long bar's lowest pitch, and a heavy flywheel's on the end of a bar it twists.
#[test]
fn it_rings_and_twists_at_its_own_pitch() {
    let [area, i, _, cell, _] = numbers();
    let crossings = |s: &mut Sim, dt: f64, until: f64, f: &dyn Fn(&Sim) -> f64| {
        let (mut was, mut at) = (f(s), Vec::new());
        while s.time < until {
            s.step(dt);
            let now = f(s);
            if was < 0.0 && now >= 0.0 {
                at.push(s.time - dt * now / (now - was));
            }
            was = now;
        }
        (at.len() - 1) as f64 / (at[at.len() - 1] - at[0])
    };
    let mut b = bar(elastic(), 3.0, 12);
    b.m.bodies[0].fixed = true;
    for (k, &j) in b.bodies.iter().enumerate().skip(1) {
        // Set off in its own shape, near enough.
        let x = k as f64 / 12.0;
        b.m.bodies[j as usize].velocity = [0.0, 0.0, 0.1 * x * x * (6.0 - 4.0 * x + x * x)];
    }
    let tip = *b.bodies.last().unwrap() as usize;
    let mut s = Sim::new(&b.m);
    let dt = 0.9 * s.stable_step();
    let hz = crossings(&mut s, dt, 0.3, &|s| s.frames.all[tip].x.z);
    let theory = 1.8751f64.powi(2) / (2.0 * std::f64::consts::PI)
        * (E * i / (7850.0 * area)).sqrt()
        / b.length.powi(2);
    println!("bending {hz:.2} against {theory:.2} Hz");
    // Shear and the section's own turning take half a per cent off so slender a bar.
    assert!((hz / theory - 1.0).abs() < 0.02);

    let mut b = bar(elastic(), 0.5, 3);
    b.m.bodies[0].fixed = true;
    let tip = *b.bodies.last().unwrap() as usize;
    let wheel = 2.0;
    b.m.bodies[tip] = Body {
        mass: 200.0,
        inertia: [wheel, wheel, wheel, 0.0, 0.0, 0.0],
        spin: [1.0, 0.0, 0.0],
        ..b.m.bodies[tip].clone()
    };
    let mut s = Sim::new(&b.m);
    let dt = 0.9 * s.stable_step();
    let hz = crossings(&mut s, dt, 0.12, &|s| s.frames.all[tip].turn.x);
    let flat = 2.0 * (B + H) * T.powi(3) / 3.0;
    let theory = (G * (cell + flat) / 0.5 / wheel).sqrt() / (2.0 * std::f64::consts::PI);
    println!("twisting {hz:.2} against {theory:.2} Hz");
    assert!((hz / theory - 1.0).abs() < 0.01);
}

/// A post holds a load up to Euler's and falls over past it.
#[test]
fn it_buckles_where_euler_says() {
    let [_, _, i, _, _] = numbers();
    let length = 3.0;
    let euler = std::f64::consts::PI.powi(2) * E * i / (4.0 * length * length);
    for (share, falls) in [(0.93, false), (1.07, true)] {
        let mut b = bar(elastic(), length, 8);
        b.m.bodies[0].fixed = true;
        let tip = *b.bodies.last().unwrap() as usize;
        b.m.bodies[tip].mass = share * euler / 9.81;
        // A breath sideways.
        b.m.bodies[tip].velocity = [0.0, 1e-3, 0.0];
        let mut s = Sim::new(&b.m);
        s.gravity = DVec3::new(-9.81, 0.0, 0.0);
        let dt = 0.9 * s.stable_step();
        let mut far = 0.0f64;
        while s.time < 12.0 && far < 0.05 {
            s.step(dt);
            far = far.max(s.frames.all[tip].x.y.abs());
        }
        println!("{share} of Euler's load: {:.2} mm sideways", far * 1e3);
        assert_eq!(far >= 0.05, falls);
    }
}

/// Bent past its yield, metal that does not harden holds exactly the plastic moment, and pulled,
/// its area times its yield; the heat is the work.
#[test]
fn a_hinge_holds_the_plastic_moment() {
    let y = 300e6;
    // Thick enough walls not to fold: the law's peak is yield right across, and its mean is
    // taken out of the way by a material that cannot fold at less.
    let steel = Material {
        flow: engine_crash::material::Flow::perfect(y),
        ..Material::mild()
    };
    let mut b = bar(steel, 0.4, 2);
    b.m.resolved = true;
    let far = b.m.bodies.len() - 1;
    for (k, spin) in [(0, 1.0), (far, -1.0)] {
        b.m.bodies[k].fixed = true;
        // Bent evenly, and drawn along so that it is not also stretched.
        b.m.bodies[k].spin = [0.0, spin, 0.0];
    }
    let mut s = Sim::new(&b.m);
    let dt = 0.5 * s.stable_step();
    while s.time < 0.04 {
        s.step(dt);
    }
    let theory = y * (B * T * H + T * H * H / 2.0);
    let load = s.beams.all[0].load();
    let got = (0.5 * (load[4] - load[2])).abs();
    let l = s.ledger;
    println!(
        "{got:.0} against {theory:.0} N m; pull {:.0} N; heat {:.1} of {:.1} J put in, gap {:.3}",
        load[0],
        l.plastic,
        l.outside,
        l.gap()
    );
    assert!((got / theory - 1.0).abs() < 0.03);
    assert!(l.gap().abs() < 0.01 * l.outside);
}

/// Cut in half and welded, a loaded cantilever hangs as a whole one does, and its weld carries the
/// textbook force and moment: at rest, the tip's weight and that times its distance.
#[test]
fn a_welded_bar_is_as_good_as_a_whole_one() {
    let hang = |cut: bool| {
        let mut b = bar(elastic(), 1.0, 4);
        if cut {
            // The third station becomes two: one for each half.
            b.m.bodies.push(b.m.bodies[2].clone());
            let other = b.m.bodies.len() as u32 - 1;
            b.m.members[2].ends[0] = other;
            let spots = [[-0.02, 0.0], [0.02, 0.0], [0.0, -0.03], [0.0, 0.03]];
            let spots = spots.map(|[y, z]| Spot {
                at: [0.5, y, z],
                normal: [1.0, 0.0, 0.0],
                pull: 1e6,
                shear: 1e6,
                open: [1e-3; 2],
                rate: 0.0,
            });
            b.m.welds.push(Weld {
                bodies: [2, other],
                spots: spots.into(),
            });
        }
        b.m.bodies[0].fixed = true;
        b.m.bodies[4].mass = 100.0;
        let mut s = Sim::new(&b.m);
        s.gravity = DVec3::new(0.0, 0.0, -9.81);
        let dt = 0.9 * s.stable_step();
        s.fit(dt);
        // Stilled as it swings, so it comes to rest.
        while s.time < 0.3 {
            s.step(dt);
            for f in &mut s.frames.all {
                (f.v, f.whirl, f.spin) = (f.v * 0.995, f.whirl * 0.995, f.spin * 0.995);
            }
        }
        let load = s.joints.seams.first().map(|w| w.load);
        (s.frames.all[s.frames.parts[4].frame as usize].x.z, load)
    };
    let ((whole, _), (cut, load)) = (hang(false), hang(true));
    let [f, t] = load.unwrap();
    println!("droops {whole:.6e} and {cut:.6e} m; weld carries {f:.1?} N, {t:.2?} N m");
    assert!((cut / whole - 1.0).abs() < 1e-3);
    // Beyond the weld: the tip's weight and half the bar's own.
    let [area, ..] = numbers();
    let bar = 7850.0 * area * 0.5;
    let weight = (100.0 + bar) * 9.81;
    let moment = (100.0 * 0.5 + bar * 0.25) * 9.81;
    assert!((f.z / weight - 1.0).abs() < 5e-3, "{weight}");
    assert!((t.y / -moment - 1.0).abs() < 5e-3, "{moment}");
}

/// Thrown and tumbling, with a weight on one end and yielding as it goes: momentum and spin
/// stay to the last digit, and energy is accounted for.
#[test]
fn it_tumbles_free() {
    let mut b = bar(Material::mild(), 1.0, 5);
    let part = b.m.part("weight");
    let (_, ids) = (0, b.m.point([1.0, 0.3, 0.0]));
    b.m.ties.push(Tie::new(ids, *b.bodies.last().unwrap()));
    b.m.lumps.push((ids, 6.0));
    let _ = part;
    b.m.bodies[0].velocity = [0.0, 40.0, 25.0];
    b.m.bodies[2].velocity = [30.0, 0.0, -20.0];
    b.m.bodies[5].spin = [90.0, 50.0, 0.0];
    let mut s = Sim::new(&b.m);
    let dt = 0.8 * s.stable_step();
    s.fit(dt);
    let (p0, l0) = s.momentum();
    while s.time < 0.05 {
        s.step(dt);
    }
    let (p, l) = s.momentum();
    let g = s.ledger;
    println!(
        "of {:.0} J: bent {:.0}, moving {:.0}, ringing {:.0}, gap {:.2}, outside {:.1e}",
        g.start,
        g.plastic,
        g.kinetic,
        g.damping,
        g.gap(),
        g.outside
    );
    assert!((p - p0).length() < 1e-11 * p0.length(), "{p0} {p}");
    assert!((l - l0).length() < 1e-11 * l0.length(), "{l0} {l}");
    assert!(g.plastic > 0.1 * g.start);
    assert!(g.gap().abs() < 0.01 * g.start);
    assert!(g.outside.abs() < 1e-6 * g.start);
}
