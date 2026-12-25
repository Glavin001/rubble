//! Nothing crosses and contact takes nothing, however hard things meet. Every step's motion is
//! asked by the checker in `engine_crash::crossing`, which shares no method with the solver.

use engine_crash::{crossing::in_step, Material, Model, Sim};
use engine_crash_lab::scenes::scene;

fn run(name: &str, kmh: f64, ms: f64) {
    let set = scene(name, kmh / 3.6, 1, Material::mild());
    let mut s = Sim::new(&set.model);
    let dt = 0.95 * s.stable_step();
    let tris: Vec<[u32; 3]> = s.tris.iter().map(|t| t.v).collect();
    let (p0, l0) = s.momentum();
    while s.time < ms / 1e3 {
        let (from, on) = (s.x.clone(), s.frames.on.clone());
        let splits = s.contact.tally.splits;
        let halt = set
            .press_gap
            .is_some_and(|g| s.x[s.x.len() - 1].y - s.x[s.x.len() - 10].y < g);
        s.step_with(dt, |_, v| {
            if halt {
                let n = v.len();
                v[n - 18..].fill(glam::DVec3::ZERO);
            }
        });
        let missed = s.contact.overlooked(&tris, &on, &s.x);
        assert!(
            missed.is_empty(),
            "{name} at {kmh} km/h, {:.3} ms: overlooked {:?}",
            s.time * 1e3,
            missed[0]
        );
        if s.contact.tally.splits == splits {
            let dipped = s.contact.dipped(&from, &s.x);
            assert!(
                dipped.is_empty(),
                "{name} at {kmh} km/h, {:.3} ms: too near {:?}",
                s.time * 1e3,
                dipped[0]
            );
        }
        let c = in_step(&tris, &from, &s);
        assert!(
            c.is_empty(),
            "{name} at {kmh} km/h, {:.3} ms: {:?}",
            s.time * 1e3,
            c[0]
        );
    }
    let l = s.ledger;
    let all = l.start + l.outside;
    // Free contact should take nothing. What it does take comes from pairs let go while loaded.
    assert!(
        l.contact.abs() < 1e-3 * all,
        "{name} at {kmh}: contact {:.1} J of {all:.1}",
        l.contact
    );
    assert!(
        l.gap().abs() < 0.01 * all,
        "{name} at {kmh}: {:.1} J of {all:.1} unaccounted for",
        l.gap()
    );
    assert!(
        l.plastic > 0.0 && s.contact.tally.pressing > 0,
        "{name} at {kmh}: they never met"
    );
    if set.model.fixed.is_empty() {
        let (p, turn) = s.momentum();
        let size = 2.0 * s.kinetic().max(l.start) / (kmh / 3.6);
        assert!(
            (p - p0).length() < 1e-8 * size,
            "{name}: momentum {p0} to {p}"
        );
        assert!(
            (turn - l0).length() < 1e-6 * size,
            "{name}: spin {l0} to {turn}"
        );
    }
}

#[test]
fn tubes_nose_to_nose() {
    run("tubes", 100.0, 8.0);
}
#[test]
fn tubes_nose_to_nose_at_200() {
    run("tubes", 200.0, 5.0);
}
#[test]
fn sheets_edge_to_edge() {
    run("edges", 100.0, 20.0);
    run("edges", 200.0, 10.0);
}
#[test]
fn hoods_over_each_other() {
    run("hoods", 100.0, 20.0);
    run("hoods", 200.0, 12.0);
}
#[test]
fn a_stack_squeezed_flat() {
    run("stack", 20.0, 40.0);
}

/// Crush two tubes into each other, then pull their far ends apart by hand. Nothing may hold
/// them: they part without a crossing, and what the pull costs is the metal it bends and rubs.
#[test]
fn crushed_tubes_pull_apart() {
    let set = scene("tubes", 100.0 / 3.6, 1, Material::mild());
    let m = &set.model;
    let mut s = Sim::new(m);
    let dt = 0.95 * s.stable_step();
    let tris: Vec<[u32; 3]> = m.tris.iter().map(|t| t.v).collect();
    while s.time < 0.03 {
        s.step(dt);
    }
    let half = m.lumps.len() / 2;
    let (left, right) = (&m.lumps[..half], &m.lumps[half..]);
    // How deep in x each tube reaches into the other.
    let side = m.points.len() / 2;
    let overlap = |s: &Sim| {
        let reach = s.x[..side].iter().map(|p| p.x).fold(f64::MIN, f64::max);
        let back = s.x[side..].iter().map(|p| p.x).fold(f64::MAX, f64::min);
        reach - back
    };
    let before = overlap(&s);
    assert!(
        before > 0.0,
        "they should be crushed into each other: {before}"
    );
    let (start, held) = (s.time, s.ledger.outside);
    while overlap(&s) > -0.02 {
        assert!(
            s.time - start < 0.2,
            "still {:.0} mm into each other",
            overlap(&s) * 1e3
        );
        let from = s.x.clone();
        s.step_with(dt, |_, v| {
            for (ends, to) in [(left, -8.0), (right, 8.0)] {
                ends.iter()
                    .for_each(|&(i, _)| v[i as usize] = glam::DVec3::X * to);
            }
        });
        if s.steps.is_multiple_of(4) {
            let c = in_step(&tris, &from, &s);
            assert!(c.is_empty(), "crossed while parting: {:?}", c[0]);
        }
    }
    let l = s.ledger;
    println!(
        "{:.0} mm into each other, parted {:.0} ms after the pull began; contact {:.2} J of {:.0}, pull {:.0} J",
        before * 1e3,
        (s.time - start) * 1e3,
        l.contact,
        l.start,
        l.outside - held
    );
    assert!(l.contact.abs() < 1e-3 * l.start && l.gap().abs() < 0.01 * l.start);
}

/// A light sheet held for a long time between a wall and a heavy press that never stops
/// pushing: however long it goes on, the gaps stay open.
#[test]
fn a_squeeze_that_never_ends() {
    let mut m = Model::default();
    let (steel, part) = (m.material(Material::mild()), m.part("all"));
    let plate = |m: &mut Model, y: f64, w: f64, n: usize| {
        let o = [-0.5 * w, y, -0.5 * w];
        m.sheet(o, [w, 0.0, 0.0], [0.0, 0.0, w], n, n, 1e-3, steel, part)
    };
    let wall = plate(&mut m, 0.0, 0.3, 2);
    plate(&mut m, 1.05e-3, 0.1, 3);
    let press = plate(&mut m, 2.1e-3, 0.3, 2);
    m.fixed.extend(&wall);
    m.lumps.extend(press.iter().map(|&i| (i, 100.0)));
    let mut s = Sim::new(&m);
    let dt = 0.9 * s.stable_step();
    let tris: Vec<[u32; 3]> = m.tris.iter().map(|t| t.v).collect();
    let mut thin = Vec::new();
    for k in 0..20_000 {
        let from = s.x.clone();
        s.step_with(dt, |_, v| {
            press
                .iter()
                .for_each(|&i| v[i as usize] = glam::DVec3::NEG_Y);
        });
        if k % 50 == 0 {
            assert!(in_step(&tris, &from, &s).is_empty(), "crossed at step {k}");
        }
        if k % 4000 == 3999 {
            thin.push(s.contact.tally.thinnest);
        }
    }
    println!("thinnest gap, as a share of touching, every 4000 steps: {thin:.6?}");
    assert!(thin[4] > 0.05, "{thin:?}");
}

/// A post driven at a wall of two triangles nine metres wide, larger than the fast distances
/// reach: they must know.
#[test]
fn a_wall_of_two_large_triangles() {
    let mut m = Model::default();
    let (steel, part) = (m.material(Material::mild()), m.part("all"));
    let wall = m.sheet(
        [0.0, -4.5, -4.5],
        [0.0, 9.0, 0.0],
        [0.0, 0.0, 9.0],
        1,
        1,
        0.01,
        steel,
        part,
    );
    m.fixed.extend(&wall);
    for at in [[-4.2, -4.1], [4.1, 3.9], [0.3, -0.2]] {
        let o = [-0.3, at[0], at[1]];
        let ids = m.sheet(o, [0.2, 0.0, 0.0], [0.0, 0.1, 0.1], 2, 2, 1e-3, steel, part);
        m.set_velocity(ids, [30.0, 0.0, 0.0]);
    }
    let mut s = Sim::new(&m);
    let dt = 0.9 * s.stable_step();
    let tris: Vec<[u32; 3]> = m.tris.iter().map(|t| t.v).collect();
    while s.time < 0.012 {
        let from = s.x.clone();
        s.step(dt);
        let c = in_step(&tris, &from, &s);
        assert!(c.is_empty(), "{:.2} ms: {:?}", s.time * 1e3, c[0]);
    }
    let through = s.x[4..].iter().filter(|p| p.x > 0.0).count();
    assert_eq!(through, 0);
}
