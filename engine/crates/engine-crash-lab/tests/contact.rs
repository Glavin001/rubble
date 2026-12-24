//! Nothing crosses and contact takes nothing, however hard things meet. Every step's motion is
//! asked by the checker in `engine_crash::crossing`, which shares no method with the solver.

use engine_crash::{crossing::crossings, Material, Sim};
use engine_crash_lab::scenes::scene;

fn run(name: &str, kmh: f64, ms: f64) {
    let set = scene(name, kmh / 3.6, 1, Material::mild());
    let mut s = Sim::new(&set.model);
    let dt = 0.95 * s.stable_step();
    let tris: Vec<[u32; 3]> = s.tris.iter().map(|t| t.v).collect();
    let (p0, l0) = s.momentum();
    while s.time < ms / 1e3 {
        let from = s.x.clone();
        let halt = set
            .press_gap
            .is_some_and(|g| s.x[s.x.len() - 1].y - s.x[s.x.len() - 10].y < g);
        s.step_with(dt, |_, v| {
            if halt {
                let n = v.len();
                v[n - 18..].fill(glam::DVec3::ZERO);
            }
        });
        let c = crossings(&tris, &from, &s.x);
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
        l.contact.abs() < 0.01 * all,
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
            (p - p0).length() < 1e-6 * size,
            "{name}: momentum {p0} to {p}"
        );
        assert!(
            (turn - l0).length() < 1e-4 * size,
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
