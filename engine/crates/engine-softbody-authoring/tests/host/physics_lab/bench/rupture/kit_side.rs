//! Independently resolve an isolated point strike, then open exactly
//! the same window by releasing one of its actual damage-group beams.
use super::*;

pub(super) fn check(
    car: &ExplicitBeams,
    vis: &ShowcaseVisual,
    unit: usize,
    p: Vec3,
    dir: Vec3,
    faces: &[[usize; 3]],
) {
    let (glass, ids) = faces
        .iter()
        .filter_map(|&f| ray(p, dir, f.map(|id| vis.positions[id].into())).map(|h| (h, f)))
        .max_by(|a, b| a.0.t.total_cmp(&b.0.t))
        .unwrap();
    let start = p + dir * glass.t;
    let actual = hit(car, start, dir, -5.);
    let away = hit(car, start, dir, 5.);
    let n = actual.vehicles[1].nodes[0];
    let mass = n.mass as f64;
    let (expected, reactions) =
        skin_load::directed_prediction(car, vis, glass, ids, mass, None, dir.as_dvec3());
    let observed = (n.vel - away.vehicles[1].nodes[0].vel + dir * 10.).as_dvec3() * mass;
    let mut balance = observed;
    let mut torque = DVec3::ZERO;
    let mut err = expected.distance(observed);
    for (i, expected) in reactions.iter().enumerate() {
        let q = actual.vehicles[0].nodes[i];
        let j = (q.vel - away.vehicles[0].nodes[i].vel).as_dvec3() * q.mass as f64;
        err = err.max(j.distance(*expected));
        balance += j;
        torque += (car.nodes[i].pos + car.origin - start).as_dvec3().cross(j);
    }
    assert!(
        balance.length() < 1e-6 && torque.length() < 1e-6 && err < 1e-6,
        "force {balance}, moment {torque}, impulse error {err}"
    );
    let mut open = car.clone();
    open.beams[vis.units[unit].beams[0] as usize].broken = true;
    let states: Vec<_> = open
        .beams
        .iter()
        .map(|b| skin::BeamState {
            broken: b.broken,
            rest: b.rest,
        })
        .collect();
    assert!(skin::unit_states(vis, &states)[unit].broken);
    let mut w = launch(&open, start, dir, -5.);
    for tick in 1..=4 {
        w.step();
        let tool = &w.vehicles[1];
        let n = tool.nodes[0];
        let advance = (n.pos + tool.origin - start).dot(dir);
        assert!(w.continuous.as_ref().unwrap().laminate_hits.is_empty());
        assert!(
            (n.vel.dot(dir) + 5.).abs() < 1e-5
                && (advance - (0.001 - 0.0025 * tick as f32)).abs() < 1e-6,
            "released window tick {tick}, advance {advance}, speed {}",
            n.vel.dot(dir)
        );
    }
}
