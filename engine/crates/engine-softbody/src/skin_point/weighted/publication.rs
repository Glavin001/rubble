//! An exact elastic impulse sits on the energy boundary. Rounding its
//! support velocities independently can move the published state outside
//! that boundary. For an isolated incoming strike, test the scalar impulse
//! itself and the two adjacent f32 values immediately below it. Never
//! clamp a velocity or change the force direction to correct roundoff.
use super::*;

pub(super) fn passive(
    exact: f64,
    carrier: usize,
    bodies: &[ExplicitBeams],
    v: &[Vec<DVec3>],
    pre: &[Vec<Vec3>],
    ((point, node), hit, row): &((usize, usize), sweep::Hit, Vec<DVec3>),
) -> f64 {
    let certified = |j: f64| {
        let mut centered = 0.;
        let mut published = 0.;
        let mut kinetic = 0.;
        let mut separation = 0.;
        let mut kick = |b: usize, i: usize, g: DVec3| {
            let m = bodies[b].nodes[i].mass as f64;
            let free = v[b][i];
            let end = (free + g * j / m).as_vec3();
            let impulse = (end.as_dvec3() - free) * m;
            let initial = pre[b][i];
            separation += g.dot(end.as_dvec3());
            centered += impulse.dot(end.as_dvec3() + initial.as_dvec3());
            kinetic += impulse.dot(end.as_dvec3() + free);
            // Same independently rounded differences and sums as the
            // whole-step CPU ledger. The factor 1/2 cancels in the sign.
            published += m
                * (end - free.as_vec3())
                    .as_dvec3()
                    .dot((initial + end).as_dvec3());
        };
        kick(*point, *node, hit.normal);
        for (k, &g) in row.iter().enumerate() {
            if g != DVec3::ZERO {
                kick(carrier, k, g);
            }
        }
        centered <= 0. && kinetic <= 0. && published <= 0. && separation >= 0.
    };
    if !certified(exact) {
        let mut down = exact as f32;
        if down as f64 >= exact {
            down = down.next_down();
        }
        for candidate in [down, down.next_down()] {
            if candidate > 0. && certified(candidate as f64) {
                return candidate as f64;
            }
        }
    }
    // No roundoff-only certificate (e.g. a loaded reversal). Leave the
    // mechanical solution unchanged and the discrepancy visible to tests.
    exact
}
