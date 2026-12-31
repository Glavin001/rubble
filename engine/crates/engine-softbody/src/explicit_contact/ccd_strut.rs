//! A wire endpoint against a panel is already swept against the whole
//! face. Avoid multiplying that constraint by the number of incident
//! struts. Recheck ownership whenever the solver changes the trajectories.
use super::CcdPair;
use glam::{DVec3, Vec3};
use std::collections::{HashMap, HashSet};

type Key = (usize, u32);

// A tentative trajectory may run the tip right through the panel, making
// the strut interior appear to hit too. Solve the tip first, then sweep
// ALL pairs on the resulting paths before allowing convergence. Restrict
// this to the first round, and only to tips with an actual face impact.
pub(in super::super) fn active_tips(pairs: &[CcdPair], hits: &[(usize, f32)]) -> HashSet<Key> {
    if !hits.iter().any(|&(i, _)| pairs[i].covered != 0) {
        return HashSet::new();
    }
    hits.iter()
        .map(|&(i, _)| &pairs[i])
        .filter(|p| p.nn == 3)
        .map(|p| p.k[3])
        .collect()
}

impl CcdPair {
    pub(in super::super) fn waits_for_tip(&self, tips: &HashSet<Key>) -> bool {
        self.covered != 0
            && (0..4).any(|i| self.covered & (1 << i) != 0 && tips.contains(&self.k[i]))
    }
}

// Each bit marks a wire endpoint with a point-face sweep covering the
// opposite edge at least as far out as the edge-edge sweep.
pub(in super::super) fn mark(pairs: &mut [CcdPair], wire: impl Fn(usize) -> bool) {
    let mut faces = HashMap::new();
    let key = |v: Key, i: Key, j: Key| (v, i.min(j), i.max(j));
    for p in pairs.iter().filter(|p| p.nn == 3 && wire(p.k[3].0)) {
        let [a, b, c, v] = p.k;
        for (i, j) in [(a, b), (a, c), (b, c)] {
            let gap = faces.entry(key(v, i, j)).or_insert(0f32);
            *gap = gap.max(p.xi);
        }
    }
    for p in pairs.iter_mut().filter(|p| p.nn == 2) {
        for i in 0..4 {
            let j = if i < 2 { 2 } else { 0 };
            if faces
                .get(&key(p.k[i], p.k[j], p.k[j + 1]))
                .is_some_and(|&x| x >= p.xi)
            {
                p.covered |= 1 << i;
            }
        }
    }
}

// Quadratic Bernstein coefficients of the dot of two linear vectors.
fn dot([a, b]: [DVec3; 2], [c, d]: [DVec3; 2]) -> [f64; 3] {
    [a.dot(c), 0.5 * (a.dot(d) + b.dot(c)), b.dot(d)]
}

fn dominates(a: [Vec3; 4], b: [Vec3; 4], i: usize) -> bool {
    let j = if i < 2 { 2 } else { 0 };
    let diff = |l: usize, r: usize| [a, b].map(|x| x[l].as_dvec3() - x[r].as_dvec3());
    let d = diff(i ^ 1, i);
    let e = diff(j + 1, j);
    let r = diff(j, i);
    let s = diff(j + 1, i);
    // For the closest point on the opposite segment, its displacement
    // from the wire tip must have negative dot with the outgoing wire.
    // Convexity then makes the tip optimal on the entire wire. Check
    // each possible projection region over the whole linear time step.
    let rd = dot(r, d);
    let sd = dot(s, d);
    let re = dot(r, e);
    let se = dot(s, e);
    // Stay conservative near a degenerate edge or a feature transition.
    let scale = [d, e, r, s]
        .into_iter()
        .flatten()
        .map(|v| v.length_squared())
        .fold(0., f64::max);
    let eps = 128. * f64::EPSILON * scale;
    let neg = |p: [f64; 3]| p.iter().all(|&v| v < -eps);
    if !neg(re) && !neg(rd) {
        return false;
    }
    if !neg(se.map(|x| -x)) && !neg(sd) {
        return false;
    }
    if neg(re.map(|x| -x)) || neg(se) {
        return true;
    }
    // Interior projection: (r·d)(e·e) − (r·e)(d·e) < 0.
    // Degree-four coefficients, omitting positive binomial divisors.
    let ee = dot(e, e);
    let de = dot(d, e);
    let mut coeff = [0.; 5];
    for k in 0..3 {
        for l in 0..3 {
            coeff[k + l] += [1., 2., 1.][k] * [1., 2., 1.][l] * (rd[k] * ee[l] - re[k] * de[l]);
        }
    }
    coeff.iter().all(|&v| v < -eps * scale)
}

pub(super) fn redundant(mask: u8, a: [Vec3; 4], b: [Vec3; 4]) -> bool {
    (0..4).any(|i| mask & (1 << i) != 0 && dominates(a, b, i))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn closest_endpoint_at_both_ends_can_hide_an_interior_collision() {
        // Fixed panel edge along Z. The tip moves horizontally at y=1.
        // Both end poses point away, but halfway through the step the
        // strut spans y=+1 to -1 through the middle of the panel edge.
        let pose = |x: f32| {
            [
                -Vec3::Z,
                Vec3::Z,
                Vec3::new(x, 1., 0.),
                Vec3::new(2. * x, -1., 0.),
            ]
        };
        let (a, b) = (pose(-2.), pose(2.));
        assert!(redundant(4, a, a) && redundant(4, b, b));
        assert!(!redundant(4, a, b));
        assert!(!redundant(0, a, a));
        let flip = |p: [Vec3; 4]| [p[3], p[2], p[1], p[0]];
        assert!(redundant(2, flip(a), flip(a)));
        assert!(!redundant(2, flip(a), flip(b)));
    }

    #[test]
    fn only_a_listed_face_covering_the_edge_and_gap_can_own_a_tip() {
        let face = CcdPair {
            k: [(1, 2), (1, 1), (1, 0), (0, 0)],
            nn: 3,
            covered: 0,
            xi: 0.001,
        };
        let edge = CcdPair {
            k: [(0, 0), (0, 1), (1, 0), (1, 2)],
            nn: 2,
            covered: 0,
            xi: 0.001,
        };
        let mut pairs = [face, edge.clone(), edge.clone(), edge];
        pairs[2].xi *= 2.;
        pairs[3].k[3] = (1, 3);
        mark(&mut pairs, |v| v == 0);
        assert_eq!(pairs.each_ref().map(|p| p.covered), [0, 1, 0, 0]);
        assert!(!pairs[1].waits_for_tip(&active_tips(&pairs, &[(1, 0.)])));
        assert!(pairs[1].waits_for_tip(&active_tips(&pairs, &[(1, 0.), (0, 0.)])));
    }
}
