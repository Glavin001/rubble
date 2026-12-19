//! When two constraints have nearly the same normal and lever arm,
//! the residual can be tiny while both retain substantial impulses.
//! Transfer pressure to the tighter row along a feasible dual direction.
use super::{Ctx, State, VRow};

impl crate::explicit_contact::Dat {
    pub fn exchange_impulses(&mut self, on: bool) {
        self.warm.exchange = on;
    }
}

use glam::DVec3;
use std::collections::BTreeMap;

struct Node {
    v: DVec3,
    inverse: f64,
    incident: Vec<usize>,
}

struct Row {
    k: [usize; 4],
    g: [DVec3; 4],
    norm: f64,
    b: f64,
    lambda: f64,
}
impl Row {
    fn residual(&self, nodes: &[Node]) -> f64 {
        self.k
            .iter()
            .zip(self.g)
            .fold(self.b, |h, (&k, g)| h + nodes[k].v.dot(g))
    }
    fn apply(&mut self, nodes: &mut [Node], impulse: f64) {
        self.lambda += impulse;
        for (&k, g) in self.k.iter().zip(self.g) {
            let node = &mut nodes[k];
            node.v += g * (node.inverse * impulse);
        }
    }
    fn gram(&self, other: &Self, nodes: &[Node]) -> f64 {
        let mut dot = 0.;
        for (&i, a) in self.k.iter().zip(self.g) {
            for (&j, b) in other.k.iter().zip(other.g) {
                if i == j {
                    dot += nodes[i].inverse * a.dot(b);
                }
            }
        }
        dot
    }
}

impl Ctx<'_> {
    // Minimize the same normal-contact quadratic as APGD. Scale each
    // Jacobian to unit mass norm, so an impulse transfer from i to j has
    // curvature 2(1 - <i,j>). A coordinate sweep alone can spend many
    // iterations shuffling a tiny residual between nearly equal rows.
    // Only form products with neighbours. No dense contact matrix.
    pub(super) fn exchange(
        &self,
        rows: &[VRow],
        ids: &[usize],
        impulses: &mut [f32],
        base: &State,
    ) -> bool {
        let mut local = BTreeMap::new();
        let mut nodes = Vec::new();
        let mut group = Vec::with_capacity(ids.len());
        for &i in ids {
            let r = &rows[i];
            let k = r.k.map(|key| {
                *local.entry(key).or_insert_with(|| {
                    let index = nodes.len();
                    nodes.push(Node {
                        v: base[key.0][key.1 as usize].as_dvec3(),
                        inverse: self.mi(key) as f64,
                        incident: vec![],
                    });
                    index
                })
            });
            let mut row = Row {
                k,
                g: r.w.map(|w| r.n.as_dvec3() * f64::from(w)),
                norm: 1.,
                b: r.b as f64,
                lambda: 0.,
            };
            row.norm = row.gram(&row, &nodes).sqrt();
            if !row.norm.is_finite() || row.norm == 0. {
                return false;
            }
            row.b /= row.norm;
            for (g, key) in row.g.iter_mut().zip(k) {
                *g /= row.norm;
                if nodes[key].inverse > 0. && *g != DVec3::ZERO {
                    nodes[key].incident.push(group.len());
                }
            }
            row.apply(&mut nodes, impulses[i] as f64 * row.norm);
            group.push(row);
        }
        let mut seen = vec![usize::MAX; group.len()];
        for _ in 0..self.iters {
            let mut changed = false;
            seen.fill(usize::MAX);
            for i in 0..group.len() {
                let donor = &group[i];
                if donor.lambda <= 0. {
                    continue;
                }
                let h = donor.residual(&nodes);
                let mut best = (0., i, 0.);
                for key in donor.k {
                    for &j in &nodes[key].incident {
                        if j == i || seen[j] == i {
                            continue;
                        }
                        seen[j] = i;
                        let drop = h - group[j].residual(&nodes);
                        if drop <= 0. {
                            continue;
                        }
                        let curvature = 2. * (1. - donor.gram(&group[j], &nodes)).max(0.);
                        let transfer = if curvature == 0. {
                            donor.lambda
                        } else {
                            donor.lambda.min(drop / curvature)
                        };
                        let gain = transfer * (drop - 0.5 * transfer * curvature);
                        if gain > best.0 {
                            best = (gain, j, transfer);
                        }
                    }
                }
                if best.0 > 0. {
                    group[i].apply(&mut nodes, -best.2);
                    group[best.1].apply(&mut nodes, best.2);
                    changed = true;
                }
            }
            for r in &mut group {
                let d = (-r.residual(&nodes)).max(-r.lambda);
                if d != 0. {
                    r.apply(&mut nodes, d);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        if group
            .iter()
            .any(|r| !((r.lambda / r.norm) as f32).is_finite() || r.lambda < 0.)
        {
            return false;
        }
        for (&i, r) in ids.iter().zip(group) {
            impulses[i] = (r.lambda / r.norm) as f32;
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Vec3, Warm};
    use super::*;
    use crate::explicit_contact::ccd::{CcdPair, CcdStats};

    // A 1 kg probe approaches two nearly parallel stationary faces.
    // Only the closer plane should support it. A tangential velocity
    // remains and the entire 5 N s reaction belongs to that plane.
    #[test]
    fn nearly_parallel_faces_do_not_share_pressure_across_clearance() {
        for sign in [-1., 1.] {
            for swap in [false, true] {
                let pairs = [0, 3].map(|i| CcdPair {
                    k: [(0, i), (0, i + 1), (0, i + 2), (1, 0)],
                    nn: 3,
                    xi: 0.0005,
                    covered: 0,
                });
                let ctx = Ctx {
                    pairs: &pairs,
                    x0: &[],
                    im: &[vec![0.; 6], vec![1.]],
                    h: 0.0005,
                    iters: 32,
                    newton_e: 0.,
                    pressure: false,
                    precise: false,
                    first_sphere: None,
                };
                let mut rows = [0, 1].map(|q| {
                    let near = (q == 0) != swap;
                    let b = if near { 0. } else { 0.0002 };
                    VRow {
                        q,
                        k: pairs[q].k,
                        w: [-0.25, -0.25, -0.5, 1.],
                        n: if near {
                            Vec3::Z
                        } else {
                            (Vec3::Z + Vec3::X * sign * 0.0001).normalize()
                        },
                        b,
                        l: 2.5,
                        s0: pairs[q].xi + ctx.h * b,
                        imp: true,
                    }
                });
                let base = vec![vec![Vec3::ZERO; 6], vec![Vec3::new(sign, 0., -5.)]];
                let warm = Warm {
                    vf: base.clone(),
                    exchange: true,
                    ..Default::default()
                };
                let mut v = base.clone();
                let mut st = CcdStats::default();
                if !ctx.solve(&mut rows, &base, &mut v, &mut st) {
                    assert!(ctx.pressed(&mut rows, &base, &mut v, &base, &warm, &mut st));
                }
                assert_eq!(rows[swap as usize].l, 5.);
                assert_eq!(rows[!swap as usize].l, 0.);
                assert_eq!(v[1][0], Vec3::X * sign);
            }
        }
    }
}
