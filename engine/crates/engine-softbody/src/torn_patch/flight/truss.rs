//! Elastic impact of a free truss on an intact or split sheet. Forward
//! event integration of the one kicked drift, including edge crossings.
use super::{bend::Path, ExplicitBeamsWorld, Flight, Point, Result, NODE_IMMOVABLE, STEP, V};
use std::collections::BTreeMap;
mod sweep;
#[cfg(test)]
mod tests;

/// One isolated event from a certified full-truss drift. An intact
/// face has no sector. Work is the instantaneous kinetic change.
#[derive(Clone, Debug)]
pub struct TrussStrike {
    pub face: usize,
    pub sector: Option<usize>,
    pub edge: bool,
    pub fraction: f64,
    pub position: V,
    pub impulse_ns: f64,
    pub work_j: f64,
    pub midpoint_j: f64,
}

struct Drift {
    from: Vec<V>,
    to: Vec<V>,
    velocity: Vec<V>,
    pre: Vec<V>,
    inverse: Vec<f64>,
}
impl Drift {
    fn path(&self, point: Point) -> Path {
        Path {
            point,
            from: point.ids.map(|k| self.from[k as usize]),
            to: point.ids.map(|k| self.to[k as usize]),
        }
    }
    fn jacobian(paths: [Path; 4], hit: &sweep::Witness) -> BTreeMap<usize, V> {
        let mut g = BTreeMap::<usize, V>::new();
        for (p, b) in paths.into_iter().zip(hit.weights) {
            let forces = p.point.scatter_at(p.at(hit.time), b * hit.normal);
            for (k, f) in p.point.ids.into_iter().zip(forces) {
                *g.entry(k as usize).or_default() += f;
            }
        }
        g
    }
    // Combine duplicate Jacobian columns before computing the effective
    // mass. Apply a normal impulse to both members at the crossing, then
    // drift with the outgoing velocities only over the remaining time.
    fn impact(
        &mut self,
        paths: [Path; 4],
        hit: &sweep::Witness,
        remaining: f64,
    ) -> Result<(f64, f64, f64)> {
        let g = Self::jacobian(paths, hit);
        let inv = g
            .iter()
            .map(|(&k, n)| self.inverse[k] * n.length_squared())
            .sum::<f64>();
        let approach = g
            .iter()
            .map(|(&k, n)| self.velocity[k].dot(*n))
            .sum::<f64>();
        let v0 = g.iter().map(|(&k, n)| self.pre[k].dot(*n)).sum::<f64>();
        // For signed normal speed u, pre-kick speed p and inverse
        // effective mass D, kinetic and step-midpoint work are
        // J*(2u+JD)/2 and J*(p+u+JD)/2. Use the maximal rebound
        // satisfying both, and fail if separation would require gain.
        // After an event add its delta to both velocity arrays so
        // each work sum also includes the cross term with prior kicks.
        if approach >= 0. || v0 * approach <= 0. {
            return Err("elastic truss has no passive separating impulse");
        }
        let j = -(approach + v0.max(approach)) / inv;
        if !j.is_finite() || j == 0. {
            return Err("singular truss impact");
        }
        for (&to, x) in self.to.iter().zip(&mut self.from) {
            *x = x.lerp(to, hit.time);
        }
        for (k, n) in g {
            let dv = n * (j * self.inverse[k]);
            self.velocity[k] += dv;
            self.pre[k] += dv;
            self.to[k] += dv * remaining;
        }
        Ok((
            j.abs(),
            j * (approach + 0.5 * j * inv),
            0.5 * j * (approach + v0 + j * inv),
        ))
    }
}
fn node(i: usize) -> Point {
    Point::linear([i as u32; 3], [1., 0., 0.])
}

pub(super) fn solve(f: &Flight, w: &mut ExplicitBeamsWorld) -> Result<Vec<TrussStrike>> {
    let first = &f.sheet_start;
    let truss = f.full_start.as_ref().ok_or("missing truss start")?;
    let s = &w.vehicles[0];
    let b = &w.vehicles[1];
    let mut patches: Vec<_> = f
        .rows
        .iter()
        .map(|r| (r.face, Some(r.sector), r.points))
        .collect();
    for (i, t) in s.triangles.iter().enumerate() {
        if !f.rows.iter().any(|r| r.face == i) {
            if s.tri_torn(i) || s.tri_anti_only(i) {
                return Err("missing material face");
            }
            patches.push((i, None, t.nodes.map(|j| node(j as usize))));
        }
    }
    let mut d = Drift {
        from: first.iter().chain(truss).copied().collect(),
        to: vec![],
        velocity: vec![],
        pre: f.pre.clone(),
        inverse: vec![],
    };
    for body in &w.vehicles {
        for (i, n) in body.nodes.iter().enumerate() {
            if body.is_retired(i) {
                return Err("unsupported retired truss contact node");
            }
            d.to.push(n.pos.as_dvec3() + body.origin.as_dvec3());
            d.velocity.push(n.vel.as_dvec3());
            d.inverse.push(if n.has(NODE_IMMOVABLE) {
                0.
            } else {
                1. / f64::from(n.mass)
            });
        }
    }
    let mut remaining = f64::from(STEP);
    let mut previous = None;
    let mut strikes = vec![];
    loop {
        let mut earliest: Option<([Path; 4], sweep::Witness, bool, usize, Option<usize>)> = None;
        let mut simultaneous = false;
        let mut consider =
            |paths: [Path; 4], edge: bool, face: usize, sector: Option<usize>| -> Result<()> {
                if let Some(h) = sweep::first(&paths, edge, previous)? {
                    if let Some((q, other, ..)) = &earliest {
                        if (h.time - other.time).abs() <= 1e-10 {
                            // Adjacent faces can list the exact same edge.
                            // Distinct supports need a manifold even when
                            // their release positions still coincide.
                            let mut delta = Drift::jacobian(paths, &h);
                            for (k, v) in Drift::jacobian(*q, other) {
                                *delta.entry(k).or_default() -= v;
                            }
                            simultaneous |= delta.values().any(|v| v.length() > 1e-10);
                            return Ok(());
                        }
                        if h.time > other.time {
                            return Ok(());
                        }
                    }
                    simultaneous = false;
                    earliest = Some((paths, h, edge, face, sector));
                }
                Ok(())
            };
        let tool = (0..b.nodes.len())
            .map(|i| d.path(node(first.len() + i)))
            .collect::<Vec<_>>();
        for &(face, sector, tri) in &patches {
            let p = tri.map(|k| d.path(k));
            for &t in &tool {
                consider([p[0], p[1], p[2], t], false, face, sector)?;
            }
            for i in 0..3 {
                for e in b.beams.iter().filter(|e| !e.broken) {
                    consider(
                        [p[i], p[(i + 1) % 3], tool[e.a as usize], tool[e.b as usize]],
                        true,
                        face,
                        sector,
                    )?;
                }
            }
        }
        let Some((paths, hit, edge, face, sector)) = earliest else {
            break;
        };
        if simultaneous {
            return Err("simultaneous truss impact needs a manifold");
        }
        remaining *= 1. - hit.time;
        let (impulse_ns, work_j, midpoint_j) = d.impact(paths, &hit, remaining)?;
        strikes.push(TrussStrike {
            face,
            sector,
            edge,
            fraction: 1. - remaining / f64::from(STEP),
            position: hit.position,
            impulse_ns,
            work_j,
            midpoint_j,
        });
        previous = Some((hit.position, hit.normal));
        if remaining == 0. {
            break;
        }
        if strikes.len() > 128 {
            return Err("elastic truss event sequence did not terminate");
        }
    }
    if !strikes.is_empty() {
        let mut i = 0;
        for body in &mut w.vehicles {
            for n in &mut body.nodes {
                n.pos = (d.to[i] - body.origin.as_dvec3()).as_vec3();
                n.vel = d.velocity[i].as_vec3();
                i += 1;
            }
        }
    }
    Ok(strikes)
}
