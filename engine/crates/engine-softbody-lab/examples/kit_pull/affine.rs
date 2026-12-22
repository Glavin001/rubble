//! CPU-only alternative to the triangle-normal witness. Fit each seat once
//! in rest coordinates. A fold can flatten the point cloud without making
//! the force singular. Large negative weights still amplify local forces.
use super::{ExplicitBeams, ExplicitKind, Patch, Probe};
use glam::{DMat3, DVec3};
use serde_json::{json, Value};
use std::collections::BTreeSet;

struct Cloud {
    nodes: Vec<(usize, f64)>,
    // Local endpoints and global beam index, including parallel links.
    edges: Vec<(usize, usize, usize)>,
    radius: f64,
}

// Minimum Euclidean norm under sum(w)=1 and sum(w*p)=seat.
// Subtracting the centroid separates the constant and linear constraints.
// The correction lives in the row space of the centred coordinates, so
// any other solution adds a null vector orthogonal to this one.
fn fit(ps: &[DVec3], seat: DVec3) -> Result<Vec<f64>, String> {
    if ps.len() < 4 {
        return Err("need four or more supports per affine seat".into());
    }
    let uniform = 1. / ps.len() as f64;
    let centre = ps.iter().copied().sum::<DVec3>() * uniform;
    let mut gram = DMat3::ZERO;
    let mut trace = 0.;
    for &p in ps {
        let d = p - centre;
        gram += DMat3::from_cols(d * d.x, d * d.y, d * d.z);
        trace += d.length_squared();
    }
    if !trace.is_finite() || gram.determinant() <= 1e-10 * trace.powi(3) {
        return Err("singular affine rest cloud".into());
    }
    let slope = gram.inverse() * (seat - centre);
    let w: Vec<_> = ps
        .iter()
        .map(|&p| uniform + slope.dot(p - centre))
        .collect();
    let residual = ps
        .iter()
        .zip(&w)
        .map(|(&p, &a)| a * (p - seat))
        .sum::<DVec3>();
    if !residual.is_finite()
        || residual.length() > 1e-9
        || (w.iter().sum::<f64>() - 1.).abs() > 1e-10
    {
        return Err("inexact affine seat reproduction".into());
    }
    // Fixture bounds on extrapolation. At most twice a single node's
    // force norm and at most two units of negative counter-load.
    let l1 = w.iter().map(|x| x.abs()).sum::<f64>();
    let l2 = w.iter().map(|x| x * x).sum::<f64>().sqrt();
    if l2 > 2. || l1 > 5. {
        return Err(format!(
            "excessive affine extrapolation L1={l1:.3}, L2={l2:.3}"
        ));
    }
    Ok(w)
}

impl Cloud {
    fn bind(patch: &Patch, car: &ExplicitBeams, seat: DVec3) -> Result<Self, String> {
        let owner = |i: usize| car.self_groups.get(i).copied().unwrap_or(0);
        let group = owner(patch.nodes[0]);
        if group == 0 || patch.nodes.iter().any(|&i| owner(i) != group) {
            return Err("missing or mixed affine support ownership".into());
        }
        let pos = |i: usize| car.nodes[i].pos.as_dvec3();
        let members = car.beams.iter().enumerate().filter_map(|(i, b)| {
            let (a, c) = (b.a as usize, b.b as usize);
            (!b.broken
                && b.k > 0.
                && b.kind == ExplicitKind::JbeamPlain
                && owner(a) == group
                && owner(c) == group)
                .then_some((a, c, i))
        });
        // One physical edge out from the original triangle, within two
        // patch radii. No search farther afield if the neighbourhood fails.
        let mut ids = BTreeSet::from(patch.nodes);
        for (a, b, _) in members.clone() {
            for (i, j) in [(a, b), (b, a)] {
                if patch.nodes.contains(&i) && pos(j).distance(seat) <= 2. * f64::from(patch.radius)
                {
                    ids.insert(j);
                }
            }
        }
        let ids: Vec<_> = ids.into_iter().collect();
        let edges = members
            .filter_map(|(a, b, i)| {
                Some((ids.binary_search(&a).ok()?, ids.binary_search(&b).ok()?, i))
            })
            .collect();
        let ps: Vec<_> = ids.iter().map(|&i| pos(i)).collect();
        let radius = ps.iter().map(|p| p.distance(seat)).fold(0., f64::max);
        let nodes = ids.into_iter().zip(fit(&ps, seat)?).collect();
        let cloud = Self {
            nodes,
            edges,
            radius,
        };
        if cloud.disconnected(car) {
            return Err("disconnected rest cloud".into());
        }
        Ok(cloud)
    }

    // Keep the original weights through redundant link loss. Never couple
    // disconnected fragments or bridge a tear via a different component.
    fn disconnected(&self, car: &ExplicitBeams) -> bool {
        let mut seen = vec![false; self.nodes.len()];
        seen[0] = true;
        loop {
            let mut changed = false;
            for &(i, j, b) in &self.edges {
                let beam = &car.beams[b];
                if !beam.broken && beam.k > 0. && seen[i] != seen[j] {
                    seen[i] = true;
                    seen[j] = true;
                    changed = true;
                }
            }
            if !changed {
                return seen.contains(&false);
            }
        }
    }

    fn report(&self) -> Value {
        let negative = self.nodes.iter().map(|(_, w)| (-w).max(0.)).sum::<f64>();
        let l1 = self.nodes.iter().map(|(_, w)| w.abs()).sum::<f64>();
        let l2 = self.nodes.iter().map(|(_, w)| w * w).sum::<f64>().sqrt();
        json!({"nodeWeights": self.nodes, "radiusM":self.radius, "l1":l1, "l2":l2,
            "negativeWeight":negative, "supportEdges":self.edges.len()})
    }
}

pub struct Affine([Cloud; 2]);

impl Probe {
    /// Bind only in the unloaded spawn state, before replacing any arm.
    pub fn affine(&self, car: &ExplicitBeams, site: usize) -> Result<Affine, String> {
        let s = self.seats.get(site).ok_or("unknown affine seat")?;
        let error = |why: String| format!("{}: {why}", s.geometry["site"]);
        let gap = self.points(car, site)?.gap();
        if car.steps != 0 || !gap.is_finite() || gap.length() > 1e-9 {
            return Err("affine seats require coincident rest anchors".into());
        }
        if car.self_groups.get(s.cover.nodes[0]) == car.self_groups.get(s.receiver.nodes[0]) {
            return Err("affine seats require distinct owners".into());
        }
        let seat = s.pivot.ok_or("missing seat pivot")?.as_dvec3() - car.origin.as_dvec3();
        Ok(Affine([
            Cloud::bind(&s.cover, car, seat).map_err(error)?,
            Cloud::bind(&s.receiver, car, seat).map_err(error)?,
        ]))
    }
}

impl Affine {
    pub fn support_broken(&self, car: &ExplicitBeams) -> bool {
        self.0.iter().any(|c| c.disconnected(car))
    }

    pub fn report(&self) -> Value {
        json!({"cover":self.0[0].report(),"receiver":self.0[1].report()})
    }

    fn signed(&self) -> impl Iterator<Item = (usize, f64)> + '_ {
        self.0[0]
            .nodes
            .iter()
            .copied()
            .chain(self.0[1].nodes.iter().map(|&(i, w)| (i, -w)))
    }

    pub fn points(&self, car: &ExplicitBeams) -> Result<AffinePair<'_>, String> {
        if self.support_broken(car) {
            return Err("torn affine support".into());
        }
        let pos: Vec<_> = self
            .signed()
            .map(|(i, _)| car.nodes[i].pos.as_dvec3())
            .collect();
        if !car.origin.is_finite() || pos.iter().any(|p| !p.is_finite()) {
            return Err("invalid affine point".into());
        }
        Ok(AffinePair {
            seat: self,
            pos,
            origin: car.origin.as_dvec3(),
        })
    }
}

pub struct AffinePair<'a> {
    seat: &'a Affine,
    pos: Vec<DVec3>,
    origin: DVec3,
}

impl AffinePair<'_> {
    pub fn gap(&self) -> DVec3 {
        self.seat
            .signed()
            .zip(&self.pos)
            .map(|((_, w), &p)| w * p)
            .sum()
    }

    pub fn relative_velocity(&self, car: &ExplicitBeams) -> DVec3 {
        self.seat
            .signed()
            .map(|(i, w)| w * car.nodes[i].vel.as_dvec3())
            .sum()
    }

    pub fn weights(&self, dir: DVec3) -> Vec<(usize, DVec3)> {
        self.seat.signed().map(|(i, w)| (i, w * dir)).collect()
    }

    pub fn positions(&self) -> Vec<(usize, DVec3)> {
        self.seat
            .signed()
            .zip(&self.pos)
            .map(|((i, _), &p)| (i, p + self.origin))
            .collect()
    }

    pub fn apply(&self, car: &mut ExplicitBeams, tension_n: f64) -> Result<(), String> {
        if !tension_n.is_finite() || tension_n < 0. || !self.relative_velocity(car).is_finite() {
            return Err("invalid affine tension or velocity".into());
        }
        if self.seat.support_broken(car)
            || self
                .seat
                .signed()
                .zip(&self.pos)
                .any(|((i, _), &p)| car.nodes[i].pos.as_dvec3() != p)
        {
            return Err("stale or torn affine support".into());
        }
        if tension_n == 0. {
            return Ok(());
        }
        let dir = self
            .gap()
            .try_normalize()
            .ok_or("no direction at zero affine gap")?;
        let forces: Vec<_> = self
            .weights(-dir * tension_n)
            .into_iter()
            .map(|(i, f)| (i, (car.nodes[i].force.as_dvec3() + f).as_vec3()))
            .collect();
        if forces.iter().any(|(_, f)| !f.is_finite()) {
            return Err("invalid affine reaction".into());
        }
        for (i, f) in forces {
            car.nodes[i].force = f;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_softbody::explicit_beams::{Beam, ExplicitType, Node};
    use glam::Vec3;
    use std::path::Path;

    #[test]
    fn minimum_norm_or_explicit_rejection() {
        let mut ps = vec![DVec3::ZERO, DVec3::X, DVec3::Y, DVec3::Z, DVec3::ONE];
        let centre = ps.iter().copied().sum::<DVec3>() / 5.;
        let w = fit(&ps, centre).unwrap();
        assert!(w.iter().all(|a| (*a - 0.2).abs() < 1e-12));
        assert!(fit(&ps, DVec3::X * 40.).is_err());
        assert!(fit(&ps[..3], DVec3::ZERO).is_err());
        for p in &mut ps {
            p.z = 0.;
        }
        assert!(fit(&ps, DVec3::ZERO).is_err());
    }

    #[test]
    fn flat_state_preserves_balance_and_torn_support_releases() {
        let mut car = ExplicitBeams::empty(Default::default());
        let anchor = DVec3::new(0.2, 0.3, 0.1);
        let mut tetra = |start: usize| {
            for p in [Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::Z] {
                car.nodes.push(Node {
                    pos: p,
                    vel: Vec3::ZERO,
                    force: Vec3::ZERO,
                    mass: 1.,
                    friction: 0.,
                    flags: 0,
                });
                car.self_groups.push((start + 1) as u32);
            }
            for (a, b) in [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)] {
                car.beams.push(Beam::new(
                    (a + start) as u32,
                    (b + start) as u32,
                    ExplicitKind::JbeamPlain,
                    ExplicitType::Deformable,
                    1000.,
                    0.,
                    1.,
                    100.,
                    200.,
                    0.,
                ));
            }
            let p = Patch {
                nodes: [start, start + 1, start + 2],
                beams: [0, 1, 2],
                radius: 1.,
                offset: Vec3::ZERO,
            };
            Cloud::bind(&p, &car, anchor).unwrap()
        };
        let seat = Affine([tetra(0), tetra(4)]);
        assert!(seat.points(&car).unwrap().gap().length() < 1e-10);
        for (i, n) in car.nodes.iter_mut().enumerate() {
            n.pos.y = 0.;
            if i < 4 {
                n.pos += Vec3::new(0.5, 0.125, 0.25);
            }
            n.vel = Vec3::Y.cross(n.pos);
        }
        car.beams[0].broken = true;
        let pair = seat.points(&car).unwrap();
        let gap = pair.gap();
        assert!(gap.distance(DVec3::new(0.5, 0.125, 0.25)) < 1e-10);
        assert!(pair.relative_velocity(&car).distance(DVec3::Y.cross(gap)) < 1e-10);
        let mut net = DVec3::ZERO;
        let mut torque = DVec3::ZERO;
        for ((i, x), (j, f)) in pair.positions().into_iter().zip(pair.weights(-gap)) {
            assert_eq!(i, j);
            net += f;
            torque += x.cross(f);
        }
        assert!(net.length() < 1e-10 && torque.length() < 1e-10);
        pair.apply(&mut car, gap.length()).unwrap();
        for (i, w) in pair.weights(-gap) {
            assert!(car.nodes[i].force.as_dvec3().distance(w) < 1e-7);
        }
        for b in &mut car.beams[3..6] {
            b.broken = true;
        }
        assert!(seat.support_broken(&car));
        assert!(seat.points(&car).is_err());
        assert!(pair.apply(&mut car, 2.).is_err());
    }

    #[test]
    #[ignore = "requires KIT_PEEL_RIG with arch audit"]
    fn bind_both_arch_clouds() {
        let path = std::env::var_os("KIT_PEEL_RIG").unwrap();
        let dir = Path::new(&path);
        let t = crate::template_from_files("pull", &crate::read_export(dir).unwrap()).unwrap();
        let d = &t.desc;
        let (car, _) =
            ExplicitBeams::from_desc_jbeam_raycast(d, Vec3::ZERO, Vec3::ZERO, t.settings).unwrap();
        let owner = d.part("kit_midsize_bumper_F").unwrap();
        let links: Vec<_> = car
            .beams
            .iter()
            .enumerate()
            .filter_map(|(i, b)| {
                let a = owner.nodes.contains(&b.a);
                let (x, y) = if a { (b.a, b.b) } else { (b.b, b.a) };
                (a != owner.nodes.contains(&b.b) && b.kind == ExplicitKind::JbeamPlain && !b.broken)
                    .then_some((i, x as usize, y as usize))
            })
            .collect();
        for (side, sign) in [("l", 1.), ("r", -1.)] {
            let start = car.nodes[d.node_index()[&format!("bpfs4{side}")] as usize].pos;
            let probe = Probe::new(dir, side, &car, d, &links, sign, start).unwrap();
            for site in 0..3 {
                let affine = probe.affine(&car, site).unwrap();
                let points = affine.points(&car).unwrap();
                assert!(points.gap().length() < 1e-9);
                for key in ["cover", "receiver"] {
                    let c = &affine.report()[key];
                    println!(
                        "{side} {site} {key} n={} L1={:.3} L2={:.3} radius={:.3}",
                        c["nodeWeights"].as_array().unwrap().len(),
                        c["l1"].as_f64().unwrap(),
                        c["l2"].as_f64().unwrap(),
                        c["radiusM"].as_f64().unwrap()
                    );
                }
            }
        }
    }
}
