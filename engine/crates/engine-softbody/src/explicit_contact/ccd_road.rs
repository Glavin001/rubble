//! Couple the flat road to a *proposed* rigid impact zone. Alternating
//! individual node impulses and rigid projections can keep pressing the same
//! corner below the plane indefinitely. Instead include the angular part of
//! the zone's effective mass in the unilateral road impulse.
use glam::{DMat3, DQuat, DVec3, Vec3};

pub(crate) struct Road<'a> {
    pub plane: &'a dyn Fn(usize, usize) -> Option<f32>,
    pub reaction: &'a mut DVec3,
    pub work: &'a mut f64,
    pub torque: DVec3,
}

impl Road<'_> {
    pub(super) fn apply(
        &mut self,
        nodes: &[(usize, u32)],
        x0: &[Vec<Vec3>],
        x1: &mut [Vec<Vec3>],
        vel: &mut [Vec<Vec3>],
        m: &[Vec<f32>],
        h: f32,
    ) {
        let eligible = |&(v, i): &(usize, u32)| {
            let i = i as usize;
            let y = (self.plane)(v, i)?;
            (x0[v][i].y >= y).then_some((v, i, y))
        };
        if !nodes
            .iter()
            .filter_map(eligible)
            .any(|(v, i, y)| x1[v][i].y < y)
        {
            return;
        }
        let h = f64::from(h);
        let mut mass = 0.;
        let mut c = DVec3::ZERO;
        let mut p = DVec3::ZERO;
        for &(v, i) in nodes {
            let i = i as usize;
            let mi = m[v][i] as f64;
            mass += mi;
            c += x0[v][i].as_dvec3() * mi;
            p += vel[v][i].as_dvec3() * mi;
        }
        c /= mass;
        let mut vc = p / mass;
        let mut inertia = DMat3::ZERO;
        let mut l = DVec3::ZERO;
        for &(v, i) in nodes {
            let i = i as usize;
            let mi = m[v][i] as f64;
            let r = x0[v][i].as_dvec3() - c;
            l += r.cross(vel[v][i].as_dvec3() - vc) * mi;
            inertia += (DMat3::IDENTITY * r.length_squared()
                - DMat3::from_cols(r * r.x, r * r.y, r * r.z))
                * mi;
        }
        let inv = if inertia.determinant() > 0. {
            inertia.inverse()
        } else {
            return;
        };
        let mut w = inv * l;
        // The mean arm over the trial arc gives exactly the normal closing
        // speed over the step (including rotation). Each compressive impulse
        // cancels at most that closing. Re-evaluate all arms after each
        // sweep. Any residual still goes through the regular re-list gate.
        for _ in 0..32 {
            let mut changed = false;
            for (v, i, y) in nodes.iter().filter_map(eligible) {
                let a = w * h;
                let r = x0[v][i].as_dvec3() - c;
                let theta = a.length();
                let mean = if theta < 1e-5 {
                    r + 0.5 * a.cross(r) + a.cross(a.cross(r)) / 6.
                } else {
                    let axis = a / theta;
                    let tangent = axis.cross(r);
                    r + tangent * ((1. - theta.cos()) / theta)
                        + axis.cross(tangent) * (1. - theta.sin() / theta)
                };
                let arm = mean.cross(DVec3::Y);
                let vn = vc.y + w.dot(arm);
                let gap = f64::from(x0[v][i].y) - f64::from(y);
                let closing = -gap / h - vn;
                if closing <= 0. {
                    continue;
                }
                let dw = inv * arm;
                let k = 1. / mass + dw.dot(arm);
                // The updated spin changes the arc. If the frozen arm
                // overestimates the impulse, bracket first contact on the
                // actual arc instead of leaving the corner bouncing away.
                let mut j = closing / k;
                let height = |amount: f64| {
                    let rot = DQuat::from_scaled_axis((w + amount * dw) * h);
                    gap + (vc.y + amount / mass) * h + (rot * r - r).y
                };
                if height(j) > 1e-12 {
                    let mut lo = 0.;
                    for _ in 0..32 {
                        let mid = 0.5 * (lo + j);
                        if height(mid) < 0. {
                            lo = mid
                        } else {
                            j = mid
                        }
                    }
                }
                vc.y += j / mass;
                w += dw * j;
                *self.work += j * (vn + 0.5 * j * k);
                self.reaction.y -= j;
                self.torque -= (c + mean).cross(DVec3::Y) * j;
                changed = true;
            }
            if !changed {
                break;
            }
        }
        let rot = DQuat::from_scaled_axis(w * h);
        for &(v, i) in nodes {
            let i = i as usize;
            let start = x0[v][i].as_dvec3();
            let r = start - c;
            vel[v][i] = (vc + w.cross(r)).as_vec3();
            x1[v][i] = (start + vc * h + (rot * r - r)).as_vec3();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_corner_transfers_only_its_closing_impulse_and_can_turn() {
        let nodes = [(0, 0), (0, 1), (0, 2), (0, 3)];
        let m = [vec![2.; 4]];
        let h = 0.0005;
        let x0 = [vec![
            Vec3::new(-0.25, 0.001, -0.2),
            Vec3::new(0.25, 0.01, -0.2),
            Vec3::new(0.25, 0.02, 0.2),
            Vec3::new(-0.25, 0.01, 0.2),
        ]];
        let v = Vec3::new(5., -8., 2.);
        let mut x1 = [x0[0].iter().map(|x| *x + h * v).collect::<Vec<_>>()];
        let mut vel = [vec![v; 4]];
        let mut reaction = DVec3::ZERO;
        let mut work = 0.;
        let mut road = Road {
            plane: &|_, _| Some(0.),
            reaction: &mut reaction,
            work: &mut work,
            torque: DVec3::ZERO,
        };
        road.apply(&nodes, &x0, &mut x1, &mut vel, &m, h);
        assert!(
            x1[0][0].y.abs() < 1e-7 && x1[0].iter().all(|x| x.y >= -1e-8),
            "{x1:?}"
        );
        assert!(vel[0][2].y < vel[0][0].y && vel[0][0].y < 0.);
        let mut dp = DVec3::ZERO;
        let mut dl = DVec3::ZERO;
        let mut energy = 0.;
        for i in 0..4 {
            let change = 2. * (vel[0][i].as_dvec3() - v.as_dvec3());
            dp += change;
            dl += x0[0][i].as_dvec3().cross(change);
            energy += vel[0][i].as_dvec3().length_squared() - v.as_dvec3().length_squared();
            for j in 0..i {
                assert!((x0[0][i].distance(x0[0][j]) - x1[0][i].distance(x1[0][j])).abs() < 1e-6);
            }
        }
        assert!((dp + *road.reaction).length() < 1e-5);
        assert!((dl + road.torque).length() < 1e-5);
        assert!(energy < 0. && (energy - *road.work).abs() < 1e-4);
    }
}
