//! Optional per-step trace of rigid projection. Keep absolute velocities
//! so a reader can recompute each increment without the solver's meter.
use glam::Vec3;

#[derive(Clone, Debug)]
pub struct ZoneMember {
    pub body: usize,
    pub node: u32,
    pub mass: f32,
    pub fixed: bool,
    /// Incoming, after the force kick, entering this projection, leaving it.
    pub velocities: [Vec3; 4],
}

#[derive(Clone, Debug)]
pub struct ZoneWork {
    pub round: u32,
    pub members: Vec<ZoneMember>,
}

impl ZoneWork {
    /// Impulse delivered to a stationary support by the pinned projection.
    /// The prescribed final velocity is zero for every member. The incoming
    /// momentum immediately before *this* projection goes to the support.
    /// Do not use measured outgoing speeds or the world balance to infer it.
    /// A free cluster owes the support nothing, even if its solve is wrong.
    pub fn support_impulse(&self) -> glam::DVec3 {
        if !self.members.iter().any(|m| m.fixed) {
            return glam::DVec3::ZERO;
        }
        self.members
            .iter()
            .filter(|m| !m.fixed)
            .map(|m| m.velocities[2].as_dvec3() * f64::from(m.mass))
            .sum()
    }

    // g(out) - g(in) = m/2 (out-in) · (out+in+incoming-free).
    // With a previous contact in the same drift, in differs from free.
    pub fn increment(&self) -> f64 {
        self.members
            .iter()
            .map(|m| {
                let [pre, free, before, after] = m.velocities.map(|v| v.as_dvec3());
                0.5 * f64::from(m.mass) * (after - before).dot(after + before + pre - free)
            })
            .sum()
    }
}

impl super::CcdStats {
    // Each component of a velocity update is rounded to the nearest
    // unit before fixed-point summation. Delta from this conversion
    // only, before the rounded sum is added to the f32 base velocity.
    pub(in super::super) fn measure_rounding(&mut self, dv: glam::DVec3, im: f32, scale: f64) {
        let unit = 1. / scale;
        let scaled = dv / unit;
        let nearest = glam::DVec3::from_array(scaled.to_array().map(f64::round_ties_even));
        self.row_rounding += (nearest - scaled) * (unit / f64::from(im));
        self.row_rounding_bound += 3f64.sqrt() * 0.5 * unit / f64::from(im);
    }
}

pub(super) struct Trace<'a> {
    pub pre: &'a [Vec<Vec3>],
    pub free: &'a [Vec<Vec3>],
    pub output: &'a mut Vec<ZoneWork>,
}

impl Trace<'_> {
    pub fn record(
        &mut self,
        round: u32,
        nodes: &[(usize, u32)],
        mass: &[Vec<f32>],
        inverse: &[Vec<f32>],
        before: &[Vec3],
        post: &[Vec<Vec3>],
    ) {
        let members = nodes
            .iter()
            .zip(before)
            .map(|(&(body, node), &v)| {
                let i = node as usize;
                ZoneMember {
                    body,
                    node,
                    mass: mass[body][i],
                    fixed: inverse[body][i] == 0.,
                    velocities: [self.pre[body][i], self.free[body][i], v, post[body][i]],
                }
            })
            .collect();
        self.output.push(ZoneWork { round, members });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn repeated_projection_counts_only_incremental_work() {
        // One 2 kg mass with incoming 1 m/s and free speed 5 m/s.
        // Its first contact takes it to 3 m/s. The second takes it to
        // rest. Total centred work is -5 J, kinetic change is -25 J.
        let mut output = vec![];
        let mut trace = Trace {
            pre: &[vec![Vec3::X]],
            free: &[vec![5. * Vec3::X]],
            output: &mut output,
        };
        for (round, (u, v)) in [(5., 3.), (3., 0.)].into_iter().enumerate() {
            trace.record(
                round as u32,
                &[(0, 0)],
                &[vec![2.]],
                &[vec![0.5]],
                &[u * Vec3::X],
                &[vec![v * Vec3::X]],
            );
        }
        assert_eq!(output[0].support_impulse(), glam::DVec3::ZERO);
        assert_eq!(output[0].increment(), -8.);
        assert_eq!(output[1].increment(), 3.);
        assert_eq!(output.iter().map(ZoneWork::increment).sum::<f64>(), -5.);
    }

    use crate::explicit_contact::{ccd, ccd_vel};
    use glam::DVec3;

    fn strike(
        st: &mut ccd::CcdStats,
        mobile: bool,
        rounds: u32,
        e: f32,
        pressure: bool,
    ) -> (Vec<Vec<Vec3>>, Vec<ZoneWork>) {
        strike_with_policy(Some(8), st, mobile, rounds, e, pressure)
    }

    #[test]
    fn strict_mode_preserves_certified_support() {
        let mut st = ccd::CcdStats::default();
        let (v, z) = strike_with_policy(None, &mut st, false, 0, 0., false);
        assert_eq!(v[1][0], Vec3::ZERO);
        assert!(z.is_empty());
        assert_eq!((st.zones, st.rigid_projections), (1, 0));
    }

    #[test]
    #[should_panic(expected = "deformable contact unresolved before rigid projection: pair count 1")]
    fn strict_mode_rejects_the_same_pinned_projection_before_motion() {
        strike_with_policy(None, &mut Default::default(), false, 0, 0., true);
    }

    fn strike_with_policy(
        rigid_rounds: Option<u32>,
        st: &mut ccd::CcdStats,
        mobile: bool,
        rounds: u32,
        e: f32,
        pressure: bool,
    ) -> (Vec<Vec<Vec3>>, Vec<ZoneWork>) {
        let gap = 0.0005;
        let pair = ccd::CcdPair {
            k: [(0, 0), (0, 1), (0, 2), (1, 0)],
            nn: 3,
            xi: gap,
            covered: 0,
        };
        let x0 = [
            vec![Vec3::new(-1., -1., 0.), Vec3::new(1., -1., 0.), Vec3::Y],
            vec![Vec3::Z * gap],
        ];
        let mut x1 = x0.clone();
        let mut v = vec![vec![Vec3::ZERO; 3], vec![-5. * Vec3::Z]];
        x1[1][0] += v[1][0] * 0.0005;
        let mut incoming = v.clone();
        if e > 0. {
            incoming[1][0] = -Vec3::Z;
        }
        let mut warm = ccd_vel::Warm {
            vf: v.clone(),
            pressure,
            measure_rows: true,
            zone_trace: Some(vec![]),
            ..Default::default()
        };
        ccd::resolve(
            &[pair],
            &x0,
            &mut x1,
            &mut v,
            &[vec![2.; 3], vec![2.]],
            &[vec![0., 0., if mobile { 0.5 } else { 0. }], vec![0.5]],
            0.0005,
            rounds,
            0,
            rigid_rounds,
            st,
            &incoming,
            e,
            Some(&mut warm),
            None,
            None,
            None,
        );
        (v, warm.zone_trace.unwrap())
    }

    #[test]
    fn fixed_row_share_is_measured_once_across_passes_and_retries() {
        // Triangle weights 1/4, 1/4, 1/2. A 2 kg tip at -5 m/s hits
        // one mobile 2 kg vertex. J=5/(1/2 + (1/2)^2/2)=8 N s.
        // Each fixed vertex receives -2 N s, the mobile vertex -4 N s.
        let mut st = ccd::CcdStats::default();
        let (v, z) = strike(&mut st, true, 8, 0., false);
        assert!(z.is_empty());
        assert_eq!(v[1][0], -Vec3::Z);
        assert_eq!(v[0][2], -2. * Vec3::Z);
        assert_eq!(st.fixed_row_impulse, -4. * DVec3::Z);
        // Accumulate a second accepted pass on a fully fixed plane.
        // Kick from -1 to -5 m/s. Both Poisson attempts (+5 and +2.5)
        // exceed the positive-work limit. Only the final stop pays 10 N s.
        let (v, z) = strike(&mut st, false, 8, 1., false);
        assert!(z.is_empty());
        assert_eq!(st.e_scaled, 2);
        assert_eq!(v[1][0], Vec3::ZERO);
        assert_eq!(st.fixed_row_impulse, -14. * DVec3::Z);
    }

    #[test]
    fn stationary_plane_receives_the_fallback_impulse_once() {
        let mut st = ccd::CcdStats::default();
        let (v, z) = strike(&mut st, false, 0, 0., false);
        assert_eq!(v[1][0], Vec3::ZERO);
        assert!(z.is_empty());
        assert_eq!(st.fixed_row_impulse, -10. * DVec3::Z);
        assert_eq!(st.work_zones, -25.);
    }

    #[test]
    fn pinned_projection_receives_only_its_entry_momentum() {
        // Isolate the fallback. For a normal strike on a fixed wall
        // the prescribed zero outgoing velocity requires -10 N s.
        let mut st = ccd::CcdStats::default();
        // The frictionless normal fallback now handles this geometry.
        // Pressure mode still forces the pinned path under test.
        let (v, mut z) = strike(&mut st, false, 0, 0., true);
        assert_eq!(v[1][0], Vec3::ZERO);
        assert_eq!(z.len(), 1);
        assert_eq!(st.rigid_projections, 1);
        assert_eq!(st.fixed_row_impulse, DVec3::ZERO);

        assert_eq!(z[0].support_impulse(), -10. * DVec3::Z);

        // Fabricating an exit velocity cannot buy a balancing reaction.
        let hit = z[0].members.iter_mut().find(|m| m.body == 1).unwrap();
        hit.velocities[3] = Vec3::Z;
        let dp = 2. * (hit.velocities[3] - hit.velocities[1]).as_dvec3();
        assert_eq!(dp + z[0].support_impulse(), 2. * DVec3::Z);
    }
    #[test]
    fn rounding_is_bounded_and_never_booked_to_the_support() {
        // Each axis lands on a half-unit tie. At mass 128 kg the
        // impulse error has length sqrt(3)*64*2^-22 N s.
        let mut stats = ccd::CcdStats::default();
        let unit = 1. / ccd::VEL_FIXED;
        stats.measure_rounding(
            DVec3::new(0.5, 1.5, -1.5) * f64::from(unit),
            1. / 128.,
            f64::from(ccd::VEL_FIXED),
        );
        assert_eq!(
            stats.row_rounding,
            DVec3::new(-1., 1., -1.) * 64. * f64::from(unit)
        );
        assert_eq!(stats.row_rounding.length(), stats.row_rounding_bound);
        assert_eq!(stats.fixed_row_impulse, DVec3::ZERO);
    }
}

#[cfg(test)]
#[path = "ccd_anchor_tests.rs"]
mod anchor;
