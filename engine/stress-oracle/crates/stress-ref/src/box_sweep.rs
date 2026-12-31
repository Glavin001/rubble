//! Continuous queries for translating box probes against moving rigid geometry.
use crate::contact::OBox;
use crate::math::Vec3;

impl OBox {
    /// Certify clearance of a translating probe during one recorded
    /// interval. Centres interpolate linearly, the obstacle rotates on
    /// the shortest arc. False means possible contact, never a hit for
    /// impulse response. Neither dimensions nor solver state are changed.
    pub fn clear_during_motion(
        &self,
        travel: Vec3,
        from: &OBox,
        to: &OBox,
    ) -> Result<bool, &'static str> {
        if (from.half - to.half).norm2() != 0. {
            return Err("box size changed during sweep");
        }
        // Validate both transforms before deriving a relative rotation.
        to.translation_interval(Vec3::ZERO, from)?;
        if from.rotation.det() < 0. || to.rotation.det() < 0. {
            return Err("a reflection has no rotation arc");
        }
        // Along that arc no corner turns farther from its initial
        // position than 2 |half| sin(angle/2). For rotation matrices
        // ||R1-R0||_F² = 8 sin²(angle/2), including the half turn.
        let chord2 = (0..3)
            .map(|i| (to.rotation.col(i) - from.rotation.col(i)).norm2())
            .sum::<f64>()
            / 2.;
        let radius = chord2.sqrt() * from.half.norm();
        let envelope = OBox {
            center: from.center,
            rotation: from.rotation,
            half: from.half + Vec3::splat(radius),
            hull: None,
            parts: None,
        };
        Ok(self
            .translation_interval(travel - (to.center - from.center), &envelope)?
            .is_none())
    }

    /// Fraction of a straight translation during which the two oriented
    /// boxes touch or overlap, clipped to [0, 1]. Both rotations are fixed.
    /// Pass relative displacement if both bodies translate. A stationary
    /// overlap gives (0, 1), a single grazing instant gives (t, t).
    /// Hulls and compounds need a different query, never substitute an AABB.
    pub fn translation_interval(
        &self,
        displacement: Vec3,
        obstacle: &OBox,
    ) -> Result<Option<(f64, f64)>, &'static str> {
        for b in [self, obstacle] {
            if b.hull.is_some() || b.parts.is_some() {
                return Err("translation_interval only supports boxes");
            }
            if !(0..3).all(|i| {
                b.center[i].is_finite()
                    && b.half[i].is_finite()
                    && b.half[i] > 0.
                    && displacement[i].is_finite()
                    && (0..3).all(|j| {
                        let expected = if i == j { 1. } else { 0. };
                        (b.rotation.col(i).dot(b.rotation.col(j)) - expected).abs() < 1e-9
                    })
            }) {
                return Err("invalid box transform, size or displacement");
            }
        }
        let axes = |b: &OBox| [0, 1, 2].map(|i| b.rotation.col(i));
        let a = axes(self);
        let b = axes(obstacle);
        let mut enter = 0_f64;
        let mut exit = 1_f64;
        // For each separating axis n, intersect |d - t v| <= r
        // with the interval on every other axis. Zero cross products
        // impose no restriction. The common scale cancels in the ratio.
        let cross = a.into_iter().flat_map(|x| b.map(|y| x.cross(y)));
        for n in a.into_iter().chain(b).chain(cross) {
            let d = n.dot(obstacle.center - self.center);
            let v = n.dot(displacement);
            let r: f64 = (0..3)
                .map(|i| self.half[i] * n.dot(a[i]).abs() + obstacle.half[i] * n.dot(b[i]).abs())
                .sum();
            if v == 0. {
                if d.abs() > r {
                    return Ok(None);
                }
            } else {
                let first = (d - r) / v;
                let last = (d + r) / v;
                enter = enter.max(first.min(last));
                exit = exit.min(first.max(last));
                if enter > exit {
                    return Ok(None);
                }
            }
        }
        Ok(Some((enter, exit)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::Mat3;

    fn cube(center: Vec3) -> OBox {
        OBox {
            center,
            rotation: Mat3::IDENTITY,
            half: Vec3::splat(0.5),
            hull: None,
            parts: None,
        }
    }

    #[test]
    fn crossing_between_clear_endpoints_and_graze() {
        let wall = cube(Vec3::ZERO);
        let p = cube(Vec3::new(-2., 0., 0.));
        let v = Vec3::new(4., 0., 0.);
        assert_eq!(p.translation_interval(v, &wall), Ok(Some((0.25, 0.75))));
        assert_eq!(wall.translation_interval(-v, &p), Ok(Some((0.25, 0.75))));
        assert_eq!(p.translation_interval(Vec3::ZERO, &wall), Ok(None));
        assert_eq!(
            wall.translation_interval(Vec3::ZERO, &wall),
            Ok(Some((0., 1.)))
        );
        assert_eq!(
            p.translation_interval(Vec3::new(2., 2., 0.), &wall),
            Ok(Some((0.5, 0.5)))
        );
        assert_eq!(
            p.translation_interval(Vec3::new(2., 2.001, 0.), &wall),
            Ok(None)
        );
    }

    #[test]
    fn turning_bar_can_cross_between_clear_poses() {
        // A 4 m bar at ±45 degrees misses a small target on the X
        // axis at each end, but covers it halfway through the arc.
        let mut bar = cube(Vec3::ZERO);
        bar.half = Vec3::new(2., 0.05, 0.05);
        let mut probe = cube(Vec3::X * 1.75);
        probe.half = Vec3::splat(0.05);
        let pose = |angle| OBox {
            rotation: crate::math::Quat::from_axis_angle(Vec3::Z, angle).to_mat3(),
            ..bar.clone()
        };
        let a = pose(-std::f64::consts::FRAC_PI_4);
        let b = pose(std::f64::consts::FRAC_PI_4);
        for end in [&a, &b] {
            assert_eq!(probe.translation_interval(Vec3::ZERO, end), Ok(None));
        }
        assert_eq!(
            probe.translation_interval(Vec3::ZERO, &bar),
            Ok(Some((0., 1.)))
        );
        assert_eq!(probe.clear_during_motion(Vec3::ZERO, &a, &b), Ok(false));
        probe.center = Vec3::X * 10.;
        assert_eq!(probe.clear_during_motion(Vec3::ZERO, &a, &b), Ok(true));
        assert_eq!(
            probe.clear_during_motion(Vec3::ZERO, &a, &probe),
            Err("box size changed during sweep")
        );
    }

    #[test]
    fn relative_sweep_is_invariant_to_common_motion() {
        let probe = cube(Vec3::X * -2.);
        let wall = cube(Vec3::ZERO);
        let travel = Vec3::X * 4.;
        assert_eq!(probe.clear_during_motion(travel, &wall, &wall), Ok(false));
        assert_eq!(
            probe.clear_during_motion(travel, &wall, &cube(travel)),
            Ok(true)
        );
        assert_eq!(
            probe.clear_during_motion(Vec3::ZERO, &wall, &cube(-travel)),
            Ok(false)
        );
    }

    #[test]
    fn rotated_corner_and_invalid_inputs() {
        let mut wall = cube(Vec3::ZERO);
        let c = 0.5_f64.sqrt();
        wall.rotation = Mat3 {
            m: [[c, c, 0.], [-c, c, 0.], [0., 0., 1.]],
        };
        let mut p = cube(Vec3::new(-2., 0., 0.));
        let v = Vec3::new(4., 0., 0.);
        let (enter, exit) = p.translation_interval(v, &wall).unwrap().unwrap();
        assert!((enter - (1.5 - c) / 4.).abs() < 1e-14);
        assert!((exit - (2.5 + c) / 4.).abs() < 1e-14);
        p.half.z = 0.;
        assert!(p.translation_interval(v, &wall).is_err());
        assert!(wall
            .translation_interval(Vec3::splat(f64::NAN), &wall)
            .is_err());
    }
}
