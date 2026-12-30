//! CPU experiment for a brittle axial law. Positions sit on integer
//! ticks, velocities on half ticks. A force sample at t supplies the
//! impulse from t−h/2 to t+h/2. Cutting the *entire* kick as soon as
//! a tie exceeds strength can put almost one extra kick across the
//! neighbouring tie, even if the two crossings differ by microseconds.
//!
//! Approximate the load by its last secant over this centred interval.
//! Integrate up to first failure. This changes the integrated force
//! only. The recorded point load and the sampled topology decision
//! still come from the original law. The right half uses a forecast,
//! so reversals near strength require separate validation before any
//! default change.
use super::*;

impl ExplicitBeams {
    /// CPU experiment for a brittle member under monotone loading near
    /// fracture. Integrate its last force sample over the intact fraction
    /// of the kick. Select after building the system, before stepping.
    /// The caller must verify that near-threshold loading does not reverse.
    pub fn enable_brittle_impulse(&mut self, i: usize) -> Result<(), String> {
        let beam = self
            .beams
            .get(i)
            .ok_or_else(|| format!("missing beam {i}"))?;
        if !eligible(beam) || beam.broken || self.ext_of.get(i).is_some_and(|j| *j != 0) {
            return Err(format!(
                "beam {i} must be an intact, ungrouped, undamped brittle JBeam spring"
            ));
        }
        self.brittle_impulses.resize(self.beams.len(), false);
        self.brittle_impulses[i] = true;
        Ok(())
    }
}

fn eligible(beam: &Beam) -> bool {
    beam.kind == ExplicitKind::JbeamPlain
        && beam.c == 0.
        && beam.strength < beam.tc.min(beam.tt)
        && beam.group == 0
        && beam.strength > 0.
        && beam.k > 0.
        && beam.rest == beam.rest0
}

pub(super) fn average(beam: &Beam, out: &BeamOut, a: &Node, b: &Node, normal: f32) -> f32 {
    if !eligible(beam) {
        return normal;
    }
    let prev = (out.d - (a.vel - b.vel) * STEP).length();
    let old = -beam.k * (prev - beam.rest);
    let Some(f) = terminal(old, out.force, beam.strength) else {
        return normal;
    };
    // The terminal impulse must oppose axial motion and cannot add
    // kinetic energy to the isolated pair, even for a very light node.
    let inv = |n: &Node| {
        if n.has(NODE_IMMOVABLE) {
            0.
        } else {
            1. / n.mass
        }
    };
    let relative = (a.vel - b.vel).dot(out.d) * out.inv;
    if passive(f * STEP, relative, inv(a) + inv(b)) {
        f
    } else {
        normal
    }
}

fn passive(j: f32, u: f32, inv: f32) -> bool {
    j * (u + 0.5 * j * inv) <= 0.
}

// Same-sign rising force only. If failure lies outside this kick
// interval, the original force sample already gives its exact area.
fn terminal(previous: f32, current: f32, strength: f32) -> Option<f32> {
    let load = current.abs();
    let old = previous * current.signum();
    let rise = load - old;
    if old < 0. || rise <= 0. || old > strength {
        return None;
    }
    let s = 0.5 + (strength - load) / rise;
    if !(0. ..1.).contains(&s) {
        return None;
    }
    Some(current.signum() * s * (load - 0.5 * rise * (1. - s)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_selected_brittle_links_integrate_the_last_kick() {
        // Two identical members. A 1/2048 m drift raises load from 256
        // to 320 N. The centred kick starts at 288 N and rupture at
        // 304 N leaves one quarter of the kick, hence 74 N on average.
        let mut body = ExplicitBeams::empty(ExplicitBeamsSettings {
            fast_inv_sqrt: false,
            ..Default::default()
        });
        let node = |x, speed| Node {
            pos: Vec3::X * x,
            vel: Vec3::X * speed,
            force: Vec3::ZERO,
            mass: 1.,
            friction: 0.,
            flags: 0,
        };
        for i in [0, 2] {
            body.nodes.push(node(0., 0.));
            body.nodes
                .push(node(0.25 + 5. / 2048., 1. / (STEP * 2048.)));
            let mut beam = Beam::new(
                i,
                i + 1,
                ExplicitKind::JbeamPlain,
                ExplicitType::Deformable,
                131072.,
                0.,
                0.25,
                f32::INFINITY,
                304.,
                0.,
            );
            beam.gate = 304.;
            body.beams.push(beam);
        }
        body.finish();
        let mut sibling = body.clone();
        assert!(body.enable_brittle_impulse(2).is_err());
        body.enable_brittle_impulse(0).unwrap();
        body.beam_pass();
        sibling.beam_pass();
        assert!(body.beams.iter().all(|b| b.broken));
        assert_eq!(body.beams, sibling.beams);
        assert!((body.nodes[0].force.x - 74.).abs() < 0.0001);
        assert_eq!(body.nodes[1].force, -body.nodes[0].force);
        assert_eq!(body.nodes[2..], sibling.nodes[2..]);
        assert_eq!(sibling.nodes[0].force, Vec3::ZERO);
        assert!(body.enable_brittle_impulse(0).is_err());
    }

    #[test]
    fn signed_trapezoids_match_fracture_work() {
        // k=200 kN/m and an axial separation rate of 1 m/s raise load by
        // 100 N per 0.5 ms. Starting from the force at the left half tick
        // integrate up to 300 N and compare with Δ(F²/2k), independently.
        let h = 0.0005;
        for sign in [-1., 1.] {
            for (start, duration) in [(225., 0.75), (250., 0.5), (275., 0.25)] {
                let f = terminal(sign * (start - 50.), sign * (start + 50.), 300.).unwrap();
                let j = f * h;
                let expected = h * duration * 0.5 * (start + 300.);
                assert!((j - sign * expected).abs() < 1e-7);
                let stored = (300. * 300. - start * start) / 400000.;
                assert!((j * sign - stored).abs() < 1e-7);
                assert!(passive(j, -sign, 10.));
            }
        }
    }
    #[test]
    fn reversals_and_nonterminal_kicks_keep_the_point_law() {
        for (old, now) in [
            (200., 100.),
            (-100., 290.),
            (100., 200.),
            (250., 400.),
            (301., 310.),
            (100., 100.),
        ] {
            assert_eq!(terminal(old, now, 300.), None);
        }
        assert!(!passive(0.1, -0.1, 10.));
        assert!(!passive(0.1, 0.1, 10.));
    }
}
