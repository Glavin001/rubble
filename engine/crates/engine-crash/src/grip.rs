//! How two things in contact take an impulse: one gets it, the other its opposite, and between
//! them they gain no spin.
//!
//! The two points that are pushed are not always in line with the push: there is the gap, and
//! things that slide fast meet elsewhere than they were when the step began. Equal and opposite
//! pushes at points out of line are a couple, which would add spin from nowhere. So the push
//! acts along one line for both: a rigid frame is simply pushed at another place, and where
//! there are only free points they turn as one by as much as the couple would have turned them.
//!
//! The same numbers say how fast the pair parts and how much a push changes that, so an impulse
//! that stops a pair can only take energy out, whatever else leans on it. (To correct the spin
//! afterwards instead put in more energy than a crash has, where thin pieces are squeezed hard.)

use crate::frame::{Ease, Frames, FREE};
use crate::movers::Movers;
use glam::{DMat3, DVec3};

/// One of the things held: a free point, or a frame at one or more points.
#[derive(Clone, Copy, Debug, Default)]
pub struct Hold {
    /// Its number ([`Frames::owner`]).
    pub who: u32,
    /// The share of the impulse it gets.
    pub line: f64,
    /// Where a frame gets it, from its centre, times that share. For four free points
    /// ([`Grip::twist`]): where it is from their middle, times its mass.
    pub arm: DVec3,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Grip {
    /// The pair's four points, and their weights: A's nearest point less B's.
    pub v: [u32; 4],
    pub w: [f64; 4],
    hold: [Hold; 4],
    n: usize,
    /// For four free points: how they turn, of an impulse. Each gets its arm across that besides
    /// its share.
    twist: Option<DMat3>,
}

/// `d ×` as a matrix.
fn cross(d: DVec3) -> DMat3 {
    DMat3::from_cols(
        DVec3::new(0.0, d.z, -d.y),
        DVec3::new(-d.z, 0.0, d.x),
        DVec3::new(d.y, -d.x, 0.0),
    )
}

impl Grip {
    /// Hold the points `v` by the weights `w`, as they are at `x`.
    pub fn new(v: [u32; 4], w: [f64; 4], x: &[DVec3], m: &Movers) -> Self {
        let mut g = Grip {
            v,
            w,
            ..Default::default()
        };
        let on = v.map(|i| m.frames.on[i as usize]);
        // How much each resists being turned; nothing need be done where the ground takes it.
        let (mut stiff, mut all, mut still) = ([0.0; 4], 0.0, false);
        for c in 0..4 {
            let f = on[c];
            if f != FREE && on[..c].contains(&f) {
                continue;
            }
            let mut h = Hold {
                who: m.frames.owner(v[c]),
                line: w[c],
                ..Default::default()
            };
            if f == FREE {
                still |= m.inv[v[c] as usize] == 0.0;
            } else {
                h.line = 0.0;
                for d in (c..4).filter(|&d| on[d] == f) {
                    h.line += w[d];
                    h.arm += m.frames.arm[v[d] as usize] * w[d];
                }
                let f = &m.frames.all[f as usize];
                still |= f.inv == 0.0;
                stiff[g.n] = f.stubborn();
                all += stiff[g.n];
            }
            g.hold[g.n] = h;
            g.n += 1;
        }
        if still {
            return g;
        }
        let apart = (0..4).fold(DVec3::ZERO, |d, c| d + x[v[c] as usize] * w[c]);
        if all > 0.0 {
            for (h, s) in g.hold[..g.n].iter_mut().zip(stiff) {
                // Where the other is pushed, by as much as it is the easier to turn.
                h.arm -= apart * (s / all);
            }
        } else if on == [FREE; 4] {
            let p = v.map(|i| (1.0 / m.inv[i as usize], x[i as usize]));
            if let Some((arm, how)) = twist(p, apart) {
                (0..4).for_each(|c| g.hold[c].arm = arm[c]);
                g.twist = Some(how);
            }
        }
        g
    }

    pub fn holds(&self) -> &[Hold] {
        &self.hold[..self.n]
    }

    pub fn twist(&self) -> Option<DMat3> {
        self.twist
    }

    /// What hold `c` gets of an impulse `j`: momentum, and a moment.
    #[inline(always)]
    pub fn share(&self, c: usize, j: DVec3) -> (DVec3, DVec3) {
        let h = &self.hold[c];
        match &self.twist {
            None => (j * h.line, h.arm.cross(j)),
            Some(how) => (j * h.line + h.arm.cross(*how * j), DVec3::ZERO),
        }
    }

    /// How fast the pair parts at this moment, as its push feels it; `of` says how hold `c` moves
    /// and spins.
    #[inline(always)]
    pub fn parting(&self, of: impl Fn(usize, &Hold) -> (DVec3, DVec3)) -> DVec3 {
        let (mut u, mut whirl) = (DVec3::ZERO, DVec3::ZERO);
        for (c, h) in self.holds().iter().enumerate() {
            let (v, spin) = of(c, h);
            u += v * h.line + spin.cross(h.arm);
            whirl += v.cross(h.arm);
        }
        match &self.twist {
            None => u,
            Some(how) => u + how.transpose() * whirl,
        }
    }

    /// What the pair weighs along `n` (kg), 0 if nothing can move it; `of` says how hold `c`
    /// answers momentum and a moment.
    #[inline(always)]
    pub fn weigh(&self, of: impl Fn(usize, &Hold) -> (f64, Ease), n: DVec3) -> f64 {
        let mut s = 0.0;
        for (c, h) in self.holds().iter().enumerate() {
            let ((j, l), (inv, ease)) = (self.share(c, n), of(c, h));
            s += j.length_squared() * inv + l.dot(ease.of(l));
        }
        if s > 0.0 {
            1.0 / s
        } else {
            0.0
        }
    }

    /// How fast a unit impulse parts the pair, whatever way it goes: 1/kg; `of` as in
    /// [`Grip::weigh`].
    pub fn gives(&self, of: impl Fn(usize, &Hold) -> (f64, Ease)) -> Ease {
        let axes = [DVec3::X, DVec3::Y, DVec3::Z];
        let mut sum = [0.0; 6];
        for (c, h) in self.holds().iter().enumerate() {
            let (inv, ease) = of(c, h);
            let each = axes.map(|n| {
                let (j, l) = self.share(c, n);
                (j, l, j * inv, ease.of(l))
            });
            for (s, [a, b]) in sum.iter_mut().zip(Ease::ORDER) {
                *s += each[a].0.dot(each[b].2) + each[a].1.dot(each[b].3);
            }
        }
        Ease(sum)
    }

    /// Give the pair the impulse `j`.
    #[inline]
    pub fn give(&self, m: &mut Movers, j: DVec3) {
        for (c, h) in self.holds().iter().enumerate() {
            let (j, l) = self.share(c, j);
            m.push(h.who, j, l);
        }
    }

    /// The work of an impulse `j`, given every free point's velocity a step ago and now: with
    /// the mean of the two, that is just what it did to the energy of motion.
    pub fn work(&self, j: DVec3, was: &[DVec3], v: &[DVec3], frames: &Frames) -> f64 {
        let mut e = 0.0;
        for (c, h) in self.holds().iter().enumerate() {
            let (j, l) = self.share(c, j);
            let i = h.who as usize;
            e += if i < v.len() {
                j.dot(was[i] + v[i])
            } else {
                let f = &frames.all[i - v.len()];
                j.dot(f.was.0 + f.v) + l.dot(f.was.1 + f.spin)
            };
        }
        0.5 * e
    }
}

/// How four free points (mass and place) turn as one against the couple of an impulse on two of
/// theirs `apart` from each other: each one's place from their middle times its mass, and the turn
/// that an impulse gives.
fn twist(p: [(f64, DVec3); 4], apart: DVec3) -> Option<([DVec3; 4], DMat3)> {
    let kg: f64 = p.iter().map(|p| p.0).sum();
    let mid = p.iter().map(|p| p.1 * p.0).sum::<DVec3>() / kg;
    let mut inertia = DMat3::ZERO;
    for (kg, x) in p {
        let c = cross(x - mid);
        inertia += c * c.transpose() * kg;
    }
    let size = inertia.x_axis.x + inertia.y_axis.y + inertia.z_axis.z;
    // Points in a line cannot be turned about it, nor would the couple.
    let back = (inertia + DMat3::from_diagonal(DVec3::splat(1e-9 * size))).inverse() * cross(apart);
    back.is_finite()
        .then(|| (p.map(|(kg, x)| (x - mid) * kg), back))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// However far out of line two points are, a push between them adds no momentum and no spin.
    #[test]
    fn four_points_gain_no_spin() {
        let x = [
            [0.0, 0.01, 0.0],
            [0.1, 0.0, 0.0],
            [-0.1, 0.0, 0.1],
            [0.0, 0.0, -0.1],
        ];
        let x = x.map(DVec3::from_array);
        let (w, kg) = ([1.0, -0.2, -0.3, -0.5], [0.1, 0.2, 0.3, 0.4]);
        let apart = (0..4).fold(DVec3::ZERO, |d, c| d + x[c] * w[c]);
        let (arm, how) = twist(std::array::from_fn(|c| (kg[c], x[c])), apart).unwrap();
        let j = DVec3::new(0.3, 1.0, -0.2);
        let get: [DVec3; 4] = std::array::from_fn(|c| j * w[c] + arm[c].cross(how * j));
        let (p, l) = (0..4).fold((DVec3::ZERO, DVec3::ZERO), |(p, l), c| {
            (p + get[c], l + x[c].cross(get[c]))
        });
        assert!(apart.cross(j).length() > 1e-3, "nothing to correct");
        assert!(p.length() < 1e-12 && l.length() < 1e-9, "{p} {l}");
    }
}
