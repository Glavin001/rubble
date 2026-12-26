//! How fast a length of member rings against its share of its two bodies' mass, as it stands.
//! Members' own top pitches bound the whole's (the element theorem), however the mass is shared
//! out, and whatever its bodies are welded to: welds may break.
//!
//! A light end turned sideways gives way far more easily than one in line: a pull that met all
//! of its mass now only spins it. So the pitch is reckoned again as a length bends.

use crate::span::{Six, Span};
use glam::{DMat3, DVec3};

/// A push on each end of a length and the turn about its body's centre, for a unit of one of its
/// six numbers.
pub type Slope = [[DVec3; 2]; 2];

/// A body's share in the lengths that meet at it: 1/kg, how hard it is to turn (as the model
/// had it), and where the length ends from its centre.
#[derive(Clone, Copy, Debug, Default)]
pub struct Share {
    pub light: f64,
    pub inertia: DMat3,
    pub arm: DVec3,
}

/// Its six ways to ring: stretch along its section's middle, twist, S-bending ×2 and C-bending ×2, each scaled by the root
/// of its stiffness.
pub struct Ring {
    pull: [[DVec3; 2]; 6],
    turn: [[DVec3; 2]; 6],
    light: [f64; 2],
    inertia: [DMat3; 2],
}

impl Ring {
    /// `slopes`: of the length, the twist, and the four turns about y and z, turns in each
    /// body's own axes.
    #[inline(always)]
    pub fn new(m: &Span, ends: &[Share; 2], slopes: &[Slope; 6]) -> Ring {
        let (l, e, g) = (m.length, m.young, m.shear);
        let s = |bend: f64, web: f64| {
            1.0 / (l / (12.0 * e * bend.max(1e-30)) + 1.0 / (g * web.max(1e-30) * l))
        };
        let stiffness = [
            e * m.volume / (l * l),
            g * (m.cell + m.flat) / l,
            s(m.bend[0], m.webs[0]),
            s(m.bend[1], m.webs[1]),
            e * m.bend[0] / l,
            e * m.bend[1] / l,
        ];
        let [long, twist, a2, a3, b2, b3] = *slopes;
        // How it bends in an S is the mean of its ends' turns, in a C their difference.
        let mix = |a: Slope, b: Slope, p: f64, q: f64| -> Slope {
            [0, 1].map(|i| [0, 1].map(|k| a[i][k] * p + b[i][k] * q))
        };
        let bent = [mix(a2, b2, -1.0, 1.0), mix(a3, b3, -1.0, 1.0)];
        // Off the line between its ends, its middle is stretched by bending too.
        let by = mix(bent[0], bent[1], m.middle[0], -m.middle[1]);
        let each = [
            mix(long, by, 1.0, 1.0),
            twist,
            mix(a2, b2, 0.5, 0.5),
            mix(a3, b3, 0.5, 0.5),
            bent[0],
            bent[1],
        ];
        let mut r = Ring {
            pull: [[DVec3::ZERO; 2]; 6],
            turn: [[DVec3::ZERO; 2]; 6],
            light: ends.map(|s| s.light),
            inertia: ends.map(|s| s.inertia),
        };
        for j in 0..6 {
            let by = stiffness[j].sqrt();
            r.pull[j] = each[j][0].map(|p| p * by);
            r.turn[j] = each[j][1].map(|t| t * by);
        }
        r
    }

    /// The top squared frequency of the ways `of`, with `extra` inertia at each end.
    fn top(&self, of: &[usize], extra: f64) -> f64 {
        let give = [0, 1].map(|k| {
            if self.light[k] == 0.0 || extra == f64::INFINITY {
                DMat3::ZERO
            } else {
                (self.inertia[k] + DMat3::from_diagonal(DVec3::splat(extra))).inverse()
            }
        });
        let mut m = [[0.0; 6]; 6];
        for &i in of {
            for &j in of {
                m[i][j] = (0..2)
                    .map(|k| {
                        self.pull[i][k].dot(self.pull[j][k]) * self.light[k]
                            + self.turn[i][k].dot(give[k] * self.turn[j][k])
                    })
                    .sum();
            }
        }
        // Power iteration: symmetric, and at most five wide.
        let mut v = [1.0, 0.9, 1.1, 0.8, 1.2, 0.7];
        let mut top = 0.0;
        for _ in 0..60 {
            let mut w = [0.0; 6];
            for &i in of {
                w[i] = of.iter().map(|&j| m[i][j] * v[j]).sum();
            }
            top = w.iter().map(|x| x * x).sum::<f64>().sqrt();
            if top == 0.0 {
                return 0.0;
            }
            v = w.map(|x| x / top);
        }
        // It closes in from below.
        1.02 * top
    }
    /// Of all but stretching, and of that, at the metal's true stiffness.
    pub fn bend(&self, extra: f64) -> f64 {
        self.top(&[1, 2, 3, 4, 5], extra)
    }
    pub fn stretch(&self) -> f64 {
        self.top(&[0], 0.0)
    }
    /// Of all but stretching and swaying (bending in an S), and of swaying.
    pub fn apart(&self) -> [f64; 2] {
        [self.top(&[1, 4, 5], 0.0), self.top(&[2, 3], 0.0)]
    }
}

/// The slopes of a straight length, along `axes`.
pub fn straight(axes: &DMat3, l: f64, ends: &[Share; 2]) -> [Slope; 6] {
    let [e1, e2, e3] = [axes.x_axis, axes.y_axis, axes.z_axis];
    let zero = DVec3::ZERO;
    // Pushes on a and b, turns of a and b.
    let shapes = [
        ([-e1, e1], [zero, zero]),
        ([zero, zero], [-e1, e1]),
        ([-e3 / l, e3 / l], [e2, zero]),
        ([e2 / l, -e2 / l], [e3, zero]),
        ([-e3 / l, e3 / l], [zero, e2]),
        ([e2 / l, -e2 / l], [zero, e3]),
    ];
    shapes.map(|(pull, turn)| [pull, [0, 1].map(|k| turn[k] + ends[k].arm.cross(pull[k]))])
}

/// Whether a length has changed its shape enough to be reckoned again.
pub fn changed(seen: &Six, now: &Six) -> bool {
    /// A turn (rad), and a share of its length, that make no odds.
    const LITTLE: f64 = 0.1;
    (now[0] - seen[0]).abs() > LITTLE * seen[0] || (2..6).any(|k| (now[k] - seen[k]).abs() > LITTLE)
}
