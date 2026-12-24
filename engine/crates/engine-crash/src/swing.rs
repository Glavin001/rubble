//! How far the end of a length of member has turned from the line between its ends, and how far
//! the two ends have twisted against each other, for any turn whatever.
//!
//! As a function of where things are, no such number can be smooth: folded right back on the line
//! an end has turned half round every way at once, and the least nudge carries it from one side
//! to the other. So up to [`BEYOND`] the turns are those functions, and past it they are counted
//! as they happen, at slopes that stay smooth and small through the point of folding back and out
//! the other side. What a turn costs is always what the pushes did, because both use the slopes.

use glam::DVec3;

/// The cosine of the turn past which it is counted: about 115 degrees.
const BEYOND: f64 = -0.42;

/// θ/sin θ and its slope against c = cos θ; past [`BEYOND`] what carries on from there to turn
/// smoothly through c = −1.
#[inline(always)]
fn slopes(c: f64) -> (f64, f64) {
    let u = 1.0 - c;
    if u < 0.01 {
        let f = 1.0 + u * (1.0 / 3.0 + u * (2.0 / 15.0 + u * (2.0 / 35.0 + u * 8.0 / 315.0)));
        let d = 1.0 / 3.0 + u * (4.0 / 15.0 + u * (6.0 / 35.0 + u * 32.0 / 315.0));
        return (f, -d);
    }
    if c > BEYOND {
        let s2 = 1.0 - c * c;
        let f = c.acos() / s2.sqrt();
        return (f, (c * f - 1.0) / s2);
    }
    // −1 at c = −1, where only that lets a turn go straight on; and as it was at BEYOND, with
    // the same slope: one parabola does that. A turn away from the line always counts in full.
    let s2 = 1.0 - BEYOND * BEYOND;
    let f = BEYOND.acos() / s2.sqrt();
    let d = (BEYOND * f - 1.0) / s2;
    let (long, x) = (1.0 + BEYOND, c.max(-1.0) - BEYOND);
    let curve = (-1.0 - f + d * long) / (long * long);
    let g = f + x * (d + x * curve);
    // (g c − 1)/(1 − c²), with the 1 + c both have in common taken out.
    let over = |c: f64| {
        // g = −1 + (1 + c)·k(c)
        let k = d - 2.0 * curve * long + curve * (1.0 + c);
        (k * c - 1.0) / (1.0 - c)
    };
    (g, over(c.max(-1.0)))
}

/// An end's turn: where it saw the line a step ago, how far it had turned, and how much of that
/// is not what the place alone would say.
#[derive(Clone, Copy, Debug)]
pub struct Turned {
    saw: [f64; 3],
    turn: [f64; 2],
    more: [f64; 2],
}

/// The slopes of an end's two turns against the frame's turning and the line's direction.
pub struct End {
    pub turn: [f64; 2],
    pub by_frame: [DVec3; 2],
    pub by_line: [DVec3; 2],
}

impl Turned {
    pub const NONE: Turned = Turned {
        saw: [1.0, 0.0, 0.0],
        turn: [0.0; 2],
        more: [0.0; 2],
    };

    /// How far the axes `a` (along it, y, z) stand from the line `e` now, about y and z.
    #[inline(always)]
    pub fn end(&mut self, a: [DVec3; 3], e: DVec3) -> End {
        let saw = a.map(|a| a.dot(e));
        let [c, y, z] = saw;
        let (f, d) = slopes(c);
        let exact = [f * z, -f * y];
        if c > BEYOND && self.saw[0] > BEYOND {
            self.turn = [exact[0] + self.more[0], exact[1] + self.more[1]];
        } else {
            let [c0, y0, z0] = self.saw;
            let (f0, d0) = slopes(c0);
            let by = |now: f64, was: f64| {
                0.5 * ((f + f0) * (now - was) + (d * now + d0 * was) * (c - c0))
            };
            self.turn = [self.turn[0] + by(z, z0), self.turn[1] - by(y, y0)];
            self.more = [self.turn[0] - exact[0], self.turn[1] - exact[1]];
        }
        self.saw = saw;
        let (over, along) = (a[0].cross(e), a[0]);
        End {
            turn: self.turn,
            by_frame: [
                a[2].cross(e) * f + over * (d * z),
                a[1].cross(e) * -f - over * (d * y),
            ],
            by_line: [a[2] * f + along * (d * z), a[1] * -f - along * (d * y)],
        }
    }
}

/// The twist between two ends: what the place alone would say a step ago, what share of its
/// change counts, and the twist.
#[derive(Clone, Copy, Debug)]
pub struct Twisted {
    exact: f64,
    share: f64,
    twist: f64,
}

impl Twisted {
    pub const NONE: Twisted = Twisted {
        exact: 0.0,
        share: 1.0,
        twist: 0.0,
    };

    /// The twist of the axes `c` against `a`, and its slope against the turning of `c`.
    #[inline(always)]
    pub fn between(&mut self, a: [DVec3; 3], c: [DVec3; 3]) -> (f64, DVec3) {
        let across = a[2].cross(c[1]) - a[1].cross(c[2]);
        let level = a[1].cross(c[1]) + a[2].cross(c[2]);
        let sin = a[2].dot(c[1]) - a[1].dot(c[2]);
        let cos = a[1].dot(c[1]) + a[2].dot(c[2]);
        let exact = sin.atan2(cos);
        // (1 + the cosine between the two)², small when they stand against each other.
        let size = sin * sin + cos * cos;
        const LEAST: f64 = (1.0 + BEYOND) * (1.0 + BEYOND);
        let share = (size / LEAST).min(1.0);
        let round = std::f64::consts::TAU;
        let by = exact - self.exact;
        let by = by - round * (by / round).round();
        self.twist += by * 0.5 * (share + self.share);
        (self.exact, self.share) = (exact, share);
        (self.twist, (across * cos - level * sin) / size.max(LEAST))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::{DMat3, DQuat};

    /// Whatever way an end swings about the line, even right through folding back on it, the
    /// slopes tell how far its turn moves, and they stay small. Below 115 degrees and back again
    /// by the way it came, the turn is what the place alone says.
    #[test]
    fn turns_follow_their_slopes_all_round() {
        for miss in [0.0, 1e-9, 1e-3, 0.03, 0.4] {
            let (mut t, mut worst, mut most) = (Turned::NONE, 0.0f64, 0.0f64);
            let steps = 4000;
            let at = |k: usize| {
                // Out through the far point (missing it by `miss`) and all the way back.
                let k = if k > steps { 2 * steps - k } else { k };
                let angle = 5.0 * k as f64 / steps as f64;
                let way = DQuat::from_rotation_y(miss) * DVec3::Z;
                DMat3::from_quat(DQuat::from_axis_angle(way, angle) * DQuat::from_rotation_x(0.7))
            };
            let axes = |m: DMat3| [m.x_axis, m.y_axis, m.z_axis];
            let tilt = DQuat::from_rotation_z(miss) * DVec3::X;
            let first = t.end(axes(at(0)), tilt);
            let mut last: Option<End> = None;
            for k in 1..=2 * steps {
                let (m0, m1) = (at(k - 1), at(k));
                let now = t.end(axes(m1), tilt);
                let spun = DQuat::from_mat3(&(m1 * m0.transpose())).to_scaled_axis();
                if let Some(was) = &last {
                    for i in 0..2 {
                        let says = 0.5 * (was.by_frame[i] + now.by_frame[i]).dot(spun);
                        worst = worst.max((now.turn[i] - was.turn[i] - says).abs());
                        most = most
                            .max(now.by_frame[i].length())
                            .max(now.by_line[i].length());
                    }
                }
                last = Some(now);
            }
            let back = last.unwrap().turn;
            let off = (0..2)
                .map(|i| (back[i] - first.turn[i]).abs())
                .fold(0.0, f64::max);
            println!(
                "miss {miss}: slopes off {worst:.1e}, at most {most:.2}, back within {off:.1e}"
            );
            assert!(worst < 2e-6 && most < 4.0 && off < 1e-3);
        }
    }

    /// Turned about its own length a full turn and a half, the twist is that; and it stays small
    /// and follows its slope when the ends stand against each other.
    #[test]
    fn twist_goes_on_counting() {
        let axes = |q: DQuat| {
            let m = DMat3::from_quat(q);
            [m.x_axis, m.y_axis, m.z_axis]
        };
        let (mut t, a) = (Twisted::NONE, axes(DQuat::IDENTITY));
        let mut got = 0.0;
        for k in 0..=1000 {
            got = t
                .between(a, axes(DQuat::from_rotation_x(9.4 * k as f64 / 1000.0)))
                .0;
        }
        assert!((got.abs() - 9.4).abs() < 1e-9, "{got}");
        let (mut t, mut worst) = (Twisted::NONE, 0.0f64);
        let at = |k: usize| {
            let k = k as f64 / 4000.0;
            DQuat::from_rotation_z(6.0 * k) * DQuat::from_rotation_y(0.1 * k)
        };
        let mut last = t.between(a, axes(at(0)));
        for k in 1..=4000 {
            let now = t.between(a, axes(at(k)));
            let spun = (at(k) * at(k - 1).conjugate()).to_scaled_axis();
            worst = worst.max((now.0 - last.0 - 0.5 * (now.1 + last.1).dot(spun)).abs());
            assert!(now.1.length() < 2.0);
            last = now;
        }
        println!("twist off its slope by {worst:.1e} at worst");
        assert!(worst < 1e-3, "{worst}");
    }
}
