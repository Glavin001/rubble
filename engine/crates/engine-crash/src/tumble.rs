//! How a rigid thing turns when nothing pushes it. Its angular momentum L stays, so unless it is
//! as easy to turn every way its axis wanders, and a splinter wanders wildly.
//!
//! With e₁, e₂, e₃ the ease (1/I) of turning about its principal axes and l its angular momentum
//! along them, its energy is ½e₁|L|² + ½(e₂ − e₁)l₂² + ½(e₃ − e₁)l₃². Each part by itself is a
//! plain turn: about L, about the second axis, about the third. The first goes along with the
//! others exactly; with axes 1 and 2 the most alike, those are followed in small turns by halves,
//! which keeps L, and the energy within a share that does not grow. A rod or a disc is exact.

use glam::{DMat3, DQuat, DVec3};

/// The largest turn the uneven part is followed in at once (rad).
const CLOSELY: f64 = 0.1;

#[derive(Clone, Copy, Debug, Default)]
pub struct Tumble {
    /// From its principal axes to its own.
    axes: DQuat,
    ease: [f64; 3],
}

impl Tumble {
    pub fn new(inertia: DMat3) -> Self {
        let (mut axes, mut size) = principal(inertia);
        // Last the one least like the others.
        let ease = |i: f64| if i > 0.0 { 1.0 / i } else { 0.0 };
        let e = size.map(ease);
        let odd = |k: usize| (e[(k + 1) % 3] - e[(k + 2) % 3]).abs();
        let last = (0..3).min_by(|&a, &b| odd(a).total_cmp(&odd(b)));
        let last = last.expect("three axes");
        let order = [(last + 1) % 3, (last + 2) % 3, last];
        axes = DMat3::from_cols(axes.col(order[0]), axes.col(order[1]), axes.col(order[2]));
        size = order.map(|k| size[k]);
        Tumble {
            axes: DQuat::from_mat3(&axes).normalize(),
            ease: size.map(ease),
        }
    }

    /// Where `turn` is after `dt`, with angular momentum `l`.
    pub fn after(&self, turn: DQuat, l: DVec3, dt: f64) -> DQuat {
        let [e, second, third] = self.ease;
        let (b, c) = ((second - e) * dt, (third - e) * dt);
        let mut q = turn * self.axes;
        if b != 0.0 || c != 0.0 {
            let mut own = q.conjugate() * l;
            let n = ((b * c).abs().sqrt() * l.length() / CLOSELY).ceil();
            let n = n.clamp(1.0, 1e5);
            let (b, c) = (0.5 * b / n, c / n);
            for _ in 0..n as usize {
                turn_y(&mut q, &mut own, b);
                turn_z(&mut q, &mut own, c);
                turn_y(&mut q, &mut own, b);
            }
        }
        let (s, c) = half(l.length() * e * dt);
        let about = l.normalize_or_zero() * s;
        (DQuat::from_xyzw(about.x, about.y, about.z, c) * q * self.axes.conjugate()).normalize()
    }
}

/// Turn about its second axis for as long as `by` allows, at the pace of its spin there.
#[inline(always)]
fn turn_y(q: &mut DQuat, own: &mut DVec3, by: f64) {
    let (s, c) = half(own.y * by);
    *q *= DQuat::from_xyzw(0.0, s, 0.0, c);
    let (s, c) = (2.0 * s * c, 1.0 - 2.0 * s * s);
    (own.x, own.z) = (c * own.x - s * own.z, c * own.z + s * own.x);
}
#[inline(always)]
fn turn_z(q: &mut DQuat, own: &mut DVec3, by: f64) {
    let (s, c) = half(own.z * by);
    *q *= DQuat::from_xyzw(0.0, 0.0, s, c);
    let (s, c) = (2.0 * s * c, 1.0 - 2.0 * s * s);
    (own.x, own.y) = (c * own.x + s * own.y, c * own.y - s * own.x);
}

/// Sine and cosine of half an angle.
#[inline(always)]
fn half(angle: f64) -> (f64, f64) {
    let a = 0.5 * angle;
    let s = a * a;
    if s > 0.01 {
        return a.sin_cos();
    }
    // Their series, to the last bit for so small a turn.
    let sin = 1.0 - s / 6.0 * (1.0 - s / 20.0 * (1.0 - s / 42.0 * (1.0 - s / 72.0)));
    let cos =
        1.0 - s / 2.0 * (1.0 - s / 12.0 * (1.0 - s / 30.0 * (1.0 - s / 56.0 * (1.0 - s / 90.0))));
    (a * sin, cos)
}

/// The principal axes of a symmetric matrix as the columns of a rotation, and its size along
/// each: whatever is off the diagonal is turned away, pair by pair.
fn principal(mut m: DMat3) -> (DMat3, [f64; 3]) {
    let mut axes = DMat3::IDENTITY;
    for _ in 0..12 {
        for (i, j) in [(0, 1), (0, 2), (1, 2)] {
            let off = m.col(j)[i];
            if off == 0.0 {
                continue;
            }
            let angle = 0.5 * (2.0 * off).atan2(m.col(i)[i] - m.col(j)[j]);
            let (s, c) = angle.sin_cos();
            let mut r = DMat3::IDENTITY;
            r.col_mut(i)[i] = c;
            r.col_mut(i)[j] = s;
            r.col_mut(j)[i] = -s;
            r.col_mut(j)[j] = c;
            m = r.transpose() * m * r;
            axes *= r;
        }
    }
    (axes, [m.x_axis.x, m.y_axis.y, m.z_axis.z])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn askew(sizes: DVec3) -> DMat3 {
        let r = DMat3::from_quat(DQuat::from_scaled_axis(DVec3::new(0.4, -1.1, 0.7)));
        r * DMat3::from_diagonal(sizes) * r.transpose()
    }

    /// A splinter, forty times as easy to turn about its length as across it, tumbles through
    /// six radians a step: its energy stays, however it wobbles.
    #[test]
    fn a_splinter_keeps_its_energy() {
        let i = askew(DVec3::new(2e-5, 5e-7, 2.2e-5));
        let (free, answer) = (Tumble::new(i), i.inverse());
        let l = i * DVec3::new(9e3, 9e4, 5e3);
        let energy = |q: DQuat| {
            let own = q.conjugate() * l;
            0.5 * own.dot(answer * own)
        };
        let (mut q, mut off) = (DQuat::IDENTITY, 0.0f64);
        for _ in 0..1000 {
            q = free.after(q, l, 6.25e-5);
            off = off.max((energy(q) / energy(DQuat::IDENTITY) - 1.0).abs());
        }
        println!("energy off by {off:.1e} at worst");
        assert!(off < 1e-3, "{off}");
    }

    /// It turns the way its spin says: R' = ω × R, and one long turn is many short ones.
    #[test]
    fn it_turns_at_its_spin() {
        let i = askew(DVec3::new(1.0, 2.0, 3.5));
        let (free, l) = (Tumble::new(i), i * DVec3::new(2.0, -1.0, 3.0));
        let q = free.after(DQuat::IDENTITY, l, 1e-6);
        let spin = q.to_scaled_axis() / 1e-6;
        assert!(
            (spin - DVec3::new(2.0, -1.0, 3.0)).length() < 1e-4,
            "{spin}"
        );
        let far = free.after(DQuat::IDENTITY, l, 0.3);
        let near = (0..3000).fold(DQuat::IDENTITY, |q, _| free.after(q, l, 1e-4));
        let off = far.angle_between(near);
        println!("{off:.1e} rad off after {:.1}", near.to_axis_angle().1);
        assert!(off < 2e-3, "{off}");
    }
}
