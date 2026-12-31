//! How a panel goes with its cage.

use crate::build::name;
use crate::{Cage, Home, Lie, Sheet};
use glam::{Mat3, Vec3};

/// The axes of a triangle: along its first side, and up.
fn frame([a, b, c]: [Vec3; 3]) -> Mat3 {
    let x = (b - a).normalize_or(Vec3::X);
    let z = x.cross(c - a).normalize_or(Vec3::Z);
    Mat3::from_cols(x, z.cross(x), z)
}

/// The turn nearest to a sum of turns, or to none if they cancel out.
fn even(m: Mat3) -> Mat3 {
    let z = m.z_axis.normalize_or(Vec3::Z);
    let x = (m.x_axis - z * z.dot(m.x_axis)).normalize_or(z.any_orthonormal_vector());
    Mat3::from_cols(x, z.cross(x), z)
}

impl Cage {
    pub(crate) fn corners(&self, x: &[Vec3], cell: usize) -> [Vec3; 3] {
        self.t[cell].map(|i| x[i as usize])
    }

    /// How far each corner has turned since it was built, now that they are at `x`: as the cells round it have.
    pub(crate) fn turned(&self, x: &[Vec3]) -> Vec<Mat3> {
        let mut sum = vec![Mat3::ZERO; x.len()];
        for k in 0..self.t.len() {
            let [was, now] = [&self.x[..], x].map(|x| self.corners(x, k));
            let area = (was[1] - was[0]).cross(was[2] - was[0]).length();
            let turn = frame(now) * frame(was).transpose() * area;
            self.t[k].iter().for_each(|&i| sum[i as usize] += turn);
        }
        sum.into_iter().map(even).collect()
    }

    /// The place on the cage that is nearest to `p`.
    pub(crate) fn home(&self, p: Vec3) -> (u32, [f32; 3]) {
        let mut best = (f32::MAX, 0, [1.0, 0.0, 0.0]);
        for k in 0..self.t.len() {
            let c = self.corners(&self.x, k);
            let by = nearest(c, p);
            let far = (c[0] * by[0] + c[1] * by[1] + c[2] * by[2]).distance_squared(p);
            if far < best.0 {
                best = (far, k as u32, by);
            }
        }
        (best.1, best.2)
    }
}

/// The place on a triangle nearest to `p`, by how near it is to each corner (Ericson 2005).
fn nearest([a, b, c]: [Vec3; 3], p: Vec3) -> [f32; 3] {
    let (ab, ac, ap) = (b - a, c - a, p - a);
    let (d1, d2) = (ab.dot(ap), ac.dot(ap));
    if d1 <= 0.0 && d2 <= 0.0 {
        return [1.0, 0.0, 0.0];
    }
    let (d3, d4) = (ab.dot(p - b), ac.dot(p - b));
    if d3 >= 0.0 && d4 <= d3 {
        return [0.0, 1.0, 0.0];
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return [1.0 - v, v, 0.0];
    }
    let (d5, d6) = (ab.dot(p - c), ac.dot(p - c));
    if d6 >= 0.0 && d5 <= d6 {
        return [0.0, 0.0, 1.0];
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return [1.0 - w, 0.0, w];
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && d4 - d3 >= 0.0 && d5 - d6 >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return [0.0, 1.0 - w, w];
    }
    let all = va + vb + vc;
    [va / all, vb / all, vc / all]
}

impl Home {
    pub(crate) fn new(cage: &Cage, (cell, by): (u32, [f32; 3]), p: Vec3) -> Home {
        let c = cage.corners(&cage.x, cell as usize);
        Home {
            cell,
            place: by,
            by,
            off: c.map(|c| p - c),
        }
    }
}

impl Sheet {
    /// How the panel lies on the cage whose corners are at `at` and have `turned` so.
    pub(crate) fn lies(&self, at: &[Vec3], turned: &[Mat3]) -> Lie {
        let one = |h: &Home| {
            let v = self.cage.t[h.cell as usize].map(|i| i as usize);
            let (mut x, mut turn) = (Vec3::ZERO, Mat3::ZERO);
            for k in 0..3 {
                x += (at[v[k]] + turned[v[k]] * h.off[k]) * h.by[k];
                turn += turned[v[k]] * h.by[k];
            }
            (x, even(turn))
        };
        let (x, turn) = self.home.iter().map(one).unzip();
        Lie { x, turn }
    }

    /// The sides of the cells, and how neighbours stand to each other.
    pub(crate) fn shape(&self, x: &[Vec3]) -> (Vec<[f32; 3]>, Vec<f32>) {
        let long = |k: usize| {
            let [a, b, c] = self.cage.corners(x, k);
            [a.distance(b), b.distance(c), c.distance(a)]
        };
        let up = |k: u32| frame(self.cage.corners(x, k as usize)).z_axis;
        let turn = |&[a, b]: &[u32; 2]| up(a).dot(up(b)).clamp(-1.0, 1.0).acos();
        (
            (0..self.cage.t.len()).map(long).collect(),
            self.beside.iter().map(turn).collect(),
        )
    }

    /// The sides of the cage, by the cells that have them.
    pub(crate) fn sides(&self) -> impl Iterator<Item = (usize, [u32; 2])> + '_ {
        let all = self.cage.t.iter().enumerate();
        all.flat_map(|(k, t)| (0..3).map(move |c| (k, name(t[c], t[(c + 1) % 3]))))
    }
}
