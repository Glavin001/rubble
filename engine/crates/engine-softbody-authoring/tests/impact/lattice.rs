//! Independent reference for the braced square bar at fixed spatial resolution.
//! Symmetry leaves two coordinates per slice, axial position x and half width r.
//! One corner is enough. Integrate Newton's equations in f64 with velocity
//! Verlet and a specular impact at the symmetry plane. No engine calls,
//! contact bands, air drag, generated topology or fitted reference constants.
use super::{DX, K, MASS, SIDE, SLICES};
type Row = [f64; 2];

fn acceleration(x: &[Row; SLICES]) -> [Row; SLICES] {
    let dx = f64::from(DX);
    let width = f64::from(SIDE);
    // One transverse edge and one transverse diagonal per coordinate.
    let mut a = x.map(|[_, r]| [0., -4. * (r - width / 2.)]);
    for i in 0..SLICES - 1 {
        let dz = x[i + 1][0] - x[i][0];
        let dr = x[i + 1][1] - x[i][1];
        let span = x[i + 1][1] + x[i][1];
        let edge = 1. - dx / dz.hypot(dr * 2f64.sqrt());
        // Each of the two face braces sees the width along one direction
        // and the half-width change in the orthogonal direction.
        let brace = 1. - dx.hypot(width) / (dz * dz + dr * dr + span * span).sqrt();
        let axial = dz * (edge + 2. * brace);
        a[i][0] += axial;
        a[i + 1][0] -= axial;
        a[i][1] += dr * edge + (dr - span) * brace;
        a[i + 1][1] -= dr * edge + (dr + span) * brace;
    }
    a.map(|r| r.map(|f| f * f64::from(K) / f64::from(MASS)))
}

pub(super) fn reference(steps: usize) -> f64 {
    let h = 0.2 / steps as f64;
    let end = SLICES - 1;
    let mut x = std::array::from_fn(|i| {
        [
            -0.005 - (end - i) as f64 * f64::from(DX),
            f64::from(SIDE) * 0.5,
        ]
    });
    let mut v = [[5., 0.]; SLICES];
    let mut a = acceleration(&x);
    for _ in 0..steps {
        for i in 0..SLICES {
            for j in 0..2 {
                v[i][j] += h * 0.5 * a[i][j];
                x[i][j] += h * v[i][j];
            }
        }
        // Exact flight to the wall and back over the remaining drift.
        if x[end][0] > 0. {
            x[end][0] = -x[end][0];
            v[end][0] = -v[end][0];
        }
        a = acceleration(&x);
        for i in 0..SLICES {
            for j in 0..2 {
                v[i][j] += h * 0.5 * a[i][j];
            }
        }
    }
    -v.iter().map(|p| p[0]).sum::<f64>() / (5. * SLICES as f64)
}
