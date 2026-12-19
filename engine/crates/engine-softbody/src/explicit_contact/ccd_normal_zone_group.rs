//! Small coupled normal groups. If no certified active set is found,
//! the caller keeps the entire group for its ordinary zone solve.
use super::Row;

#[cfg(test)]
use crate::normal_system::Matrix;
pub(super) use crate::normal_system::LIMIT;
use crate::normal_system::{active, Vector};

pub(super) fn solve(group: &[usize], rows: &[Row], mass: &[Vec<f32>]) -> Option<Vector> {
    let mut a = [[0.; LIMIT]; LIMIT];
    let mut c = [0.; LIMIT];
    for (i, &k) in group.iter().enumerate() {
        let r = &rows[k];
        c[i] = r.closing;
        a[i][i] = r.inverse;
        for (j, &other) in group[..i].iter().enumerate() {
            a[i][j] = r.coupling(&rows[other], mass);
            a[j][i] = a[i][j];
        }
    }
    active(&a, &c[..group.len()])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chain(shared: f64) -> Matrix {
        let mut a = [[0.; LIMIT]; LIMIT];
        for i in 0..LIMIT {
            a[i][i] = 1.;
            if i > 0 {
                a[i - 1][i] = shared;
                a[i][i - 1] = shared;
            }
        }
        a
    }

    #[test]
    fn release_then_reactivate() {
        // Equal 2 kg masses, the two outer rows share the middle
        // contact's two bodies. The unrestricted solve gives negative
        // outer impulses. Releasing both leaves A j - c = -0.75 in row
        // zero, which must be reactivated to reach (1, 10, 0).
        let a = chain(0.5);
        let j = active(&a, &[6., 10.5, -6.]).unwrap();
        assert_eq!(&j[..3], &[1., 10., 0.]);
        assert_eq!(active(&a, &[-1., 0., -2.]), Some([0.; LIMIT]));
    }

    #[test]
    fn full_chain_and_degenerate_controls() {
        // Unit relative speed at each link, 2 kg bodies. The i-th
        // cut takes the sum of the first i momenta in the centre frame.
        let mut a = chain(-0.5);
        let j = active(&a, &[1.; LIMIT]).unwrap();
        for i in 1..=LIMIT {
            let exact = (i * (LIMIT + 1 - i)) as f64;
            assert!((j[i - 1] - exact).abs() <= 16. * f64::EPSILON * exact);
        }
        for c in [1., 1. - f64::EPSILON, f64::NAN] {
            a[0][1] = c;
            a[1][0] = c;
            assert!(active(&a, &[1., 2., 3.]).is_none());
        }
    }
}
