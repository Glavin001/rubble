//! Small coupled normal groups. If no certified active set is found,
//! the caller keeps the entire group for its ordinary zone solve.
use super::Row;

pub(super) const LIMIT: usize = 8;
type Matrix = [[f64; LIMIT]; LIMIT];
type Vector = [f64; LIMIT];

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

// Solve the principal system on the loaded rows by symmetric
// elimination. The first solve includes all rows. Reject dependent
// or nearly parallel normals instead of perturbing their masses.
fn principal(a: &Matrix, c: &[f64], loaded: usize) -> Option<Vector> {
    let n = c.len();
    let mut d = *a;
    let mut j = [0.; LIMIT];
    let on = |i| (loaded & (1usize << i)) != 0;
    for i in 0..n {
        if on(i) {
            j[i] = c[i];
        }
    }
    for i in (0..n).filter(|&i| on(i)) {
        let pivot = d[i][i];
        if !pivot.is_finite() || pivot <= f64::EPSILON.sqrt() * a[i][i] {
            return None;
        }
        for k in (i + 1..n).filter(|&k| on(k)) {
            let w = d[k][i] / pivot;
            j[k] -= w * j[i];
            for l in i + 1..n {
                d[k][l] -= w * d[i][l];
            }
        }
    }
    for i in (0..n).rev().filter(|&i| on(i)) {
        for k in i + 1..n {
            j[i] -= d[i][k] * j[k];
        }
        j[i] /= d[i][i];
    }
    j.iter().all(|x| x.is_finite()).then_some(j)
}

// Release a pulling contact and re-solve. A released row may have
// to load again after another impulse changes. Bound the pivot search
// and fail closed on cycles. Every accepted result also needs the
// independent geometry and work certificates on the actual f32 drift.
fn active(a: &Matrix, c: &[f64]) -> Option<Vector> {
    let n = c.len();
    if !c.iter().all(|x| x.is_finite()) || (0..n).any(|i| !(a[i][i] > 0.)) {
        return None;
    }
    let mut loaded = (1usize << n) - 1;
    for _ in 0..=2 * n {
        let j = principal(a, c, loaded)?;
        if let Some(i) = (0..n).find(|&i| j[i] < 0.) {
            loaded &= !(1 << i);
            continue;
        }
        let mut add = None;
        for i in 0..n {
            let mut slack = -c[i];
            let mut scale = c[i].abs();
            for k in 0..n {
                let term = a[i][k] * j[k];
                slack += term;
                scale += term.abs();
            }
            // The dot product and subtraction have at most 2n+1
            // rounded operations. Never admit an attractive impulse.
            let error = (2 * n + 1) as f64 * f64::EPSILON * scale;
            if !scale.is_finite() || !slack.is_finite() {
                return None;
            }
            if loaded & (1 << i) != 0 {
                if slack.abs() > error {
                    return None;
                }
            } else if slack < -error {
                add = Some(i);
                break;
            }
        }
        match add {
            Some(i) => loaded |= 1 << i,
            None => return Some(j),
        }
    }
    None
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
