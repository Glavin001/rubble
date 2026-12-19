//! Small symmetric normal systems for contact. Given inverse mass matrix
//! A and required change c, find nonnegative impulses j with A j >= c
//! and equality for every loaded row. Callers choose the impact law.
pub(crate) const LIMIT: usize = 8;
pub(crate) type Matrix = [[f64; LIMIT]; LIMIT];
pub(crate) type Vector = [f64; LIMIT];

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
pub(crate) fn active(a: &Matrix, c: &[f64]) -> Option<Vector> {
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
