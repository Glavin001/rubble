//! Symmetric normal systems for contact. Given inverse mass matrix
//! A and required change c, find nonnegative impulses j with A j >= c
//! and equality for every loaded row. Callers choose the impact law.
/// One resource bound for CPU dense contact systems (matrix + factor).
pub(crate) const DENSE_LIMIT: usize = 4096;
/// Inline storage for small systems.
pub(crate) const LIMIT: usize = 8;
pub(crate) type Matrix = [[f64; LIMIT]; LIMIT];
pub(crate) type Vector = [f64; LIMIT];

// Solve the principal system on the loaded rows by symmetric
// elimination. The first solve includes all rows. Reject dependent
// or nearly parallel normals instead of perturbing their masses.
fn principal(
    a: &[f64],
    stride: usize,
    c: &[f64],
    loaded: &[bool],
    d: &mut [f64],
    j: &mut [f64],
) -> Option<()> {
    let n = c.len();
    d.copy_from_slice(a);
    j.fill(0.);
    let on = |i: usize| loaded[i];
    for i in 0..n {
        if on(i) {
            j[i] = c[i];
        }
    }
    for i in (0..n).filter(|&i| on(i)) {
        let pivot = d[i * stride + i];
        if !pivot.is_finite() || pivot <= f64::EPSILON.sqrt() * a[i * stride + i] {
            return None;
        }
        for k in (i + 1..n).filter(|&k| on(k)) {
            let w = d[k * stride + i] / pivot;
            j[k] -= w * j[i];
            for l in i + 1..n {
                d[k * stride + l] -= w * d[i * stride + l];
            }
        }
    }
    for i in (0..n).rev().filter(|&i| on(i)) {
        for k in i + 1..n {
            j[i] -= d[i * stride + k] * j[k];
        }
        j[i] /= d[i * stride + i];
    }
    j.iter().all(|x| x.is_finite()).then_some(())
}

// Release a pulling contact and re-solve. A released row may have
// to load again after another impulse changes. Bound the pivot search
// and fail closed on cycles. Every accepted result also needs the
// independent geometry and work certificates on the actual f32 drift.
pub(crate) fn active(a: &Matrix, c: &[f64]) -> Option<Vector> {
    let mut j = [0.; LIMIT];
    if c.len() > LIMIT {
        return None;
    }
    solve(
        a.as_flattened(),
        LIMIT,
        c,
        &mut [true; LIMIT],
        &mut [0.; LIMIT * LIMIT],
        &mut j,
    )?;
    Some(j)
}

// Same active-set and residual checks with heap scratch for a connected
// system larger than the inline buffer. No per-pivot allocation.
pub(crate) fn active_dense(a: &[f64], c: &[f64]) -> Option<Vec<f64>> {
    let n = c.len();
    if n == 0 || n > DENSE_LIMIT || n.checked_mul(n)? != a.len() {
        return None;
    }
    let mut j = vec![0.; n];
    solve(a, n, c, &mut vec![true; n], &mut vec![0.; a.len()], &mut j)?;
    // The cache stores f32 impulses. If those values reproduce every
    // original equality in f64, use them for the drift too. This avoids
    // an artificial normal velocity from cancellation of neighboring
    // impulses. Otherwise retain the full precision solution.
    let stored = |v: f64| f64::from(v as f32);
    if a.chunks_exact(n).zip(c).all(|(row, &b)| {
        row.iter()
            .zip(&j)
            .map(|(&a, &v)| a * stored(v))
            .sum::<f64>()
            == b
    }) {
        for v in &mut j {
            *v = stored(*v);
        }
    }
    Some(j)
}

fn solve(
    a: &[f64],
    stride: usize,
    c: &[f64],
    loaded: &mut [bool],
    d: &mut [f64],
    j: &mut [f64],
) -> Option<()> {
    let n = c.len();
    if !c.iter().all(|x| x.is_finite()) || (0..n).any(|i| !(a[i * stride + i] > 0.)) {
        return None;
    }
    for _ in 0..=2 * n {
        principal(a, stride, c, loaded, d, j)?;
        if let Some(i) = (0..n).find(|&i| j[i] < 0.) {
            loaded[i] = false;
            continue;
        }
        let mut add = None;
        for i in 0..n {
            let mut slack = -c[i];
            let mut scale = c[i].abs();
            for k in 0..n {
                let term = a[i * stride + k] * j[k];
                slack += term;
                scale += term.abs();
            }
            // The dot product and subtraction have at most 2n+1
            // rounded operations. Never admit an attractive impulse.
            let error = (2 * n + 1) as f64 * f64::EPSILON * scale;
            if !scale.is_finite() || !slack.is_finite() {
                return None;
            }
            if loaded[i] {
                if slack.abs() > error {
                    return None;
                }
            } else if slack < -error {
                add = Some(i);
                break;
            }
        }
        match add {
            Some(i) => loaded[i] = true,
            None => return Some(()),
        }
    }
    None
}
