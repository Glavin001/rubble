//! A dependent Jacobian does not imply a redundant bound. For example
//! a slider can meet parallel or nearly parallel faces at different gaps.
//! The normal of a nearer face can match that of a looser row exactly.
//! Dropping whichever row is last can then leave the nearer one closing.
use super::{Factor, Matrix};

/// Given a Cholesky rejection at k, write the row as the orthogonal
/// projection on prior independent rows. Increase its nonnegative impulse
/// while subtracting their contributions until one multiplier hits zero.
/// For exact dependence the velocity is unchanged and only the linear term
/// of the dual changes. For near dependence check the full quadratic change.
/// Re-solve the new free set, and still require all rows to pass settlement.
/// `factor` may hold rows already factored.
pub(super) fn exchange_with(
    factor: &mut Factor,
    a: &Matrix,
    free: &[usize],
    k: usize,
    gradient: &[f64],
    impulse: &mut [f64],
    tol: f64,
) -> Option<usize> {
    let j = free[k];
    let basis = &free[..k];
    let column = a.column(j);
    let alpha = factor.solve(a, basis, &column.iter().map(|x| -x).collect::<Vec<_>>()).ok()?;
    let terms = || basis.iter().copied().zip(alpha.iter().copied());
    let (leave, step) = terms()
        .filter(|&(_, weight)| weight > 0.)
        .map(|(i, weight)| (i, impulse[i] / weight))
        .min_by(|a, b| a.1.total_cmp(&b.1))?;
    let slope = gradient[j] - terms().map(|(i, weight)| weight * gradient[i]).sum::<f64>();
    let curvature = (a.diagonal(j)
        - terms()
            .map(|(i, weight)| weight * column[i])
            .sum::<f64>())
    .max(0.);
    if !step.is_finite() || slope + 0.5 * step * curvature >= -tol {
        return None;
    }
    for (i, weight) in terms() {
        impulse[i] = (impulse[i] - weight * step).max(0.);
    }
    impulse[leave] = 0.;
    impulse[j] += step;
    Some(leave)
}

#[cfg(test)]
pub(super) fn exchange(a: &[f64], free: &[usize], k: usize, gradient: &[f64], impulse: &mut [f64], tol: f64) -> Option<usize> {
    exchange_with(&mut Factor::new(impulse.len()), &Matrix::dense(a, impulse.len()), free, k, gradient, impulse, tol)
}
