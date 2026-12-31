//! The exact cluster solve's Cholesky factor, kept from one pivot to the next.
//!
//! A pivot adds one row to the end of the free set or takes one out. The factor's rows before the
//! change depend only on the rows before them, so they are the ones a fresh factorisation would
//! give, bit for bit, and only the rest is computed. The factor is stored by columns: a row's sums
//! then run side by side, each still subtracting its terms in the same order.

use super::EXACT_PIVOT;
use glam::DVec3;

pub(super) struct Factor {
    stride: usize,
    /// Column k at `k * stride`: L[j][k] at j ≥ k.
    lo: Vec<f64>,
    /// The rows factored so far, in order.
    rows: Vec<usize>,
    /// The forward solve's right-hand side and result, over the rows last solved for.
    forward: Vec<(f64, f64)>,
}

/// x[j] -= s · y[j]. (Nothing to do at s = 0: no term changes a value.)
fn subtract(x: &mut [f64], s: f64, y: &[f64]) {
    if s != 0. {
        for (x, y) in x.iter_mut().zip(y) {
            *x -= s * y;
        }
    }
}

impl Factor {
    pub(super) fn new(stride: usize) -> Self {
        Self { stride, lo: Vec::new(), rows: Vec::new(), forward: Vec::new() }
    }

    /// Solves A_FF z = −c_F by Cholesky (f64). Err(k) when the k-th free row's pivot is not
    /// positive past rounding (that row is a combination of the ones before it).
    pub(super) fn solve(&mut self, am: &Matrix, f: &[usize], c: &[f64]) -> Result<Vec<f64>, usize> {
        let (n, p) = (f.len(), self.stride);
        let same = self.rows.iter().zip(f).take_while(|(a, b)| a == b).count();
        self.rows.truncate(same);
        self.forward.truncate(same);
        self.lo.resize(self.lo.len().max(n * p), 0.);
        let (mut s, mut row) = (vec![0.; n], vec![0.; p]);
        for i in same..n {
            for &(j, x) in &am.rows[f[i]] {
                row[j] = x;
            }
            for (s, &j) in s.iter_mut().zip(&f[..=i]) {
                *s = row[j];
            }
            for &(j, _) in &am.rows[f[i]] {
                row[j] = 0.;
            }
            for k in 0..i {
                let l = s[k] / self.lo[k * p + k];
                self.lo[k * p + i] = l;
                subtract(&mut s[k + 1..=i], l, &self.lo[k * p + k + 1..=k * p + i]);
            }
            if s[i] <= EXACT_PIVOT * am.diagonal(f[i]).max(1e-300) {
                return Err(i);
            }
            self.lo[i * p + i] = s[i].sqrt();
            self.rows.push(f[i]);
        }
        // The forward solve's rows before the first new row or side are the ones it had.
        let kept = self.forward.iter().zip(f).take_while(|(a, &i)| a.0.to_bits() == (-c[i]).to_bits()).count();
        self.forward.truncate(kept);
        self.forward.extend(f[kept..].iter().map(|&i| (-c[i], 0.)));
        let mut z: Vec<f64> = self.forward.iter().map(|x| x.0).collect();
        for k in 0..n {
            z[k] = if k < kept { self.forward[k].1 } else { z[k] / self.lo[k * p + k] };
            let (y, from) = (z[k], kept.max(k + 1));
            self.forward[k].1 = y;
            subtract(&mut z[from..], y, &self.lo[k * p + from..k * p + n]);
        }
        for i in (0..n).rev() {
            let column = &self.lo[i * p..i * p + n];
            let s = (i + 1..n).fold(z[i], |s, k| s - column[k] * z[k]);
            z[i] = s / column[i];
        }
        Ok(z)
    }
}

/// A cluster's matrix: each row's nonzero entries and each column's. (Both, because entries (a, b)
/// and (b, a) can round differently when both rows push one node twice.)
pub(super) struct Matrix {
    rows: Vec<Vec<(usize, f64)>>,
    columns: Vec<Vec<(usize, f64)>>,
}

impl Matrix {
    /// J M⁻¹ Jᵀ for `p` rows, from what each row pushes at each node. An entry adds its terms node
    /// by node.
    pub(super) fn new<'a>(p: usize, nodes: impl Iterator<Item = &'a Vec<(usize, DVec3)>>) -> Self {
        let nodes: Vec<_> = nodes.collect();
        let mut pushes = vec![Vec::new(); p];
        for (n, list) in nodes.iter().enumerate() {
            for &(a, u) in *list {
                pushes[a].push((n, u));
            }
        }
        let mut sum = vec![0.; p];
        Self::from_rows(p, |a| {
            let mut at = Vec::with_capacity(pushes[a].iter().map(|x| nodes[x.0].len()).sum());
            for &(n, u) in &pushes[a] {
                for &(b, v) in nodes[n] {
                    sum[b] += u.dot(v);
                    at.push(b);
                }
            }
            at.into_iter().map(|b| (b, std::mem::take(&mut sum[b]))).filter(|x| x.1 != 0.).collect()
        })
    }

    #[cfg(test)]
    pub(super) fn dense(a: &[f64], p: usize) -> Self {
        Self::from_rows(p, |i| (0..p).map(|j| (j, a[i * p + j])).filter(|x| x.1 != 0.).collect())
    }

    fn from_rows(p: usize, row: impl FnMut(usize) -> Vec<(usize, f64)>) -> Self {
        let rows: Vec<Vec<_>> = (0..p).map(row).collect();
        let mut count = vec![0; p];
        rows.iter().flatten().for_each(|x| count[x.0] += 1);
        let mut columns: Vec<Vec<_>> = count.into_iter().map(Vec::with_capacity).collect();
        for (a, row) in rows.iter().enumerate() {
            for &(b, x) in row {
                columns[b].push((a, x));
            }
        }
        Self { rows, columns }
    }

    /// Entry (a, a).
    pub(super) fn diagonal(&self, a: usize) -> f64 {
        self.rows[a].iter().find(|x| x.0 == a).map_or(0., |x| x.1)
    }

    /// Column `b`, zeros and all.
    pub(super) fn column(&self, b: usize) -> Vec<f64> {
        let mut out = vec![0.; self.rows.len()];
        for &(a, x) in &self.columns[b] {
            out[a] = x;
        }
        out
    }

    /// A·x. Each row adds its terms in the order of its own sum, and only for x's nonzero entries:
    /// most of a cluster's rows push nothing.
    pub(super) fn times(&self, x: &[f64]) -> Vec<f64> {
        let mut out = vec![0.; x.len()];
        for (column, &x) in self.columns.iter().zip(x) {
            if x != 0. {
                for &(a, y) in column {
                    out[a] += y * x;
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The textbook factorisation, from nothing each time.
    fn fresh(am: &[f64], p: usize, f: &[usize], c: &[f64]) -> Result<Vec<f64>, usize> {
        let n = f.len();
        let mut lo = vec![0.0f64; n * n];
        for i in 0..n {
            for j in 0..=i {
                let mut s = am[f[i] * p + f[j]];
                for k in 0..j {
                    s -= lo[i * n + k] * lo[j * n + k];
                }
                if i == j {
                    if s <= EXACT_PIVOT * am[f[i] * p + f[i]].max(1e-300) {
                        return Err(i);
                    }
                    lo[i * n + i] = s.sqrt();
                } else {
                    lo[i * n + j] = s / lo[j * n + j];
                }
            }
        }
        let mut y = vec![0.0f64; n];
        for i in 0..n {
            let mut s = -c[f[i]];
            for k in 0..i {
                s -= lo[i * n + k] * y[k];
            }
            y[i] = s / lo[i * n + i];
        }
        for i in (0..n).rev() {
            let mut s = y[i];
            for k in i + 1..n {
                s -= lo[k * n + i] * y[k];
            }
            y[i] = s / lo[i * n + i];
        }
        Ok(y)
    }

    /// 600 pivots on 40 contacts over 12 nodes, so many rows are dependent. Every solution and
    /// every rejected row is the fresh factorisation's, bit for bit.
    #[test]
    fn a_kept_factor_is_the_fresh_one_bit_for_bit() {
        let mut seed = 7u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as usize
        };
        const P: usize = 40;
        let j: Vec<[(usize, f64); 4]> = (0..P).map(|_| [0u8; 4].map(|_| (next() % 12, next() as f64 / 1e9 - 1.))).collect();
        let mut am = vec![0.; P * P];
        for a in 0..P {
            for b in 0..P {
                am[a * P + b] = j[a].iter().flat_map(|x| j[b].iter().filter(move |y| y.0 == x.0).map(move |y| x.1 * y.1)).sum();
            }
        }
        let c: Vec<f64> = (0..P).map(|_| next() as f64 / 1e9 - 1.).collect();
        let matrix = Matrix::dense(&am, P);
        let (mut kept, mut free, mut solved, mut rejected) = (Factor::new(P), Vec::new(), 0, 0);
        for _ in 0..600 {
            let i = next() % P;
            match free.iter().position(|&x| x == i) {
                Some(at) => _ = free.remove(at),
                None => free.push(i),
            }
            let (a, b) = (kept.solve(&matrix, &free, &c), fresh(&am, P, &free, &c));
            match (a, b) {
                (Ok(a), Ok(b)) => {
                    assert!(a.iter().zip(&b).all(|(a, b)| a.to_bits() == b.to_bits()));
                    solved += 1;
                }
                (Err(a), Err(b)) => {
                    assert_eq!(a, b);
                    free.remove(a);
                    rejected += 1;
                }
                _ => panic!("only one was rejected"),
            }
        }
        assert!(solved > 100 && rejected > 100, "{solved} solved, {rejected} rejected");
        // A third of the entries push nothing, as in a cluster.
        let x: Vec<f64> = c.iter().enumerate().map(|(i, &c)| if i % 3 == 0 { 0. } else { c }).collect();
        for (a, y) in matrix.times(&x).into_iter().enumerate() {
            assert_eq!(y.to_bits(), (0..P).map(|b| am[a * P + b] * x[b]).sum::<f64>().to_bits());
        }
    }
}
