//! The exact cluster solve's Cholesky factor, kept from one pivot to the next.
//!
//! A pivot adds one row to the end of the free set or takes one out. The factor's rows before the
//! change depend only on the rows before them, so they are the ones a fresh factorisation would
//! give, bit for bit, and only the rest is computed. The factor is stored by columns: a row's sums
//! then run side by side, each still subtracting its terms in the same order.

use super::EXACT_PIVOT;

pub(super) struct Factor {
    stride: usize,
    /// Column k at `k * stride`: L[j][k] at j ≥ k.
    lo: Vec<f64>,
    /// The rows factored so far, in order.
    rows: Vec<usize>,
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
        Self { stride, lo: vec![0.; stride * stride], rows: Vec::new() }
    }

    /// Solves A_FF z = −c_F by Cholesky (f64). Err(k) when the k-th free row's pivot is not
    /// positive past rounding (that row is a combination of the ones before it).
    pub(super) fn solve(&mut self, am: &[f64], f: &[usize], c: &[f64]) -> Result<Vec<f64>, usize> {
        let (n, p) = (f.len(), self.stride);
        let same = self.rows.iter().zip(f).take_while(|(a, b)| a == b).count();
        self.rows.truncate(same);
        let mut s = vec![0.; n];
        for i in same..n {
            for (s, &j) in s.iter_mut().zip(&f[..=i]) {
                *s = am[f[i] * p + j];
            }
            for k in 0..i {
                let l = s[k] / self.lo[k * p + k];
                self.lo[k * p + i] = l;
                subtract(&mut s[k + 1..=i], l, &self.lo[k * p + k + 1..=k * p + i]);
            }
            if s[i] <= EXACT_PIVOT * am[f[i] * p + f[i]].max(1e-300) {
                return Err(i);
            }
            self.lo[i * p + i] = s[i].sqrt();
            self.rows.push(f[i]);
        }
        let mut z: Vec<f64> = f.iter().map(|&i| -c[i]).collect();
        for k in 0..n {
            z[k] /= self.lo[k * p + k];
            let y = z[k];
            subtract(&mut z[k + 1..], y, &self.lo[k * p + k + 1..k * p + n]);
        }
        for i in (0..n).rev() {
            let column = &self.lo[i * p..i * p + n];
            let s = (i + 1..n).fold(z[i], |s, k| s - column[k] * z[k]);
            z[i] = s / column[i];
        }
        Ok(z)
    }
}

/// The rows of a matrix without their zeros, which add nothing to a product.
pub(super) struct Sparse(Vec<Vec<(usize, f64)>>);

impl Sparse {
    pub(super) fn new(am: &[f64], p: usize) -> Self {
        Self(am.chunks_exact(p.max(1)).map(|row| row.iter().copied().enumerate().filter(|x| x.1 != 0.).collect()).collect())
    }

    /// Row `a` times x.
    pub(super) fn dot(&self, a: usize, x: &[f64]) -> f64 {
        self.0[a].iter().map(|&(b, v)| v * x[b]).sum()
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
        let (mut kept, mut free, mut solved, mut rejected) = (Factor::new(P), Vec::new(), 0, 0);
        for _ in 0..600 {
            let i = next() % P;
            match free.iter().position(|&x| x == i) {
                Some(at) => _ = free.remove(at),
                None => free.push(i),
            }
            let (a, b) = (kept.solve(&am, &free, &c), fresh(&am, P, &free, &c));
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
        let sparse = Sparse::new(&am, P);
        for a in 0..P {
            assert_eq!(sparse.dot(a, &c).to_bits(), (0..P).map(|b| am[a * P + b] * c[b]).sum::<f64>().to_bits());
        }
    }
}
