//! The exact cluster solve's Cholesky factor, kept between pivots.

use super::EXACT_PIVOT;

/// The factor L of A_FF for the last free set F, as its transpose by rows (`at[k * p + i]` is
/// L[i][k]). Two free sets that begin with the same rows share the factor's first rows, so only
/// the rest is worked out again. Every entry takes the same subtractions in the same order as the
/// textbook loop, a row's worth at a time: the same bits.
pub(super) struct Factor {
    p: usize,
    rows: Vec<usize>,
    at: Vec<f64>,
}

impl Factor {
    pub(super) fn new(p: usize) -> Self {
        Self {
            p,
            rows: Vec::new(),
            at: vec![0.0; p * p],
        }
    }

    /// Solves A_FF z = −c_F (f64), `am` the same matrix at every call. Err(k) when the k-th free
    /// row's pivot is not positive past rounding (it is a combination of the ones before it).
    pub(super) fn solve(&mut self, am: &[f64], f: &[usize], c: &[f64]) -> Result<Vec<f64>, usize> {
        let (n, p) = (f.len(), self.p);
        let kept = self.rows.iter().zip(f).take_while(|(a, b)| a == b).count();
        self.rows.truncate(kept);
        let mut s = vec![0.0f64; n];
        for i in kept..n {
            for (s, &j) in s[..=i].iter_mut().zip(f) {
                *s = am[f[i] * p + j];
            }
            for k in 0..i {
                let x = s[k] / self.at[k * p + k];
                self.at[k * p + i] = x;
                for (s, l) in s[k + 1..=i]
                    .iter_mut()
                    .zip(&self.at[k * p + k + 1..=k * p + i])
                {
                    *s -= x * l;
                }
            }
            if s[i] <= EXACT_PIVOT * am[f[i] * p + f[i]].max(1e-300) {
                return Err(i);
            }
            self.at[i * p + i] = s[i].sqrt();
            self.rows.push(f[i]);
        }
        let mut y: Vec<f64> = f.iter().map(|&a| -c[a]).collect();
        for k in 0..n {
            let l = &self.at[k * p..k * p + n];
            y[k] /= l[k];
            let x = y[k];
            for (y, l) in y[k + 1..].iter_mut().zip(&l[k + 1..]) {
                *y -= l * x;
            }
        }
        for i in (0..n).rev() {
            let l = &self.at[i * p..i * p + n];
            let mut s = y[i];
            for k in i + 1..n {
                s -= l[k] * y[k];
            }
            y[i] = s / l[i];
        }
        Ok(y)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The textbook loop, from nothing each time: what [`Factor`] must match to the bit.
    fn plain(am: &[f64], p: usize, f: &[usize], c: &[f64]) -> Result<Vec<f64>, usize> {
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

    #[test]
    fn a_kept_factor_solves_to_the_same_bits() {
        // Rows of a matrix JJᵀ with fewer columns than rows: the later ones depend on the others,
        // so both outcomes occur. The free set grows and shrinks as the pivots do it.
        let (p, q) = (40, 25);
        let mut seed = 11u32;
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            f64::from(seed >> 8) / f64::from(1u32 << 24) - 0.5
        };
        let j: Vec<f64> = (0..p * q).map(|_| next()).collect();
        let c: Vec<f64> = (0..p).map(|_| next()).collect();
        let mut am = vec![0.0; p * p];
        for a in 0..p {
            for b in 0..p {
                am[a * p + b] = (0..q).map(|k| j[a * q + k] * j[b * q + k]).sum();
            }
        }
        let mut kept = Factor::new(p);
        let mut f: Vec<usize> = Vec::new();
        let (mut solved, mut dependent) = (0, 0);
        for _ in 0..600 {
            let a = ((next() + 0.5) * p as f64) as usize % p;
            match f.iter().position(|&x| x == a) {
                Some(k) => drop(f.remove(k)),
                None => f.push(a),
            }
            if next() > 0.0 {
                f.sort_unstable();
            }
            let bits = |z: Result<Vec<f64>, usize>| {
                z.map(|z| z.iter().map(|x| x.to_bits()).collect::<Vec<_>>())
            };
            let (new, old) = (bits(kept.solve(&am, &f, &c)), bits(plain(&am, p, &f, &c)));
            assert_eq!(new, old);
            match new {
                Ok(_) => solved += 1,
                Err(k) => {
                    dependent += 1;
                    f.remove(k);
                }
            }
        }
        assert!(
            solved > 100 && dependent > 10,
            "{solved} solved, {dependent} dependent"
        );
    }
}
