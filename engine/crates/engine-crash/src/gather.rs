//! Adding up what many things push on each point, so that several cores can: each piece of work
//! adds up its own pushes, a row for each point it knows, and each point then adds up its rows.

use crate::simd::L;

/// Where pushes go, eight at a time.
#[derive(Clone, Debug, Default)]
pub struct Gather {
    /// The row of each push among its piece's, and each piece's first row.
    pub at: Vec<[u32; L]>,
    pieces: Vec<u32>,
    /// Each point's rows.
    start: Vec<u32>,
    from: Vec<u32>,
    pub rows: Vec<[f32; 4]>,
}

impl Gather {
    /// `who` feels each push, of `n` points; each piece makes so many eights of them.
    pub fn new(n: usize, who: &[[u32; L]], pieces: impl Iterator<Item = usize>) -> Self {
        let mut s = Gather {
            pieces: vec![0],
            ..Default::default()
        };
        let (mut rows, mut known, mut rest) = (Vec::new(), vec![u32::MAX; n], who);
        for size in pieces {
            let (own, others) = rest.split_at(size);
            rest = others;
            let first = rows.len();
            let mut row = |i: u32| {
                let k = &mut known[i as usize];
                if *k == u32::MAX {
                    *k = (rows.len() - first) as u32;
                    rows.push(i);
                }
                *k
            };
            s.at.extend(own.iter().map(|w| w.map(&mut row)));
            rows[first..]
                .iter()
                .for_each(|&i| known[i as usize] = u32::MAX);
            s.pieces.push(rows.len() as u32);
        }
        assert!(rest.is_empty(), "pushes that no piece makes");
        s.rows = vec![[0.0; 4]; rows.len()];
        s.start = vec![0; n + 1];
        rows.iter().for_each(|&i| s.start[i as usize + 1] += 1);
        for i in 0..n {
            s.start[i + 1] += s.start[i];
        }
        let mut next = s.start.clone();
        s.from = vec![0; rows.len()];
        for (k, i) in rows.into_iter().enumerate() {
            s.from[next[i as usize] as usize] = k as u32;
            next[i as usize] += 1;
        }
        s
    }

    /// The rows of piece `k`.
    pub fn own(&self, k: usize) -> std::ops::Range<usize> {
        self.pieces[k] as usize..self.pieces[k + 1] as usize
    }

    /// Add what the points from `first` on feel in all.
    #[inline]
    pub fn sum(&self, first: usize, to: &mut [[f32; 4]]) {
        for (i, to) in (first..).zip(to) {
            let own = &self.from[self.start[i] as usize..self.start[i + 1] as usize];
            *to = own.iter().fold(*to, |a, &k| {
                let p = &self.rows[k as usize];
                [a[0] + p[0], a[1] + p[1], a[2] + p[2], a[3] + p[3]]
            });
        }
    }
}
