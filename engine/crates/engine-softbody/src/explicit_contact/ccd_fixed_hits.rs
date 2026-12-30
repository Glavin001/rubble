//! A vertex can meet the wall before its adjacent beam would reach
//! the wall's diagonal. Linearising both at once turns a late edge
//! prediction into a sideways impulse. Solve the earlier face first.
//! This orders the first iteration only. The next sweep retests ALL
//! edges on the new paths, even if the face impulse was zero.
use super::{CcdPair, HashMap};

type Node = (usize, u32);
pub(super) struct FirstRound {
    tips: std::collections::HashSet<Node>,
    fixed: HashMap<(Node, Node, Node), f32>,
}

impl FirstRound {
    pub(super) fn new(
        pairs: &[CcdPair],
        hits: &[(usize, f32)],
        im: &[Vec<f32>],
        enabled: bool,
    ) -> Self {
        let mut map = Self {
            tips: super::super::ccd::strut::active_tips(pairs, hits),
            fixed: HashMap::new(),
        };
        if !enabled {
            return map;
        }
        for &(i, t) in hits {
            let pair = &pairs[i];
            if pair.nn != 3 || pair.k[..3].iter().any(|&(v, j)| im[v][j as usize] != 0.) {
                continue;
            }
            let [a, b, c, point] = pair.k;
            for (u, v) in [(a, b), (b, c), (c, a)] {
                let first = map.fixed.entry((point, u.min(v), u.max(v))).or_insert(t);
                *first = first.min(t);
            }
        }
        map
    }

    pub(super) fn defer(&self, pair: &CcdPair, t: f32) -> bool {
        if pair.waits_for_tip(&self.tips) {
            return true;
        }
        if pair.nn != 2 || self.fixed.is_empty() {
            return false;
        }
        let [a, b, c, d] = pair.k;
        [(a, c, d), (b, c, d), (c, a, b), (d, a, b)]
            .iter()
            .any(|&(point, u, v)| {
                self.fixed
                    .get(&(point, u.min(v), u.max(v)))
                    .is_some_and(|&first| first < t)
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_later_incident_edges_wait_for_a_fixed_face() {
        let [a, b, c, p, q] = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1)];
        let face = CcdPair {
            covered: 0,
            k: [a, b, c, p],
            nn: 3,
            xi: 0.,
        };
        let edge = |k| CcdPair {
            covered: 0,
            k,
            nn: 2,
            xi: 0.,
        };
        let mut im = [vec![0.; 4], vec![1.; 3]];
        let first = FirstRound::new(std::slice::from_ref(&face), &[(0, 0.4)], &im, true);
        for k in [[a, c, p, q], [q, p, c, a], [p, q, b, a]] {
            assert!(first.defer(&edge(k), 0.5));
            assert!(!first.defer(&edge(k), 0.4));
            assert!(!first.defer(&edge(k), 0.3));
        }
        assert!(!first.defer(&face, 0.5));
        assert!(!first.defer(&edge([a, (0, 3), p, q]), 0.5));
        assert!(!first.defer(&edge([a, b, q, (1, 2)]), 0.5));
        let off = FirstRound::new(std::slice::from_ref(&face), &[(0, 0.4)], &im, false);
        assert!(!off.defer(&edge([a, b, p, q]), 0.5));
        im[0][2] = 1.;
        let mobile = FirstRound::new(&[face], &[(0, 0.4)], &im, true);
        assert!(!mobile.defer(&edge([a, b, p, q]), 0.5));
    }
}
