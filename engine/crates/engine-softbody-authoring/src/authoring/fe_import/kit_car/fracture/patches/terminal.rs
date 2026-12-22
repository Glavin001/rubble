//! FE_HOOD_TERMINAL=1 with hood fracture and patches. A virtual brace
//! draws support from sheet area at either end. Where its terminal
//! segment follows a perimeter strip with exactly one incident triangle,
//! any broken side removes that area. The real perimeter beam retains
//! its own yield and rupture law. This is an authoring hypothesis about
//! brace support, not a different material failure threshold.
use super::{pair, Edge};
use std::collections::BTreeMap;

#[derive(Default)]
pub(super) struct Backing {
    // None means multiple incident faces. One break need not remove
    // both, so an OR of their release groups would over-release.
    opposite: BTreeMap<Edge, Option<usize>>,
}

impl Backing {
    pub(super) fn new(faces: impl Iterator<Item = [usize; 3]>) -> Self {
        let mut out = Self::default();
        for [a, b, c] in faces {
            for (i, j, k) in [(a, b, c), (b, c, a), (c, a, b)] {
                out.opposite
                    .entry(pair(i, j))
                    .and_modify(|other| *other = None)
                    .or_insert(Some(k));
            }
        }
        out
    }

    pub(super) fn support(&self, path: &mut Vec<Edge>, adj: &[Vec<usize>]) {
        // Sheet::sites preserves both terminal segments even on longer
        // paths. Snapshot them so no added dependency can spread further.
        let (Some(&first), Some(&last)) = (path.first(), path.last()) else {
            return;
        };
        for (a, b) in [first, last] {
            if let Some(&Some(k)) = self.opposite.get(&(a, b)) {
                for i in [a, b] {
                    let side = pair(i, k);
                    // A valid two-link face has no release site on its
                    // third side. Never invent a trigger for that side.
                    if adj[i].contains(&k) && !path.contains(&side) {
                        path.push(side);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn graph(faces: &[[usize; 3]]) -> (Backing, Vec<Vec<usize>>) {
        let mut adj = vec![vec![]; 10];
        for f in faces {
            for &a in f {
                adj[a].extend(f.iter().copied().filter(|&b| b != a));
            }
        }
        (Backing::new(faces.iter().copied()), adj)
    }

    #[test]
    fn perimeter_tie_follows_sole_triangle_without_crossing_into_the_next_face() {
        // Hood lip, centre and shoulder. A torn shoulder can leave
        // the centre-lip edge intact but its only face gone.
        let (backing, adj) = graph(&[[0, 1, 2], [2, 1, 3]]);
        let mut path = vec![(0, 1)];
        backing.support(&mut path, &adj);
        assert_eq!(path, [(0, 1), (0, 2), (1, 2)]);
        let mut shared = vec![(1, 2)];
        backing.support(&mut shared, &adj);
        assert_eq!(shared, [(1, 2)]);
    }

    #[test]
    fn retain_both_ends_and_middle_without_extending_the_middle() {
        let (backing, adj) = graph(&[[0, 1, 4], [1, 2, 5], [2, 3, 6]]);
        let mut path = vec![(0, 1), (1, 2), (2, 3)];
        let mut reverse = path.iter().copied().rev().collect();
        backing.support(&mut path, &adj);
        backing.support(&mut reverse, &adj);
        assert_eq!(
            path,
            [(0, 1), (1, 2), (2, 3), (0, 4), (1, 4), (2, 6), (3, 6)]
        );
        path.sort();
        reverse.sort();
        assert_eq!(path, reverse);
    }

    #[test]
    fn no_duplicate_or_phantom_triggers() {
        let (backing, mut adj) = graph(&[[0, 1, 2]]);
        let mut both = vec![(0, 1), (1, 2)];
        backing.support(&mut both, &adj);
        assert_eq!(both, [(0, 1), (1, 2), (0, 2)]);
        adj[0].retain(|&j| j != 2);
        adj[2].retain(|&j| j != 0);
        let mut one = vec![(0, 1)];
        backing.support(&mut one, &adj);
        assert_eq!(one, [(0, 1), (1, 2)]);
        let mut empty = Vec::new();
        backing.support(&mut empty, &adj);
        assert!(empty.is_empty());
    }
}
