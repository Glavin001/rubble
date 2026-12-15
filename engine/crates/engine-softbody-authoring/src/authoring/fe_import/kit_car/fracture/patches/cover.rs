//! A front cover brace can follow all its sampled strip edges, yet ride
//! an edge that has lost every face. Look for a single rupture which
//! leaves two surviving patches with no common node. Add a dependency
//! only for virtual ties spanning that complete cut. The remaining real
//! strips still carry load up to their own tensile limit.
use super::{pair, Edge};
use std::collections::{BTreeMap, BTreeSet};

pub(super) struct Cut {
    edge: Edge,
    side: BTreeSet<usize>,
    orphaned: BTreeSet<Edge>,
}

type Face = [usize; 3];

fn flood(faces: &[Face], seed: usize) -> BTreeSet<usize> {
    let mut reached = BTreeSet::from([seed]);
    loop {
        let count = reached.len();
        for f in faces {
            if f.iter().any(|v| reached.contains(v)) {
                reached.extend(f);
            }
        }
        if count == reached.len() {
            return reached;
        }
    }
}

/// Do not infer fracture at a hinge node, a rim nick or a triangle
/// whose loss would leave a vertex with no surviving support.
pub(super) fn cuts(faces: &[Face], adj: &[Vec<usize>]) -> Result<Vec<Cut>, String> {
    let nodes: BTreeSet<_> = faces.iter().flatten().copied().collect();
    let &first = nodes.first().ok_or("missing front cover surface")?;
    if flood(faces, first) != nodes {
        return Err("front cover starts with disconnected surface patches".into());
    }
    let mut counts = BTreeMap::new();
    for f in faces {
        for i in 0..3 {
            *counts.entry(pair(f[i], f[(i + 1) % 3])).or_insert(0) += 1;
        }
    }
    let mut result = Vec::new();
    for (&(a, b), &count) in &counts {
        if count != 2 || !adj[a].contains(&b) {
            continue;
        }
        let live: Vec<_> = faces
            .iter()
            .copied()
            .filter(|f| !f.contains(&a) || !f.contains(&b))
            .collect();
        let side = flood(&live, a);
        if side.contains(&b) || side.len() < 3 {
            continue;
        }
        let other = flood(&live, b);
        if other.len() < 3 || side.len() + other.len() != nodes.len() {
            continue;
        }
        // The broken edge itself is already covered by normal trigger
        // routing. Consider only *other* strips whose last incident
        // triangle disappears when this edge breaks.
        let mut orphaned = BTreeSet::new();
        for f in faces.iter().filter(|f| f.contains(&a) && f.contains(&b)) {
            for i in 0..3 {
                let e = pair(f[i], f[(i + 1) % 3]);
                if counts[&e] == 1 {
                    orphaned.insert(e);
                }
            }
        }
        result.push(Cut {
            edge: (a, b),
            side,
            orphaned,
        });
    }
    Ok(result)
}

/// A virtual diagonal can remain loaded through an unsupported rim strip.
/// Follow the rupture only if the tie relied on such a strip AND its two
/// anchors are on opposite patches. Preserve every original trigger. If
/// they cannot all fit, never guess which side should release first.
pub(super) fn supplement(path: &mut Vec<Edge>, cuts: &[Cut], a: usize, b: usize) {
    let extra: Vec<_> = cuts
        .iter()
        .filter(|c| {
            c.side.contains(&a) != c.side.contains(&b)
                && !path.contains(&c.edge)
                && path.iter().any(|e| c.orphaned.contains(e))
        })
        .map(|c| c.edge)
        .collect();
    if path.len() + extra.len() <= 3 {
        path.extend(extra);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_complete_split_releases_only_a_crossing_brace() {
        // Two end triangles joined by the central pair. Losing 2–3
        // leaves 1–3 and 2–4 as unsupported, but real, perimeter strips.
        let faces = [[0, 1, 2], [1, 2, 3], [2, 3, 4], [3, 4, 5]];
        let mut adj = vec![vec![]; 6];
        for f in faces {
            for &a in &f {
                adj[a].extend(f);
            }
        }
        let cut = cuts(&faces, &adj).unwrap();
        assert_eq!(cut.len(), 1);
        assert_eq!(cut[0].edge, (2, 3));
        let mut across = vec![(1, 3)];
        supplement(&mut across, &cut, 3, 1);
        assert_eq!(across, [(1, 3), (2, 3)]);
        let mut supported = vec![(0, 1)];
        supplement(&mut supported, &cut, 1, 3);
        assert_eq!(supported, [(0, 1)]);
        let mut local = vec![(1, 2)];
        supplement(&mut local, &cut, 1, 2);
        assert_eq!(local, [(1, 2)]);
        let mut bypass = faces.to_vec();
        bypass.push([0, 1, 5]);
        assert!(cuts(&bypass, &adj)
            .unwrap()
            .iter()
            .all(|c| c.edge != (2, 3)));
        assert!(cuts(&[faces[0], faces[3]], &adj).is_err());
    }

    #[test]
    fn no_eviction_or_left_right_bias_at_three_sites() {
        let edge = |i| Cut {
            edge: (i, i + 1),
            orphaned: BTreeSet::from([(0, 1)]),
            side: BTreeSet::from([1]),
        };
        let cuts = [edge(3), edge(4)];
        let mut path = vec![(0, 1), (2, 3)];
        supplement(&mut path, &cuts, 1, 2);
        assert_eq!(path, [(0, 1), (2, 3)]);
        path.pop();
        supplement(&mut path, &cuts, 2, 1);
        assert_eq!(path, [(0, 1), (3, 4), (4, 5)]);
        supplement(&mut path, &[edge(6)], 1, 2);
        assert_eq!(path, [(0, 1), (3, 4), (4, 5)]);
    }
}
