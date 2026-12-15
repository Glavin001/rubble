//! Align a hood's centre sample with a transverse pair of shoulders. On
//! the midsize the inner stamping has a cross-web near midspan. Staggering
//! the centre and shoulders forces a bend there to stretch the diagonals.
//! Keep the material and attachment forces, let the triangles rotate about
//! a common row, and interpolate the centre's height on its own crown.
//!
//! The row is inferred from the reduced sheet topology. This experiment
//! does not identify a particular stamping from the source geometry.
use super::{BeamKind, BeamRole, Draft, Kind};
use crate::authoring::fe_import::draft::{round, MIN_BEAM};
use glam::DVec3;

/// Only adjust a free sheet node. A push-only bearing may follow the
/// sheet. Do not move a fastener, an authored stop gap, or an edge node.
fn allowed(d: &Draft, i: usize, p: DVec3) -> bool {
    let g = d.nodes[i].group;
    if d.of(g)
        .iter()
        .any(|&j| i != j && d.p(j).distance(p) < MIN_BEAM)
    {
        return false;
    }
    for (k, b) in d
        .beams
        .iter()
        .enumerate()
        .filter(|(_, b)| b.a == i || b.b == i)
    {
        let j = if b.a == i { b.b } else { b.a };
        let sheet = b.kind == BeamKind::Normal
            && d.nodes[j].group == g
            && matches!(b.role, BeamRole::Panel | BeamRole::Brace);
        if !(sheet || b.kind == BeamKind::Support)
            || b.break_group.is_some()
            || b.break_n.is_some()
            || d.precomp.contains_key(&k)
            || p.distance(d.p(j)) < MIN_BEAM
        {
            return false;
        }
    }
    let mut edges = std::collections::BTreeMap::new();
    for t in d.tris.iter().filter(|t| t.n.contains(&i)) {
        if t.group != g || t.inner || t.break_group.is_some() {
            return false;
        }
        let [a, b, c] = t.n;
        let (u, v) = if a == i {
            (b, c)
        } else if b == i {
            (c, a)
        } else {
            (a, b)
        };
        for j in [u, v] {
            *edges.entry(j).or_insert(0) += 1;
        }
        let normal = |p: DVec3| (d.p(u) - p).cross(d.p(v) - p);
        if normal(d.p(i)).dot(normal(p)) <= 0. {
            return false;
        }
    }
    edges.values().all(|&n| n == 2)
}

/// Two triangles sharing an axial edge must have mirror shoulders on
/// either side. Snap only the nearer endpoint, staying in that half of
/// the interval. The next axial neighbour on its far side gives a third
/// sample for a quadratic estimate of crown height.
fn candidate(d: &Draft, i: usize, j: usize, shoulder: usize) -> Option<DVec3> {
    let (a, b, s) = (d.p(i), d.p(j), d.p(shoulder));
    if a.x != 0. || b.x != 0. || s.x <= 0. || a.z == b.z {
        return None;
    }
    let fraction = (s.z - a.z) / (b.z - a.z);
    if fraction <= 0. || fraction >= 0.5 {
        return None;
    }
    let mirror = d.mirror(shoulder)?;
    let g = d.nodes[i].group;
    if d.nodes[mirror].group != g || !d.nodes[mirror].contact {
        return None;
    }
    if !d
        .tris
        .iter()
        .any(|t| t.group == g && t.n.contains(&i) && t.n.contains(&j) && t.n.contains(&mirror))
    {
        return None;
    }
    let c = d
        .tris
        .iter()
        .filter(|t| t.group == g && t.n.contains(&i))
        .flat_map(|t| t.n)
        .map(|k| d.p(k))
        .filter(|c| c.x == 0. && (c.z - a.z) * (b.z - a.z) < 0.)
        .min_by(|c, e| (c.z - a.z).abs().total_cmp(&(e.z - a.z).abs()))?;
    let y = |u: DVec3, v: DVec3, w: DVec3| {
        u.y * (s.z - v.z) * (s.z - w.z) / ((u.z - v.z) * (u.z - w.z))
    };
    let p = round(DVec3::new(0., y(a, b, c) + y(b, c, a) + y(c, a, b), s.z));
    // Avoid introducing a new extremum or departing from the sheet by
    // more than the N6 surface tolerance.
    let linear = a.y + (b.y - a.y) * fraction;
    if !(a.y.min(b.y)..=a.y.max(b.y)).contains(&p.y) || (p.y - linear).abs() > 0.02 {
        return None;
    }
    allowed(d, i, p).then_some(p)
}

pub(super) fn align(d: &mut Draft) -> Vec<(usize, DVec3)> {
    let mut moves = Vec::new();
    for g in 0..d.groups.len() {
        if d.groups[g].kind != Kind::Hood {
            continue;
        }
        let mut rows = Vec::new();
        for t in d.tris.iter().filter(|t| t.group == g && !t.inner) {
            if !t
                .n
                .iter()
                .all(|&k| d.nodes[k].group == g && d.nodes[k].contact)
            {
                continue;
            }
            let [a, b, c] = t.n;
            for (i, j, s) in [(a, b, c), (b, c, a), (c, a, b)] {
                for (i, j) in [(i, j), (j, i)] {
                    if let Some(p) = candidate(d, i, j, s) {
                        rows.push((i, p));
                    }
                }
            }
        }
        // Multiple plausible rows require a manufacturing hint.
        if let [(i, p)] = rows[..] {
            moves.push((i, d.p(i)));
            d.move_node(i, p);
        }
    }
    moves
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::authoring::fe_import::draft::{DGroup, DTri};

    fn patch() -> Draft {
        let mut d = Draft::default();
        d.groups.push(DGroup {
            name: "hood".into(),
            kind: Kind::Hood,
            zone: engine_vehiclegen::crash::Zone::FrontUpper,
            mirror: None,
            prefix: String::new(),
        });
        // The crown is y = 1 - z²/10. At the shoulder station its height
        // differs from both the shoulder and the interpolated chord.
        for (i, p) in [
            [0., 0.991, 0.3],
            [0., 1., 0.],
            [0., 0.964, 0.6],
            [0.3, 0.97, 0.2],
            [-0.3, 0.97, 0.2],
        ]
        .into_iter()
        .enumerate()
        {
            d.node(0, format!("n{i}"), DVec3::from_array(p), true);
        }
        for n in [[0, 1, 3], [0, 4, 1], [2, 0, 3], [2, 4, 0]] {
            d.tris.push(DTri {
                n,
                group: 0,
                inner: false,
                break_group: None,
            });
        }
        for j in 1..=4 {
            assert!(d.plain(0, j, 0, BeamRole::Panel, Some(600.)));
        }
        d
    }

    #[test]
    fn aligns_the_existing_crown_on_the_transverse_row_once() {
        let mut d = patch();
        d.nodes[0].mass = 1.2;
        let faces: Vec<_> = d.tris.iter().map(|t| t.n).collect();
        let before = d.p(0);
        assert_eq!(align(&mut d), vec![(0, before)]);
        assert_eq!(d.p(0), DVec3::new(0., 0.996, 0.2));
        assert_eq!(d.mirror(0), Some(0));
        assert_eq!(d.nodes[0].mass, 1.2);
        assert_eq!(d.beams.len(), 4);
        assert!(d.beams.iter().all(|b| b.yield_n == Some(600.)));
        assert_eq!(faces, d.tris.iter().map(|t| t.n).collect::<Vec<_>>());
        assert!(align(&mut d).is_empty());
    }

    #[test]
    fn leaves_hardware_edges_and_unsafe_stencils_alone() {
        for change in [
            (|d: &mut Draft| d.groups[0].kind = Kind::Door) as fn(&mut Draft),
            |d| d.nodes[0].contact = false,
            |d| d.beams[0].role = BeamRole::Latch,
            |d| d.beams[0].break_group = Some("seam".into()),
            |d| {
                d.precomp.insert(1, 0.98);
            },
            |d| {
                d.tris.pop();
            },
            |d| d.move_node(4, DVec3::new(-0.3, 0.97, 0.21)),
            // The new axial edge would be shorter than MIN_BEAM.
            |d| d.move_node(1, DVec3::new(0., 1., 0.1)),
            // Don't extrapolate a crown over a sharp bend.
            |d| d.move_node(2, DVec3::new(0., 0.7, 0.6)),
        ] {
            let mut d = patch();
            change(&mut d);
            assert!(align(&mut d).is_empty());
            assert_eq!(d.p(0), DVec3::new(0., 0.991, 0.3));
        }
    }
}
