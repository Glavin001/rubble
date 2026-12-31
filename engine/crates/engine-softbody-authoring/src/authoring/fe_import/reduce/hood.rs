//! Experimental load paths for the shaped centre of a hood. Long lateral
//! ties spanning the crown work like bowstrings. They pull the two shoulders
//! together while holding the rear centre high, bypassing the sheet between
//! them. Keep the ties for stability, but allow the local triangles to take
//! the membrane load. Uses the existing section-derived yields and Y3's
//! brace allowance. The additional web trial aligns one
//! centre sample on a transverse sheet row, keeping assigned yields.
//!
//! This is a reduction hypothesis, not a measured bending or failure law.
//! The tie transfer preserves the sum of yield times rest length. This
//! does not imply unchanged work under arbitrary multiaxial deformation.
//! The optional web placement then changes the affected rest lengths.
pub(super) mod corner;
mod web;

use super::super::{
    classify::Kind,
    coarse::{BeamKind, BeamRole},
    draft::{DBeam, Draft},
    strength::BRACE_SHARE,
};
use std::collections::BTreeSet;

fn pair(a: usize, b: usize) -> (usize, usize) {
    (a.min(b), a.max(b))
}

/// For equal small increments of plastic strain, a tie yielding at F
/// dissipates work proportional to F times its rest length. Keep Y3's brace
/// share on the tie and split the rest evenly between the two ends. At
/// either end allocate edge force in proportion to its direction cosine,
/// so sum(delta_yield_i * length_i) = (removed yield * tie length) / 2.
/// Ignore backward edges. Skip the whole tie for a poorly aligned fan.
fn fan(d: &Draft, edges: &[usize], start: usize, end: usize) -> Option<Vec<(usize, f64)>> {
    let axis = (d.p(end) - d.p(start)).normalize();
    let mut aligned = Vec::new();
    let mut norm = 0.;
    let mut span = 0.;
    for &i in edges {
        let b = &d.beams[i];
        let other = if b.a == start {
            b.b
        } else if b.b == start {
            b.a
        } else {
            continue;
        };
        let c = (d.p(other) - d.p(start)).normalize().dot(axis);
        if c > 0. {
            norm += c * c;
            span += c * d.len(start, other);
            aligned.push((i, c));
        }
    }
    // At least the projection of one edge within 45 degrees of the axis.
    if norm < 0.5 {
        return None;
    }
    for (_, w) in &mut aligned {
        *w *= d.len(start, end) / (2. * span);
    }
    Some(aligned)
}

fn sheet(d: &Draft, b: &DBeam) -> bool {
    b.kind == BeamKind::Normal
        && matches!(b.role, BeamRole::Panel | BeamRole::Brace)
        && b.break_group.is_none()
        && b.break_n.is_none()
        && b.yield_n.is_some_and(|y| y.is_finite() && y > 0.)
        && [b.a, b.b]
            .iter()
            .all(|&n| d.nodes[n].group == b.group && d.nodes[n].contact)
}

// A tie across the rear hem can skip a node on the folded edge beside
// the windshield. Only consider transverse chords with one end on the
// centreline, across two successive boundary edges in the rear half.
fn bypasses_hem(d: &Draft, b: &DBeam, rim: &BTreeSet<(usize, usize)>, mid_z: f64) -> bool {
    let a = d.p(b.a);
    let c = d.p(b.b);
    (a.x == 0. || c.x == 0.)
        && a.z.max(c.z) < mid_z
        && (a.x - c.x).abs() > (a.z - c.z).abs()
        && rim.iter().any(|&(i, j)| {
            let m = if i == b.a {
                j
            } else if j == b.a {
                i
            } else {
                return false;
            };
            d.p(m).z < mid_z && rim.contains(&pair(m, b.b))
        })
}

fn route(d: &mut Draft, hem: bool) -> usize {
    let mut count = 0;
    for g in 0..d.groups.len() {
        if d.groups[g].kind != Kind::Hood {
            continue;
        }
        let mut surface = BTreeSet::new();
        let mut shared = BTreeSet::new();
        let (mut min_z, mut max_z) = (f64::INFINITY, f64::NEG_INFINITY);
        for t in d.tris.iter().filter(|t| t.group == g) {
            let [a, b, c] = t.n;
            for e in [pair(a, b), pair(b, c), pair(c, a)] {
                if !surface.insert(e) {
                    shared.insert(e);
                }
                min_z = min_z.min(d.p(e.0).z).min(d.p(e.1).z);
                max_z = max_z.max(d.p(e.0).z).max(d.p(e.1).z);
            }
        }
        let rim = surface.difference(&shared).copied().collect();
        let mut edges = Vec::new();
        let mut ties = Vec::new();
        for (i, b) in d.beams.iter().enumerate() {
            if b.group != g || !sheet(d, b) {
                continue;
            }
            if surface.contains(&pair(b.a, b.b)) {
                edges.push(i);
            } else if d.p(b.a).x * d.p(b.b).x < 0. {
                // Strict crossing only. A link terminating on the crown
                // already permits rotation about its centre node.
                ties.push((i, 1.));
            } else if hem && bypasses_hem(d, b, &rim, (min_z + max_z) * 0.5) {
                // The folded return and the face sheet provide parallel paths.
                // Retain the direct return and route the face share locally.
                // Equal shares are a hypothesis pending section measurements.
                ties.push((i, 0.5));
            }
        }
        for (i, share) in ties {
            let b = &d.beams[i];
            let Some(left) = fan(d, &edges, b.a, b.b) else {
                continue;
            };
            let Some(right) = fan(d, &edges, b.b, b.a) else {
                continue;
            };
            let y = b.yield_n.unwrap();
            d.beams[i].yield_n = Some(y * ((1. - share) + share * BRACE_SHARE));
            for (j, w) in left.into_iter().chain(right) {
                *d.beams[j].yield_n.as_mut().unwrap() += (1. - BRACE_SHARE) * y * w * share;
            }
            count += 1;
        }
    }
    if count > 0 {
        // Panels added since the general symmetry pass have independent yields.
        // Reaveraging those here would change fenders and lamps with the hood.
        super::super::symmetry::yields_where(d, |d, b| {
            d.groups[b.group].kind == Kind::Hood && sheet(d, b)
        });
    }
    count
}

pub(super) fn apply(d: &mut Draft, material: &mut Vec<(String, [f64; 3])>) -> Option<String> {
    if !super::switch("FE_HOOD_BUCKLE", false) {
        return None;
    }
    let hem = super::switch("FE_HOOD_HEM", false);
    let count = route(d, hem);
    if count == 0 {
        return None;
    }
    let paths = if hem { "crown and hem" } else { "cross-centre" };
    let mut note =
        format!("hood: {count} {paths} ties share their yield with the local sheet edges");
    if super::switch("FE_HOOD_WEB", false) {
        for (i, before) in web::align(d) {
            let name = &d.nodes[i].name;
            material.push((name.clone(), before.to_array()));
            note.push_str(&format!(
                ", transverse web aligned {name} from {:?} to {:?} retaining material paths",
                before.to_array(),
                d.p(i).to_array()
            ));
        }
    }
    Some(note)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::authoring::fe_import::draft::{DGroup, DTri};
    use glam::DVec3;

    fn diamond() -> Draft {
        let mut d = Draft::default();
        d.groups.push(DGroup {
            name: "hood".into(),
            kind: Kind::Hood,
            zone: engine_vehiclegen::crash::Zone::FrontUpper,
            mirror: None,
            prefix: String::new(),
        });
        let a = d.node(0, "left".into(), DVec3::new(-0.5, 1., 0.), true);
        let b = d.node(0, "right".into(), DVec3::new(0.5, 1., 0.), true);
        let c = d.node(0, "front".into(), DVec3::new(0., 1.1, 0.4), true);
        let e = d.node(0, "rear".into(), DVec3::new(0., 1.1, -0.4), true);
        for n in [[a, c, e], [b, e, c]] {
            d.tris.push(DTri {
                n,
                group: 0,
                inner: false,
                break_group: None,
            });
        }
        for (i, j) in [(a, c), (a, e), (b, c), (b, e), (c, e), (a, b)] {
            assert!(d.plain(i, j, 0, BeamRole::Panel, Some(100.)));
        }
        d
    }

    #[test]
    fn both_shoulders_gain_local_support_at_constant_equal_strain_work() {
        let mut d = diamond();
        let work = |d: &Draft| {
            d.beams
                .iter()
                .map(|b| d.len(b.a, b.b) * b.yield_n.unwrap())
                .sum::<f64>()
        };
        let before = work(&d);
        assert_eq!(route(&mut d, false), 1);
        assert_eq!(d.beams.len(), 6);
        assert_eq!(d.beams[5].yield_n, Some(100. * BRACE_SHARE));
        assert_eq!(d.beams[4].yield_n, Some(100.));
        for beam in &d.beams[..4] {
            assert!(beam.yield_n.unwrap() > 100.);
            assert_eq!(beam.yield_n, d.beams[0].yield_n);
        }
        assert!((work(&d) - before).abs() < 1e-9);
    }

    #[test]
    fn balancing_the_hood_preserves_other_panels_and_hardware() {
        let mut d = diamond();
        // Two unequal mirror-image beams on an independent panel, then a
        // mirror-image pair attaching that panel to the hood.
        d.groups.push(DGroup {
            name: "other".into(),
            kind: Kind::Body,
            zone: engine_vehiclegen::crash::Zone::FrontUpper,
            mirror: None,
            prefix: String::new(),
        });
        let left = d.node(1, "l".into(), DVec3::new(-0.8, 1., 0.), true);
        let right = d.node(1, "r".into(), DVec3::new(0.8, 1., 0.), true);
        let mid = d.node(1, "m".into(), DVec3::new(0., 0.9, 0.), true);
        for (group, a, b, y) in [
            (1, left, mid, 20.),
            (1, right, mid, 30.),
            (0, 0, left, 40.),
            (0, 1, right, 50.),
        ] {
            assert!(d.plain(a, b, group, BeamRole::Panel, Some(y)));
        }
        d.beams[0].yield_n = Some(110.);
        assert_eq!(route(&mut d, false), 1);
        assert_eq!(d.beams[0].yield_n, d.beams[2].yield_n);
        for (b, y) in d.beams[6..].iter().zip([20., 30., 40., 50.]) {
            assert_eq!(b.yield_n, Some(y));
        }
    }

    fn hem_strip() -> Draft {
        let mut d = Draft::default();
        d.groups.push(DGroup {
            name: "hood".into(),
            kind: Kind::Hood,
            zone: engine_vehiclegen::crash::Zone::FrontUpper,
            mirror: None,
            prefix: String::new(),
        });
        let a = d.node(0, "corner".into(), DVec3::new(0.6, 1., -0.4), true);
        let b = d.node(0, "hinge".into(), DVec3::new(0.3, 1.1, -0.45), true);
        let c = d.node(0, "centre".into(), DVec3::new(0., 1., -0.5), true);
        let e = d.node(0, "front".into(), DVec3::new(0.3, 1., 0.5), true);
        for n in [[a, b, e], [b, c, e]] {
            d.tris.push(DTri {
                n,
                group: 0,
                inner: false,
                break_group: None,
            });
        }
        for (i, j) in [(a, b), (b, c), (b, e), (a, e), (c, e), (a, c)] {
            assert!(d.plain(i, j, 0, BeamRole::Panel, Some(100.)));
        }
        d
    }

    #[test]
    fn rear_hem_keeps_one_direct_path_at_constant_equal_strain_work() {
        let mut d = hem_strip();
        let work = |d: &Draft| {
            d.beams
                .iter()
                .map(|b| d.len(b.a, b.b) * b.yield_n.unwrap())
                .sum::<f64>()
        };
        let before = work(&d);
        assert_eq!(route(&mut d, false), 0);
        assert_eq!(route(&mut d, true), 1);
        assert_eq!(d.beams[5].yield_n, Some(50. * (1. + BRACE_SHARE)));
        assert!(d.beams[..2].iter().all(|b| b.yield_n.unwrap() > 100.));
        assert!((work(&d) - before).abs() < 1e-9);
    }

    #[test]
    fn hem_routing_requires_two_boundary_edges_at_the_rear() {
        for change in [
            |d: &mut Draft| d.move_node(1, DVec3::new(0.3, 1.1, 0.1)),
            |d: &mut Draft| d.move_node(2, DVec3::new(0.1, 1., -0.5)),
            |d: &mut Draft| d.move_node(0, DVec3::new(0.2, 1., -0.1)),
            |d: &mut Draft| {
                d.tris.pop();
            },
            |d: &mut Draft| d.beams[5].break_group = Some("latch".into()),
        ] {
            let mut d = hem_strip();
            change(&mut d);
            assert_eq!(route(&mut d, true), 0);
            assert!(d.beams.iter().all(|b| b.yield_n == Some(100.)));
        }
    }

    #[test]
    fn ignore_other_panels_breakable_hardware_and_incomplete_paths() {
        let exceptions: [fn(&mut Draft); 6] = [
            |d| d.groups[0].kind = Kind::Body,
            |d| d.beams[5].break_n = Some(200.),
            |d| d.beams[5].break_group = Some("latch".into()),
            |d| d.nodes[0].contact = false,
            |d| {
                d.tris.pop();
            },
            |d| d.tris[0].n = [0, 1, 2],
        ];
        for change in exceptions {
            let mut d = diamond();
            change(&mut d);
            assert_eq!(route(&mut d, false), 0);
            assert!(d.beams.iter().all(|b| b.yield_n == Some(100.)));
        }
    }
}
