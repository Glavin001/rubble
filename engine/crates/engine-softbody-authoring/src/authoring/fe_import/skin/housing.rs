//! A lamp is shorter than the skin mesher's minimum open loop. Give its
//! lens and rear housing a closed collision volume on the lamp's own nodes.
//! The front fascia design aims the lens forward and outboard at 45 degrees.
//! Only the lens-facing side carries exterior air load. Both faces collide.

use super::super::classify::Kind;
use super::super::draft::{DTri, Draft};
use super::super::{skin_checks, skin_hull, skin_mesh};
use glam::DVec3;
use std::collections::BTreeSet;

pub(super) fn housing(d: &Draft, g: usize) -> bool {
    d.groups[g].kind == Kind::Panel && d.groups[g].name.starts_with("headlamp_")
}

/// A closed convex housing has outward winding. An adjacent sheet above
/// its face is exposed, not hidden by the housing. Keep the outer load
/// path, even at a tight seam. Intersection and clearance checks still
/// apply to the complete pair of surfaces.
pub(super) fn in_front(point: DVec3, [a, b, c]: [DVec3; 3]) -> bool {
    let outward = (b - a).cross(c - a).normalize_or_zero();
    (point - a).dot(outward) >= f64::from(crate::authoring::lint::SKIN_CLEARANCE)
}

// The underside of the extended housing rests inside the bumper
// aperture. A face aimed more at the floor than out of the lens
// is a return, even if slightly tilted forward. It still collides.
fn return_face(normal: DVec3, outward: DVec3, span: bool) -> bool {
    normal.dot(outward) <= 0. || (span && -normal.y > normal.dot(outward.normalize()))
}

// A straight wrap from the front of the glass to the rear bolt bosses
// can enclose the radiator support. Use the largest closed envelope of
// housing nodes that clears the actual steel webs fitted later. The rear
// lugs stay contact nodes and keep every beam, bolt and tab.
fn lens_hull(pos: &[DVec3], steel: &[[glam::Vec3; 3]]) -> Vec<[usize; 3]> {
    let Some(first) = pos.first() else {
        return vec![];
    };
    let tips = super::super::panels::lens_tips(first.x.signum());
    clear_hull(pos, steel, &tips)
}

fn clear_hull(pos: &[DVec3], steel: &[[glam::Vec3; 3]], tips: &[DVec3]) -> Vec<[usize; 3]> {
    use super::super::kit_car::contact_skin::clears;
    if !(4..=9).contains(&pos.len()) {
        return vec![];
    }

    let mut best = Vec::new();
    let mut volume = 0.;
    let free: Vec<_> = (0..pos.len())
        .filter(|&i| tips.iter().all(|p| p.distance(pos[i]) > 0.0001))
        .collect();
    if pos.len() - free.len() != tips.len() {
        return vec![];
    }
    for mask in 0..(1 << free.len()) {
        let ids: Vec<_> = (0..pos.len())
            .filter(|k| {
                !free
                    .iter()
                    .enumerate()
                    .any(|(i, j)| k == j && mask & (1 << i) != 0)
            })
            .collect();
        if ids.len() < 4 {
            continue;
        }
        let points: Vec<_> = ids.iter().map(|&i| pos[i]).collect();
        let hull = skin_hull::hull(&points);
        let size: f64 = hull
            .iter()
            .map(|&[a, b, c]| points[a].dot(points[b].cross(points[c])))
            .sum();
        if size <= volume
            || hull.iter().any(|&t| {
                let [a, b, c] = t.map(|i| points[i]);
                skin_mesh::sliver(a, b, c)
                    || steel
                        .iter()
                        .any(|&f| !clears([a, b, c].map(|p| p.as_vec3()), f))
            })
        {
            continue;
        }
        volume = size;
        best = hull.iter().map(|t| t.map(|k| ids[k])).collect();
        if mask == 0 {
            break;
        }
    }
    best
}

// The stock exporter subsequently requires every named node in the web
// list. During draft assembly use all complete triangles available so far.
fn front_webs(d: &Draft) -> Vec<[glam::Vec3; 3]> {
    super::super::kit_car::contact_skin::nose_patches()
        .into_iter()
        .flat_map(|(_, tris)| tris)
        .filter_map(|t| {
            let [Some(a), Some(b), Some(c)] = t.map(|n| {
                d.nodes
                    .iter()
                    .find(|v| v.name == n)
                    .map(|v| v.pos.as_vec3())
            }) else {
                return None;
            };
            Some([a, b, c])
        })
        .collect()
}

pub(super) fn patch(d: &mut Draft, g: usize, out: &BTreeSet<usize>, fitted: bool) {
    patch_with(
        d,
        g,
        out,
        d.lens_span,
        fitted,
        std::env::var("FE_FITTED_COVER").as_deref() == Ok("1"),
    );
}

fn patch_with(
    d: &mut Draft,
    g: usize,
    out: &BTreeSet<usize>,
    span: bool,
    fitted: bool,
    fitted_cover: bool,
) {
    let ids: Vec<_> = d
        .of(g)
        .into_iter()
        .filter(|&i| d.nodes[i].contact && !out.contains(&i))
        .collect();
    let pos: Vec<_> = ids.iter().map(|&i| d.p(i)).collect();
    let Some(corner) = pos.first() else { return };
    let outward = DVec3::new(corner.x.signum(), 0., 1.);
    let hull = if span {
        lens_hull(&pos, &front_webs(d))
    } else if fitted {
        // A rear lug may sit behind the fender or fitted bumper skin.
        // Keep every contact node and fit a closed envelope to the aperture
        // without moving the surrounding sheets or losing a lens tip.
        let adjacent: Vec<_> = d
            .tris
            .iter()
            .filter(|t| {
                d.groups[t.group].name.starts_with("fender_")
                    || (fitted_cover && d.groups[t.group].name == "bumper_F")
            })
            .map(|t| t.n.map(|i| d.p(i).as_vec3()))
            .collect();
        let tips = if fitted_cover && std::env::var("FE_HOUSING_DEPTH").as_deref() == Ok("1") {
            // Include temporarily omitted seam candidates, so removing a
            // lens corner cannot silently replace it with a new extremum.
            let all: Vec<_> = d.of(g).into_iter().map(|i| d.p(i)).collect();
            super::super::panels::fitted_tips(&all, outward.x).expect("nonempty housing")
        } else {
            vec![*pos.iter().max_by(|a, b| a.z.total_cmp(&b.z)).unwrap()]
        };
        clear_hull(&pos, &adjacent, &tips)
    } else {
        skin_hull::hull(&pos)
    };
    for t in hull {
        let [a, b, c] = t.map(|k| pos[k]);
        let normal = (b - a).cross(c - a);
        let inner = return_face(normal, outward, span);
        d.tris.push(DTri {
            inner,
            n: t.map(|k| ids[k]),
            group: g,
            break_group: None,
        });
    }
}

/// The tip of a wraparound light can lie behind the fender. Choosing
/// whichever vertex is farthest from the exposed samples removes the rear
/// of the housing first, eventually leaving no triangles. Test each single
/// omission, keeping the largest closed collision volume that passes the
/// same checks as the whole skin. The nodes themselves remain contacters.
pub(super) fn seam(
    d: &mut Draft,
    named: &[usize],
    out: &BTreeSet<usize>,
    fitted: bool,
) -> Option<usize> {
    let g = named
        .iter()
        .map(|&i| d.nodes[i].group)
        .find(|&g| housing(d, g))?;
    let mut previous = Vec::new();
    d.tris.retain(|t| {
        if t.group != g {
            return true;
        }
        previous.push(DTri {
            n: t.n,
            group: t.group,
            inner: t.inner,
            break_group: t.break_group.clone(),
        });
        false
    });
    let base = d.tris.len();
    let mut best: Option<(f64, usize)> = None;
    for i in d.of(g) {
        if !d.nodes[i].contact || out.contains(&i) {
            continue;
        }
        let mut omit = out.clone();
        omit.insert(i);
        d.tris.truncate(base);
        patch(d, g, &omit, fitted);
        let patch = &d.tris[base..];
        if patch.len() < 4
            || patch.iter().any(|t| {
                let [a, b, c] = t.n.map(|j| d.p(j));
                skin_mesh::sliver(a, b, c)
            })
        {
            continue;
        }
        let volume: f64 = patch
            .iter()
            .map(|t| {
                let [a, b, c] = t.n.map(|j| d.p(j));
                a.dot(b.cross(c))
            })
            .sum();
        if best.is_some_and(|(v, _)| v >= volume) {
            continue;
        }
        if !skin_checks::failures(d)
            .iter()
            .any(|(_, ids)| ids.iter().any(|&j| d.nodes[j].group == g))
        {
            best = Some((volume, i));
        }
    }
    d.tris.truncate(base);
    d.tris.extend(previous);
    best.map(|(_, i)| i)
}

#[cfg(test)]
mod tests {
    use super::super::super::draft::DGroup;
    use super::*;
    use engine_vehiclegen::crash::Zone;

    #[test]
    fn housing_envelope_clears_a_mount_without_losing_corner_contacts() {
        use super::super::super::panels::lens_tips;
        for sign in [1., -1.] {
            let tips = lens_tips(sign);
            let centre = (tips[0] + tips[1] + tips[2]) / 3.;
            let axis = (tips[1] - tips[0]).cross(tips[2] - tips[0]).normalize();
            let mut pts = tips.to_vec();
            pts.extend([centre + axis * 0.12, centre - axis * 0.12]);
            let web = tips.map(|p| (p + axis * 0.06).as_vec3());
            let faces = lens_hull(&pts, &[web]);
            assert_eq!(faces.len(), 4);
            assert!(faces.iter().all(|t| !t.contains(&3)));
            for k in [0, 1, 2, 4] {
                assert!(faces.iter().any(|t| t.contains(&k)));
            }
            assert!(lens_hull(&pts[1..], &[web]).is_empty());
        }
    }

    #[test]
    fn a_wrapped_housing_keeps_its_lens_and_clears_the_fender() {
        let at = |z| DVec3::new(0.5, 0.5, z);
        let points = [
            at(0.3),
            at(0.) + DVec3::X,
            at(0.) - DVec3::X,
            at(0.) + DVec3::Y,
            at(-0.2),
        ];
        let fender = [
            at(-0.1) + DVec3::X * 2.,
            at(-0.1) - DVec3::X * 2.,
            at(-0.1) + DVec3::Y * 2.,
        ]
        .map(|p| p.as_vec3());
        let faces = clear_hull(&points, &[fender], &[points[0]]);
        assert_eq!(faces.len(), 4);
        assert!(faces.iter().any(|f| f.contains(&0)));
        assert!(faces.iter().all(|f| !f.contains(&4)));
        assert!(clear_hull(&points, &[fender], &[points[0], points[4]]).is_empty());
    }

    #[test]
    fn fitted_bumper_aperture_keeps_the_crest_and_closes_ahead_of_the_cover() {
        for sign in [-1., 1.] {
            let mut d = Draft::default();
            for name in ["headlamp_l", "bumper_F"] {
                d.groups.push(DGroup {
                    name: name.into(),
                    kind: Kind::Panel,
                    zone: Zone::FrontUpper,
                    mirror: None,
                    prefix: name.into(),
                });
            }
            let at = |x: f64, y, z| DVec3::new(sign * (0.5 + x), 0.5 + y, z);
            for (i, p) in [
                at(0., 0., 0.25),
                at(0.3, 0., 0.),
                at(-0.25, 0., 0.),
                at(0., 0.25, 0.),
                at(0., 0., -0.2),
            ]
            .into_iter()
            .enumerate()
            {
                d.node(0, format!("lamp{i}"), p, true);
            }
            let cover = [at(-0.4, -0.1, -0.1), at(0.4, -0.1, -0.1), at(0., 0.4, -0.1)];
            let n = cover.map(|p| d.node(1, format!("cover{}", d.nodes.len()), p, true));
            d.tris.push(DTri {
                n,
                group: 1,
                inner: false,
                break_group: None,
            });
            patch_with(&mut d, 0, &BTreeSet::new(), false, true, true);
            assert_eq!(d.tris[0].n, n);
            let hull = &d.tris[1..];
            assert_eq!(hull.len(), 4);
            for i in 0..4 {
                assert!(hull.iter().any(|t| t.n.contains(&i)));
            }
            assert!(d.nodes[4].contact);
            assert!(hull.iter().all(|t| !t.n.contains(&4)));
        }
    }

    #[test]
    fn lower_return_tilts_forward_inside_the_aperture() {
        for sign in [1., -1.] {
            let outward = DVec3::new(sign, 0., 1.);
            let underside = outward * 0.25 - DVec3::Y;
            assert!(!return_face(underside, outward, false));
            assert!(return_face(underside, outward, true));
            assert!(!return_face(outward - DVec3::Y * 0.25, outward, true));
            assert!(return_face(-outward, outward, true));
        }
    }

    #[test]
    fn seam_keeps_only_the_exposed_side_of_a_closed_housing() {
        let mut d = Draft::default();
        for (name, kind) in [("headlamp_l", Kind::Panel), ("hood", Kind::Hood)] {
            d.groups.push(DGroup {
                name: name.into(),
                kind,
                zone: Zone::FrontUpper,
                mirror: None,
                prefix: name.into(),
            });
        }
        // Tetrahedron with its front at z = 1. All three sheet points
        // are within the ordinary 10 mm seam band. One is behind the
        // surface and one is too close to satisfy hard skin clearance.
        for (i, p) in [DVec3::ZERO, DVec3::X, DVec3::Y, -DVec3::Z]
            .into_iter()
            .enumerate()
        {
            d.node(0, format!("lamp{i}"), DVec3::ONE + p * 0.3, true);
        }
        patch_with(&mut d, 0, &BTreeSet::new(), false, false, false);
        assert_eq!(d.tris.len(), 4);
        let sheet = [0.009, -0.009, 0.001].map(|z| {
            d.node(1, format!("h{z}"), DVec3::new(1.1, 1.1, 1. + z), true)
        });
        let omit = super::super::seam_nodes(&d, &[vec![], sheet.to_vec()], &BTreeSet::new());
        assert_eq!(omit, &sheet[1..]);
    }

    #[test]
    fn housing_back_faces_collide_without_exterior_drag() {
        let mut d = Draft::default();
        d.groups.push(DGroup {
            name: "headlamp_l".into(),
            kind: Kind::Panel,
            zone: Zone::FrontUpper,
            mirror: None,
            prefix: "lamp".into(),
        });
        for (i, p) in [DVec3::ZERO, DVec3::X, DVec3::Y, DVec3::Z]
            .into_iter()
            .enumerate()
        {
            d.node(0, format!("lamp{i}"), DVec3::ONE + p * 0.2, true);
        }
        patch_with(&mut d, 0, &BTreeSet::new(), false, false, false);
        assert_eq!(d.tris.len(), 4);
        let desc = skin_checks::desc(&d);
        assert!(desc.triangles.iter().all(|t| t.collision));
        assert!(desc.triangles.iter().any(|t| t.aero[0] > 0.));
        assert!(desc
            .triangles
            .iter()
            .any(|t| t.aero[0] == 0. && t.aero[1] == 0.));
        for face in &d.tris {
            let [a, b, c] = face.n.map(|i| d.p(i));
            assert!((b - a).cross(c - a).dot(a - DVec3::splat(1.05)) > 0.);
        }
    }
}
