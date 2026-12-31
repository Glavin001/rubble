//! The sampling pass still includes removable panels when placing the
//! permanent frame. A point carried only by such a panel must not remain
//! welded to the car after the panel acquires its own independent support.
use super::{Classification, DVec3, Draft, Group, Kind, Summary};
use crate::authoring::fe_import::{
    draft::{round, MIN_BEAM},
    summary::Grid,
};

use crate::authoring::{
    fe_import::{bumper::clips::divisors, coarse::CoarseCar},
    lint::HARDWARE_REACH,
};
use std::collections::BTreeMap;

const NEAR: f64 = 0.02; // N6

/// In a fitted car the decorative skin may be farther than the hardware
/// reach from the nearest steel. Choose frame samples from the steel in
/// the first place. Keep the full source, masses, hosts and join locations
/// for assembly. Only the geometry presented to placement changes.
pub(crate) fn frame_groups(groups: &[Group], detached: impl Fn(usize) -> bool) -> Vec<Group> {
    let mut frame = groups.to_vec();
    for group in frame.iter_mut().filter(|g| g.kind == Kind::Body) {
        group.parts.retain(|&pi| !detached(pi));
        group.joined.retain(|&pi| !detached(pi));
    }
    frame
}

fn outboard_bolt(
    lamp: i64,
    joins: &[super::super::summary::Join],
    on_frame: impl Fn(i64) -> bool,
) -> Option<DVec3> {
    joins
        .iter()
        .filter(|j| {
            j.kind == "rigid_body"
                && ((j.a == lamp && on_frame(j.b)) || (j.b == lamp && on_frame(j.a)))
        })
        .flat_map(|j| j.points_m.iter().copied().map(DVec3::from_array))
        .max_by(|a, b| a.x.abs().total_cmp(&b.x.abs()))
}

/// A housing extends along its rail. Preserve its real outboard bolt
/// position in the first draw of the frame, before a fender receiver
/// (which no longer belongs to the frame) can take a nearby sample.
pub(crate) fn lamp_seeds(
    s: &Summary,
    cls: &Classification,
    names: &[String],
    seeds: &mut [Vec<DVec3>],
    tags: &mut [Vec<String>],
) {
    for (g, group) in cls
        .groups
        .iter()
        .enumerate()
        .filter(|(_, g)| g.kind == Kind::Body)
    {
        for p in &s.model.parts {
            if !p.name.starts_with("headlamp_") || !names.contains(&p.name) {
                continue;
            }
            let on_frame = |id| {
                s.part_index
                    .get(&id)
                    .is_some_and(|pi| group.parts.contains(pi) && !group.joined.contains(pi))
            };
            if let Some(bolt) = outboard_bolt(p.id, &s.model.joins, on_frame) {
                seeds[g].insert(0, bolt);
                tags[g].insert(0, format!("mount {}", p.name));
            }
        }
    }
}

pub(crate) fn refit(
    s: &Summary,
    cls: &Classification,
    names: &[String],
    d: &mut Draft,
) -> Result<Vec<String>, String> {
    // Diagnostic ablation. Keep the cowl samples unchanged while isolating
    // the effects of reseating body samples at source cover attachment sites.
    // A partial refit must never claim to validate the complete frame.
    let cover_only = std::env::var("FE_FRAME_COVER_ONLY").as_deref() == Ok("1");
    let mut notes = Vec::new();
    for (g, group) in cls
        .groups
        .iter()
        .enumerate()
        .filter(|(_, q)| q.kind == Kind::Body)
    {
        let (panel, structure): (Vec<_>, Vec<_>) = group
            .parts
            .iter()
            .copied()
            .partition(|&pi| names.contains(&s.model.parts[pi].name));
        if panel.is_empty() {
            continue;
        }
        let grid = |parts: Vec<usize>| {
            Grid::new(
                parts
                    .into_iter()
                    .flat_map(|pi| s.part_nodes(pi))
                    .map(|n| s.pos(n))
                    .collect(),
                0.05,
            )
        };
        let carried = grid(panel);
        let steel = grid(
            structure
                .into_iter()
                .filter(|i| !group.joined.contains(i))
                .collect(),
        );
        let ids = d.of(g);
        if cover_only {
            let sites: Vec<_> = super::super::hardware::frame_sites(s, cls, names)
                .into_iter()
                .filter(|site| {
                    site.from_fe && site.to == g && cls.groups[site.g].name == "bumper_F"
                })
                .map(|site| DVec3::from_array(site.to_at))
                .collect();
            if sites.is_empty() {
                return Err("Cover-only refit needs source front cover receivers".into());
            }
            notes.push("Diagnostic cover-only frame refit. Other panel supports unchecked.".into());
            notes.extend(place_near(d, &ids, &carried, &steel, Some(&sites))?);
        } else {
            notes.extend(place(d, &ids, &carried, &steel)?);
        }
    }
    Ok(notes)
}

fn place(
    d: &mut Draft,
    ids: &[usize],
    carried: &Grid,
    steel: &Grid,
) -> Result<Vec<String>, String> {
    place_near(d, ids, carried, steel, None)
}

fn place_near(
    d: &mut Draft,
    ids: &[usize],
    carried: &Grid,
    steel: &Grid,
    receivers: Option<&[DVec3]>,
) -> Result<Vec<String>, String> {
    let selected = |p: DVec3| {
        receivers.is_none_or(|sites| {
            sites
                .iter()
                .any(|q| p.distance(*q) <= f64::from(HARDWARE_REACH))
        })
    };
    let mut notes = Vec::new();
    for &i in ids {
        let p = d.p(i);
        if !selected(p)
            || p.x <= 0.
            || carried.nearest(p, NEAR).is_none()
            || steel.nearest(p, NEAR).is_some()
        {
            continue;
        }
        let j = d
            .mirror(i)
            .filter(|&j| ids.contains(&j))
            .ok_or_else(|| format!("Unpaired {}", d.nodes[i].name))?;
        let mirror = |p: DVec3| DVec3::new(-p.x, p.y, p.z);
        let at = steel
            .pts
            .iter()
            .copied()
            .filter(|q| q.x >= MIN_BEAM / 2. && q.distance(p) <= f64::from(HARDWARE_REACH))
            .map(round)
            .filter(|&q| {
                ids.iter().all(|&n| {
                    n == i
                        || n == j
                        || (d.p(n).distance(q) >= MIN_BEAM
                            && d.p(n).distance(mirror(q)) >= MIN_BEAM)
                })
            })
            .filter(|&q| steel.nearest(mirror(q), NEAR).is_some())
            .min_by(|a, b| a.distance_squared(p).total_cmp(&b.distance_squared(p)))
            .ok_or_else(|| {
                format!(
                    "{} has no independent frame support near {p:?}",
                    d.nodes[i].name
                )
            })?;
        notes.push(format!(
            "{} / {} moved from detached panel to frame, {p:?} to {at:?} m on the left.",
            d.nodes[i].name, d.nodes[j].name
        ));
        d.move_node(i, at);
        d.move_node(j, mirror(at));
    }
    for &i in ids {
        if selected(d.p(i))
            && carried.nearest(d.p(i), NEAR).is_some()
            && steel.nearest(d.p(i), NEAR).is_none()
        {
            return Err(format!(
                "{} is supported only by a removable panel",
                d.nodes[i].name
            ));
        }
    }
    Ok(notes)
}

// Fitting the finished arch can turn three well-spread spokes into nearly
// parallel links. Re-evaluate the site's directional allocation on the final
// coordinates. The pre-fit spring ceiling and material rating stay fixed.
pub(crate) fn reshare(
    car: &mut CoarseCar,
    before: &BTreeMap<String, DVec3>,
    notes: &mut Vec<String>,
) -> Result<(), String> {
    let after: BTreeMap<_, _> = car
        .nodes
        .iter()
        .map(|n| (n.name.clone(), DVec3::from_array(n.pos)))
        .collect();
    let mut groups = BTreeMap::<String, Vec<usize>>::new();
    for (i, b) in car.beams.iter().enumerate() {
        if let Some(site) = b
            .break_group
            .as_ref()
            .filter(|name| name.starts_with("fender_") && name.contains("_bolt_"))
        {
            groups.entry(site.clone()).or_default().push(i);
        }
    }
    for (site, ids) in groups {
        let directions = |p: &BTreeMap<String, DVec3>| {
            ids.iter()
                .map(|&i| {
                    let b = &car.beams[i];
                    p[&b.b] - p[&b.a]
                })
                .collect::<Vec<_>>()
        };
        let a = directions(before);
        let b = directions(&after);
        if a == b {
            continue;
        }
        let (f0, k0) = divisors(&a);
        let (f1, k1) = divisors(&b);
        for i in ids {
            let beam = &mut car.beams[i];
            for value in [&mut beam.yield_n, &mut beam.break_n] {
                *value
                    .as_mut()
                    .ok_or_else(|| format!("{site}: missing panel rating"))? *= f0 / f1;
            }
            *beam
                .k
                .as_mut()
                .ok_or_else(|| format!("{site}: missing spring allocation"))? *= k0 / k1;
        }
        notes.push(format!("{site} after arch fit, directional divisors for force {f0:.4} to {f1:.4}, stiffness {k0:.4} to {k1:.4}"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_placement_excludes_only_the_detachable_panels_from_the_body() {
        let body = Group {
            name: "body".into(),
            kind: Kind::Body,
            parts: vec![0, 1, 2, 3],
            joined: vec![1, 3],
            mass_kg: 36.,
            cg: DVec3::ZERO,
            lo: -DVec3::ONE,
            hi: DVec3::ONE,
            mirror: None,
        };
        let cover = Group {
            name: "bumper_F".into(),
            kind: Kind::Bumper,
            parts: vec![4],
            joined: Vec::new(),
            ..body.clone()
        };
        let original = [body, cover];
        let placed = frame_groups(&original, |p| matches!(p, 1 | 4));
        assert_eq!(placed[0].parts, [0, 2, 3]);
        assert_eq!(placed[0].joined, [3]);
        assert_eq!(placed[0].mass_kg, original[0].mass_kg);
        assert_eq!(placed[1].parts, original[1].parts);
        assert_eq!(original[0].parts, [0, 1, 2, 3]);
        assert_eq!(original[0].joined, [1, 3]);
    }

    #[test]
    fn lamp_pickup_is_the_outermost_real_bolt_into_permanent_structure() {
        use super::super::super::summary::Join;
        let bolt = |a, b, x| Join {
            a,
            b,
            kind: "rigid_body".into(),
            count: 1,
            points_m: vec![[x, 0., 0.]],
            joint: None,
        };
        let joins = [
            bolt(0, 1, -0.55),
            bolt(1, 0, -0.63),
            bolt(0, 2, -0.92),
            Join {
                kind: "tied_contact".into(),
                ..bolt(0, 1, -0.95)
            },
        ];
        assert_eq!(
            outboard_bolt(0, &joins, |id| id == 1),
            Some(-0.63 * DVec3::X)
        );
        assert_eq!(outboard_bolt(0, &joins, |_| false), None);
    }

    fn pair() -> (Draft, Grid) {
        let mut d = Draft::default();
        d.node(0, "left".into(), DVec3::X, true);
        d.node(0, "right".into(), -DVec3::X, true);
        (d, grid(1.))
    }

    fn grid(x: f64) -> Grid {
        Grid::new(vec![DVec3::X * x, -DVec3::X * x], 0.05)
    }

    #[test]
    fn relocate_only_panel_owned_pairs_and_preserve_contact() {
        let (mut d, skin) = pair();
        assert!(place(&mut d, &[0, 1], &skin, &grid(0.99))
            .unwrap()
            .is_empty());
        assert_eq!(d.p(0), DVec3::X);
        assert_eq!(place(&mut d, &[0, 1], &skin, &grid(0.90)).unwrap().len(), 1);
        assert!(d.p(0).distance(DVec3::X * 0.90) < 1e-6);
        assert_eq!(d.mirror(0), Some(1));
        assert!(d.nodes.iter().all(|n| n.contact));
    }

    #[test]
    fn receiver_control_keeps_unselected_members_in_spacing_check() {
        let (mut d, skin) = pair();
        let remote = [DVec3::Y];
        assert!(
            place_near(&mut d, &[0, 1], &skin, &grid(0.9), Some(&remote))
                .unwrap()
                .is_empty()
        );
        assert_eq!(d.p(0), DVec3::X);
        d.node(0, "adjacent".into(), DVec3::X * 0.8, true);
        let local = [DVec3::X, -DVec3::X];
        assert!(place_near(&mut d, &[0, 1, 2], &skin, &grid(0.89), Some(&local)).is_err());
        assert_eq!(
            place_near(&mut d, &[0, 1, 2], &skin, &grid(0.93), Some(&local))
                .unwrap()
                .len(),
            1
        );
    }

    #[test]
    fn refuse_one_sided_support_and_short_members() {
        let (mut d, skin) = pair();
        for x in [0.91, -0.91] {
            let one = Grid::new(vec![DVec3::X * x], 0.05);
            assert!(place(&mut d, &[0, 1], &skin, &one).is_err());
        }
        d.node(0, "near".into(), DVec3::X * 0.8, true);
        assert!(place(&mut d, &[0, 1, 2], &skin, &grid(0.89)).is_err());
        assert!(place(&mut d, &[0, 1, 2], &skin, &grid(0.70)).is_err());
    }

    #[test]
    fn centreline_support_cannot_be_silently_ignored() {
        let mut d = Draft::default();
        d.node(0, "middle".into(), DVec3::ZERO, true);
        assert!(place(&mut d, &[0], &grid(0.), &grid(1.))
            .unwrap_err()
            .contains("middle"));
    }
}
