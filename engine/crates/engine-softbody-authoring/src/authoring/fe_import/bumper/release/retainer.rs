//! Sensitivity trial for a thin retainer around the wheel opening.
//! A single axial tie can swing without loading the joint. A second
//! direction, sharing its strength, can carry transverse load as well.
//! Do not close a triangle through another detachable component.
use super::{BeamKind, BeamRole, CoarseCar, Draft, COVER, REACH};
use crate::authoring::fe_import::{draft::MIN_BEAM, fit};
use glam::DVec3;

// Two equally loaded edges, one failure group. Neither summed elastic
// stiffness nor total tab rating increases even if both become parallel.
fn edge(
    k: f64,
    y: f64,
    ultimate: f64,
    travel: f64,
    length: f64,
) -> Result<(f64, f64, f64, f64), String> {
    if [k, y, ultimate, travel, length]
        .iter()
        .any(|x| !x.is_finite() || *x <= 0.)
        || y >= ultimate
    {
        return Err("Invalid tab spring, travel or yield interval".into());
    }
    Ok((0.5 * k, 0.5 * y, 0.5 * ultimate, travel / length))
}

fn pick(d: &Draft, tab: usize, seat: usize, at: DVec3) -> Option<usize> {
    let unit = |id| (d.p(id) - d.p(tab)).normalize();
    let axis = unit(seat);
    d.beams
        .iter()
        .filter(|b| b.kind == BeamKind::Normal && b.break_n.is_none() && b.break_group.is_none())
        .filter_map(|b| {
            if b.a == seat {
                Some(b.b)
            } else if b.b == seat {
                Some(b.a)
            } else {
                None
            }
        })
        .filter(|&i| {
            d.nodes[i].group == d.nodes[seat].group
                && !d.rigid.contains(&i)
                && !d.has(tab, i)
                && d.len(i, seat) <= 2. * MIN_BEAM
                && d.p(i).distance(at) <= 2. * REACH
                && (MIN_BEAM..=2. * REACH).contains(&d.len(i, tab))
        })
        .map(|i| (i, axis.cross(unit(i)).length_squared()))
        .filter(|(_, sin2)| *sin2 > 1e-6)
        .max_by(|(i, x), (j, y)| {
            x.total_cmp(y)
                .then_with(|| d.len(tab, *j).total_cmp(&d.len(tab, *i)))
                .then(j.cmp(i))
        })
        .map(|(i, _)| i)
}

pub(super) fn apply(
    d: &mut Draft,
    car: &mut CoarseCar,
    sites: &[super::Site],
) -> Result<(), String> {
    let width = d
        .nodes
        .iter()
        .filter(|n| d.groups[n.group].name == COVER)
        .map(|n| n.pos.x.abs())
        .fold(0., f64::max);
    let fit = fit::fit(car);
    let mut counts = [0; 2];
    for i in 0..d.beams.len() {
        let b = &d.beams[i];
        let parent = &mut car.beams[i];
        if b.role != BeamRole::Mount
            || !parent.break_at_expansion
            || !parent.part.starts_with("headlamp_")
        {
            continue;
        }
        let (seat, tab) = (b.a, b.b);
        if d.groups[d.nodes[tab].group].name != COVER || d.p(tab).x.abs() < width - REACH {
            continue;
        }
        let site = sites
            .iter()
            .find(|s| {
                Some(&s.name) == parent.break_group.as_ref()
                    && s.g == d.nodes[seat].group
                    && s.to == d.nodes[tab].group
            })
            .ok_or("No matching lamp bond")?;
        let at = DVec3::from_array(site.at);
        let anchor = pick(d, tab, seat, at).ok_or_else(|| {
            format!(
                "{}: no independent local retainer support",
                d.nodes[tab].name
            )
        })?;
        let (Some(y), Some(f), Some(t)) = (
            parent.yield_n,
            parent.break_n,
            parent.deform_limit_expansion,
        ) else {
            return Err("Incomplete retainer".into());
        };
        if parent.break_group.is_none()
            || parent.kind != BeamKind::Normal
            || parent.sheet_sites.is_some()
        {
            return Err("Expected an independent normal tab".into());
        }
        let k = f64::from(fit.rig.car.beams[i].k);
        let (ek, ey, ef, et) = edge(k, y, f, t * d.len(tab, seat), d.len(tab, anchor))?;
        parent.k = Some(ek);
        parent.yield_n = Some(ey);
        parent.break_n = Some(ef);
        let src = &mut d.beams[i];
        src.k = parent.k;
        src.yield_n = parent.yield_n;
        src.break_n = parent.break_n;
        let mut link = src.clone();
        link.a = anchor;
        let mut brace = parent.clone();
        brace.a = d.nodes[anchor].name.clone();
        brace.deform_limit_expansion = Some(et);
        if !d.beam(link) {
            return Err("Duplicated retainer edge".into());
        }
        counts[usize::from(d.p(tab).x < 0.)] += 1;
        car.beams.push(brace);
    }
    if counts != [2, 2] {
        return Err(format!("Expected two lamp edges per arch, got {counts:?}"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn split_respects_strength_and_elastic_budget() {
        for length in [0.12, 0.20, 0.30] {
            let (k, y, f, t) = edge(100000., 1800., 3600., 0.02, length).unwrap();
            assert_eq!((2. * k, 2. * y, 2. * f), (100000., 1800., 3600.));
            assert!((t * length - 0.02).abs() < 1e-10);
        }
        assert!(edge(100000., 1800., 3600., f64::NAN, 0.2).is_err());
    }
    #[test]
    fn reject_a_collinear_arm_and_a_neighbour_on_another_component() {
        let mut d = Draft::default();
        let tab = d.node(0, "tab".into(), DVec3::ZERO, true);
        let seat = d.node(1, "seat".into(), DVec3::X * 0.2, true);
        for (g, p) in [(1, DVec3::X * 0.34), (2, DVec3::new(0.2, 0.15, 0.))] {
            let i = d.node(g, format!("arm{g}"), p, true);
            assert!(d.plain(seat, i, 1, BeamRole::Structure, None));
        }
        assert_eq!(pick(&d, tab, seat, DVec3::ZERO), None);
        let valid = d.node(1, "ok".into(), DVec3::new(0.2, 0., 0.15), true);
        assert!(d.plain(seat, valid, 1, BeamRole::Structure, None));
        assert_eq!(pick(&d, tab, seat, DVec3::ZERO), Some(valid));
        assert_eq!(pick(&d, tab, seat, -DVec3::X), None);
    }
}
