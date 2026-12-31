//! Experimental post-fit pass for FE_LAMP_SEATS=paired. A single normal
//! spring constrains length only. Minimize its lever arm while keeping
//! one distinct anchor per grip on each side of the interface.
use super::super::{
    coarse::{BeamKind, BeamRole, CoarseCar},
    draft::MIN_BEAM,
    hardware::SiteKind,
    report::Report,
};
use crate::authoring::lint::HARDWARE_REACH;
use glam::DVec3;

// Enumerate all four grips together. Greedy selection can leave a later
// grip without a local anchor. Stable ties follow the rig's node order.
fn choose(lamp: &[DVec3], cover: &[DVec3], seats: &[DVec3]) -> Option<Vec<(usize, usize)>> {
    fn search(
        options: &[Vec<(usize, usize, f64)>],
        used: &mut Vec<(usize, usize)>,
        cost: f64,
        best: &mut (f64, Vec<(usize, usize)>),
    ) {
        let Some((first, rest)) = options.split_first() else {
            *best = (cost, used.clone());
            return;
        };
        for &(a, b, len) in first {
            if cost + len >= best.0 || used.iter().any(|&(i, j)| i == a || j == b) {
                continue;
            }
            used.push((a, b));
            search(rest, used, cost + len, best);
            used.pop();
        }
    }
    if seats.len() != 4 {
        return None;
    }
    let reach = f64::from(HARDWARE_REACH);
    let mut options = Vec::new();
    for &seat in seats {
        let mut arms = Vec::new();
        for (a, &p) in lamp.iter().enumerate() {
            if p.distance(seat) > reach {
                continue;
            }
            for (b, &q) in cover.iter().enumerate() {
                let len = p.distance(q);
                if q.distance(seat) <= reach && (MIN_BEAM..=2. * reach).contains(&len) {
                    arms.push((a, b, len));
                }
            }
        }
        arms.sort_by(|a, b| a.2.total_cmp(&b.2));
        options.push(arms);
    }
    let mut best = (f64::INFINITY, vec![]);
    search(&options, &mut vec![], 0., &mut best);
    best.0.is_finite().then_some(best.1)
}

pub(super) fn apply(car: &mut CoarseCar, report: &mut Report) -> Result<(), String> {
    for name in ["headlamp_l", "headlamp_r"] {
        let sites: Vec<_> = report
            .sites
            .iter()
            .filter(|s| {
                s.kind == SiteKind::Bond
                    && report.groups[s.g].name == name
                    && report.groups[s.to].name == "bumper_F"
            })
            .collect();
        let points: Vec<_> = sites.iter().map(|s| DVec3::from_array(s.at)).collect();
        let nodes = |part: &str| {
            car.nodes
                .iter()
                .filter(|n| n.part == part && n.contact)
                .collect::<Vec<_>>()
        };
        let lamp = nodes(name);
        let cover = nodes("bumper_F");
        let grips = choose(
            &lamp.iter().map(|n| n.pos.into()).collect::<Vec<_>>(),
            &cover.iter().map(|n| n.pos.into()).collect::<Vec<_>>(),
            &points,
        )
        .ok_or_else(|| {
            format!("{name}: no four distinct paired grips within one patch at {points:.3?}")
        })?;
        for (site, (i, j)) in sites.iter().zip(grips) {
            let mut links = car
                .beams
                .iter_mut()
                .filter(|b| b.break_group.as_deref() == Some(site.name.as_str()));
            let beam = links
                .next()
                .ok_or_else(|| format!("{}: missing tab", site.name))?;
            if links.next().is_some()
                || !site.from_fe
                || site.at != site.to_at
                || beam.part != name
                || beam.role != BeamRole::Mount
                || beam.kind != BeamKind::Normal
                || !beam.break_at_expansion
            {
                return Err(format!("{}: expected one independent lamp tab", site.name));
            }
            // Spring ceilings and material ratings still come from the
            // reduction. Preserve the plastic pull-through travel in metres.
            let old = |id: &str| {
                car.nodes
                    .iter()
                    .find(|n| n.name == id)
                    .map(|n| DVec3::from_array(n.pos))
                    .ok_or("unknown lamp grip")
            };
            let travel = beam
                .deform_limit_expansion
                .ok_or("lamp tab without travel")?
                * old(&beam.a)?.distance(old(&beam.b)?);
            let span = DVec3::from_array(lamp[i].pos).distance(cover[j].pos.into());
            if !(travel.is_finite() && travel > 0.) {
                return Err(format!("{}: invalid tab travel", site.name));
            }
            beam.a = lamp[i].name.clone();
            beam.b = cover[j].name.clone();
            beam.deform_limit_expansion = Some(travel / span);
            report.substitutions.push(format!(
                "{} after reduction: {} to {} across {:.1} mm, plastic travel {:.1} mm",
                site.name,
                beam.a,
                beam.b,
                span * 1000.,
                travel * 1000.
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn choose_shortest_feasible_independent_grips() {
        // The first seat's shorter link would steal the second seat's
        // only receiver. A 100 mm link is too short even at a local seat.
        let seats = [0., 0.12, 0.5, 1.].map(|x| DVec3::X * x);
        let lamp = seats.map(|p| p + DVec3::Y * 0.06);
        let cover = [
            DVec3::new(-0.09, -0.06, 0.),
            DVec3::new(0.04, -0.06, 0.),
            DVec3::new(0.5, -0.09, 0.),
            DVec3::new(1., -0.09, 0.),
            DVec3::new(1., -0.04, 0.),
        ];
        assert_eq!(
            choose(&lamp, &cover, &seats),
            Some(vec![(0, 0), (1, 1), (2, 2), (3, 3)])
        );
        assert!(choose(&lamp, &cover[1..], &seats).is_none());
        assert!(choose(&lamp[1..], &cover, &seats).is_none());
        assert!(choose(&lamp, &cover, &seats[1..]).is_none());
    }
}
