//! A three-link pin has two solutions reflected about the triangle of
//! supports. The road midsize's pivot crossed this plane and returned
//! without yielding a single link. Add one independent distance to a
//! neighbour of the actual receiver. Leave rotation about the pin free.
use super::super::{
    coarse::CoarseCar,
    draft::{dir_tensor, spread},
    fit,
};
use super::{BeamKind, BeamRole, DVec3, Draft, Kind, Site, SiteKind, MIN_BEAM};

/// Largest resultant when every link can pull or push up to one unit.
/// The norm is convex in each link force, so an extremum is at a corner.
fn capacity(arms: &[DVec3]) -> f64 {
    (0..1 << arms.len())
        .map(|bits| {
            arms.iter()
                .enumerate()
                .map(|(i, p)| if bits & (1 << i) == 0 { *p } else { -*p })
                .map(DVec3::normalize)
                .sum::<DVec3>()
                .length()
        })
        .fold(0., f64::max)
}

fn pick(d: &Draft, pin: usize, seat: usize, arms: [DVec3; 3]) -> Option<usize> {
    let [a, b, c] = arms;
    let n = (b - a).cross(c - a).normalize_or_zero();
    let offset = a.dot(n);
    let rank = |u| spread(dir_tensor([a, b, c, u].into_iter())).0;
    let original = spread(dir_tensor(arms.into_iter())).0;
    d.beams
        .iter()
        .filter(|b| b.kind == BeamKind::Normal)
        .filter_map(|b| match (b.a == seat, b.b == seat) {
            (true, _) => Some(b.b),
            (_, true) => Some(b.a),
            _ => None,
        })
        .filter(|&i| {
            d.nodes[seat].group == d.nodes[i].group
                && !d.rigid.contains(&i)
                && !d.has(pin, i)
                && (MIN_BEAM..=0.6).contains(&d.len(pin, i))
        })
        .filter_map(|i| {
            let u = d.p(i) - d.p(pin);
            // Bracket the pin across the parallel plane passing through
            // it. A fourth coplanar anchor cannot remove the reflection.
            if offset * u.dot(n) >= 0. {
                return None;
            }
            // Maximise the weakest directional stiffness at fixed total k.
            let score = rank(u);
            (score > original).then_some((i, score))
        })
        .max_by(|a, b| a.1.total_cmp(&b.1).then(b.0.cmp(&a.0)))
        .map(|(i, _)| i)
}

fn brace(d: &mut Draft, site: &Site, fit: &fit::Fitted) -> Result<(), String> {
    let links = d
        .beams
        .iter()
        .enumerate()
        .filter(|(_, b)| b.group == site.g && b.break_group.as_ref() == Some(&site.name))
        .map(|(i, _)| i)
        .collect::<Vec<_>>();
    let ids: [usize; 3] = links.try_into().map_err(|_| {
        format!(
            "{}: expected a single three-link pivot, check FE_HOOD_LOCAL_FOLD",
            site.name
        )
    })?;
    let mut extra = d.beams[ids[0]].clone();
    let pin = extra.a;
    let seat = super::nearest_nodes(d, site.to, DVec3::from_array(site.to_at), 1)
        .into_iter()
        .next()
        .filter(|&i| super::latch::local(DVec3::from_array(site.to_at), d.p(i)))
        .ok_or_else(|| format!("{}: no local cowl receiver", site.name))?;
    if !super::latch::local(DVec3::from_array(site.at), d.p(pin))
        || ids.iter().any(|&j| {
            let b = &d.beams[j];
            b.a != pin
                || d.nodes[b.b].group != site.to
                || b.role != BeamRole::Hinge
                || b.kind != BeamKind::Normal
                || b.yield_n.is_none()
                || b.break_n.is_none()
                || b.yield_n != extra.yield_n
                || b.break_n != extra.break_n
        })
    {
        return Err(format!("{}: unresolved hood hinge", site.name));
    }
    let arms = ids.map(|j| d.p(d.beams[j].b) - d.p(pin));
    extra.b = pick(d, pin, seat, arms)
        .ok_or_else(|| format!("{}: no independent support on the receiver", site.name))?;
    let mut next = arms.to_vec();
    next.push(d.p(extra.b) - d.p(pin));
    // Preserve the original spring budget and cap both the sum of
    // ratings and the peak resultant for the undeformed geometry.
    let force = 0.75_f64.min(capacity(&arms) / capacity(&next));
    let k = ids
        .map(|i| f64::from(fit.rig.car.beams[i].k))
        .iter()
        .sum::<f64>()
        / 4.;
    let fourth = d.beams.len();
    if !d.beam(extra) {
        return Err(format!("{}: invalid fourth anchor", site.name));
    }
    for i in ids.into_iter().chain([fourth]) {
        let b = &mut d.beams[i];
        b.yield_n = b.yield_n.map(|y| y * force);
        b.break_n = b.break_n.map(|y| y * force);
        b.k = Some(k);
    }
    Ok(())
}

/// Check the completed fan after mirroring and panel fitting. One good
/// anchor can mask another that ties the folding shoulder to the cowl.
/// Only the hood pickup must lie on the plate. Body anchors deliberately
/// spread for stability and the compression-only seals can be remote.
fn check_pickups(d: &Draft, site: &Site) -> Result<(), String> {
    let at = DVec3::from_array(site.at);
    let on_plate = |i| !d.rigid.contains(&i) && super::latch::local(at, d.p(i));
    if !d.of(site.g).into_iter().any(on_plate) {
        // Retain the coarse fallback used by latch::hinge.
        return Ok(());
    }
    let mut found = false;
    for link in d
        .beams
        .iter()
        .filter(|b| b.kind != BeamKind::Support && b.break_group.as_ref() == Some(&site.name))
    {
        let (pin, carrier) = if d.nodes[link.a].group == site.g {
            (link.a, link.b)
        } else {
            (link.b, link.a)
        };
        if d.nodes[pin].group != site.g
            || d.nodes[carrier].group != site.to
            || link.role != BeamRole::Hinge
        {
            return Err(format!("{}: unexpected hood hinge endpoints", site.name));
        }
        if !on_plate(pin) {
            return Err(format!(
                "{}: hood pickup {} lies {:.0} mm from the site, check the local hinge plate",
                site.name,
                d.nodes[pin].name,
                1000. * at.distance(d.p(pin))
            ));
        }
        found = true;
    }
    if !found {
        return Err(format!("{}: missing local hood hinge links", site.name));
    }
    Ok(())
}

/// Run immediately after the initial conversion, before any coarse-only
/// edits. Refit with the new links so stability and damping still apply.
pub(in super::super) fn apply(
    d: &mut Draft,
    sites: &[Site],
    car: CoarseCar,
    enabled: bool,
) -> Result<CoarseCar, String> {
    car.validate()?;
    let local = std::env::var("FE_HOOD_LOCAL_FOLD").as_deref() == Ok("1");
    if !enabled && !local {
        return Ok(car);
    }
    let hinges = sites
        .iter()
        .filter(|s| s.from_fe && s.kind == SiteKind::Hinge && d.groups[s.g].kind == Kind::Hood)
        .collect::<Vec<_>>();
    if local {
        for site in &hinges {
            check_pickups(d, site)?;
        }
    }
    if !enabled {
        return Ok(car);
    }
    if hinges.len() != 2 {
        return Err("FE_HOOD_HINGE_BRACE needs two resolved FE hood hinges".into());
    }
    let fitted = fit::fit(&car);
    for site in hinges {
        brace(d, site, &fitted)?;
    }
    let next = d.to_coarse(&car.name, &car.source, car.refs, car.gauges);
    next.validate()?;
    Ok(next)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_local_hood_pin_cannot_mask_a_second_remote_pickup() {
        let mut d = Draft::default();
        let site = Site {
            name: "hood_hinge_l".into(),
            g: 0,
            to: 1,
            at: [0.; 3],
            to_at: [0.; 3],
            from_fe: true,
            kind: SiteKind::Hinge,
        };
        let body = d.node(1, "cowl".into(), DVec3::X * 0.4, true);
        let shoulder = d.node(0, "shoulder".into(), DVec3::Z * 0.27, true);
        assert!(d.plain(shoulder, body, 0, BeamRole::Hinge, None));
        d.beams[0].break_group = Some(site.name.clone());
        check_pickups(&d, &site).unwrap(); // No local pin available yet.
        let pin = d.node(0, "pin".into(), DVec3::X * 0.008, true);
        assert!(d.plain(body, pin, 0, BeamRole::Hinge, None));
        assert!(check_pickups(&d, &site).is_err());
        d.beams[1].break_group = Some(site.name.clone());
        let msg = check_pickups(&d, &site).unwrap_err();
        assert!(msg.contains("shoulder") && msg.contains("270 mm"));
        d.beams[0].kind = BeamKind::Support;
        check_pickups(&d, &site).unwrap();
        d.beams[1].break_group = None;
        assert!(check_pickups(&d, &site).unwrap_err().contains("missing"));
    }

    #[test]
    fn reject_the_reflected_pin_without_a_remote_body_anchor() {
        let mut d = Draft::default();
        let pin = d.node(0, "p".into(), DVec3::ZERO, true);
        let seat = d.node(1, "s".into(), DVec3::X * 0.006, true);
        let arms = [
            DVec3::new(0.038, 0.005, -0.234),
            DVec3::new(-0.312, -0.230, -0.211),
            DVec3::new(0.077, -0.145, -0.215),
        ];
        let [a, b, c] = arms;
        let n = (b - a).cross(c - a).normalize();
        let reflection = 2. * a.dot(n) * n;
        for arm in arms {
            assert!((arm.distance(reflection) - arm.length()).abs() < 1e-10);
        }
        let mut candidate = |p| {
            let i = d.node(1, "candidate".into(), p, true);
            assert!(d.plain(i, seat, 1, BeamRole::Structure, None));
        };
        candidate(0.5 * (a + b));
        candidate(DVec3::Z * 0.9);
        candidate(DVec3::X * -0.116 + DVec3::Z * 0.015);
        let other = DVec3::new(0.166, -0.272, 0.238);
        let t = d.node(1, "corner".into(), other, true);
        assert_eq!(pick(&d, pin, seat, arms), None);
        assert!(d.plain(t, seat, 1, BeamRole::Structure, None));
        assert_eq!(pick(&d, pin, seat, arms), Some(t));
        assert!(other.distance(reflection) - other.length() > 0.3);
    }

    #[test]
    fn preserve_the_resultant_limit_for_redundant_links() {
        let arms = [DVec3::X, DVec3::Y, DVec3::Z];
        assert!((capacity(&arms) - 3f64.sqrt()).abs() < 1e-10);
        assert_eq!(capacity(&[DVec3::X; 4]), 4.);
    }
}
