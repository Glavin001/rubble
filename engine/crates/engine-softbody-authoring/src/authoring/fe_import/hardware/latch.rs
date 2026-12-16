//! A striker holds the metal at its mounting site. A second row of hood
//! nodes can be far outside the bracket and must be able to rotate away.
//! The normal seal pass may still support it in compression.
use super::super::coarse::{BeamKind, BeamRole, CoarseCar};
use super::{Draft, Kind, Site, SiteKind};
use crate::authoring::lint::HARDWARE_REACH;
use glam::DVec3;

pub(in super::super) fn enabled() -> bool {
    std::env::var("FE_LOCAL_HOOD_LATCH").as_deref() == Ok("1")
}

pub(in super::super) fn applies(d: &Draft, site: &Site) -> bool {
    site.from_fe && site.kind == SiteKind::Latch && d.groups[site.g].kind == Kind::Hood
}

pub(super) fn local(at: DVec3, p: DVec3) -> bool {
    p.distance(at) <= f64::from(HARDWARE_REACH)
}

pub(super) fn receiver_enabled() -> bool {
    std::env::var("FE_HOOD_RECEIVER").as_deref() == Ok("1")
}

/// A short local link is not permitted by the hardware rule. Find a new
/// sample on the same upper carrier where it is long enough, before
/// fitting masses, links or the collision skin. Keep centre-plane symmetry.
fn seat(
    triangles: impl Iterator<Item = [DVec3; 3]>,
    d: &Draft,
    receiver: usize,
    striker: usize,
    joint: DVec3,
    fitted: bool,
) -> Option<DVec3> {
    use super::super::draft::round;
    let current = d.p(receiver);
    let legal = |p: &DVec3| {
        local(joint, *p)
            && p.y < d.p(striker).y
            && p.distance(d.p(striker)) >= super::MIN_BEAM
            && d.nodes.iter().enumerate().all(|(i, n)| {
                i == receiver
                    || n.group != d.nodes[receiver].group
                    || p.distance(n.pos) >= super::MIN_BEAM
            })
    };
    if current.x != 0. || d.p(striker).x != 0. || (!fitted && !local(joint, current)) {
        return None;
    }
    if !fitted && legal(&current) {
        return Some(current);
    }
    triangles
        .flat_map(|[a, b, c]| [(a, b), (b, c), (c, a)])
        .filter_map(|(a, b)| {
            if a.x == 0. {
                Some(round(a))
            } else if a.x * b.x < 0. {
                Some(round(a.lerp(b, -a.x / (b.x - a.x))))
            } else {
                None
            }
        })
        .filter(legal)
        .min_by(|a, b| {
            a.distance_squared(current)
                .total_cmp(&b.distance_squared(current))
        })
}

pub(in super::super) fn refit(
    s: &super::Summary,
    sites: &[Site],
    surface: &[Vec<DVec3>],
    d: &mut Draft,
) -> Result<Option<String>, String> {
    if !receiver_enabled() {
        return Ok(None);
    }
    if !enabled() || std::env::var("FE_HOOD_LATCH_TRAVEL").as_deref() != Ok("1") {
        return Err("FE_HOOD_RECEIVER needs FE_LOCAL_HOOD_LATCH and FE_HOOD_LATCH_TRAVEL".into());
    }
    let mut matches = sites.iter().filter(|site| applies(d, site));
    let site = matches.next().ok_or("no FE hood latch")?;
    let fitted =
        d.groups[site.to].kind == Kind::Bumper && d.groups[site.to].name == "bumper_beam_F";
    if matches.next().is_some() || (!fitted && d.groups[site.to].kind != Kind::Body) {
        return Err("expected one hood latch on the body or radiator module".into());
    }
    let joint = DVec3::from_array(site.to_at);
    let join_at = if fitted { site.at } else { site.to_at };
    let mut receivers = s
        .model
        .joins
        .iter()
        .filter(|j| j.kind == "extra_nodes" && j.points_m.as_slice() == [join_at])
        .flat_map(|j| [j.a, j.b])
        .filter_map(|id| s.part_index.get(&id).copied())
        .filter(|&i| s.model.parts[i].name.starts_with("radiator_support_"));
    let part = receivers
        .next()
        .ok_or("missing radiator receiver at hood latch")?;
    if receivers.next().is_some() {
        return Err("ambiguous hood latch receiver".into());
    }
    let nearest = |group| {
        super::nearest_nodes(d, group, joint, 1)
            .into_iter()
            .next()
            .ok_or("unresolved hood latch")
    };
    let (pin, receiver) = (nearest(site.g)?, nearest(site.to)?);
    // Fit this one striker to the hood now. The normal skin pass is
    // after hardware, when the initial short link has already been lost.
    let seed = d.p(pin);
    let fit = super::super::skin_snap::predict(&[seed], &surface[site.g], &[])[0];
    let fit = super::super::draft::round(fit);
    if seed.x != 0.
        || !local(joint, fit)
        || d.nodes
            .iter()
            .enumerate()
            .any(|(i, n)| i != pin && i != receiver && fit.distance(n.pos) < super::MIN_BEAM)
    {
        return Err(format!(
            "no stable striker on hood near {seed:?}, tried {fit:?}"
        ));
    }
    d.move_node(pin, fit);
    let triangles = s
        .part_tris(part)
        .map(|i| s.tris[i].map(|n| s.pos(n as usize)));
    let old = d.p(receiver);
    // A fitted radiator shares its group with the entire reinforcement.
    // Its centre seed can still be at the lower bar before the skin pass.
    // Only accept a new position on the actual upper support.
    let next = seat(triangles, d, receiver, pin, joint, fitted).ok_or_else(|| {
        format!(
            "no legal local hood latch span on {} at {joint:?}, {} {:?} to {} {old:?}",
            s.model.parts[part].name,
            d.nodes[pin].name,
            d.p(pin),
            d.nodes[receiver].name
        )
    })?;
    d.move_node(receiver, next);
    Ok(Some(format!(
        "hood latch striker {seed:?} to {fit:?}, receiver {} on {} from {old:?} to {next:?}",
        d.nodes[receiver].name, s.model.parts[part].name
    )))
}

/// Keep the other directions. The local point plus the two upper ends
/// alone are almost collinear on the midsize. clips::share distributes
/// the one existing site rating over the final, mirrored set.
pub(super) fn anchors(d: &Draft, site: &Site, f: usize, targets: &[usize], n: usize) -> Vec<usize> {
    let at = DVec3::from_array(site.to_at);
    let Some(seat) = super::nearest_nodes(d, site.to, at, 1)
        .into_iter()
        .find(|&t| local(at, d.p(t)) && d.len(f, t) >= super::MIN_BEAM)
    else {
        return Vec::new(); // travel() rejects a missing direct link.
    };
    let others: Vec<_> = targets.iter().copied().filter(|&t| t != seat).collect();
    let mut links = super::spread_pick(d, f, &others, n, 0.6, super::MIN_BEAM);
    links.push(seat);
    links
}

/// A hood hinge can hold more than one point on its mounting plate, but
/// not a second inboard point across the cowl. On the midsize, that point
/// lies 398 mm from the hinge. Three tension links from it to the body
/// prevent the rear edge rotating when the struck shoulder folds.
/// Keep the existing fan at each actual hinge. Leave the seal pass to
/// select compression bearings. Do not strand a coarse unresolved site.
pub(super) fn hinge(d: &Draft, at: DVec3, held: &mut Vec<usize>) {
    if held.iter().any(|&i| local(at, d.p(i))) {
        held.retain(|&i| local(at, d.p(i)));
    }
}

/// The load fan reaches remote carrier nodes to span three directions.
/// Its length is not a gauge length. Only the local steel between the
/// striker and the nearest receiver can stretch before pulling through.
/// Use the same frame-grade proxy as the inner hood, pending a measured
/// bracket pull. The existing site rating still applies independently.
pub(in super::super) fn travel(
    car: &mut CoarseCar,
    d: &Draft,
    sites: &[&Site],
) -> Result<(), String> {
    set_travel(car, d, sites, receiver_enabled())
}

fn set_travel(
    car: &mut CoarseCar,
    d: &Draft,
    sites: &[&Site],
    require_direct: bool,
) -> Result<(), String> {
    if sites.is_empty() {
        return Err(
            "FE_HOOD_LATCH_TRAVEL needs FE_LOCAL_HOOD_LATCH with a resolved hood latch".into(),
        );
    }
    let elong = f64::from(crate::authoring::material::Grades::default().frame.elong);
    for s in sites {
        let at = DVec3::from_array(s.to_at);
        let point = DVec3::from_array(s.at);
        let fitted = s.from_fe
            && d.groups[s.to].kind == Kind::Bumper
            && d.groups[s.to].name == "bumper_beam_F"
            && local(point, at);
        let target = if fitted && !require_direct {
            // Actual FE bracket span, independent of the spread of reduced nodes.
            None
        } else {
            let target = super::nearest_nodes(d, s.to, at, 1)
                .into_iter()
                .find(|&t| local(at, d.p(t)))
                .ok_or_else(|| format!("{}: no local latch receiver", s.name))?;
            Some(target)
        };
        let mut linked = false;
        let mut direct = false;
        for (b, src) in car.beams.iter_mut().zip(&d.beams) {
            if src.group != s.g || src.break_group.as_ref() != Some(&s.name) {
                continue;
            }
            if src.kind != BeamKind::Normal
                || src.role != BeamRole::Latch
                || d.nodes[src.a].group != s.g
                || d.nodes[src.b].group != s.to
                || b.break_n.is_none()
                || b.deform_limit_expansion.is_some()
            {
                return Err(format!("{}: expected shared normal latch links", s.name));
            }
            let gauge = if fitted {
                at.distance(point)
            } else {
                d.len(src.a, target.unwrap())
            };
            if !(gauge > 0. && local(point, d.p(src.a))) {
                return Err(format!("{}: unresolved striker gauge length", s.name));
            }
            b.deform_limit_expansion = Some(gauge * elong / d.len(src.a, src.b));
            b.break_at_expansion = true;
            linked = true;
            direct |= Some(src.b) == target;
        }
        if require_direct && !direct {
            return Err(format!("{}: missing direct hood latch link", s.name));
        }
        if !linked {
            return Err(format!("{}: no retaining links", s.name));
        }
    }
    Ok(())
}

/// Reserve the nearest local bearing on the receiver before the general
/// seal pass. A remote hood row can bear against the bracket, but cannot
/// carry tension across the gap or restrain rotation about the striker.
pub(super) fn select(d: &mut Draft, site: &Site, held: &mut Vec<usize>) {
    let at = DVec3::from_array(site.at);
    let receiver = DVec3::from_array(site.to_at);
    let nearby = super::nearest_nodes(d, site.to, receiver, 1);
    held.retain(|&f| {
        if local(at, d.p(f)) {
            return true;
        }
        if let Some(&t) = nearby.first() {
            let len = d.len(f, t);
            if local(receiver, d.p(t))
                && d.p(t).y < d.p(f).y
                && (super::MIN_BEAM..=0.30).contains(&len)
            {
                super::support(d, site.g, f, t, None);
            }
        }
        false
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn receiver_resamples_the_carrier_without_shortening_the_minimum_link() {
        let mut d = Draft::default();
        let at = DVec3::new(0.0246, 0.7716, 0.6857);
        let old = DVec3::new(0., 0.745, 0.678);
        let receiver = d.node(0, "receiver".into(), old, true);
        let tip = d.node(1, "striker".into(), DVec3::new(0., 0.8263, 0.7176), true);
        let section = |p: DVec3| [p - 0.1 * DVec3::X, p + 0.1 * DVec3::X, old];
        let face = section(DVec3::new(0., 0.7531, 0.6196));
        let remote = section(DVec3::new(0., 0.45, 0.6196));
        assert!(d.len(tip, receiver) < super::super::MIN_BEAM);
        assert!(seat([remote].into_iter(), &d, receiver, tip, at, false).is_none());
        let fit = seat([remote, face].into_iter(), &d, receiver, tip, at, false).unwrap();
        assert!(fit.distance((face[0] + face[1]) * 0.5) < 1e-8);
        assert!(fit.distance(d.p(tip)) >= super::super::MIN_BEAM);
        d.node(0, "other".into(), fit + 0.1 * DVec3::X, true);
        assert!(seat([face].into_iter(), &d, receiver, tip, at, false).is_none());
    }

    #[test]
    fn fitted_module_can_reseat_a_lower_bar_seed_only_on_a_legal_upper_face() {
        let mut d = Draft::default();
        let at = DVec3::new(0.099, 0.794, 0.527);
        let old = DVec3::new(0., 0.513, 0.731);
        let receiver = d.node(0, "carrier".into(), old, true);
        let tip = d.node(1, "tip".into(), DVec3::new(0., 0.841, 0.607), true);
        let face = |y| [DVec3::new(-0.2, y, 0.525), DVec3::new(0.2, y, 0.525), old];
        let legal = face(0.74);
        let short = face(0.79);
        let remote = face(0.45);
        assert!(seat([legal].into_iter(), &d, receiver, tip, at, false).is_none());
        assert!(seat([short, remote].into_iter(), &d, receiver, tip, at, true).is_none());
        let fitted = seat(
            [short, remote, legal].into_iter(),
            &d,
            receiver,
            tip,
            at,
            true,
        )
        .unwrap();
        assert_eq!(fitted, DVec3::new(0., 0.74, 0.525));
    }

    #[test]
    fn hinge_constrains_the_mounting_plate_only_when_resolved() {
        let mut d = Draft::default();
        let pivot = d.node(0, "pivot".into(), DVec3::ZERO, true);
        let arm = d.node(0, "arm".into(), DVec3::Z * 0.13, true);
        let inboard = d.node(0, "inboard".into(), DVec3::X * 0.398, true);
        let mut held = vec![pivot, arm, inboard];
        hinge(&d, DVec3::Y, &mut held);
        assert_eq!(held, [pivot, arm, inboard]);
        hinge(&d, DVec3::ZERO, &mut held);
        assert_eq!(held, [pivot, arm]);
        assert!(d.beams.is_empty());
    }

    #[test]
    fn striker_reach_is_measured_from_the_join_in_three_dimensions() {
        let at = DVec3::new(0.02, 0.8, 1.2);
        assert!(local(at, at + DVec3::Y * 0.10));
        assert!(!local(at, at - DVec3::Z * 0.28));
        assert!(!local(at, at + DVec3::splat(0.10)));
    }

    #[test]
    fn plastic_travel_depends_on_the_local_bracket_not_the_length_of_the_fan() {
        use crate::authoring::fe_import::{
            coarse::Refs,
            draft::{DBeam, DGroup},
        };
        let mut d = Draft::default();
        for kind in [Kind::Body, Kind::Hood] {
            d.groups.push(DGroup {
                name: format!("{kind:?}"),
                kind,
                zone: engine_vehiclegen::crash::Zone::FrontUpper,
                mirror: None,
                prefix: String::new(),
            });
        }
        let receiver = d.node(0, "receiver".into(), DVec3::ZERO, true);
        let tip = d.node(1, "tip".into(), DVec3::Y * 0.09, true);
        let site = Site {
            kind: SiteKind::Latch,
            g: 1,
            to: 0,
            at: [0.; 3],
            to_at: [0.; 3],
            name: "latch".into(),
            from_fe: true,
        };
        for x in [-0.5, 0.64] {
            let t = d.node(0, x.to_string(), DVec3::X * x, true);
            assert!(d.beam(DBeam {
                a: tip,
                b: t,
                group: 1,
                role: BeamRole::Latch,
                kind: BeamKind::Normal,
                yield_n: Some(6000.),
                break_n: Some(15000.),
                k: Some(80000.),
                break_group: Some(site.name.clone()),
            }));
        }
        let shoulder = d.node(1, "shoulder".into(), DVec3::new(0.17, 0.10, 0.), true);
        super::super::support(&mut d, 1, shoulder, receiver, None);
        let refs = Refs {
            origin: "receiver".into(),
            back: "tip".into(),
            left: "-0.5".into(),
            up: "0.64".into(),
        };
        let mut car = d.to_coarse("fixture", "test", refs.clone(), vec![]);
        assert!(set_travel(&mut car, &d, &[], false).is_err());
        let mut missing = d.to_coarse("fixture", "test", refs.clone(), vec![]);
        assert!(set_travel(&mut missing, &d, &[&site], true)
            .unwrap_err()
            .contains("missing direct"));
        set_travel(&mut car, &d, &[&site], false).unwrap();
        for (b, src) in car.beams[..2].iter().zip(&d.beams) {
            assert!(b.break_at_expansion);
            assert!(
                (b.deform_limit_expansion.unwrap() * d.len(src.a, src.b) - 0.09 * 0.32).abs()
                    < 1e-8
            );
            assert_eq!(
                (b.k, b.yield_n, b.break_n),
                (src.k, src.yield_n, src.break_n)
            );
        }
        assert!(!car.beams[2].break_at_expansion);
        assert!(car.beams[2].deform_limit_expansion.is_none());
        d.move_node(receiver, DVec3::Z * 0.50);
        assert!(set_travel(&mut car, &d, &[&site], false)
            .unwrap_err()
            .contains("no local latch receiver"));

        // The fitted radiator module can retain its FE bracket even when
        // all of the reduced carrier nodes lie outside the bracket.
        d.groups[0].kind = Kind::Bumper;
        d.groups[0].name = "bumper_beam_F".into();
        let fitted = Site {
            at: [0., 0.04, 0.],
            ..site
        };
        let mut car = d.to_coarse("fixture", "test", refs.clone(), vec![]);
        assert!(set_travel(&mut car, &d, &[&fitted], true)
            .unwrap_err()
            .contains("no local"));
        set_travel(&mut car, &d, &[&fitted], false).unwrap();
        d.move_node(receiver, -DVec3::Y * 0.05);
        let mut direct = d.to_coarse("fixture", "test", refs.clone(), vec![]);
        assert!(set_travel(&mut direct, &d, &[&fitted], true)
            .unwrap_err()
            .contains("missing direct"));
        let mut retained = d.beams[0].clone();
        retained.b = receiver;
        assert!(d.beam(retained));
        let mut direct = d.to_coarse("fixture", "test", refs, vec![]);
        set_travel(&mut direct, &d, &[&fitted], true).unwrap();
        let expansion = direct.beams.last().unwrap().deform_limit_expansion.unwrap();
        assert!((expansion * d.len(tip, receiver) - 0.04 * 0.32).abs() < 1e-8);
        for (b, src) in car.beams[..2].iter().zip(&d.beams) {
            assert!(b.break_at_expansion);
            assert!(
                (b.deform_limit_expansion.unwrap() * d.len(src.a, src.b) - 0.04 * 0.32).abs()
                    < 1e-8
            );
        }
    }

    #[test]
    fn only_local_anchors_retain_the_hood() {
        use super::super::{BeamKind, BeamRole};
        let mut d = Draft::default();
        for kind in [Kind::Body, Kind::Hood] {
            d.groups.push(crate::authoring::fe_import::draft::DGroup {
                name: format!("{kind:?}"),
                kind,
                zone: engine_vehiclegen::crash::Zone::FrontUpper,
                mirror: None,
                prefix: String::new(),
            });
        }
        let receiver = d.node(0, "receiver".into(), DVec3::ZERO, true);
        let tip = d.node(1, "tip".into(), DVec3::Y * 0.08, true);
        let fold = d.node(1, "row".into(), DVec3::new(0., 0.10, -0.25), true);
        let far = d.node(1, "far".into(), DVec3::new(0., 0.10, -0.5), true);
        let site = Site {
            kind: SiteKind::Latch,
            g: 1,
            to: 0,
            at: [0.; 3],
            to_at: [0.; 3],
            name: "test".into(),
            from_fe: true,
        };
        let mut held = vec![tip, fold, far];
        select(&mut d, &site, &mut held);
        assert_eq!(held, [tip]);
        assert_eq!(d.beams.len(), 1);
        assert!(d.has(fold, receiver));
        assert_eq!(d.beams[0].kind, BeamKind::Support);
        assert_eq!(d.beams[0].role, BeamRole::Stop);
        assert!(d.beams[0].break_group.is_none());
        let sides: Vec<_> = [-1., 1.]
            .into_iter()
            .flat_map(|x| {
                [
                    DVec3::new(0.49 * x, 0., -0.07),
                    DVec3::new(0.52 * x, -0.26, 0.08),
                ]
            })
            .enumerate()
            .map(|(i, p)| d.node(0, format!("side{i}"), p, true))
            .collect();
        let mut targets = sides.clone();
        targets.push(receiver);
        assert!(anchors(&d, &site, tip, &targets, 3).is_empty());
        d.move_node(receiver, DVec3::Z * -0.10);
        let mut links = anchors(&d, &site, tip, &targets, 3);
        assert_eq!(links.pop(), Some(receiver));
        assert_eq!(links.len(), 3);
        assert_eq!(
            links,
            super::super::spread_pick(&d, tip, &sides, 3, 0.6, super::super::MIN_BEAM)
        );
    }
}
