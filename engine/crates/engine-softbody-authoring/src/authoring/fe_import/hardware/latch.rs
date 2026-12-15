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
    if sites.is_empty() {
        return Err(
            "FE_HOOD_LATCH_TRAVEL needs FE_LOCAL_HOOD_LATCH with a resolved hood latch".into(),
        );
    }
    let elong = f64::from(crate::authoring::material::Grades::default().frame.elong);
    for s in sites {
        let at = DVec3::from_array(s.to_at);
        let point = DVec3::from_array(s.at);
        let target = if s.from_fe
            && d.groups[s.to].kind == Kind::Bumper
            && d.groups[s.to].name == "bumper_beam_F"
            && local(point, at)
        {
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
            let gauge = target.map_or_else(|| at.distance(point), |t| d.len(src.a, t));
            if !(gauge > 0. && local(point, d.p(src.a))) {
                return Err(format!("{}: unresolved striker gauge length", s.name));
            }
            b.deform_limit_expansion = Some(gauge * elong / d.len(src.a, src.b));
            b.break_at_expansion = true;
            linked = true;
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
        assert!(travel(&mut car, &d, &[]).is_err());
        travel(&mut car, &d, &[&site]).unwrap();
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
        assert!(travel(&mut car, &d, &[&site])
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
        let mut car = d.to_coarse("fixture", "test", refs, vec![]);
        travel(&mut car, &d, &[&fitted]).unwrap();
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
    }
}
