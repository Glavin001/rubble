//! A striker holds the metal at its mounting site. A second row of hood
//! nodes can be far outside the bracket and must be able to rotate away.
//! The normal seal pass may still support it in compression.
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
