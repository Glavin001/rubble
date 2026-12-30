//! FE_LOCAL_FLANGES=1 with FE_LOCAL_UPPER=1 on a fitted assembly.
//! A clustered crash-box fixing represents one end of the box. Holding
//! the three nearest module nodes instead also picks up the other end
//! and the radiator. That parallel path can stay intact after the local
//! fixing breaks. Use one distinct module pickup for each flange and
//! spread its original proof load across three nearby body anchors.
//!
//! This isolates the tensile pickups only. The later hardware::support_share
//! pass fills a global fraction of beams with compression stops. Shorter
//! bolt fans lower its quota and free up pairs. In the fitted compact this
//! changed the reinforcement stops and removed the last top-up seal on
//! every door. Compare the emitted SUPPORT endpoints across the whole
//! vehicle before attributing a crash difference to the flange alone.
//! A mirrored fan can still be nearly coplanar. The rank check below
//! rejects degeneracy but does not establish transverse stiffness.
use super::{Draft, Fan, Site, SiteKind, Summary, MIN_BEAM};
use crate::authoring::fe_import::hardware::{spread_pick, BUMPER_CLUSTER_M};
use glam::DVec3;

pub(super) fn enabled() -> bool {
    std::env::var("FE_LOCAL_FLANGES").as_deref() == Ok("1")
}

pub(super) fn append(
    s: &Summary,
    d: &Draft,
    sites: &[Site],
    fans: &mut Vec<Fan>,
) -> Result<(), String> {
    let rails: Vec<_> = s
        .model
        .parts
        .iter()
        .filter(|p| p.name.starts_with("front_rail_"))
        .map(|p| (p.lo(), p.hi()))
        .collect();
    let mut lower = Vec::new();
    for i in lower_sites(s, sites, fans)? {
        let site = &sites[i];
        let fan = plan(d, site, i, &rails)?;
        if fans.iter().chain(&lower).any(|f| f.source == fan.source) {
            return Err(format!("{} aliases another fixing", site.name));
        }
        lower.push(fan);
    }
    if lower.len() != 4
        || !lower.iter().all(|f| {
            lower.iter().any(|g| {
                f.source != g.source
                    && d.mirror(f.source) == Some(g.source)
                    && f.targets
                        .iter()
                        .all(|&i| d.mirror(i).is_some_and(|j| g.targets.contains(&j)))
            })
        })
    {
        return Err("Expected paired front and rear flanges with mirrored supports".into());
    }
    fans.extend(lower);
    Ok(())
}

pub(super) fn lower_sites(s: &Summary, sites: &[Site], fans: &[Fan]) -> Result<Vec<usize>, String> {
    if fans.len() != 2 {
        return Err("Expected the two local upper radiator fixings".into());
    }
    let group = sites[fans[0].site].g;
    let carrier = sites[fans[0].site].to;
    let mut lower = Vec::new();
    for (i, site) in sites.iter().enumerate() {
        if site.g != group || site.to != carrier || fans.iter().any(|f| f.site == i) {
            continue;
        }
        let at = DVec3::from_array(site.at);
        if !site.from_fe
            || site.kind != SiteKind::Bolt
            || site.to_at != site.at
            || !s.model.parts.iter().any(|p| {
                p.name.starts_with("crash_box_")
                    && at.distance(at.clamp(p.lo(), p.hi())) < MIN_BEAM * 0.5
            })
        {
            return Err(format!(
                "Expected a fitted crash-box fixing at {}",
                site.name
            ));
        }
        lower.push(i);
    }
    Ok(lower)
}

pub(super) fn pickups(d: &Draft, site: &Site) -> Result<(usize, usize), String> {
    let at = DVec3::from_array(site.at);
    // Each joint lies within half the minimum resolved chord of a
    // unique pickup. Fail closed when the fit cannot resolve that end.
    let own: Vec<_> = d
        .of(site.g)
        .into_iter()
        .filter(|&i| !d.rigid.contains(&i) && d.p(i).distance(at) < MIN_BEAM * 0.5)
        .collect();
    let &[source] = own.as_slice() else {
        return Err(format!("{} needs one local flange pickup", site.name));
    };
    let other = d
        .mirror(source)
        .filter(|&j| {
            d.nodes[j].group == site.g
                && !d.rigid.contains(&j)
                && j != source
                && d.mirror(j) == Some(source)
        })
        .ok_or_else(|| format!("{} needs a mirrored flange pickup", site.name))?;
    Ok((source, other))
}

fn plan(d: &Draft, site: &Site, index: usize, rails: &[(DVec3, DVec3)]) -> Result<Fan, String> {
    let (source, other) = pickups(d, site)?;
    // Choose on the same side for both fans. A local candidate can be
    // asymmetric even on a mirrored module. Require both ends of each
    // reflection to be real rail samples before scoring directions.
    let (left, right) = if d.p(source).x > 0. {
        (source, other)
    } else {
        (other, source)
    };
    let p = d.p(left);
    let eligible = |from, i| {
        let q = d.p(i);
        d.nodes[i].group == site.to
            && !d.rigid.contains(&i)
            && !d.has(from, i)
            && rails
                .iter()
                .any(|&(lo, hi)| q.cmpge(lo).all() && q.cmple(hi).all())
    };
    let candidates: Vec<_> = d
        .of(site.to)
        .into_iter()
        .filter(|&i| {
            let q = d.p(i);
            eligible(left, i)
                && d.mirror(i)
                    .is_some_and(|j| d.mirror(j) == Some(i) && eligible(right, j))
                && q.x * p.x > 0.
                && (p.x - q.x).hypot(p.y - q.y) <= BUMPER_CLUSTER_M
                && (MIN_BEAM..=0.6).contains(&p.distance(q))
        })
        .collect();
    let targets: [usize; 3] = spread_pick(d, left, &candidates, 3, 0.6, MIN_BEAM)
        .try_into()
        .map_err(|_| format!("{} lacks three flange supports", site.name))?;
    let [u, v, w] = targets.map(|i| (d.p(i) - p).normalize());
    if u.cross(v).dot(w).abs() < 1e-6 {
        return Err(format!("{} lacks independent flange directions", site.name));
    }
    Ok(Fan {
        site: index,
        source,
        targets: if source == left {
            targets
        } else {
            targets.map(|i| d.mirror(i).unwrap())
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::authoring::fe_import::{bumper, classify::Kind, draft::DGroup, hardware};
    use engine_vehiclegen::crash::Zone;

    fn rig() -> (Draft, Vec<Site>, Vec<(DVec3, DVec3)>) {
        let mut d = Draft::default();
        for (name, kind) in [("body", Kind::Body), ("bumper_beam_F", Kind::Bumper)] {
            d.groups.push(DGroup {
                name: name.into(),
                kind,
                zone: Zone::FrontUpper,
                mirror: None,
                prefix: String::new(),
            });
        }
        let mut sites = Vec::new();
        let mut rails = Vec::new();
        for side in [1., -1.] {
            let at = [side * 0.5, 0.5, 0.6];
            d.node(1, format!("pickup_{side}"), DVec3::from_array(at), true);
            sites.push(Site {
                at,
                to_at: at,
                name: format!("flange_{side}"),
                kind: SiteKind::Bolt,
                g: 1,
                to: 0,
                from_fe: true,
            });
            rails.push((
                DVec3::new(if side > 0. { 0.35 } else { -0.65 }, 0.35, 0.),
                DVec3::new(if side > 0. { 0.65 } else { -0.35 }, 0.65, 0.46),
            ));
            // Closer paired sample at the other end of the box is outside the rail.
            for (name, x, y, z) in [
                ("box", 0.5, 0.5, 0.74),
                ("tip", 0.5, 0.5, 0.40),
                ("web", 0.6, 0.5, 0.25),
                ("base", 0.5, 0.4, 0.15),
            ] {
                d.node(
                    0,
                    format!("{name}_{side}"),
                    DVec3::new(side * x, y, z),
                    true,
                );
            }
        }
        // This nearer, unpaired sample should never beat a real pair.
        d.node(0, "extra".into(), DVec3::new(0.5, 0.5, 0.45), true);
        (d, sites, rails)
    }

    #[test]
    fn paired_rail_supports_retain_each_bolts_axial_proof() {
        let (mut d, sites, rails) = rig();
        let fans: Vec<_> = sites
            .iter()
            .enumerate()
            .map(|(i, s)| plan(&d, s, i, &rails).unwrap())
            .collect();
        assert_eq!(
            fans[0].targets.map(|i| d.mirror(i).unwrap()),
            fans[1].targets
        );
        hardware::build_with_groups(&mut d, &sites, true, false, &fans);
        for f in fans {
            let ties: Vec<_> = d
                .beams
                .iter()
                .filter(|b| b.break_group.as_ref() == Some(&sites[f.site].name))
                .collect();
            assert_eq!(ties.len(), 3);
            assert!(ties.iter().all(|b| b.a == f.source && d.p(b.b).z <= 0.40));
            let proof: f64 = ties
                .iter()
                .map(|b| b.yield_n.unwrap() * (d.p(b.b) - d.p(b.a)).normalize().z.abs())
                .sum();
            assert!((proof - bumper::BOLT_PROOF_N).abs() < 1e-6);
        }
    }

    #[test]
    fn reject_unpaired_support_and_ambiguous_pickup() {
        let (mut d, sites, rails) = rig();
        let fan = plan(&d, &sites[0], 0, &rails).unwrap();
        d.rigid.insert(d.mirror(fan.targets[0]).unwrap());
        assert!(plan(&d, &sites[0], 0, &rails).is_err());
        d.rigid.clear();
        d.node(1, "second".into(), d.p(fan.source) + 0.01 * DVec3::Y, true);
        assert!(plan(&d, &sites[0], 0, &rails).is_err());
    }
}
