//! FE_LOCAL_REAR_FLANGES=1 isolates the direct tie from the back fixing
//! to the nose of the crash box. Run after support selection and symmetry.
//! Leave all stops, the front fixing and radiator ties in place. A tie's
//! mirror can belong to a different fixing, so transfer only between pairs
//! owned by the two rear fixings. Keep their actual projected ratings,
//! including any mirror top-up, to distinguish the route from its capacity.
//! This changes stiffness and does not calibrate a spot weld.
use super::super::{BeamKind, BeamRole};
use super::{flanges, Draft, Fan, Site, Summary, MIN_BEAM};
use std::collections::HashSet;

pub(in super::super::super) fn apply(
    d: &mut Draft,
    s: &Summary,
    sites: &[Site],
    upper: &[Fan],
) -> Result<String, String> {
    if upper.len() != 2 || flanges::enabled() {
        return Err(
            "FE_LOCAL_REAR_FLANGES requires FE_LOCAL_UPPER without FE_LOCAL_FLANGES".into(),
        );
    }
    let lower = flanges::lower_sites(s, sites, upper)?;
    let n = isolate(d, lower.iter().map(|&i| &sites[i]).collect())?;
    Ok(format!("FE_LOCAL_REAR_FLANGES moved {n} direct nose ties' axial ratings to the rear crash-box pickups. Front fixings, radiator ties and stops retained."))
}

fn isolate(d: &mut Draft, mut lower: Vec<&Site>) -> Result<usize, String> {
    lower.sort_by(|a, b| {
        a.at[0]
            .is_sign_negative()
            .cmp(&b.at[0].is_sign_negative())
            .then_with(|| a.at[2].total_cmp(&b.at[2]))
    });
    let &[l, lf, r, rf] = lower.as_slice() else {
        return Err("Expected two fixings on each crash box".into());
    };
    let (rear, rear_r) = flanges::pickups(d, l)?;
    let (tip, tip_r) = flanges::pickups(d, lf)?;
    if flanges::pickups(d, r)? != (rear_r, rear)
        || flanges::pickups(d, rf)? != (tip_r, tip)
        || d.p(tip).z - d.p(rear).z < MIN_BEAM
        || lower.iter().map(|s| &s.name).collect::<HashSet<_>>().len() != 4
    {
        return Err("Expected distinct mirrored front and rear crash-box fixings".into());
    }
    let ties = |site: &Site, source| {
        d.beams
            .iter()
            .enumerate()
            .filter(|(_, b)| b.a == source && b.break_group.as_ref() == Some(&site.name))
            .map(|(i, _)| i)
            .collect::<Vec<_>>()
    };
    let axial = |i: usize| {
        let b = &d.beams[i];
        (d.p(b.b) - d.p(b.a)).normalize().z.abs()
    };
    let mut remove = HashSet::new();
    let mut changes = Vec::new();
    for (site, back, front, other, image) in
        [(l, rear, tip, r, rear_r), (r, rear_r, tip_r, l, rear)]
    {
        let mirrored = |i: usize, source| {
            let b = &d.beams[i];
            ties(other, source)
                .iter()
                .any(|&j| d.mirror(b.b) == Some(d.beams[j].b))
        };
        let direct = ties(site, front);
        let keep: Vec<_> = ties(site, back)
            .into_iter()
            .filter(|&i| mirrored(i, image))
            .collect();
        let along: f64 = keep.iter().copied().map(axial).sum();
        if direct.is_empty()
            || direct
                .iter()
                .any(|&i| !mirrored(i, d.mirror(front).unwrap()))
            || keep.len() < 2
            || along < 1.0
        {
            return Err(format!(
                "{} lacks mirrored nose ties or rear load spread",
                site.name
            ));
        }
        let mut proof = 0.;
        let mut ultimate = 0.;
        for &i in direct.iter().chain(&keep) {
            let b = &d.beams[i];
            if b.group != site.g
                || d.nodes[b.b].group != site.to
                || b.kind != BeamKind::Normal
                || b.role != BeamRole::Mount
                || d.precomp.contains_key(&i)
                || !matches!((b.yield_n,b.break_n), (Some(y),Some(u)) if y>0. && u>y && u.is_finite())
            {
                return Err(format!("{} requires rated mount links", site.name));
            }
            if direct.contains(&i) {
                proof += axial(i) * b.yield_n.unwrap();
                ultimate += axial(i) * b.break_n.unwrap();
                remove.insert(i);
            }
        }
        for i in keep {
            changes.push((i, proof / along, ultimate / along));
        }
    }
    for (i, y, u) in changes {
        *d.beams[i].yield_n.as_mut().unwrap() += y;
        *d.beams[i].break_n.as_mut().unwrap() += u;
    }
    d.remove_beams(&remove);
    Ok(remove.len())
}

#[cfg(test)]
mod tests {
    use super::super::super::DBeam;
    use super::super::SiteKind;
    use super::*;
    use glam::DVec3;

    fn setup() -> (Draft, Vec<Site>) {
        let mut d = Draft::default();
        let mut sites = Vec::new();
        for x in [0.5, -0.5] {
            let back = d.node(1, "back".into(), DVec3::new(x, 0.5, 0.4), true);
            let tip = d.node(1, "tip".into(), DVec3::new(x, 0.5, 0.63), true);
            for source in [back, tip] {
                let at = d.p(source).to_array();
                sites.push(Site {
                    at,
                    to_at: at,
                    name: format!("bolt_{source}"),
                    kind: SiteKind::Bolt,
                    g: 1,
                    to: 0,
                    from_fe: true,
                });
            }
            for (i, y) in [0.4, 0.6, 0.8].into_iter().enumerate() {
                let b = d.node(0, "anchor".into(), DVec3::new(x, y, 0.2), true);
                for a in [back, tip] {
                    let stop = i == 2 && a == back;
                    if stop {
                        d.precomp.insert(d.beams.len(), 0.65);
                    }
                    assert!(d.beam(DBeam {
                        a,
                        b,
                        group: 1,
                        k: None,
                        kind: if stop {
                            BeamKind::Support
                        } else {
                            BeamKind::Normal
                        },
                        role: if stop {
                            BeamRole::Stop
                        } else {
                            BeamRole::Mount
                        },
                        yield_n: Some(20e3),
                        break_n: Some(25e3),
                        break_group: (!stop)
                            .then(|| format!("bolt_{}", if i == 2 { tip } else { back })),
                    }));
                }
            }
        }
        (d, sites)
    }

    fn ratings(d: &Draft, site: &Site) -> [f64; 2] {
        let mut sums = [0.; 2];
        for b in d
            .beams
            .iter()
            .filter(|b| b.break_group.as_ref() == Some(&site.name))
        {
            let c = (d.p(b.b) - d.p(b.a)).normalize().z.abs();
            sums[0] += c * b.yield_n.unwrap();
            sums[1] += c * b.break_n.unwrap();
        }
        sums
    }

    #[test]
    fn remove_only_rear_to_tip_paths_keep_proof_front_mounts_and_gapped_stops() {
        let (mut d, sites) = setup();
        let original: Vec<_> = sites.iter().map(|s| ratings(&d, s)).collect();
        assert_eq!(isolate(&mut d, sites.iter().rev().collect()).unwrap(), 4);
        assert_eq!(d.beams.len(), 8);
        for (i, s) in sites.iter().enumerate() {
            for (a, b) in ratings(&d, s).iter().zip(original[i]) {
                assert!((a - b).abs() < 1e-7);
            }
            for b in d
                .beams
                .iter()
                .filter(|b| b.break_group.as_ref() == Some(&s.name))
            {
                assert_eq!(d.p(b.a).to_array(), s.at);
                if i % 2 == 1 {
                    assert_eq!(b.yield_n, Some(20e3));
                }
            }
        }
        assert_eq!(d.precomp.len(), 2);
        for (i, pre) in &d.precomp {
            let b = &d.beams[*i];
            assert_eq!(b.kind, BeamKind::Support);
            assert_eq!((d.p(b.a).z, d.p(b.b).y, *pre), (0.4, 0.8, 0.65));
            assert_eq!(b.yield_n, Some(20e3));
        }
    }

    #[test]
    fn asymmetric_or_misclassified_bypass_fails_without_partial_edits() {
        let (mut d, sites) = setup();
        d.beams[7].break_group = Some(sites[3].name.clone());
        assert!(isolate(&mut d, sites.iter().collect()).is_err());
        assert_eq!(d.beams.len(), 12);
        assert!(d.beams.iter().all(|b| b.yield_n == Some(20e3)));
        d.beams[7].break_group = Some(sites[2].name.clone());
        d.beams[7].kind = BeamKind::Support;
        assert!(isolate(&mut d, sites.iter().collect()).is_err());
    }
}
