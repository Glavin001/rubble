//! FE_LOCAL_REAR_FLANGES=1 isolates which existing ties release together.
//! Numbered sites claim anchors in insertion order, so the same mirrored
//! pair can be on the front fixing at left and rear fixing at right. Simply
//! removing the rear bypass ties would leave unmatched front ties. Reassign
//! the two fans to their respective ends instead, after stop selection and
//! symmetry. Keep the radiator links, spring budget and supports untouched.
//! This tests failure routing, not weld calibration or can stiffness.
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
    Ok(format!("FE_LOCAL_REAR_FLANGES reassigned {n} crossed crash-box ties to their local end. Axial site ratings, endpoints, radiator ties and stops retained."))
}

#[derive(Default)]
struct FanLoad {
    links: Vec<(usize, bool)>,
    // Sum |cos| of all ties and of just the non-mirrored ties.
    along: f64,
    single: f64,
    // Axial proof and reserve between proof and ultimate, in newtons.
    load: [f64; 2],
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
    let sources = [rear, tip, rear_r, tip_r];
    let mut fans: [FanLoad; 4] = Default::default();
    let mut moved = 0;
    for (i, b) in d.beams.iter().enumerate() {
        let Some(end) = sources.iter().position(|&n| n == b.a || n == b.b) else {
            continue;
        };
        let site = lower[end];
        let target = if b.a == sources[end] { b.b } else { b.a };
        if d.nodes[target].group != site.to || b.kind == BeamKind::Support {
            continue;
        }
        let original = lower
            .iter()
            .position(|s| b.break_group.as_ref() == Some(&s.name))
            .ok_or_else(|| format!("Unexpected direct carrier path at {}", site.name))?;
        if original / 2 != end / 2
            || b.group != site.g
            || b.kind != BeamKind::Normal
            || b.role != BeamRole::Mount
            || d.precomp.contains_key(&i)
            || !matches!((b.yield_n,b.break_n), (Some(y),Some(u)) if y>0. && u>y && u.is_finite())
        {
            return Err(format!("{} requires rated local mount links", site.name));
        }
        moved += usize::from(original != end);
        let c = (d.p(b.a) - d.p(b.b)).normalize().z.abs();
        let y = b.yield_n.unwrap();
        fans[original].load[0] += y * c;
        fans[original].load[1] += (b.break_n.unwrap() - y) * c;
        let single = d.mirror(target).is_none();
        let f = &mut fans[end];
        f.links.push((i, single));
        f.along += c;
        if single {
            f.single += c;
        }
    }
    if moved == 0
        || fans
            .iter()
            .any(|f| f.links.len() < 3 || f.along < 1. || f.load.iter().any(|v| *v <= 0.))
    {
        return Err("Missing crossed or local crash-box ties".into());
    }
    // Each mirrored pair takes the lower uniform share. Only a genuinely
    // unmatched anchor can take a side's excess. Do this independently for
    // proof and reserve, so the ultimate always exceeds proof.
    let mut changes = Vec::new();
    for (end, f) in fans.iter().enumerate() {
        let image = &fans[end ^ 2];
        let mut shared = [0.; 2];
        let mut extra = [0.; 2];
        for k in 0..2 {
            shared[k] = (f.load[k] / f.along).min(image.load[k] / image.along);
            let residual = f.load[k] - f.along * shared[k];
            if f.single > 0. {
                extra[k] = residual / f.single;
            } else if residual.abs() > 1e-6 {
                return Err(format!(
                    "{} cannot preserve mirrored axial capacity",
                    lower[end].name
                ));
            }
        }
        for &(i, single) in &f.links {
            let [proof, reserve] = if single {
                [shared[0] + extra[0], shared[1] + extra[1]]
            } else {
                shared
            };
            changes.push((i, end, proof, proof + reserve));
        }
    }
    for (i, end, proof, ultimate) in changes {
        let b = &mut d.beams[i];
        b.break_group = Some(lower[end].name.clone());
        b.yield_n = Some(proof);
        b.break_n = Some(ultimate);
    }
    Ok(moved)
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
            for (i, y) in [0.4, 0.6, 0.7, 0.8].into_iter().enumerate() {
                let b = d.node(0, "anchor".into(), DVec3::new(x, y, 0.2), true);
                for a in [back, tip] {
                    let stop = i == 3;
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
                            .then(|| format!("bolt_{}", if i == 0 { back + tip - a } else { a })),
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
    fn reassign_only_crossed_paths_keep_site_proof_and_gapped_stops() {
        let (mut d, sites) = setup();
        let original: Vec<_> = sites.iter().map(|s| ratings(&d, s)).collect();
        assert_eq!(isolate(&mut d, sites.iter().rev().collect()).unwrap(), 4);
        assert_eq!(d.beams.len(), 16);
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
                assert!(b.break_n > b.yield_n);
            }
        }
        assert_eq!(d.precomp.len(), 4);
        for (i, pre) in &d.precomp {
            let b = &d.beams[*i];
            assert_eq!(b.kind, BeamKind::Support);
            assert_eq!((d.p(b.b).y, *pre), (0.8, 0.65));
            assert_eq!(b.yield_n, Some(20e3));
        }
    }

    #[test]
    fn unmatched_anchors_take_the_residual_while_mirrored_links_stay_equal() {
        let (mut d, sites) = setup();
        let id = d.beams[12].b;
        d.move_node(id, d.p(id) + 0.05 * DVec3::X);
        d.beams[8].yield_n = Some(17e3);
        let before: Vec<_> = sites.iter().map(|s| ratings(&d, s)).collect();
        isolate(&mut d, sites.iter().collect()).unwrap();
        for (s, old) in sites.iter().zip(before) {
            for (a, b) in ratings(&d, s).iter().zip(old) {
                assert!((a - b).abs() < 1e-7);
            }
        }
        for i in 0..4 {
            assert_eq!(d.beams[i].yield_n, d.beams[i + 8].yield_n);
            assert_eq!(d.beams[i].break_n, d.beams[i + 8].break_n);
        }
    }

    #[test]
    fn permanent_cross_site_or_unbalanced_paths_fail_before_any_edits() {
        let (mut d, sites) = setup();
        d.beams[8].break_group = None;
        assert!(isolate(&mut d, sites.iter().collect()).is_err());
        assert_eq!(d.beams.len(), 16);
        assert!(d.beams.iter().all(|b| b.yield_n == Some(20e3)));
        d.beams[8].break_group = Some(sites[3].name.clone());
        d.beams[8].yield_n = Some(10e3);
        assert!(isolate(&mut d, sites.iter().collect()).is_err());
    }
}
