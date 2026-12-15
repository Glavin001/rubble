//! A clip site has one P3 rating. All of its reduction links, including the
//! mirrored ones, share that rating. This assumes one effective clip per
//! clustered site. Neither the actual clip count nor a measured release
//! envelope is available in the source model.
//! An opted-in hood striker uses the same projection bound with its
//! own P5 rating. Its compression stops stay outside the latch group.
use super::super::{
    coarse::{BeamKind, BeamRole, CoarseCar},
    draft::{dir_tensor, eig3, Draft},
    fit,
    hardware::Site,
};
use glam::DVec3;
use std::collections::BTreeMap;

/// Material::steel stores the grade's nominal strain in its strength.
pub(in super::super) fn plastic_strain() -> f64 {
    let plastic = crate::authoring::material::Grades::default().plastic;
    f64::from((plastic.strength - plastic.deform) / plastic.kl())
}

/// For unit link directions u, the largest eigenvalue of Σ uuᵀ is the
/// greatest sum of squared projections on any axis. This is also the
/// stiffness multiplier when identical springs act together. By Cauchy–
/// Schwarz the sum of absolute projections cannot exceed √(n λmax).
/// Using that upper bound caps the rated resultant on *any* axis, including
/// oblique pulls. Both divisors scale linearly if a fan is duplicated.
pub(in super::super) fn divisors(dirs: &[DVec3]) -> (f64, f64) {
    let (values, _) = eig3(dir_tensor(dirs.iter().copied()));
    let spring = values[2].max(1.0);
    ((dirs.len() as f64 * spring).sqrt().max(1.0), spring)
}

/// The front assembly trial uses its own cover only. Keep the rear mounts
/// constant in a frontal A/B and refuse a shared opposite-corner signal.
pub(in super::super) fn cover_sites<'a>(
    d: &Draft,
    sites: &'a [Site],
    local: bool,
    mode: &str,
) -> Result<Vec<&'a Site>, String> {
    match mode {
        "" | "0" => return Ok(Vec::new()),
        "1" | "front" if !local => return Err("FE_COVER_SITE needs local bumper groups".into()),
        "1" | "front" => {}
        _ => return Err("FE_COVER_SITE expects 0, 1 or front".into()),
    }
    let mut selected = Vec::new();
    for (id, g) in d.groups.iter().enumerate() {
        if !super::is_cover(g.kind, &g.name) || (mode == "front" && g.name != "bumper_F") {
            continue;
        }
        let count = selected.len();
        selected.extend(sites.iter().filter(|s| s.g == id));
        if selected.len() == count {
            return Err(format!("{}: no clip sites on bumper cover", g.name));
        }
    }
    Ok(selected)
}

pub(in super::super) fn share(
    car: &mut CoarseCar,
    d: &Draft,
    covers: &[&Site],
    latches: &[&Site],
) -> Result<(), String> {
    let mut sites = BTreeMap::<_, Vec<usize>>::new();
    for (i, b) in d.beams.iter().enumerate() {
        let g = &d.groups[b.group];
        // Include synthesized mirror groups in the same allocation pass.
        let cover = covers.iter().any(|s| s.g == b.group);
        let clip = b.role == BeamRole::Mount && (cover || g.kind == super::Kind::Panel);
        let latch = b.role == BeamRole::Latch
            && latches
                .iter()
                .any(|s| s.g == b.group && b.break_group.as_ref() == Some(&s.name));
        if (clip || latch) && b.kind == BeamKind::Normal {
            if cover
                && (b.break_group.as_deref().unwrap_or("").is_empty()
                    || b.yield_n != Some(super::COVER_CLIP[0])
                    || b.break_n != Some(super::COVER_CLIP[1]))
            {
                return Err(format!(
                    "{}: expected a named clip with the P3 site ratings before distribution",
                    g.name
                ));
            }
            if let Some(name) = &b.break_group {
                sites.entry((b.group, name)).or_default().push(i);
            }
        }
    }
    for s in covers {
        if !sites.contains_key(&(s.g, &s.name)) {
            return Err(format!(
                "{}: no local cover links, check the clip and carrier placement",
                s.name
            ));
        }
    }
    for s in latches {
        if !sites.contains_key(&(s.g, &s.name)) {
            return Err(format!(
                "{}: no local latch links, check the striker and carrier placement",
                s.name
            ));
        }
    }
    if sites.is_empty() {
        return Ok(());
    }
    // The existing fit sets a numerical upper bound for a spring, not a
    // measured clip stiffness. Preserve that ceiling for a whole joint and
    // let the regular fit recompute each damper at the reduced stiffness.
    let fit = fit::fit(car);
    for ids in sites.values() {
        let dirs: Vec<_> = ids
            .iter()
            .map(|&i| {
                let b = &d.beams[i];
                d.p(b.b) - d.p(b.a)
            })
            .collect();
        let (force, spring) = divisors(&dirs);
        for &i in ids {
            let b = &mut car.beams[i];
            b.yield_n = b.yield_n.map(|n| n / force);
            b.break_n = b.break_n.map(|n| n / force);
            b.k = Some(f64::from(fit.rig.car.beams[i].k) / spring);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn front_trial_requires_local_sites_and_excludes_steel_and_rear() {
        use crate::authoring::fe_import::{draft::DGroup, hardware::SiteKind};
        use engine_vehiclegen::crash::Zone;
        let mut d = Draft::default();
        for name in ["bumper_F", "bumper_R", "bumper_beam_F"] {
            d.groups.push(DGroup {
                name: name.into(),
                kind: super::super::Kind::Bumper,
                zone: Zone::FrontLower,
                mirror: None,
                prefix: String::new(),
            });
        }
        let sites = [0, 1, 2].map(|g| Site {
            kind: SiteKind::Bolt,
            g,
            to: 3,
            at: [0.; 3],
            to_at: [0.; 3],
            name: format!("site{g}"),
            from_fe: true,
        });
        assert!(cover_sites(&d, &sites, false, "front").is_err());
        assert!(cover_sites(&d, &sites[1..], true, "front").is_err());
        assert!(cover_sites(&d, &sites, true, "0").unwrap().is_empty());
        assert_eq!(cover_sites(&d, &sites, true, "1").unwrap().len(), 2);
        let front = cover_sites(&d, &sites, true, "front").unwrap();
        assert_eq!(front.len(), 1);
        assert_eq!(front[0].g, 0);
    }

    #[test]
    fn duplicating_a_clip_fan_does_not_multiply_the_site_rating() {
        let fan = [DVec3::X, DVec3::Y, DVec3::new(2.0, 1.0, 3.0)];
        let (f, k) = divisors(&fan);
        let (ff, kk) = divisors(&fan.repeat(3));
        assert!((ff - 3.0 * f).abs() < 1e-9);
        assert!((kk - 3.0 * k).abs() < 1e-9);
    }

    #[test]
    fn parallel_oblique_links_share_the_whole_rating() {
        let (f, k) = divisors(&[DVec3::new(1.0, 1.0, 1.0); 9]);
        assert!((f - 9.0).abs() < 1e-9);
        assert!((k - 9.0).abs() < 1e-9);
    }
}
