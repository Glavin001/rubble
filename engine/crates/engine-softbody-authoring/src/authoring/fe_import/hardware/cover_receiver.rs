//! The fitted car carries the radiator support together with the front
//! reinforcement. It is neither a frame nor the body. Once both fenders
//! have their own hardware the ordinary frame search invents two fallback
//! body bolts. Restore the cover's own joins on the bolt-on module instead.
use super::{cluster, join_points, Classification, Site, SiteKind, Summary, BUMPER_CLUSTER_M};
use glam::DVec3;

pub(in super::super) fn resolve(
    s: &Summary,
    cls: &Classification,
    separate: &[String],
    sites: &mut Vec<Site>,
) -> Result<bool, String> {
    if std::env::var("FE_FITTED_COVER").as_deref() != Ok("1") {
        return Ok(false);
    }
    if !super::super::kit_car::contact_skin::fit::enabled(s) {
        return Err("FE_FITTED_COVER requires a fitted assembly with FE_FITTED_CONTACT".into());
    }
    // The first pass sizes the frame before the independent panels exist.
    if separate.is_empty() {
        return Ok(false);
    }
    if !["fender_l", "fender_r"]
        .iter()
        .all(|name| separate.iter().any(|p| p == name))
    {
        return Err("FE_FITTED_COVER requires both independent fenders".into());
    }
    if std::env::var("FE_COVER_RELEASE").as_deref() != Ok("1")
        || !matches!(std::env::var("FE_COVER_SITE").as_deref(), Ok("front" | "1"))
    {
        return Err("FE_FITTED_COVER needs FE_COVER_RELEASE=1 and FE_COVER_SITE=front".into());
    }
    let group = |name: &str| {
        cls.groups
            .iter()
            .position(|g| g.name == name)
            .ok_or_else(|| format!("missing fitted carrier or cover {name}"))
    };
    let held = group("bumper_F")?;
    let module = group("bumper_beam_F")?;
    let points: Vec<_> = join_points(s, cls, separate)
        .into_iter()
        .filter_map(|(g, to, p)| (g == held && to == module).then_some(p))
        .collect();
    replace(sites, held, module, &points)?;
    Ok(true)
}

// Keep the sizing pass and frame seeds unchanged. Add the bottom and top
// receiver locations to the cover sample before beam selection. This lets
// the cover reach its own clips without reaching across unrelated rows.
pub(in super::super) fn seed(
    s: &Summary,
    cls: &Classification,
    separate: &[String],
    seeds: &mut [Vec<DVec3>],
    tags: &mut [Vec<String>],
    budget: &mut super::super::budget::Budget,
) -> Result<(), String> {
    if std::env::var("FE_FITTED_COVER").as_deref() != Ok("1") || separate.is_empty() {
        return Ok(());
    }
    let mut sites = super::frame_sites(s, cls, separate);
    resolve(s, cls, separate, &mut sites)?;
    let g = cls
        .groups
        .iter()
        .position(|gr| gr.name == "bumper_F")
        .ok_or("missing fitted cover")?;
    // Reserve the usual sheet share for surface-only samples on this
    // cover. Its original 50% reservation starved the last three grips.
    // The total count, rear cover and mass floors are unchanged.
    let part = budget.parts[g]
        .as_mut()
        .ok_or("missing front cover budget")?;
    part.skin_share = super::super::budget::SKIN_SHARE;
    for site in sites.iter().filter(|st| st.g == g) {
        seeds[site.g].push(DVec3::from_array(site.at));
        tags[site.g].push("own site Bolt".to_string());
        // The upper and lower radiator supports run across the centre.
        // A centre grip needs its own receiver on that strip. Seed the
        // carrier's centre-line section where each row crosses it.
        if site.at[0].abs() <= BUMPER_CLUSTER_M {
            let mut projected = DVec3::from_array(site.at);
            projected.x = 0.;
            if !seeds[site.to]
                .iter()
                .any(|p| p.distance(projected) < super::MIN_BEAM)
            {
                seeds[site.to].push(projected);
                tags[site.to].push("cover receiver".into());
            }
        }
    }
    Ok(())
}

fn replace(
    sites: &mut Vec<Site>,
    held: usize,
    module: usize,
    points: &[DVec3],
) -> Result<(), String> {
    let old: Vec<_> = sites.iter().filter(|s| s.g == held).collect();
    if old.len() != 2 || old.iter().any(|s| s.from_fe || s.kind != SiteKind::Bolt) {
        return Err(
            "expected two inferred clips, refusing to replace authored cover hardware".into(),
        );
    }
    if points.is_empty() || !points.iter().all(|p| p.is_finite()) {
        return Err("missing or invalid cover-to-module joins".into());
    }
    let joins = cluster(points, BUMPER_CLUSTER_M);
    sites.retain(|s| s.g != held);
    for (i, p) in joins.into_iter().enumerate() {
        sites.push(Site {
            kind: SiteKind::Bolt,
            g: held,
            to: module,
            at: p.to_array(),
            to_at: p.to_array(),
            name: format!("bumper_F_bolt_{}", i + 1),
            from_fe: true,
        });
    }
    Ok(())
}

#[test]
fn changes_only_fallback_cover_sites_and_keeps_each_cluster() {
    let inferred = Site {
        kind: SiteKind::Bolt,
        g: 1,
        to: 0,
        at: [0.; 3],
        to_at: [0.; 3],
        name: "fallback".into(),
        from_fe: false,
    };
    let mut sites = vec![
        inferred.clone(),
        inferred.clone(),
        Site {
            g: 2,
            from_fe: true,
            ..inferred
        },
    ];
    let joins = [DVec3::X, DVec3::X * 0.98, -DVec3::X];
    assert!(replace(&mut sites, 1, 2, &[]).is_err());
    replace(&mut sites, 1, 2, &joins).unwrap();
    assert_eq!(sites.len(), 3);
    assert_eq!(sites[0].to, 0);
    assert!(sites[1..]
        .iter()
        .all(|s| s.to == 2 && s.from_fe && s.at == s.to_at));
    assert_ne!(sites[1].name, sites[2].name);
    assert!(replace(&mut sites, 1, 2, &joins).is_err());
}

// The exposed sampler sees the headlamp floating above the steel. Sample
// the actual module's leading web instead. Use the two half-span midpoints
// between the centre line and each rail so the bow can carry contact.
pub(in super::super) fn web(grid: &super::super::summary::Grid, have: &[DVec3]) -> Option<DVec3> {
    let half = have.iter().map(|p| p.x).fold(0., f64::max);
    let target = half * 0.5;
    let mirror = |p: DVec3| DVec3::new(-p.x, p.y, p.z);
    grid.pts
        .iter()
        .copied()
        .filter(|p| (p.x - target).abs() < target * 0.25)
        .filter(|&p| {
            grid.dist(mirror(p), super::super::nodes::MIRROR_REACH)
                <= super::super::skin_nodes::IMAGE_OFF
        })
        .filter(|&p| {
            have.iter()
                .all(|q| p.distance(*q).min(mirror(p).distance(*q)) >= super::MIN_BEAM)
        })
        .max_by(|a, b| a.z.total_cmp(&b.z))
}
