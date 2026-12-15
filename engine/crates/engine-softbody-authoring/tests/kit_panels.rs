//! Full generated integration fixture. No downloaded car or prebuilt files.
//! cargo test --profile fast -p engine-softbody-authoring --test kit_panels -- --ignored
//! Set FE_BUMPER_WEB=1 to include the experimental rear-wall assertions.
use engine_softbody_authoring::authoring::{
    fe_import::{classify::Kind, hardware::SiteKind, kit_car, reduce, summary::Summary},
    gen2::fe_summary,
};
use std::collections::BTreeSet;

#[test]
#[ignore = "builds the complete generated car and refits its collision skin"]
fn mounts_masses_and_collision_faces_follow_their_own_front_panel() {
    let name = "kit_midsize";
    let work = std::env::temp_dir().join(format!("kit-panels-{}", std::process::id()));
    fe_summary::write(name, "{}", &work).unwrap();
    let s = Summary::load(&work);
    let _ = std::fs::remove_dir_all(&work);
    let s = s.unwrap();
    let parts = [
        ("fender_l", "fender_L"),
        ("fender_r", "fender_R"),
        ("headlamp_l", "headlamp_l"),
        ("headlamp_r", "headlamp_r"),
    ];
    let mut hints = kit_car::hints(&s);
    hints.body_joined = true;
    hints.front_panels = parts.iter().map(|p| p.0.to_owned()).collect();
    let reduced = reduce::reduce(
        &s,
        &reduce::Options {
            name: Some(name.to_string()),
            hints,
            skin_fit: true,
            ..Default::default()
        },
    )
    .unwrap();
    let (car, report) = (reduced.car, reduced.report);
    assert!(report.failed.is_empty(), "{:?}", report.failed);
    assert!((report.mass.summary_kg - report.mass.coarse_kg).abs() < 1e-6);
    if std::env::var("FE_BUMPER_WEB").as_deref() == Ok("1") {
        check_rear_web(&s, &car);
    }
    for (part, owner) in parts {
        let source = report.decisions.iter().find(|d| d.name == part).unwrap();
        assert_eq!(source.host, owner);
        let g = report
            .groups
            .iter()
            .position(|g| g.kind == Kind::Panel && g.name == owner)
            .unwrap();
        let members: BTreeSet<_> = car
            .nodes
            .iter()
            .filter(|n| n.part == owner)
            .map(|n| &n.name)
            .collect();
        let mass: f64 = car
            .nodes
            .iter()
            .filter(|n| members.contains(&n.name))
            .map(|n| n.mass)
            .sum();
        assert!((mass - source.kg).abs() < 1e-6, "{owner}");
        let links: Vec<_> = car
            .beams
            .iter()
            .filter(|b| members.contains(&b.a) != members.contains(&b.b))
            .collect();
        let sites: Vec<_> = report.sites.iter().filter(|s| s.g == g).collect();
        assert!(sites.len() >= 3 && sites.iter().all(|s| s.from_fe));
        for site in &sites {
            let group: Vec<_> = links
                .iter()
                .filter(|b| b.break_group.as_ref() == Some(&site.name))
                .collect();
            assert!(group.len() >= 3, "{}", site.name);
            assert!(group
                .iter()
                .all(|b| b.break_n.is_some_and(|x| x.is_finite()) && b.k.is_some()));
        }
        assert!(links.iter().all(|b| sites
            .iter()
            .any(|s| b.break_group.as_ref() == Some(&s.name))));
        assert!(car
            .beams
            .iter()
            .any(|b| members.contains(&b.a) && members.contains(&b.b) && b.yield_n.is_some()));
        let faces: Vec<_> = car.triangles.iter().filter(|t| t.part == owner).collect();
        assert!(
            faces.len() >= 4
                && faces
                    .iter()
                    .all(|t| t.nodes.iter().all(|i| members.contains(i))),
            "{owner}"
        );
        if part.starts_with("headlamp") {
            assert!(faces.iter().any(|t| t.inner));
            assert!(sites
                .iter()
                .any(|s| s.kind == SiteKind::Bolt && report.groups[s.to].kind == Kind::Body));
            assert!(sites
                .iter()
                .any(|s| s.kind == SiteKind::Bond && report.groups[s.to].name == "bumper_F"));
            // A bolt through the lamp housing is not a second direct cover bolt.
            for site in sites.iter().filter(|s| s.kind == SiteKind::Bolt) {
                assert!(!report
                    .sites
                    .iter()
                    .any(|s| report.groups[s.g].name == "bumper_F" && s.at == site.at));
            }
        }
    }
}

fn check_rear_web(
    s: &Summary,
    car: &engine_softbody_authoring::authoring::fe_import::coarse::CoarseCar,
) {
    use engine_softbody_authoring::authoring::fe_import::{connect, draft};
    use glam::DVec3;
    let source = s
        .model
        .parts
        .iter()
        .position(|p| p.name == "bumper_beam_front_c")
        .unwrap();
    let beam: std::collections::BTreeMap<_, _> = car
        .nodes
        .iter()
        .filter(|n| n.part == "bumper_beam_F")
        .map(|n| {
            assert!(n.contact, "virtual point {} still present", n.name);
            let p = DVec3::from_array(n.pos);
            assert!(
                s.part_nodes(source).any(|i| p.distance(s.pos(i)) <= 0.02),
                "{}",
                n.name
            );
            (&n.name, p)
        })
        .collect();
    assert_eq!(beam.len(), 15);
    assert_eq!(beam.keys().filter(|name| name.contains("web")).count(), 4);
    for (&n, &p) in &beam {
        let dirs = car
            .beams
            .iter()
            .filter_map(|b| {
                let other = if &b.a == n {
                    &b.b
                } else if &b.b == n {
                    &b.a
                } else {
                    return None;
                };
                beam.get(other).map(|q| *q - p)
            })
            .collect::<Vec<_>>();
        assert!(dirs.len() >= connect::NEIGHBOURS_MIN);
        assert!(dirs.iter().all(|v| v.length() >= draft::MIN_BEAM));
        assert!(
            draft::spread(draft::dir_tensor(dirs.into_iter())).0 >= connect::SPREAD_MIN,
            "{n}"
        );
    }
}
