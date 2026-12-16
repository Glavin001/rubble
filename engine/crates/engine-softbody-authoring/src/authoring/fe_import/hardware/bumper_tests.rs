use super::*;

fn site(name: &str, x: f64) -> Site {
    let at = [x, 0.6, 1.2];
    Site {
        kind: SiteKind::Bolt,
        g: 1,
        to: 0,
        at,
        to_at: at,
        name: name.into(),
        from_fe: true,
    }
}

fn image_group(sites: &[Site]) -> String {
    let mut beam = DBeam {
        a: 1,
        b: 2,
        group: 1,
        kind: BeamKind::Normal,
        role: BeamRole::Mount,
        yield_n: Some(1000.0),
        break_n: Some(2000.0),
        k: None,
        break_group: Some(sites[0].name.clone()),
    };
    local_bumper_groups(std::slice::from_mut(&mut beam), sites);
    beam.break_group.unwrap()
}

#[test]
fn image_releases_with_local_site_only() {
    let original = site("cover_bolt_1", 0.85);
    let wrong_carrier = Site {
        to: 2,
        ..site("other", -0.85)
    };
    let unrelated = site("cover_bolt_2", -0.4);
    let mate = site("cover_bolt_3", -0.82);
    let sites = [original, wrong_carrier, unrelated, mate];
    assert_eq!(image_group(&sites), "cover_bolt_3");
    assert_eq!(image_group(&sites[..3]), "cover_bolt_1_mirror");
}

#[test]
fn central_joint_and_named_fallback_keep_their_signal() {
    assert_eq!(image_group(&[site("centre", 0.025)]), "centre");
    let fallback = Site {
        from_fe: false,
        ..site("cover_bolt_l", 0.7)
    };
    assert_eq!(image_group(&[fallback]), "cover_bolt_l");
}

#[test]
fn clip_excludes_unrelated_rows_before_spreading_supports() {
    use super::super::{bumper::release, draft::DGroup};
    use engine_vehiclegen::crash::Zone;
    let mut d = Draft::default();
    for (name, kind) in [("body", Kind::Body), ("bumper_F", Kind::Bumper)] {
        d.groups.push(DGroup {
            name: name.into(),
            kind,
            zone: Zone::FrontLower,
            mirror: None,
            prefix: String::new(),
        });
    }
    let joint = site("clip", 0.5);
    let at = DVec3::from_array(joint.at);
    let tab = d.node(1, "tab".into(), at, true);
    let other = d.node(1, "other".into(), at - DVec3::Y * 0.35, true);
    let post = d.node(0, "post".into(), at - DVec3::Z * 0.20, true);
    let remote = d.node(0, "remote".into(), at - DVec3::X * 0.5, true);
    let mut held = vec![tab, other];
    let mut targets = vec![post, remote];
    release::select(&d, &joint, &mut held, &mut targets);
    assert_eq!(held, [tab]);
    assert_eq!(spread_pick(&d, tab, &targets, 3, 0.6, MIN_BEAM), [post]);
}

#[test]
fn receiver_experiment_is_local_to_the_authored_mount() {
    let mut s = site("rear", 0.);
    s.kind = SiteKind::Mount;
    assert!(!local_receiver(&s, "engine", ""));
    assert!(!local_receiver(&s, "engine", "front"));
    assert!(!local_receiver(&s, "other", "1"));
    assert!(local_receiver(&s, "engine", "rear"));
    assert!(local_receiver(&s, "engine", "1"));
    s.from_fe = false;
    assert!(!local_receiver(&s, "engine", "1"));
    assert_eq!(footprint(0.), 1.);
    assert!(footprint(0.15) > footprint(0.60));
}
