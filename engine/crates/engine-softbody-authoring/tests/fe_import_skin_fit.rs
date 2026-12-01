//! The skin's fit and the rules it rests on (rulebook 12.aq), on planes of our own and the
//! committed box car summary: a pit's floor is not judged by coverage (`skin_surface::pits`); a
//! glass's free edge takes a node only on the part's hidden steel
//! (`skin_surface::surface_nodes_within`); a part's fitted skin nodes are counted past its
//! count and its count rule is judged without them (`Budget::part_extra`,
//! `skin_fit::count_rules`).
//!
//! `cargo test --release -p engine-softbody-authoring --test fe_import_skin_fit -- --nocapture`

use engine_softbody_authoring::authoring::fe_import::report::Rule;
use engine_softbody_authoring::authoring::fe_import::skin_surface::{self, Sample};
use engine_softbody_authoring::authoring::fe_import::summary::{Grid, Summary};
use engine_softbody_authoring::authoring::fe_import::{self, budget::Budget, skin_fit};
use glam::DVec3;
use std::path::PathBuf;

/// Samples 1.5 cm apart over a rectangle at `o` spanned by `u` and `v` (m), facing `n`.
fn sheet(o: DVec3, u: DVec3, v: DVec3, n: DVec3, kind: u8) -> Vec<Sample> {
    let (nu, nv) = ((u.length() / 0.015).round() as usize, (v.length() / 0.015).round() as usize);
    let mut out = Vec::new();
    for i in 0..=nu {
        for j in 0..=nv {
            out.push(Sample { p: o + u * (i as f64 / nu as f64) + v * (j as f64 / nv as f64), n, area: 2.25e-4, kind });
        }
    }
    out
}

fn area(v: &[Sample]) -> f64 {
    v.iter().map(|s| s.area).sum()
}

/// An open box's rim (a ring of panels 1.6 m across at y 1.4) and the middle of its floor
/// 0.5 m below, 0.55 m square: the floor stands apart, faces up and is too small to carry
/// skin, so it is marked a pit's floor (coverage does not judge it); the rim is not.
#[test]
fn a_pit_floor_is_not_outer_surface() {
    let (x, y) = (DVec3::X, DVec3::Y);
    // (each side of the rim 0.25 m wide: larger than a pit's floor may be)
    let rim: Vec<Sample> = [-1.05, 0.8].iter().flat_map(|&x0| sheet(DVec3::new(x0, 1.4, 0.0), x * 0.25, DVec3::Z * 1.9, y, skin_surface::OWN)).collect();
    let floor = sheet(DVec3::new(-0.275, 0.9, 0.6), x * 0.55, DVec3::Z * 0.55, y, skin_surface::OWN);
    let mut side = vec![rim.clone(), floor.clone()];
    let marked = skin_surface::pits(&mut side);
    assert!((marked - area(&floor)).abs() < 1e-9, "marked {marked} of {}", area(&floor));
    assert!(side[0].iter().all(|s| s.kind == skin_surface::OWN) && side[1].iter().all(|s| s.kind == skin_surface::PIT));
    // it stays a place for nodes: nothing is removed
    assert_eq!((side[0].len(), side[1].len()), (rim.len(), floor.len()));
}

/// What is no pit's floor stays outer surface: an island that faces sideways (a step bumper),
/// one a seam away from its neighbour (a cowl panel, 5 cm), one too large (a whole floor seen
/// from above, 1.2 m square), and the car's largest piece whatever its size.
#[test]
fn an_exposed_part_or_a_panel_at_a_seam_stays() {
    let (x, y, z) = (DVec3::X, DVec3::Y, DVec3::Z);
    let body = sheet(DVec3::new(-0.9, 1.4, 0.0), x * 1.8, z * 1.0, y, skin_surface::OWN);
    let cases: [(&str, Vec<Sample>); 3] = [
        ("faces back", sheet(DVec3::new(-0.3, 0.5, -0.6), x * 0.6, y * 0.3, -z, skin_surface::OWN)),
        ("a seam away", sheet(DVec3::new(-0.3, 1.4, 1.05), x * 0.6, z * 0.3, y, skin_surface::OWN)),
        ("too large", sheet(DVec3::new(-0.6, 0.6, 2.0), x * 1.2, z * 1.2, y, skin_surface::OWN)),
    ];
    for (name, island) in cases {
        let mut side = vec![body.clone(), island.clone()];
        let marked = skin_surface::pits(&mut side);
        assert!(marked == 0.0 && side[1].iter().all(|s| s.kind == skin_surface::OWN), "{name}");
    }
    // one piece alone, however small, is the car
    let mut side = vec![sheet(DVec3::ZERO, x * 0.3, z * 0.3, y, skin_surface::OWN)];
    assert_eq!(skin_surface::pits(&mut side), 0.0);
}

fn summary() -> Summary {
    Summary::load(&PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/fe_import/box_car")).unwrap()
}

/// A window whose lower edge has no outer steel (hidden by a lid): with the part's hidden
/// steel within 5 cm of that edge the edge takes nodes, so triangles can span the glass; with
/// the steel 13 cm away (a pickup's rear window cut off by its bed) or unknown it takes none.
#[test]
fn a_free_glass_edge_takes_a_node_only_on_hidden_steel() {
    let s = summary();
    let cls = fe_import::classify::classify(&s, &Default::default()).unwrap();
    let g = 0;
    let (x, y) = (DVec3::X, DVec3::Y);
    // a header of steel at y 1.4 (5 cm tall), the glass below it down to y 0.9, 1.2 m wide
    let mut samples = sheet(DVec3::new(-0.6, 1.40, -2.0), x * 1.2, y * 0.05, -DVec3::Z, skin_surface::OWN);
    samples.extend(sheet(DVec3::new(-0.6, 0.90, -2.0), x * 1.2, y * 0.49, -DVec3::Z, skin_surface::GLASS));
    let have: Vec<DVec3> = [-0.6, -0.3, 0.0, 0.3, 0.6].iter().map(|&a| DVec3::new(a, 1.42, -2.0)).collect();
    let low = |v: &[DVec3]| v.iter().filter(|p| p.y < 0.95).count();
    let flange = |dy: f64| Grid::new((0..=80).map(|i| DVec3::new(-0.6 + 0.015 * i as f64, 0.90 - dy, -2.0)).collect(), 0.05);
    let place = |fe: Option<&Grid>| skin_surface::surface_nodes_within(&samples, &have, &cls, g, true, 0.12, 0.05, 0.06, usize::MAX, None, fe);
    let (near, far, none) = (place(Some(&flange(0.03))), place(Some(&flange(0.13))), place(None));
    println!("nodes on the glass's lower edge: steel 3 cm under it {}, 13 cm under it {}, unknown {}", low(&near), low(&far), low(&none));
    assert!(low(&near) >= 2, "{near:?}");
    assert_eq!((low(&far), low(&none)), (0, 0), "{far:?} {none:?}");
    // and never in the glass's middle
    assert!(near.iter().all(|p| p.y < 0.95 || p.y > 1.35), "{near:?}");
}

/// A part's fitted skin nodes are past its count, a mirrored door's twin takes the same, the
/// body's go through its own option; the count rules (N1, N2, N3) are judged without them.
#[test]
fn fitted_skin_nodes_are_past_the_count() {
    let s = summary();
    let cls = fe_import::classify::classify(&s, &Default::default()).unwrap();
    let skin_surface::Outer(side, ..) = skin_surface::outer_samples(&s, &cls);
    let base = Budget::plan(&cls, &side);
    let mut b = Budget::plan(&cls, &side);
    let hood = cls.groups.iter().position(|g| g.name == "hood").expect("the box car's hood");
    b.part_extra(&cls, "hood", 2);
    b.part_extra(&cls, "body", 4); // the body's is `body_extra`: not taken here
    let (h0, h1) = (base.parts[hood].as_ref().unwrap(), b.parts[hood].as_ref().unwrap());
    assert_eq!((h1.count, h1.skin_extra, h1.src.as_str()), (h0.count + 2, 2, "hood"));
    for (g, gr) in cls.groups.iter().enumerate().filter(|x| x.0 != hood) {
        assert_eq!(b.count(g), base.count(g), "{}", gr.name);
    }
    // a twin's count is its source's: the fit names the source
    for (g, gr) in cls.groups.iter().enumerate() {
        if let (Some(m), Some(p)) = (gr.mirror, b.parts[g].as_ref()) {
            assert_eq!(p.src, cls.groups[m].name);
        }
    }
    let rule = |id: &str, q: &str, v: &str, band: &str| Rule { id: id.into(), quantity: q.into(), value: v.into(), band: band.into(), pass: Some(false) };
    let mut rules = vec![rule("N1", "nodes", "684", "460-680"), rule("N3", "hood nodes", "32", "21-30"), rule("N3", "trunk nodes", "18", "12-17"), rule("N2", "body nodes", "170", "130-166")];
    skin_fit::count_rules(&mut rules, &[("hood".into(), 2), ("body".into(), 4)]);
    let pass: Vec<Option<bool>> = rules.iter().map(|r| r.pass).collect();
    // N1 684 - 6 = 678 passes, the hood's 30 passes, the trunk's is untouched, the body's 166 passes
    assert_eq!(pass, [Some(true), Some(true), Some(false), Some(true)], "{rules:?}");
    assert!(rules[1].value.starts_with("30 (and 2 skin nodes fitted"), "{}", rules[1].value);
}
