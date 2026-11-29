//! The node budget and the rulebook gate (`fe_import::budget`, `fe_import::rule_gate`) on the
//! committed box car summary (`tests/data/fe_import/box_car/`):
//!
//! - every sheet part's final count (the skin's surface nodes in it, rigidifiers not counted)
//!   is its budget's count, and in its N2/N3 band, or the budget records which rule yields
//!   and why (the box car's light doors and body: N5's node mass holds, the count yields);
//! - a count put outside its band by hand fails its N2/N3 row and the gate names it, with its
//!   value and band; a waiver with a reason lets it through, one without a reason is refused;
//! - the budget's formula: a flat 1 m x 1 m panel (no creases) asks n_geom = 1 / (sqrt(3)/2 x
//!   0.4^2) = 7.2 nodes and n_bind = 5 / (pi x 0.42^2) = 9.0.
//!
//! `cargo test --release -p engine-softbody-authoring --test fe_import_rules -- --nocapture`

use engine_softbody_authoring::authoring::fe_import::classify::Kind;
use engine_softbody_authoring::authoring::fe_import::rule_gate::{self, Waiver};
use engine_softbody_authoring::authoring::fe_import::skin_surface::{Sample, OWN};
use engine_softbody_authoring::authoring::fe_import::{budget, reduce, summary::Summary};
use glam::DVec3;
use std::path::PathBuf;
use std::sync::OnceLock;

fn reduced() -> &'static reduce::Reduced {
    static R: OnceLock<reduce::Reduced> = OnceLock::new();
    R.get_or_init(|| {
        let s = Summary::load(&PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/fe_import/box_car")).unwrap();
        reduce::reduce(&s, &reduce::Options::default()).unwrap()
    })
}

#[test]
fn each_part_has_its_budgets_count_with_the_skin_inside() {
    let r = reduced();
    let b = r.report.budget.as_ref().expect("the budget");
    let mut seen = 0;
    for (g, p) in b.parts.iter().enumerate() {
        let Some(p) = p else { continue };
        let row = &r.report.groups[g];
        let rigid = r.car.nodes.iter().filter(|n| n.part == row.name && !n.contact).count();
        let have = row.nodes - rigid;
        println!("{}: count {} (structure {}, skin {}), made {have}; band {:?}, by mass {:?}; yields {:?}", p.group, p.count, p.structure, p.skin, p.band, p.by_mass, p.yields);
        // a symmetric part's nodes come in pairs: it may stop one short or over
        assert!(have.abs_diff(p.count) <= 1, "{}: {have} nodes made against a budget of {}", p.group, p.count);
        let in_band = (p.band[0]..=p.band[1]).contains(&(have as f64));
        assert!(in_band || !p.yields.is_empty(), "{}: {have} out of {:?} and no yield recorded", p.group, p.band);
        for y in &p.yields {
            assert!(y.starts_with("N2") || y.starts_with("N3") || y.starts_with("N5"), "{y}");
            assert!(y.contains("holds"), "a yield says which rule holds: {y}");
        }
        seen += 1;
    }
    assert!(seen >= 4, "{seen} sheet parts");
}

#[test]
fn the_gate_names_a_count_out_of_its_band() {
    let r = reduced();
    let mut rules = r.report.rules.clone();
    // the box car's own failures waived for this test (it is not a real car)
    let mut waive: Vec<Waiver> = rules
        .iter()
        .filter(|x| x.pass == Some(false))
        .map(|x| Waiver { rule: x.id.clone(), quantity: x.quantity.clone(), reason: "the synthetic box car is not a real car's layout".into() })
        .collect();
    assert!(rule_gate::gate(&rules, &waive).is_ok());
    // a deliberately broken budget: the hood given 40 nodes
    let mut bad = rules.iter().find(|x| x.id == "N3" && x.quantity.starts_with("hood")).unwrap().clone();
    bad.value = "40".into();
    bad.pass = Some(false);
    rules.push(bad);
    let e = rule_gate::gate(&rules, &waive).unwrap_err();
    println!("{e}");
    assert!(e.contains("N3 hood nodes: 40 (band 21-30)"), "{e}");
    waive.push(Waiver { rule: "N3".into(), quantity: "hood".into(), reason: "a test: the hood waived with a stated reason".into() });
    assert!(rule_gate::gate(&rules, &waive).is_ok());
    waive.push(Waiver { rule: "N9".into(), quantity: String::new(), reason: "".into() });
    assert!(rule_gate::gate(&rules, &waive).unwrap_err().contains("states no reason"));
}

#[test]
fn the_budget_formula_on_a_flat_panel() {
    // 1 m x 1 m at 1.5 cm samples, all facing +Y: no crease
    let mut samples = Vec::new();
    let n = 66;
    for i in 0..n {
        for j in 0..n {
            samples.push(Sample { p: DVec3::new(i as f64 / n as f64, 1.0, j as f64 / n as f64), n: DVec3::Y, area: 1.0 / (n * n) as f64, kind: OWN });
        }
    }
    let (area, crease) = budget::surface_measure(&samples);
    assert!((area - 1.0).abs() < 1e-9 && crease == 0.0, "{area} {crease}");
    let p = budget::part("hood", Kind::Hood, 15.0, &samples);
    println!("{p:?}");
    assert!((p.n_geom - 1.0 / (0.75f64.sqrt() * 0.16)).abs() < 1e-9);
    assert!((p.n_bind - 5.0 / (std::f64::consts::PI * 0.42 * 0.42)).abs() < 1e-9);
    // 15 kg allows 10-27 nodes at N5's 0.55-1.5 kg; the band 21-30 (one inside: 22-29)
    assert_eq!(p.count, 22);
}

/// Rulebook B3 by construction on the finished box car: every sheet node (rigidifiers
/// included) has its own part's beams spread at least 0.02, the hood and doors held out of
/// their plane by rigidifiers leaning 30 degrees to their farthest node.
#[test]
fn every_sheet_node_is_held_out_of_its_plane() {
    let b3 = reduced().report.rules.iter().find(|x| x.id == "B3").expect("B3 row");
    println!("{b3:?}");
    assert_eq!(b3.pass, Some(true), "{b3:?}");
}

/// Rulebook B3 at placement (`nodes::depth_seeds`): a flat row of nodes on a ladder frame's
/// top flanges (both rails, one plane), with nothing of the part off its plane within reach, takes the part's own
/// nodes on its lower flange 0.2 m below; with those in, it takes no more.
#[test]
fn a_flat_frame_takes_nodes_on_its_other_flange() {
    use engine_softbody_authoring::authoring::fe_import::nodes::{depth_seeds, Cands};
    use engine_softbody_authoring::authoring::fe_import::summary::Grid;
    let mut pts = Vec::new();
    for i in 0..60 {
        let z = i as f64 * 0.05;
        for s in [1.0, -1.0] {
            for &(x, y) in &[(0.5, 0.5), (0.55, 0.5), (0.5, 0.3), (0.55, 0.3)] {
                pts.push(DVec3::new(s * x, y, z));
            }
            // the web between the flanges
            for k in 1..4 {
                pts.push(DVec3::new(s * 0.5, 0.3 + 0.05 * k as f64, z));
            }
        }
    }
    let w = vec![1.0; pts.len()];
    let c = Cands { grid: Grid::new(pts, 0.05), w };
    let flat: Vec<DVec3> = (0..14).map(|i| DVec3::new(if i % 2 == 0 { 0.5 } else { -0.5 }, 0.5, 0.45 * (i / 2) as f64)).collect();
    let more = depth_seeds(&c, &flat, false);
    println!("{more:?}");
    assert!(!more.is_empty() && more.iter().all(|p| p.y < 0.36), "{more:?}");
    let mut deep = flat.clone();
    deep.extend(more);
    let again = depth_seeds(&c, &deep, false);
    assert!(again.is_empty(), "{again:?}");
}

/// Rulebook B4 by construction (floor `connect::fill_degree`, cap `connect::trim_degree`): the
/// box car's body beams per node in 5.0-5.8; trimming a body over the cap brings it to
/// `BEAMS_PER_NODE_CAP` and keeps every node's B2 and B3.
#[test]
fn the_body_beams_per_node_are_in_band() {
    use engine_softbody_authoring::authoring::fe_import::connect;
    let r = reduced();
    let b4 = r.report.rules.iter().find(|x| x.id == "B4").expect("B4 row");
    println!("{b4:?}");
    assert_eq!(b4.pass, Some(true), "{b4:?}");
    // a 3 x 3 x 3 lattice 0.3 m apart, every pair within 0.75 m braced: far over the cap
    use engine_softbody_authoring::authoring::fe_import::coarse::BeamRole;
    use engine_softbody_authoring::authoring::fe_import::draft::{DGroup, Draft};
    let mut d = Draft::default();
    d.groups.push(DGroup { name: "body".into(), kind: Kind::Body, zone: engine_vehiclegen::crash::Zone::Cabin, mirror: None, prefix: "b".into() });
    for i in 0..27 {
        let p = DVec3::new((i % 3) as f64, ((i / 3) % 3) as f64, (i / 9) as f64) * 0.3 + DVec3::new(0.45, 0.2, 0.0);
        d.node(0, format!("b{i}"), p, true);
    }
    for a in 0..27 {
        for b in a + 1..27 {
            if d.len(a, b) <= 0.75 {
                d.plain(a, b, 0, BeamRole::Brace, None);
            }
        }
    }
    let before = d.beams.len();
    let taken = connect::trim_degree(&mut d, 0);
    let after = d.beams.len() as f64 / 27.0;
    println!("{before} beams, {taken} taken: {after:.2} a node");
    assert!(taken > 0 && after <= connect::BEAMS_PER_NODE_CAP, "{after}");
    let r = engine_softbody_authoring::authoring::fe_import::report::flat_nodes(&d);
    let t = engine_softbody_authoring::authoring::fe_import::report::no_tetra_nodes(&d);
    assert!(r.is_empty() && t.is_empty(), "{r:?} {t:?}");
}
