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
        .map(|x| Waiver { rule: x.id.clone(), quantity: x.quantity.clone(), reason: "the synthetic box car is not a real car's layout".into(), ..Default::default() })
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
    waive.push(Waiver { rule: "N3".into(), quantity: "hood".into(), reason: "a test: the hood waived with a stated reason".into(), ..Default::default() });
    assert!(rule_gate::gate(&rules, &waive).is_ok());
    waive.push(Waiver { rule: "N9".into(), quantity: String::new(), reason: "".into(), ..Default::default() });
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

/// Rulebook B2 by construction on every sheet node of the box car (the trim of B4 keeps every
/// common neighbour's tetrahedron: the 2012 Camry's `bs9c` lost its only one to it); and on the
/// 3 x 3 x 3 lattice a brace whose ends' common neighbour has no other tetrahedron stays.
#[test]
fn every_sheet_node_is_a_corner_of_a_beamed_tetrahedron() {
    use engine_softbody_authoring::authoring::fe_import::{connect, coarse::BeamRole, draft::{DGroup, Draft}, report};
    let r = reduced();
    let b2 = r.report.rules.iter().find(|x| x.id == "B2").expect("B2 row");
    assert_eq!(b2.pass, Some(true), "{b2:?}");
    // a node `t` beamed to three lattice nodes only (0, 2, 4: its one tetrahedron), whose brace
    // 0-2 (0.6 m) is among the trim's longest; 0 and 2 keep theirs on the lattice without it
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
    let t = d.node(0, "t".into(), DVec3::new(0.75, 0.3, -0.25), true);
    for b in [0usize, 2, 4] {
        d.plain(t, b, 0, BeamRole::Structure, None);
    }
    connect::trim_degree(&mut d, 0);
    assert!(report::no_tetra_nodes(&d).is_empty(), "{:?}", report::no_tetra_nodes(&d));
}

/// Rulebook §1 "The side frame" on the box car: its sill (a closed 100 x 150 mm cell) is found
/// as a side-frame member at least `SIDE_DEEP` deep, and its nodes stand on two rows of its own
/// section (its bottom and top walls), beamed along each row and across between them (a truss
/// with the sill's own depth).
#[test]
fn a_deep_side_frame_member_gets_two_rows_and_diagonals() {
    use engine_softbody_authoring::authoring::fe_import::members::SIDE_DEEP;
    // the side frame is built and off by default (rulebook 12.ac): this reduction turns it on
    let s = Summary::load(&PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/fe_import/box_car")).unwrap();
    let r = &reduce::reduce(&s, &reduce::Options { side_frame: true, ..Default::default() }).unwrap();
    let n8 = r.report.rules.iter().find(|x| x.id == "N8").expect("N8 row");
    println!("{n8:?}");
    assert!(n8.value.contains("Sill"), "{n8:?}");
    // the sill: x 0.70-0.80, y 0.25-0.40 (bottom wall y 0.30 over the floor edge), z -2.25 to -0.65
    let car = &r.car;
    let pos = |n: &str| car.nodes.iter().find(|x| x.name == n).map(|x| DVec3::from_array(x.pos.map(f64::from)));
    let sill: Vec<(String, DVec3)> = car.nodes.iter().filter(|n| n.part == "body").map(|n| (n.name.clone(), DVec3::from_array(n.pos.map(f64::from)))).filter(|(_, p)| (0.66..=0.84).contains(&p.x) && (0.22..=0.43).contains(&p.y) && (-2.3..=-0.6).contains(&p.z)).collect();
    let (lo, hi): (Vec<&(String, DVec3)>, Vec<&(String, DVec3)>) = sill.iter().partition(|(_, p)| p.y < 0.325);
    println!("sill: {} on its bottom row, {} on its top row", lo.len(), hi.len());
    assert!(lo.len() >= 3 && hi.len() >= 3, "two rows: {lo:?} {hi:?}");
    let depth = hi.iter().map(|x| x.1.y).sum::<f64>() / hi.len() as f64 - lo.iter().map(|x| x.1.y).sum::<f64>() / lo.len() as f64;
    assert!(depth >= SIDE_DEEP, "the rows {depth:.3} m apart");
    let across = car.beams.iter().filter(|b| lo.iter().any(|x| x.0 == b.a) && hi.iter().any(|x| x.0 == b.b) || lo.iter().any(|x| x.0 == b.b) && hi.iter().any(|x| x.0 == b.a)).count();
    let along = car.beams.iter().filter(|b| hi.iter().any(|x| x.0 == b.a) && hi.iter().any(|x| x.0 == b.b) && (pos(&b.a).unwrap() - pos(&b.b).unwrap()).z.abs() > 0.2).count();
    println!("sill beams: {across} between the rows, {along} along its top row");
    assert!(across >= 2 * (hi.len() - 1) && along >= hi.len() - 2, "{across} diagonals, {along} chords");
}

/// A synthetic hood: an outer panel 1.4 m wide and 1.0 m long at y = 1.0 and an inner panel
/// (a frame round the edge and ribs) 0.12 m under it, both the part's own steel, as an FE
/// hood's candidates are.
fn hood_cands() -> (engine_softbody_authoring::authoring::fe_import::nodes::Cands, Vec<Sample>) {
    use engine_softbody_authoring::authoring::fe_import::nodes::Cands;
    use engine_softbody_authoring::authoring::fe_import::summary::Grid;
    let (mut pts, mut outer) = (Vec::new(), Vec::new());
    for i in 0..=35 {
        for k in 0..=25 {
            let (x, z) = (-0.7 + 0.04 * i as f64, 0.04 * k as f64);
            pts.push(DVec3::new(x, 1.0, z));
            outer.push(Sample { p: DVec3::new(x, 1.0, z), n: DVec3::Y, area: 0.0016, kind: OWN });
            if i < 3 || i > 32 || k < 3 || k > 22 || i % 12 == 0 {
                pts.push(DVec3::new(x, 0.88, z));
            }
        }
    }
    let w = vec![1.0; pts.len()];
    (Cands { grid: Grid::new(pts, 0.05), w }, outer)
}

/// Rulebook N6 on a skinned panel (`nodes::panel_fps`): a hood's structure nodes stand on its
/// OUTER panel, its outline first (every edge point within the skin's gap of a node), its count
/// exact; the hinge seeds stay at their joins on the inner panel. The old weighted sample, at
/// the same count, also puts nodes on the inner panel.
#[test]
fn a_hood_puts_its_nodes_on_its_outer_panel_outline_first() {
    use engine_softbody_authoring::authoring::fe_import::nodes::{fps, outline_gap, panel_fps, panel_masks};
    let (c, outer) = hood_cands();
    let masks = panel_masks(&c, &outer).expect("an outer face");
    let hinges = [DVec3::new(0.6, 0.88, 0.02), DVec3::new(-0.6, 0.88, 0.02)];
    let gap = outline_gap(Kind::Hood);
    let pts = panel_fps(&c, &hinges, 20, true, &masks, gap);
    println!("{pts:?}");
    let all: Vec<DVec3> = pts.iter().flat_map(|p| [*p, DVec3::new(-p.x, p.y, p.z)]).collect();
    let units: usize = pts.iter().map(|p| if p.x != 0.0 { 2 } else { 1 }).sum();
    assert_eq!(units, 20, "the count exactly");
    let hinge = |p: &DVec3| hinges.iter().any(|h| (h.x.abs() - p.x.abs()).abs() < 0.05 && (h.z - p.z).abs() < 0.05);
    let off: Vec<&DVec3> = pts.iter().filter(|p| (p.y - 1.0).abs() > 0.02 && !hinge(p)).collect();
    assert!(off.is_empty(), "nodes off the outer panel: {off:?}");
    for s in outer.iter().filter(|s| s.p.x.abs() > 0.69 || s.p.z < 0.01 || s.p.z > 0.99) {
        let d = all.iter().map(|q| q.distance(s.p)).fold(f64::MAX, f64::min);
        assert!(d <= gap + 0.03, "edge point {:?} {d:.3} m from a node", s.p);
    }
    let old = fps(&c, &hinges, 20, true);
    assert!(old.iter().any(|p| (p.y - 0.88).abs() < 0.02 && !hinge(p)), "the old sample used only the outer panel: {old:?}");
}

/// A light cover's count (N3 with N5's 0.3 kg floor, `bumper::COVER_NODE_KG`): 4.6 kg is 15
/// nodes (under N3's 19: the count yields, the node mass holds); and its bolt nodes stand on its
/// face (`nodes::bolt_on_face`): a clip join on a bracket 0.1 m behind a strip moves onto the
/// strip's face nearest it, one 0.3 m from any face stays at its join.
#[test]
fn a_light_cover_gets_its_count_and_bolts_on_its_face() {
    use engine_softbody_authoring::authoring::fe_import::nodes::{bolt_on_face, panel_masks, Cands};
    use engine_softbody_authoring::authoring::fe_import::summary::Grid;
    let (mut pts, mut outer) = (Vec::new(), Vec::new());
    for i in 0..=40 {
        for k in 0..=12 {
            let p = DVec3::new(-0.8 + 0.04 * i as f64, 0.3 + 0.02 * k as f64, 2.0);
            pts.push(p);
            outer.push(Sample { p, n: DVec3::Z, area: 0.0008, kind: OWN });
        }
        // a bracket behind the face's upper edge
        pts.push(DVec3::new(-0.8 + 0.04 * i as f64, 0.52, 1.9));
    }
    let c = Cands { grid: Grid::new(pts.clone(), 0.05), w: vec![1.0; pts.len()] };
    let (on, _) = panel_masks(&c, &outer).expect("an outer face");
    let q = bolt_on_face(&c, &on, DVec3::new(0.4, 0.52, 1.9));
    assert!((q.z - 2.0).abs() < 1e-9 && (q.y - 0.52).abs() < 0.03 && (q.x - 0.4).abs() < 0.03, "{q:?}");
    let far = DVec3::new(0.4, 0.52, 1.6);
    assert_eq!(bolt_on_face(&c, &on, far), far);
    let (band, kg) = engine_softbody_authoring::authoring::fe_import::bumper::bands(Kind::Bumper, "bumper_F", 4.6).unwrap();
    assert_eq!(band[0], 15.0, "{band:?}");
    assert_eq!(kg[0], 0.3);
    let p = budget::part("bumper_F", Kind::Bumper, 4.6, &outer);
    assert_eq!(p.count, 15, "{p:?}");
    assert!(p.yields.iter().any(|y| y.starts_with("N3") && y.contains("holds")), "{:?}", p.yields);
}

/// A strip (a bumper cover's face, 1.6 m by 0.24 m): its outline is its two long edges and its
/// ends, and a panel of 6 nodes placed by `panel_fps` stands on that outline, none inside.
#[test]
fn a_strip_panel_of_six_nodes_stands_on_its_outline() {
    use engine_softbody_authoring::authoring::fe_import::nodes::{panel_fps, panel_masks, Cands};
    use engine_softbody_authoring::authoring::fe_import::summary::Grid;
    let (mut pts, mut outer) = (Vec::new(), Vec::new());
    for i in 0..=40 {
        for k in 0..=12 {
            let p = DVec3::new(-0.8 + 0.04 * i as f64, 0.3 + 0.02 * k as f64, 2.0);
            pts.push(p);
            outer.push(Sample { p, n: DVec3::Z, area: 0.0008, kind: OWN });
        }
    }
    let c = Cands { grid: Grid::new(pts, 0.05), w: vec![1.0; 41 * 13] };
    let masks = panel_masks(&c, &outer).expect("an outer face");
    let p = panel_fps(&c, &[], 6, true, &masks, 0.13);
    println!("{p:?}");
    let units: usize = p.iter().map(|q| if q.x != 0.0 { 2 } else { 1 }).sum();
    assert_eq!(units, 6);
    for q in &p {
        assert!(q.y < 0.33 || q.y > 0.51 || q.x.abs() > 0.75, "a node inside the strip: {q:?}");
    }
}
