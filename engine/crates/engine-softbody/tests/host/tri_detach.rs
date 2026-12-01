//! Rubble's detach conditions on collision triangles (`jbeam-semantics-spec.md` §18.5,
//! `explicit_tri_detach`): a triangle on two parts dies once the part has separated (every
//! fastening of a cut let go), not before, and never with one fastening of several.
use engine_softbody::explicit_beams::{ExplicitBeams, ExplicitBeamsSettings, JbeamWheels};
use engine_softbody::explicit_tri_detach::{audit, detach_conditions, Structure, Unit};
use engine_softbody::jbeam::load_jbeam;
use glam::Vec3;

/// Plate A (a0 a1 a2, never breaks) and part B (b0 b1, never breaks) held by two
/// fastenings, groups g1 (a2-b0) and g2 (a2-b1); collision triangle a0 a1 b0 bridges them
/// with no beam on its two cross edges (as the generated sedan's seam bridges).
fn plates(detach: &str) -> String {
    format!(
        r#"{{ "t": {{
  "information": {{"name": "plates"}}, "slotType": "main",
  "nodes": [["id", "posX", "posY", "posZ"], {{"nodeWeight": 1, "collision": true}},
            ["a0", 0, 0, 0], ["a1", 1, 0, 0], ["a2", 0.5, 1, 0], ["b0", 0.5, 1.5, 0], ["b1", 1.5, 1.5, 0]],
  "beams": [["id1:", "id2:"], {{"beamSpring": 100000, "beamDamp": 0, "beamDeform": "FLT_MAX", "beamStrength": "FLT_MAX"}},
            ["a0", "a1"], ["a1", "a2"], ["a2", "a0"], ["b0", "b1"],
            {{"beamStrength": 1000, "breakGroup": "g1"}}, ["a2", "b0"],
            {{"breakGroup": "g2"}}, ["a2", "b1"], {{"breakGroup": ""}}],
  "triangles": [["id1:", "id2:", "id3:"], {detach} ["a0", "a1", "b0"], {{"rubbleDetach": []}}, ["a0", "a2", "a1"]]
}}}}"#
    )
}

fn load(text: &str) -> Result<ExplicitBeams, String> {
    let d = load_jbeam(&[("t.jbeam", text)], None)?;
    let settings = ExplicitBeamsSettings {
        drag: false,
        turbulence: false,
        ..Default::default()
    };
    Ok(ExplicitBeams::from_desc_jbeam_with(
        &d,
        JbeamWheels::Raycast,
        Vec3::ZERO,
        Vec3::ZERO,
        settings,
    )?
    .0)
}

fn beam(s: &ExplicitBeams, a: u32, b: u32) -> usize {
    s.beams
        .iter()
        .position(|x| (x.a, x.b) == (a, b) || (x.a, x.b) == (b, a))
        .unwrap()
}

#[test]
fn dies_once_every_fastening_let_go() {
    let s = load(&plates(r#"{"rubbleDetach": [["g1", "g2"]]},"#)).unwrap();
    assert_eq!(s.tri_detach.len(), 2);
    assert_eq!(
        s.tri_detach[1],
        Vec::<Vec<u32>>::new(),
        "the plate's own triangle has none"
    );
    let (g1, g2) = (beam(&s, 2, 3) as u32, beam(&s, 2, 4) as u32);
    assert_eq!(s.tri_detach[0], vec![vec![g1, g2]]);
    // The kill list holds a watcher of both groups (after every other beam, on one node,
    // no force); a fastening's break alone kills nothing.
    let w = *s.tri_breaks[0]
        .iter()
        .find(|&&j| j != u32::MAX && s.beams[j as usize].k == 0.0)
        .expect("a watcher in a kill slot");
    let wb = &s.beams[w as usize];
    assert_eq!((wb.a, wb.k, wb.c), (wb.b, 0.0, 0.0));
    assert!(
        !s.tri_killed(0, |j| j == g1 || j == g2),
        "the fastenings alone are not in the list"
    );
    assert!(s.tri_killed(0, |j| j == w));
}

/// One fastening breaks, the other holds: the bridge lives (the part is still on).
#[test]
fn one_fastening_of_two_keeps_it() {
    let mut s = load(&plates(r#"{"rubbleDetach": [["g1", "g2"]]},"#)).unwrap();
    let g2 = beam(&s, 2, 4);
    s.beams[g2].strength = f32::INFINITY;
    s.beams[g2].gate = f32::INFINITY;
    for i in [3usize, 4] {
        s.nodes[i].vel = Vec3::new(0.0, 60.0, 0.0);
    }
    for _ in 0..20 {
        s.frame();
    }
    assert!(s.beams[beam(&s, 2, 3)].broken && !s.beams[g2].broken);
    assert_eq!(s.tri_dead, vec![false, false]);
}

#[test]
fn without_detach_the_bridge_never_dies() {
    let s = load(&plates("")).unwrap();
    assert!(s.tri_detach.iter().all(Vec::is_empty));
    assert!(!s.tri_killed(0, |_| true) || s.tri_breaks[0].iter().any(|&j| j != u32::MAX));
    // The structure says what the rule must: the bridge spans two components and comes off
    // when both groups break; the audit finds it a ghost without its condition.
    let st = Structure::of(&s);
    assert_eq!(st.count, 2);
    let conds = detach_conditions(&s).unwrap();
    assert_eq!(conds[0].len(), 1);
    assert_eq!(conds[0][0].len(), 2);
    assert!(conds[0][0].iter().all(|u| matches!(u, Unit::Group(_))));
    assert!(conds[1].is_empty());
    assert!(audit(&s, 300).iter().any(|a| a.tri == 0 && a.ghost > 0));
    let fixed = load(&plates(r#"{"rubbleDetach": [["g1", "g2"]]},"#)).unwrap();
    assert!(
        audit(&fixed, 300).is_empty(),
        "with its condition: no ghost, no early death"
    );
}

#[test]
fn an_unknown_group_fails_the_load() {
    let e = load(&plates(r#"{"rubbleDetach": [["g1", "nope"]]},"#))
        .err()
        .unwrap();
    assert!(e.contains("nope"), "{e}");
}

#[test]
fn the_cpu_pass_kills_it_after_the_part_flies_off() {
    let mut s = load(&plates(r#"{"rubbleDetach": [["g1", "g2"]]},"#)).unwrap();
    // B thrown away at 60 m/s: both fastenings break, the bridge dies, the plate's own
    // triangle lives.
    for i in [3usize, 4] {
        s.nodes[i].vel = Vec3::new(0.0, 60.0, 0.0);
    }
    for _ in 0..20 {
        s.frame();
    }
    assert!(
        s.beams.iter().filter(|b| b.group != 0).all(|b| b.broken),
        "both fastenings broke"
    );
    assert_eq!(s.tri_dead, vec![true, false]);
}
