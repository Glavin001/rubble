//! A material-point tab retains the original beam arms for topology.
//! An explicit release must own those arms and respect passive membership.
use engine_softbody::{
    explicit_beams::{ExplicitBeams, ExplicitBeamsSettings, ExplicitKind},
    jbeam::load_jbeam,
};
use glam::Vec3;
use serde_json::json;

const DIRECT: usize = 2;
const NEIGHBOUR: usize = 3;
const UNOWNED: usize = 4;
const BRIDGE: usize = 6;
const OVERFLOW: usize = 7;

/// Two disjoint triangle faces and three connecting braces. The first
/// face is supported by the tab. Its braces also depend on other groups.
fn fixture(active_bridge: bool) -> (ExplicitBeams, i32) {
    let source = json!({"fixture":{
        "slotType":"main",
        "nodes":[["id","posX","posY","posZ"], {"nodeWeight":1},
            ["a0",0.,0.,0.], ["a1",0.2,0.,0.], ["a2",0.,0.2,0.],
            ["b0",0.,0.,0.2], ["b1",0.2,0.,0.2], ["b2",0.,0.2,0.2]],
        "beams":[["id1:","id2:"],
            {"beamSpring":10000,"beamDamp":3,"beamDeform":10000,"beamStrength":20000},
            ["a0","a1",{"breakGroup":"tab"}],
            ["a1","a2",{"breakGroup":"tab"}],
            ["a2","a0",{"breakGroup":"tab","breakGroupType":1}],
            ["b0","b1",{"breakGroup":"neighbour"}],
            ["b1","b2",{"breakGroup":"unowned","breakGroupType":1}],
            ["b2","b0"],
            ["a0","b0",{"breakGroup":["neighbour","tab"],"breakGroupType":u8::from(!active_bridge)}],
            ["a1","b1",{"breakGroup":["neighbour","left","right","tab"],"breakGroupType":1}],
            ["a2","b2",{"breakGroup":"neighbour","breakGroupType":1}]],
        "triangles":[["id1:","id2:","id3:"],["a0","a1","a2"],["b0","b1","b2"]]
    }});
    let d = load_jbeam(&[("fixture.jbeam", &source.to_string())], None).unwrap();
    let (mut s, _) = ExplicitBeams::from_desc_jbeam(
        &d,
        Default::default(),
        Vec3::Y * 3.,
        Vec3::ZERO,
        ExplicitBeamsSettings {
            drag: false,
            turbulence: false,
            ..Default::default()
        },
    )
    .unwrap();
    let group = s.beams[0].group;
    assert!(group > 0);
    for b in &mut s.beams[..2] {
        assert_eq!(b.group, group);
        // As in the pull fixture, the tab takes over both force terms.
        b.k = 0.;
        b.c = 0.;
    }
    assert_eq!(s.beams[DIRECT].group, -group);
    assert!(s.beams[DIRECT].k > 0.);
    assert!(s.beams[NEIGHBOUR].group > 0 && s.beams[NEIGHBOUR].group != group);
    assert!(s.beams[UNOWNED].group < 0);
    let ext = &s.beam_ext[s.ext_of[BRIDGE] as usize - 1];
    assert_eq!(
        ext.extra_groups[0],
        if active_bridge { group } else { -group }
    );
    assert_eq!(s.passive_groups[&OVERFLOW], [group as u32]);
    assert_eq!(s.tri_dead, [false, false]);
    assert!(s.beams.iter().all(|b| !b.broken));
    (s, group)
}

fn rejects_without_mutation(s: &mut ExplicitBeams, group: i32) {
    let before = s.clone();
    assert!(
        s.release_tab_group(group).is_err(),
        "accepted group {group}"
    );
    assert_eq!(s.beams, before.beams);
    assert_eq!(s.nodes, before.nodes);
    assert_eq!(s.groups_last, before.groups_last);
    assert_eq!(s.groups_now, before.groups_now);
    assert_eq!(s.torn.now, before.torn.now);
    assert_eq!(s.tri_dead, before.tri_dead);
    assert_eq!(s.deform_state, before.deform_state);
}

#[test]
fn requires_a_positive_owned_group() {
    let (mut s, g) = fixture(false);
    for invalid in [0, -g, i32::MIN, i32::MAX, -s.beams[UNOWNED].group] {
        rejects_without_mutation(&mut s, invalid);
    }
}

#[test]
fn checks_every_active_arm_before_releasing_any_member() {
    let (mut s, g) = fixture(false);
    s.beams[1].k = 1.;
    rejects_without_mutation(&mut s, g);
    s.beams[1].k = 0.;
    s.beams[1].c = 1.;
    rejects_without_mutation(&mut s, g);
    s.beams[1].c = 0.;
    s.beams[1].kind = ExplicitKind::JbeamSupport;
    rejects_without_mutation(&mut s, g);
}

#[test]
fn cannot_bypass_a_live_arm_through_its_secondary_group() {
    let (mut s, g) = fixture(true);
    assert!(s.beams[BRIDGE].k > 0.);
    assert_eq!(s.beams[BRIDGE].group, s.beams[NEIGHBOUR].group);
    rejects_without_mutation(&mut s, g);
}

#[test]
fn release_follows_only_the_tab_and_its_passive_dependants_once() {
    let (mut s, g) = fixture(false);
    s.step();
    let nodes = s.nodes.clone();
    s.release_tab_group(g).unwrap();
    assert_eq!(s.nodes, nodes, "release must not move the panels");
    assert_eq!(s.groups_now, [g as u32]);
    rejects_without_mutation(&mut s, g);
    for pass in 0..=2 {
        for (index, b) in s.beams.iter().enumerate() {
            let member = [0, 1, DIRECT, BRIDGE, OVERFLOW].contains(&index);
            assert_eq!(b.broken, member, "beam {index} on pass {pass}");
        }
        if pass > 0 {
            assert_eq!(s.tri_dead, [true, false]);
            assert!(s.tri_torn(0) && !s.tri_torn(1));
            assert!(
                s.groups_now.is_empty(),
                "passive links set off another group"
            );
        }
        s.step();
    }
    rejects_without_mutation(&mut s, g);
}
