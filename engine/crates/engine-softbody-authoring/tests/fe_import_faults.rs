//! The conversion faults found on the real models (rulebook 12.ak-12.am), each rebuilt on a
//! synthetic deck (the box car with parts added; no real model's data) and caught by its audit
//! (`fe_import::audit`), with the default conversion's behaviour pinned beside it:
//!
//! - A1: a plastic radiator support behind the fascia is classed as a bumper cover by default
//!   (the fault as it stands), is reported, and the cover-face rule drops it.
//! - A2: a bumper beam group as deep as a beam and a radiator support gets no front-wall
//!   seeds and is reported; a beam-deep group gets them and is not.
//! - A3: a light node holding many mounts is reported; the box car has none.
//! - The layer of a crash's created energy from two sets of runs (default contact, velocity
//!   contact), on the values measured on the real models.
//!
//! `cargo test --release -p engine-softbody-authoring --test fe_import_faults -- --nocapture`

#[path = "fe_import_decks/mod.rs"]
mod decks;

use engine_softbody_authoring::authoring::fe_import::audit::{self, Layer};
use engine_softbody_authoring::authoring::fe_import::classify::{classify, Classification, Hints, Host};
use engine_softbody_authoring::authoring::fe_import::coarse::BeamRole;
use engine_softbody_authoring::authoring::fe_import::summary::Summary;
use engine_softbody_authoring::authoring::fe_import::{bumper, reduce};

/// [`decks::with_bumpers`] with a plastic radiator support (`tie bar module`, 6.3 kg) across
/// the car above the beam, its front 0.21 m behind the front cover's face, joined to the cover
/// and to both rails: wide, low and past the axle, as a cover is.
fn with_support_behind_the_fascia() -> Summary {
    let s = decks::add_parts(
        &decks::with_bumpers(),
        &[(9601, "tie bar module", 6.3, [-0.75, 0.45, 0.60], [0.75, 0.55, 0.89])],
        &[(9601, 9402, "rigid_body", [0.0, 0.50, 0.89]), (9601, 101, "rigid_body", [0.45, 0.45, 0.70]), (9601, 102, "rigid_body", [-0.45, 0.45, 0.70])],
    );
    let mut model = s.model.clone();
    let cover = model.parts[s.part_index[&9402]].material.clone();
    let p = &mut model.parts[s.part_index[&9601]];
    (p.material, p.thickness_m) = (cover, Some(0.004));
    let mut out = Summary::new(model, s.nodes.clone(), s.tris.clone()).unwrap();
    out.welds = s.welds.clone();
    out
}

fn group_of(s: &Summary, c: &Classification, id: i64) -> String {
    match c.host[s.part_index[&id]] {
        Host::Group(g) => c.groups[g].name.clone(),
        h => format!("{h:?}"),
    }
}

/// A1 (rulebook 12.am). The default classification still takes the support for a cover (the
/// rule that drops it is off: it moves the crash's energy fault to another car), and the audit
/// names it. The rule itself, on the same candidates, keeps the fascia and drops the support.
#[test]
fn a_plastic_support_behind_the_fascia_is_reported_as_no_cover() {
    let s = with_support_behind_the_fascia();
    let c = classify(&s, &Hints::default()).unwrap();
    assert_eq!(group_of(&s, &c, 9402), "bumper_F", "the fascia is the cover");
    assert_eq!(group_of(&s, &c, 9601), "bumper_F", "the default classification takes the support for a cover (the fault as it stands)");
    let found = audit::covers_off_the_face(&s, &c);
    println!("{found:?}");
    assert_eq!(found.len(), 1, "{found:?}");
    assert!(found[0].code == "A1" && found[0].what.contains("tie bar module") && found[0].what.contains("0.21 m"), "{found:?}");
    // the plain bumpers have no such part
    let plain = decks::with_bumpers();
    assert!(audit::covers_off_the_face(&plain, &classify(&plain, &Hints::default()).unwrap()).is_empty());
    // the rule on the two candidates: the fascia stays, the support goes
    let (fascia, support) = (s.part_index[&9402], s.part_index[&9601]);
    let z = |p: usize| (s.model.parts[p].box_lo_m.unwrap()[2], s.model.parts[p].box_hi_m.unwrap()[2]);
    let mut slots = vec![("bumper_F".to_string(), fascia, String::new()), ("bumper_F".to_string(), support, String::new())];
    audit::face_only(&mut slots, false, z);
    assert_eq!(slots.len(), 2, "off: every candidate stays");
    audit::face_only(&mut slots, true, z);
    assert_eq!(slots.iter().map(|x| x.1).collect::<Vec<_>>(), vec![fascia]);
    // a rear slot is judged from the rear: a part 0.2 m ahead of the rear face is no cover
    let mut rear = vec![("bumper_R".to_string(), 0, String::new()), ("bumper_R".to_string(), 1, String::new())];
    audit::face_only(&mut rear, true, |p| if p == 0 { (-3.75, -3.60) } else { (-3.55, -3.40) });
    assert_eq!(rear.iter().map(|x| x.1).collect::<Vec<_>>(), vec![0]);
}

/// A2 (rulebook 12.al). A beam group 0.26 m deep is a beam and a radiator support: no node of
/// its count is moved onto the front wall, and the audit says why; the 0.10 m beam gets its
/// front-wall seeds and no finding.
#[test]
fn a_beam_group_as_deep_as_a_radiator_support_gets_no_front_wall_seeds() {
    for (depth, deep) in [(0.10, false), (0.26, true)] {
        let s = decks::with_meshed_beam_deep(depth);
        let c = classify(&s, &Hints::default()).unwrap();
        let g = c.groups.iter().position(|g| g.name == "bumper_beam_F").expect("a bumper beam group");
        let d = audit::group_depth(&s, &c.groups[g].parts).unwrap();
        let seeds = bumper::front_seeds(&s, &c, g, &[]);
        let found = audit::deep_beam_groups(&s, &c);
        println!("depth {depth}: measured {d:.3} m, {} front-wall seeds, {found:?}", seeds.len());
        assert!((d - depth).abs() < 0.01, "the group's depth: {d}");
        assert_eq!(seeds.is_empty(), deep, "front-wall seeds at depth {depth}");
        assert_eq!(found.len(), deep as usize, "{found:?}");
        assert!(found.iter().all(|f| f.code == "A2" && f.what.contains("bumper_beam_F")));
        // and the reduced car: the deep group's nodes are spread through its depth, the beam's
        // stand on its front wall (`fe_import_reduce::a_bumper_beams_nodes_are_on_its_front_wall`)
        let r = reduce::reduce(&s, &reduce::Options::default()).unwrap();
        let behind = r.car.nodes.iter().filter(|n| n.part == "bumper_beam_F" && !n.name.contains("rg") && n.pos[2] < 0.95 + depth - 0.02).count();
        println!("  {behind} of its nodes behind the front wall");
        if deep {
            assert!(behind >= 4, "the support's nodes stay through its depth: {behind} behind the front wall");
        }
    }
}

/// A3 (rulebook 12.ak). A 0.29 kg node given three more mounts of other parts is reported; as
/// converted, the box car has no such node.
#[test]
fn a_light_node_holding_many_mounts_is_reported() {
    let r = reduce::reduce(decks::summary(), &reduce::Options::default()).unwrap();
    let before = audit::loaded_light_nodes(&r.car);
    println!("the box car: {before:?}");
    assert!(before.is_empty(), "{before:?}");
    let mut car = r.car.clone();
    let mount = car.beams.iter().find(|b| b.role == BeamRole::Mount).expect("the engine's mounts").clone();
    let part_of = |n: &str| car.nodes.iter().find(|x| x.name == n).unwrap().part.clone();
    let (lump, body) = if part_of(&mount.a) == "body" { (mount.b.clone(), mount.a.clone()) } else { (mount.a.clone(), mount.b.clone()) };
    assert_eq!(part_of(&body), "body", "a mount ends on the body");
    car.nodes.iter_mut().find(|n| n.name == body).unwrap().mass = 0.29;
    for _ in 0..3 {
        let mut b = mount.clone();
        (b.a, b.b) = (lump.clone(), body.clone());
        car.beams.push(b);
    }
    let found = audit::loaded_light_nodes(&car);
    println!("{found:?}");
    assert_eq!(found.len(), 1, "{found:?}");
    assert!(found[0].code == "A3" && found[0].what.starts_with(&body) && found[0].what.contains("0.29 kg"), "{found:?}");
    // the same mounts on a node heavy enough are no finding
    car.nodes.iter_mut().find(|n| n.name == body).unwrap().mass = 2.4;
    assert!(audit::loaded_light_nodes(&car).is_empty());
}

/// The synthetic decks convert with no A1 and no A2 finding at defaults: a finding on a real
/// model is the model's, not the audit's noise.
#[test]
fn the_plain_decks_have_no_finding() {
    let (bumpers, meshed) = (decks::with_bumpers(), decks::with_meshed_beam());
    for (name, s) in [("box car", decks::summary()), ("bumpers", &bumpers), ("meshed beam", &meshed)] {
        let c = classify(s, &Hints::default()).unwrap();
        let r = reduce::reduce(s, &reduce::Options::default()).unwrap();
        let found: Vec<_> = audit::run(s, &c, &r.car).into_iter().filter(|f| f.code != "A3").collect();
        println!("{name}: {found:?}");
        assert!(found.is_empty(), "{name}: {found:?}");
    }
}

/// Converter or contact: the layer of a crash's created energy, on the synchronised energy a
/// step (J, four S11 runs) measured on the real models on 2026-11-30 (rulebook 12.ak-12.am).
#[test]
fn the_layer_of_created_energy_from_two_contacts() {
    let floor = 1.0;
    // the Yaris with 12.ag's seeds: 370-419 J under the default contact, none under velocity
    // contact: the position step (the conversion's layout exposed it; the fix was the layout's)
    assert_eq!(audit::layer(&[419.0, 370.1, 379.4, 381.9], &[0.0; 4], floor), Layer::ContactStep);
    // the Camry at defaults: nothing past the floor under velocity contact
    assert_eq!(audit::layer(&[8.4, 6.8, 0.0, 0.0], &[0.0; 4], floor), Layer::ContactStep);
    // the fitted Yaris after 12.al: nothing either way
    assert_eq!(audit::layer(&[0.0; 4], &[0.0; 4], floor), Layer::None);
    // the Silverado: none by default, 16 J in one run with velocity contact
    assert_eq!(audit::layer(&[0.0; 4], &[0.0, 16.2, 0.0, 0.0], floor), Layer::VelocityContact);
    // the B3-fixed Taurus: 32-108 J by default, 19.5 kJ in one run with velocity contact
    assert_eq!(audit::layer(&[92.0, 62.7, 31.6, 108.3], &[19519.0, 53.5, 0.0, 47.1], floor), Layer::VelocityContact);
    // the same energy under both: not the contact step (the wheels, a beam law, the car's beams)
    assert_eq!(audit::layer(&[22.0, 24.7, 21.6, 23.0], &[21.0, 25.0, 22.0, 23.5], floor), Layer::NotContact);
    // under the floor is no finding
    assert_eq!(audit::layer(&[0.6, 0.0, 0.2, 0.0], &[0.0, 0.9, 0.0, 0.0], floor), Layer::None);
}
