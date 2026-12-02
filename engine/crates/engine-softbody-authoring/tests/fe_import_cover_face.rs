//! The cover-face rule switched on (`FE_COVER_FACE=1`, rulebook 12.am), in a test binary of its
//! own: the switch is the process's environment, which a binary's tests share.
//!
//! The synthetic deck is `fe_import_faults`'s: the box car's bumpers with a plastic radiator
//! support across the car, its front 0.21 m behind the front cover's face, joined to the cover
//! and to both rails.

#[path = "fe_import_decks/mod.rs"]
mod decks;

use engine_softbody_authoring::authoring::fe_import::audit;
use engine_softbody_authoring::authoring::fe_import::classify::{classify, Hints, Host, Kind};
use engine_softbody_authoring::authoring::fe_import::summary::Summary;

#[test]
fn with_the_rule_on_the_support_is_no_cover_and_every_mass_has_one_carrier() {
    std::env::set_var("FE_COVER_FACE", "1");
    let b = decks::add_parts(
        &decks::with_bumpers(),
        &[(9601, "tie bar module", 6.3, [-0.75, 0.45, 0.60], [0.75, 0.55, 0.89])],
        &[(9601, 9402, "rigid_body", [0.0, 0.50, 0.89]), (9601, 101, "rigid_body", [0.45, 0.45, 0.70]), (9601, 102, "rigid_body", [-0.45, 0.45, 0.70])],
    );
    let mut model = b.model.clone();
    let cover = model.parts[b.part_index[&9402]].material.clone();
    let p = &mut model.parts[b.part_index[&9601]];
    (p.material, p.thickness_m) = (cover, Some(0.004));
    let mut s = Summary::new(model, b.nodes.clone(), b.tris.clone()).unwrap();
    s.welds = b.welds.clone();

    let c = classify(&s, &Hints::default()).unwrap();
    let cover = c.groups.iter().position(|g| g.name == "bumper_F").expect("the front cover");
    let d = &c.decisions[s.part_index[&9601]];
    println!("{} -> {}: {}", d.name, d.host, d.reason);
    assert!(c.groups[cover].parts.contains(&s.part_index[&9402]), "the fascia is the cover's part");
    assert!(!c.groups[cover].parts.contains(&s.part_index[&9601]), "the support is not the cover's geometry: {}", d.reason);
    assert!(audit::covers_off_the_face(&s, &c).is_empty(), "nothing left for A1 to report");
    // every part's mass on the one group that carries it
    for (g, gr) in c.groups.iter().enumerate() {
        if matches!(gr.kind, Kind::Hub(_)) {
            continue;
        }
        let hosted: f64 = (0..s.model.parts.len()).filter(|&p| c.host[p] == Host::Group(g)).map(|p| s.model.parts[p].total_kg()).sum();
        assert!((hosted - gr.mass_kg).abs() < 1e-9, "{}: {} against {}", gr.name, gr.mass_kg, hosted);
    }
}
