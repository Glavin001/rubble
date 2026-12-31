//! Check both fenders on the emitted stock FE_FENDER_TAB=1 car after the arch
//! fit. The fit moves a front pickup after force sharing, so evaluate actual
//! resultant force in the final geometry rather than a pre-fit tensor bound.
mod kit_corner_fixture;
use engine_softbody::desc::BeamKind;
use engine_softbody_authoring::crash_templates;
use glam::Vec3;
use std::collections::{BTreeMap, BTreeSet};

#[test]
#[ignore = "requires the stock FE_FENDER_TAB=1 export in KIT_CORNER_RIG"]
fn fender_bolts_cannot_overpower_the_sheet_at_their_mounts() {
    let t =
        crash_templates::template_from_files("kit_midsize", &kit_corner_fixture::files()).unwrap();
    let d = &t.desc;
    let point = |i: u32| Vec3::from_array(d.nodes[i as usize].position).as_dvec3();
    for side in ["L", "R"] {
        let name = format!("fender_{side}");
        let fender = d.part(&format!("kit_midsize_{name}")).unwrap();
        // The stock steel is sufficiently thick for the Y13 effective width
        // to equal the full strip width. Braces carry half the face rating.
        let mut strip = 0_f64;
        let mut groups = BTreeMap::new();
        for b in &d.beams {
            let (a, c) = match (fender.nodes.contains(&b.a), fender.nodes.contains(&b.b)) {
                (false, false) => continue,
                (true, true) => {
                    if b.deform.is_finite() {
                        strip = strip.max(b.deform as f64);
                    }
                    continue;
                }
                (true, false) => (b.a, b.b),
                (false, true) => (b.b, b.a),
            };
            assert_eq!(b.kind, BeamKind::Normal);
            assert!(b.break_group != 0 && !b.break_group_passive);
            let site = &d.break_groups[b.break_group as usize - 1];
            assert!(site.starts_with(&format!("{name}_bolt_")));
            let fan = groups.entry(site).or_insert_with(Vec::new);
            let dir = (point(c) - point(a)).normalize();
            assert!((b.deform / b.strength - 0.8).abs() < 0.001);
            fan.push((a, dir * b.deform as f64));
        }
        assert_eq!(groups.len(), 3, "{name}: lost an independent site");
        assert!(strip > 0. && 2. * strip < 9600.);
        for (site, fan) in groups {
            assert_eq!(fan.iter().map(|x| x.0).collect::<BTreeSet<_>>().len(), 2);
            assert!((3..=6).contains(&fan.len()));
            // A convex norm on the link force box reaches its maximum at
            // some corner. Enumerate all axial load signs for these small fans.
            let peak = (0..1 << fan.len())
                .map(|bits| {
                    fan.iter()
                        .enumerate()
                        .map(|(i, &(_, f))| if bits & (1 << i) == 0 { f } else { -f })
                        .sum::<glam::DVec3>()
                        .length()
                })
                .fold(0., f64::max);
            println!("{site}: {peak:.1} N peak, {:.1} N section", 2. * strip);
            // As in kit_bumper_sites allow 0.5% for coordinate and force rounding.
            assert!(peak <= 2. * strip * 1.005, "{site}: overloaded sheet");
        }
    }
}
