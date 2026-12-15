//! Check the two independent tyre-stop passes without running a full reduction.
use super::super::{classify::WheelDef, coarse::BeamKind, draft::DGroup};
use super::*;
use engine_vehiclegen::crash::Zone;

#[test]
fn skin_stops_only_reach_new_nodes_inside_tyre_width() {
    let mut d = Draft::default();
    for (name, kind) in [
        ("body", Kind::Body),
        ("hub", Kind::Hub(0)),
        ("door", Kind::Door),
    ] {
        d.groups.push(DGroup {
            name: name.into(),
            kind,
            zone: Zone::Other,
            mirror: None,
            prefix: name.into(),
        });
    }
    // Stock front wheel, in metres. The legacy carrier pass also accepts
    // inboard structural nodes outside the tread, which the skin pass must skip.
    let c = DVec3::new(0.80475, 0.3362, 0.);
    let wheel = WheelDef {
        name: "FL".into(),
        centre: c,
        radius: 0.3362,
        width: 0.21,
        front: true,
        wheel_kg: 20.,
        hub_kg: 30.,
    };
    let inner = d.node(1, "ai".into(), c - DVec3::X * HUB_HALF, false);
    let outer = d.node(1, "ao".into(), c + DVec3::X * HUB_HALF, false);
    let old = d.node(0, "rail".into(), c + DVec3::new(-0.15, 0., 0.4), true);
    let snapped = d.node(0, "existing".into(), c + DVec3::Z * 0.5, true);
    add_stops(&mut d, 1, c, &wheel, TYRE_STOP_REACH, None);
    assert_eq!(d.beams.len(), 1);
    assert!(d.has(inner, old));
    let old_precomp = d.precomp[&0];

    let first = d.nodes.len();
    d.move_node(snapped, c + DVec3::Z * 0.4);
    let arch = d.node(0, "arch".into(), DVec3::new(0.9048, 0.4383, -0.4055), true);
    d.node(
        0,
        "outside".into(),
        DVec3::new(0.9125, 0.7255, -0.0477),
        true,
    );
    d.node(0, "far".into(), c + DVec3::Z * 0.48, true);
    d.node(2, "door".into(), c - DVec3::Z * 0.4, true);
    let brace = d.node(0, "brace".into(), c + DVec3::Y * 0.4, false);
    d.rigid.insert(brace);
    add_stops(&mut d, 1, c, &wheel, TYRE_STOP_REACH, Some(first));
    assert_eq!(d.beams.len(), 2);
    assert_eq!(d.precomp[&0], old_precomp);
    assert!(d.has(outer, arch));
    assert!(matches!(d.beams[1].kind, BeamKind::Support));
    assert!(matches!(d.beams[1].role, BeamRole::Stop));
    let clearance = 0.1021_f64.hypot(0.4055) - wheel.radius;
    let gap = (1. - d.precomp[&1]) * d.len(outer, arch);
    assert!((gap - clearance).abs() < 1e-12);
}
