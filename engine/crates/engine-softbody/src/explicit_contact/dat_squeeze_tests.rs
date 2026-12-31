//! A light sheet squeezed between the road and a heavier one in strict contact. The road and the
//! pair each undo part of the other's response, so they agree only in the limit, and to rounding.
//! Reduced from side 60 under strict's laws, where one such node left 41 steps unresolved.
use crate::desc::{SoftNode, SoftTriangle, SoftVehicleDesc};
use crate::explicit_beams::ExplicitBeams;
use crate::explicit_contact::{Dat, ExplicitBeamsWorld};
use glam::Vec3;

/// 0.2 s of a sheet falling at 3 m/s onto a 1 kg-a-node sheet 1 mm over the road: the steps left
/// unresolved, the least gap between the sheets and the deepest node under the road, in metres.
fn squeeze(road: f32, heavy: f32, gap: f32) -> (u64, f32, f32) {
    let sheet = |y: f32, size: f32, mass: f32, speed: f32| {
        let desc = SoftVehicleDesc {
            nodes: [[-size, y, -size], [size, y, -size], [0., y, size]].into_iter()
                .map(|position| SoftNode { position, mass, collision: true, contacter: true, ..Default::default() }).collect(),
            triangles: vec![SoftTriangle { nodes: [0, 1, 2], ..Default::default() }],
            ..Default::default()
        };
        let mut v = ExplicitBeams::new(&desc, Vec3::ZERO, -Vec3::Y * speed, Default::default());
        (v.ground, v.surface_contact) = (-road, true);
        v
    };
    let mut w = ExplicitBeamsWorld::new(vec![sheet(0.0011 + gap - road, 0.1, heavy, 3.), sheet(0.001 - road, 0.3, 1., 0.)]);
    let mut dat = Dat::new(0.08, 0.85);
    (dat.velocity, dat.require_deformable, dat.velocity_restitution) = (true, true, 0.);
    w.continuous = Some(dat);
    let (mut least, mut depth) = (f32::MAX, 0f32);
    for _ in 0..400 {
        w.step();
        let y = |v: usize| w.vehicles[v].positions().into_iter().map(move |p| p.y);
        least = least.min(y(0).fold(f32::MAX, f32::min) - y(1).fold(f32::MIN, f32::max));
        depth = y(0).chain(y(1)).fold(depth, |d, y| d.max(-road - y));
    }
    let ccd = &w.continuous.as_ref().unwrap().total.ccd;
    assert_eq!(ccd.rigid_projections, 0);
    (ccd.unresolved, least, depth)
}

#[test]
fn a_road_squeeze_resolves_and_keeps_its_gap() {
    // The sheets have no paint thickness: contact holds them 0.5 mm apart (`Dat::min_gap`), and
    // the impact may use part of it. Pairs used to be listed without that gap, and the heavy
    // sheet fell freely to a few microns. The solver's 1% slack a step then wore a held gap to
    // 0.03 mm, where strict contact stopped.
    for road in [0., 0.4867, 0.5467] {
        for heavy in [0.1, 0.5, 1.] {
            for gap in [0.0021, 0.0015, 0.0005] {
                let (unresolved, least, depth) = squeeze(road, heavy, gap);
                assert_eq!(unresolved, 0, "road {road}, {heavy} kg, {gap} m");
                assert!(least > 0.0002 && depth <= 0., "road {road}, {heavy} kg, {gap} m: gap {least}, depth {depth}");
            }
        }
    }
    // The control: 4 to 1 needs more exchanges than the budget. The road takes more of the gap
    // than the solver's slack, and each such step must be charged.
    assert!(squeeze(0., 4., 0.0015).0 > 0);
}
