//! Internal structure against panels, reduced from two head-on crashes that contact held together.
//! A bumper bar left through its own cover and passed behind the other car's panel. A panel's edge
//! swept through the beams of a rail node and ended up behind it.
use crate::desc::{BeamKind, SoftBeam, SoftNode, SoftTriangle, SoftVehicleDesc};
use crate::explicit_beams::{ExplicitBeams, ExplicitBeamsSettings};
use crate::explicit_contact::{Dat, ExplicitBeamsWorld};
use glam::Vec3;

const SPEED: f32 = 5.;
const POINT: f32 = 2.;
const CORNER: f32 = 1.;

/// 50 ms of a 2 kg point `off` metres to the side of the centre of a panel of three 1 kg nodes,
/// `gap` in front of it: the point's distance past the panel's plane, and both speeds along it.
fn throw(strict: bool, bodies: usize, off: f32, gap: f32) -> (f32, f32, f32) {
    let node = |position, mass| SoftNode { position, mass, collision: true, contacter: true, ..Default::default() };
    let r = 0.3 * 3f32.sqrt() / 2.;
    let desc = SoftVehicleDesc {
        nodes: vec![node([0., 0.3, 0.], CORNER), node([-r, -0.15, 0.], CORNER), node([r, -0.15, 0.], CORNER), node([off, 0., -gap], POINT)],
        triangles: vec![SoftTriangle { nodes: [0, 1, 2], ..Default::default() }],
        ..Default::default()
    };
    let cars = (0..bodies).map(|k| {
        let mut v = ExplicitBeams::new(&desc, Vec3::new(5. * k as f32, 10., 0.), Vec3::ZERO, ExplicitBeamsSettings { drag: false, ..Default::default() });
        v.surface_contact = true;
        v.nodes[3].vel = Vec3::Z * SPEED;
        v
    });
    let mut w = ExplicitBeamsWorld::new(cars.collect());
    let mut dat = Dat::new(0.08, 0.85);
    (dat.velocity, dat.require_deformable, dat.velocity_laws, dat.velocity_restitution) = (true, strict, strict, 0.);
    w.continuous = Some(dat);
    for _ in 0..100 {
        w.step();
    }
    let n = &w.vehicles[0].nodes;
    let panel = |f: fn(&crate::explicit_beams::Node) -> f32| (f(&n[0]) + f(&n[1]) + f(&n[2])) / 3.;
    assert_eq!(w.continuous.as_ref().unwrap().total.ccd.rigid_projections, 0);
    (n[3].pos.z - panel(|n| n.pos.z), n[3].vel.z, panel(|n| n.vel.z))
}

#[test]
fn an_internal_point_stays_inside_its_own_skin() {
    // Struck at its centre without restitution, the panel and the point leave together at the
    // speed momentum gives them. Alone or beside another body, from 20 mm or from 0.3 mm (closer
    // than the skin's own 2 mm), the point stays on its side.
    let together = POINT * SPEED / (POINT + 3. * CORNER);
    for bodies in [1, 2] {
        for gap in [0.02, 0.0003] {
            let (past, point, panel) = throw(true, bodies, 0., gap);
            assert!(past < 0., "{bodies} bodies, {gap} m: {past} m past its own skin");
            assert!((point - together).abs() < 1e-3 && (panel - together).abs() < 1e-3, "{bodies} bodies, {gap} m: {point} and {panel} m/s, not {together}");
        }
    }
    // The controls: past the panel's edge nothing stops it, and ordinary contact does not check
    // its own skin at all, so the point goes through without a push.
    for (strict, off) in [(true, 0.4), (false, 0.)] {
        let (past, point, panel) = throw(strict, 2, off, 0.02);
        assert!(past > 0.2 && (point - SPEED).abs() < 1e-3 && panel.abs() < 1e-3, "{past} m, {point} and {panel} m/s");
    }
}

/// 30 ms of a panel of three 1 kg nodes flying edge first at the middle of another body's bar,
/// `aside` metres past its end: the bar's speed, the panel's leading edge's, and how far the edge
/// is past the bar.
fn sweep(strict: bool, aside: f32) -> (f32, f32, f32, usize) {
    sweep_past(BeamKind::Normal, strict, aside)
}

fn sweep_past(kind: BeamKind, strict: bool, aside: f32) -> (f32, f32, f32, usize) {
    let node = |position| SoftNode { position, mass: CORNER, collision: true, contacter: true, ..Default::default() };
    let settings = ExplicitBeamsSettings { drag: false, ..Default::default() };
    let panel = SoftVehicleDesc {
        nodes: vec![node([-0.3, 0., -0.02]), node([0.3, 0., -0.02]), node([0., 0., -0.5])],
        triangles: vec![SoftTriangle { nodes: [0, 1, 2], ..Default::default() }],
        ..Default::default()
    };
    // The bar stands across the edge, off its own body's skin, which is a metre behind.
    let bar = SoftVehicleDesc {
        nodes: vec![node([0., aside - 0.1, 0.]), node([0., aside + 0.1, 0.]), node([-0.3, 0., 1.]), node([0.3, 0., 1.]), node([0., 0.3, 1.])],
        beams: vec![SoftBeam { a: 0, b: 1, kind, spring: 1.0e5, damp: 10., ..Default::default() }],
        triangles: vec![SoftTriangle { nodes: [2, 3, 4], ..Default::default() }],
        ..Default::default()
    };
    let body = |desc, vel| {
        let mut v = ExplicitBeams::new(desc, Vec3::Y * 10., vel, settings);
        v.surface_contact = true;
        v
    };
    let mut w = ExplicitBeamsWorld::new(vec![body(&panel, Vec3::Z * SPEED), body(&bar, Vec3::ZERO)]);
    let mut dat = Dat::new(0.08, 0.85);
    (dat.velocity, dat.require_deformable, dat.velocity_laws, dat.velocity_restitution) = (true, strict, strict, 0.);
    w.continuous = Some(dat);
    let mut crossed = 0;
    for _ in 0..60 {
        w.step();
        crossed = crossed.max(w.mesh_crossings());
    }
    let mean = |v: usize, f: fn(&crate::explicit_beams::Node) -> f32| (f(&w.vehicles[v].nodes[0]) + f(&w.vehicles[v].nodes[1])) / 2.;
    (mean(1, |n| n.vel.z), mean(0, |n| n.vel.z), mean(0, |n| n.pos.z) - mean(1, |n| n.pos.z), crossed)
}

#[test]
fn a_panel_edge_does_not_pass_through_an_internal_member() {
    // Edge and bar meet at their middles with the same two nodes each, so without restitution
    // they leave at half the speed. The panel's third node trails and is not touched.
    let (bar, edge, past, crossed) = sweep(true, 0.);
    assert!((bar - SPEED / 2.).abs() < 1e-2 && (edge - SPEED / 2.).abs() < 1e-2, "{bar} and {edge} m/s");
    assert!(past < 0. && crossed == 0, "edge {past} m past the bar, {crossed} crossings");
    // The controls: past the bar's end the panel flies on, and ordinary contact lets the panel
    // through the bar without a push.
    for (strict, aside) in [(true, 0.2), (false, 0.)] {
        let (bar, edge, past, _) = sweep(strict, aside);
        assert!(past > 0.1 && bar.abs() < 1e-3 && (edge - SPEED).abs() < 1e-3, "{past} m, {bar} and {edge} m/s");
    }
}

/// The same with a support in place of the bar. A support only pushes two parts apart when they
/// press together, so nothing is there for an edge to meet: the panel flies on and the two points
/// stay at rest. Kit, 100 km/h head on, 2 mm over: one car's hood edge caught on the support between
/// the other's hood and body, which pulled with 19 kN, and the cars could not back apart.
#[test]
fn a_panel_edge_passes_between_two_parts_a_support_holds_apart() {
    let (bar, edge, past, crossed) = sweep_past(BeamKind::Support, true, 0.);
    assert!(past > 0.1 && bar.abs() < 1e-3 && (edge - SPEED).abs() < 1e-3 && crossed == 0, "{past} m, {bar} and {edge} m/s, {crossed} crossings");
}
