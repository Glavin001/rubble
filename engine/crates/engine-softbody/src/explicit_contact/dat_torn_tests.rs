//! What still collides of a triangle of sheet that tears along one side. The metal parted there, so
//! that side is open. Its other two sides are whole metal, and nothing may pass through them.
use crate::desc::{SoftBeam, SoftNode, SoftTriangle, SoftVehicleDesc};
use crate::explicit_beams::{ExplicitBeams, ExplicitBeamsSettings, Node};
use crate::explicit_contact::{Dat, ExplicitBeamsWorld};
use glam::Vec3;

const SPEED: f32 = 5.;

/// 6 ms of another body's edge flying at the middle of side `at` of a triangle of three 1 kg nodes,
/// across it, one end over the face and the other outside it, `torn` naming the sides that broke:
/// the side's speed, the edge's, the edge's distance past it and the kinetic energy lost.
fn strike(strict: bool, torn: &[usize], at: usize) -> (f32, f32, f32, f32) {
    let node = |p: Vec3| SoftNode {
        position: p.to_array(),
        mass: 1.,
        collision: true,
        contacter: true,
        ..Default::default()
    };
    let face = [
        Vec3::new(-0.2, 0., 0.),
        Vec3::new(0.2, 0., 0.),
        Vec3::new(0., 0.3, 0.),
    ];
    let side = |k: usize| (face[k], face[(k + 1) % 3]);
    let sheet = SoftVehicleDesc {
        nodes: face.map(node).to_vec(),
        beams: (0..3)
            .map(|k| SoftBeam {
                a: k as u32,
                b: (k as u32 + 1) % 3,
                spring: 1.0e4,
                damp: 0.,
                ..Default::default()
            })
            .collect(),
        triangles: vec![SoftTriangle {
            nodes: [0, 1, 2],
            break_sides: 7,
            ..Default::default()
        }],
        ..Default::default()
    };
    let (p, q) = side(at);
    let (mid, out) = (0.5 * (p + q), (q - p).cross(Vec3::Z).normalize());
    let gap = Vec3::Z * 0.005;
    let edge = SoftVehicleDesc {
        nodes: vec![
            node(mid - 0.08 * out - gap),
            node(mid + 0.08 * out - gap),
            node(mid + 0.5 * out - Vec3::Z * 0.4),
        ],
        triangles: vec![SoftTriangle {
            nodes: [0, 1, 2],
            ..Default::default()
        }],
        ..Default::default()
    };
    let body = |desc, vel| {
        let mut v = ExplicitBeams::new(
            desc,
            Vec3::Y * 10.,
            vel,
            ExplicitBeamsSettings {
                drag: false,
                ..Default::default()
            },
        );
        v.surface_contact = true;
        v
    };
    let mut w =
        ExplicitBeamsWorld::new(vec![body(&sheet, Vec3::ZERO), body(&edge, Vec3::Z * SPEED)]);
    w.vehicles[0].add_truck_triangle_breaks(&sheet);
    for &k in torn {
        w.vehicles[0].beams[k].broken = true;
    }
    let mut dat = Dat::new(0.08, 0.85);
    (
        dat.velocity,
        dat.require_deformable,
        dat.velocity_restitution,
    ) = (true, strict, 0.);
    w.continuous = Some(dat);
    let kinetic = |w: &ExplicitBeamsWorld| {
        w.vehicles
            .iter()
            .flat_map(|v| &v.nodes)
            .map(|n| 0.5 * n.mass * n.vel.length_squared())
            .sum::<f32>()
    };
    let before = kinetic(&w);
    for _ in 0..12 {
        w.step();
        assert_eq!(
            (w.mesh_crossings(), w.vehicles[0].tri_torn(0)),
            (0, !torn.is_empty())
        );
    }
    let mean = |v: usize, a: usize, b: usize, f: fn(&Node) -> f32| {
        0.5 * (f(&w.vehicles[v].nodes[a]) + f(&w.vehicles[v].nodes[b]))
    };
    let of = |f: fn(&Node) -> f32| (mean(0, at, (at + 1) % 3, f), mean(1, 0, 1, f));
    let ((va, vb), (xa, xb)) = (of(|n| n.vel.z), of(|n| n.pos.z));
    (va, vb, xb - xa, before - kinetic(&w))
}

#[test]
fn a_torn_triangle_keeps_its_whole_sides_and_opens_where_it_broke() {
    for strict in [false, true] {
        // Two edges of two 1 kg nodes meet at their middles: without restitution they leave at half
        // the speed, and of the 25 J the edge brought, 12.5 J is gone.
        for (torn, at) in [(&[0][..], 2), (&[0], 1), (&[0, 1], 2)] {
            let (side, edge, past, lost) = strike(strict, torn, at);
            assert!(
                (side - 2.5).abs() < 0.02 && (edge - 2.5).abs() < 0.02,
                "torn {torn:?}, side {at}: {side} and {edge} m/s"
            );
            assert!(
                past < 0. && (lost - 12.5).abs() < 0.1,
                "torn {torn:?}, side {at}: {past} m past, {lost} J lost"
            );
        }
        // The whole sheet stops it there too, and with its third corner, as the end over the face
        // rests on it.
        let (side, edge, past, lost) = strike(strict, &[], 2);
        assert!(
            past < 0. && (side - edge).abs() < 0.02 && side < 2.5 && lost > 0.,
            "whole: {side} and {edge} m/s, {past} m past, {lost} J lost"
        );
        // Where the metal parted there is a gap, and what flies at it goes through without a push.
        for (torn, at) in [(&[0][..], 0), (&[0, 1, 2], 2)] {
            let (side, edge, past, lost) = strike(strict, torn, at);
            assert!(
                past > 0.02
                    && side.abs() < 1e-3
                    && (edge - SPEED).abs() < 1e-3
                    && lost.abs() < 0.05,
                "torn {torn:?}, side {at}: {side} and {edge} m/s, {past} m, {lost} J"
            );
        }
    }
}
