//! First impulse for a single, central, frictionless elastic hit. At
//! impact the two relaxed shear joints have no impulsive reaction.
//! Resolve only the translating mode of the middle block, then hand its
//! measured momentum to the stress solver exactly once. The face's drift
//! is discarded, since the stress solver integrates this same interval.
use super::*;
use engine_softbody::{
    explicit_beams::{Triangle, NODE_CONTACTER},
    explicit_contact::{Dat, ExplicitBeamsWorld},
};

pub(super) fn strike(
    engine: &EngineCoupledSolver,
    x: f32,
    speed: f32,
) -> (Option<ContactImpulse>, f32, f32) {
    let mut nose = rail(x, speed);
    // Both participants fall freely. Gravity changes only the common Y
    // motion. No lateral kick or torque may hide in the scalar balance.
    nose.nodes[0].flags = NODE_CONTACTER;
    let centre = engine.solver.chunk_position(0, 1);
    let front = Vec3::from_array(centre.to_array().map(|v| v as f32)) - 0.1 * Vec3::Z;
    // The centre has barycentric weights 1/4, 1/4, 1/2. Use these
    // fractions of the block mass so the impulse translates the whole
    // face without introducing an artificial bending or spin mode.
    let mut face = ExplicitBeams::empty(ExplicitBeamsSettings {
        fast_inv_sqrt: false,
        drag: false,
        turbulence: false,
        ..Default::default()
    });
    for (a, b, mass) in [(-0.1, -0.1, 4.), (0.1, -0.1, 4.), (0., 0.1, 8.)] {
        face.nodes.push(Node {
            mass,
            pos: front + Vec3::new(a, b, 0.),
            vel: Vec3::ZERO,
            force: Vec3::ZERO,
            friction: 0.,
            flags: 0,
        });
    }
    face.triangles.push(Triangle {
        nodes: [0, 1, 2],
        wait: 0,
        idle: 0,
    });
    for body in [&mut nose, &mut face] {
        body.ground = -100.;
        body.surface_contact = true;
        body.edge_contact = true;
        body.two_body_contact = true;
        body.vehicle_contact_range = Some(0.0005);
        body.finish();
    }
    let mut world = ExplicitBeamsWorld::new(vec![nose, face]);
    let mut dat = Dat::new(0.08, 0.85);
    dat.measure_energy = true;
    dat.velocity = true;
    dat.surface_impacts = true;
    dat.velocity_restitution = 1.;
    world.continuous = Some(dat);
    world.enable_ledger();
    world.step();
    let stats = &world.continuous.as_ref().unwrap().total;
    let rail = &world.vehicles[0];
    let face = &world.vehicles[1];
    let nose = rail.nodes[0];
    let j: f64 = face
        .nodes
        .iter()
        .map(|n| f64::from(n.mass) * f64::from(n.vel.z))
        .sum();
    eprintln!(
        "face J={j}, work={} J, nose={}",
        stats.contact_work, nose.vel.z
    );
    assert_eq!(stats.ccd.unresolved, 0);
    let gravity = rail.nodes[1].vel.y;
    for n in rail.nodes.iter().chain(&face.nodes) {
        assert!(n.vel.x.abs() < 1e-6 && (n.vel.y - gravity).abs() < 1e-6);
    }
    let gap = face.nodes[0].pos.z + face.origin.z - (nose.pos.z + rail.origin.z);
    assert!(stats.contact_work.abs() < 1e-4);
    assert!((speed - rail.nodes[1].vel.z).abs() < 1e-6);
    assert!((j + f64::from(M * (nose.vel.z - speed))).abs() < 2e-5);
    assert!(face
        .nodes
        .iter()
        .all(|n| (f64::from(n.vel.z) - j / 16.).abs() < 1e-6));
    if x != 0. {
        assert!(gap < 0., "miss must cross the plane outside the support");
        assert_eq!(j, 0.);
        assert!(!rail.beams[0].bent());
        return (None, 0., 0.);
    }
    assert!(gap > 0., "nose must stay on the incident side");
    assert!((j / 16. - f64::from(nose.vel.z) - f64::from(speed)).abs() < 1e-5);
    let set = LENGTH - rail.beams[0].rest;
    assert!(
        !rail.beams[0].broken
            && (set - (STEP * (speed - nose.vel.z) - YIELD / K).max(0.)).abs() < 1e-6,
        "set {set}"
    );
    let loss = 0.5 * M * (speed * speed - nose.vel.z * nose.vel.z);
    (
        Some(ContactImpulse {
            structure: 0,
            chunk: 1,
            point: V::from_array(front.to_array().map(f64::from)),
            impulse: V::Z * j,
            other_mass: M.into(),
            approach_speed: speed.into(),
            other_modulus: 2e11,
            other_radius: 0.05,
            crush: None,
            other: Some(1),
        }),
        set,
        loss,
    )
}
