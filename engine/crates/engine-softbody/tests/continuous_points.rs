//! An authored contact point outside the collision skin of its own vehicle
//! can still hit the other vehicle. Every crossing here takes just one step.
use engine_softbody::explicit_beams::*;
use engine_softbody::explicit_contact::{Dat, ExplicitBeamsWorld};
use glam::Vec3;

fn panel(y: f32) -> ExplicitBeams {
    let mut v = ExplicitBeams::empty(ExplicitBeamsSettings {
        drag: false,
        turbulence: false,
        ..Default::default()
    });
    v.ground = -1e3;
    v.two_body_contact = true;
    v.dissipative_contact = true;
    v.edge_contact = true;
    for (x, z) in [(-0.15, -0.15), (0.15, -0.15), (0.0, 0.3)] {
        v.nodes.push(Node {
            pos: Vec3::new(x, y, z),
            vel: Vec3::ZERO,
            force: Vec3::ZERO,
            mass: 1.0,
            friction: 1.0,
            flags: 0,
        });
    }
    v.triangles.push(Triangle {
        nodes: [0, 1, 2],
        wait: 0,
        idle: 0,
    });
    v.finish();
    v
}

fn strike(flags: u32, retired: bool, full: bool, velocity: bool) -> ExplicitBeamsWorld {
    strike_with_meter(flags, retired, full, velocity, false)
}

fn strike_with_meter(
    flags: u32,
    retired: bool,
    full: bool,
    velocity: bool,
    measure: bool,
) -> ExplicitBeamsWorld {
    // Stationary reference nodes. The only source of both the broad-phase
    // box overlap and the relative listing reach is the last node.
    let mut striker = panel(1.0);
    striker.nodes.push(Node {
        pos: Vec3::Y * 0.01,
        vel: -Vec3::Y * 40.0,
        flags,
        ..striker.nodes[0]
    });
    striker.finish();
    striker.retired = vec![false, false, false, retired];
    if full {
        striker.opt_in_full_contact();
    }
    let mut world = ExplicitBeamsWorld::new(vec![panel(0.0), striker]);
    let mut dat = Dat::new(0.08, 0.85);
    dat.velocity = velocity;
    dat.measure_energy = measure;
    world.continuous = Some(dat);
    world.frame(1);
    world
}

fn gap(world: &ExplicitBeamsWorld) -> f32 {
    let p = world.vehicles[0].positions();
    let n = (p[2] - p[0]).cross(p[1] - p[0]).normalize();
    (world.vehicles[1].positions()[3] - p[0]).dot(n)
}

#[test]
fn measured_work_matches_the_isolated_impact_in_both_response_modes() {
    for velocity in [false, true] {
        let world = strike_with_meter(NODE_CONTACTER, false, false, velocity, true);
        let control = strike(NODE_CONTACTER, false, false, velocity);
        for (a, b) in world.vehicles.iter().zip(&control.vehicles) {
            for (p, q) in a.nodes.iter().zip(&b.nodes) {
                assert_eq!(p.pos, q.pos);
                assert_eq!(p.vel, q.vel);
            }
        }
        let stats = world.continuous.unwrap().total;
        // No beams, uniform acceleration and zero net impulse. With no
        // opposing forces doing work, contact work equals kinetic change.
        assert!(stats.contact_work < -400.);
        assert!((stats.contact_work - stats.spec_ke).abs() < 1e-3);
    }
}

#[test]
fn intervehicle_contacter_keeps_its_side_even_without_an_incident_face() {
    for velocity in [false, true] {
        let free = strike(0, false, false, velocity);
        let momentum = |world: &ExplicitBeamsWorld| {
            world
                .vehicles
                .iter()
                .flat_map(|v| &v.nodes)
                .map(|n| n.vel * n.mass)
                .sum::<Vec3>()
        };
        for (flags, full) in [(NODE_CONTACTER, false), (0, true)] {
            let w = strike(flags, false, full, velocity);
            let stats = w.continuous.as_ref().unwrap().total;
            eprintln!(
                "velocity {velocity}, contact work {} J (CCD share {} J)",
                stats.spec_ke, stats.ccd.ke
            );
            // Velocity response may relist after the panel accelerates.
            assert_eq!(stats.pairs_vt, 1 + stats.relisted);
            assert_eq!(stats.ccd.unresolved, 0);
            assert!(gap(&w) >= 0.0);
            assert!(momentum(&w).distance(momentum(&free)) < 1e-4);
            // Contact can remove at most the closing energy. The beam
            // point is 1 kg, striking the centre of three 1 kg nodes,
            // so the reduced mass is 0.75 kg. spec_ke includes CCD work.
            let closing = 0.5 * 0.75 * 40.0_f64.powi(2);
            assert!((-closing - 1e-3..=1e-3).contains(&stats.spec_ke));
        }
    }
}

#[test]
fn collision_off_retired_and_non_contacters_are_excluded() {
    for (flags, retired, full) in [
        (NODE_NO_GROUND, false, true),
        (NODE_CONTACTER, true, false),
        (0, false, false),
    ] {
        let w = strike(flags, retired, full, false);
        assert_eq!(w.continuous.as_ref().unwrap().total.pairs_vt, 0);
        if !retired {
            assert!(gap(&w) < 0.0);
        }
    }
}

#[test]
fn internal_points_do_not_require_own_skin_clearance() {
    let mut v = panel(0.0);
    v.nodes.push(Node {
        pos: Vec3::Y * 0.0001,
        flags: NODE_CONTACTER,
        ..v.nodes[0]
    });
    v.finish();
    let mut world = ExplicitBeamsWorld::new(vec![v, panel(1.0)]);
    world.continuous = Some(Dat::new(0.08, 0.85));
    world.frame(1);
    assert_eq!(world.continuous.unwrap().total.pairs_vt, 0);
}
