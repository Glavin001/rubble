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
    let mut world = approach(flags, retired, full, velocity, measure);
    world.frame(1);
    world
}

fn approach(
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
    world
}

#[test]
fn continuous_node_work_is_not_ground_work_with_or_without_the_dat_meter() {
    for velocity in [false, true] {
        for measure in [false, true] {
            let mut world = approach(NODE_CONTACTER, false, false, velocity, measure);
            // Tilt the whole fixture so both ground components would be polluted.
            let turn = glam::Quat::from_rotation_z(0.7);
            for car in &mut world.vehicles {
                for node in &mut car.nodes {
                    node.pos = turn * node.pos;
                    node.vel = turn * node.vel;
                }
            }
            let mut control = world.clone();
            control.frame(1);
            world.enable_ledger();
            let initial = world.ledger.as_ref().unwrap().kinetic;
            world.frame(1);
            for (a, b) in world.vehicles.iter().zip(&control.vehicles) {
                for (p, q) in a.nodes.iter().zip(&b.nodes) {
                    assert_eq!(p.pos, q.pos);
                    assert_eq!(p.vel, q.vel);
                }
            }
            let ledger = world.ledger.as_ref().unwrap();
            let change = ledger.kinetic - initial;
            // Only the contact impulse acts. The reduced mass is 0.75 kg,
            // so no more than 600 J of normal energy can be dissipated.
            assert!((-600.001..-400.).contains(&change));
            assert!((ledger.w_continuous - change).abs() < 1e-3);
            assert!(ledger.w_ground_vertical.abs() < 1e-3);
            assert!(ledger.w_ground_horizontal.abs() < 1e-3);
            assert!((ledger.kinetic_change() - change).abs() < 1e-3);
            let measured = world.continuous.as_ref().unwrap().total.contact_work;
            if measure {
                assert!((ledger.w_continuous - measured).abs() < 1e-3);
            } else {
                assert_eq!(measured, 0.);
            }
        }
    }
}

#[test]
fn continuous_impulse_uses_the_whole_step_mean_velocity() {
    let mut world = approach(NODE_CONTACTER, false, false, false, false);
    // A known impulse during the node pass takes the incoming point from
    // -40 to -45 m/s before contact. Its work uses the same mean velocity.
    world.vehicles[1].nodes[3].force = -Vec3::Y * (5. / STEP);
    world.enable_ledger();
    let initial = world.ledger.as_ref().unwrap().kinetic;
    world.step();
    let end = f64::from(world.vehicles[1].nodes[3].vel.y);
    let applied = -5. * (-40. + end) / 2.;
    let ledger = world.ledger.as_ref().unwrap();
    assert!(ledger.w_continuous < -400.);
    assert!((ledger.w_continuous + applied - (ledger.kinetic - initial)).abs() < 1e-3);
    assert!(ledger.w_ground_vertical.abs() < 1e-3);
}

#[test]
fn ground_and_continuous_contact_split_the_same_nodes_work() {
    let mut hit = approach(NODE_CONTACTER, false, false, false, false);
    hit.vehicles[0].ground = 0.001;
    for n in &mut hit.vehicles[0].nodes {
        n.vel = Vec3::new(4., -5., 0.);
    }
    // Without the continuous response, the ground is the only force on
    // the initially unloaded panel. Recover its impulse independently.
    let mut ground = hit.clone();
    ground.continuous = None;
    ground.enable_ledger();
    ground.step();
    assert_eq!(ground.ledger.as_ref().unwrap().w_continuous, 0.);

    hit.enable_ledger();
    let initial = hit.ledger.as_ref().unwrap().kinetic;
    hit.step();
    let ledger = hit.ledger.as_ref().unwrap();
    let mut work = glam::DVec3::ZERO;
    for (p, q) in ground.vehicles[0].nodes.iter().zip(&hit.vehicles[0].nodes) {
        let start = Vec3::new(4., -5., 0.);
        work += f64::from(p.mass) * (p.vel - start).as_dvec3() * (q.vel + start).as_dvec3() * 0.5;
    }
    assert!(work.y.abs() > 1. && work.x.abs() > 1.);
    assert!((ledger.w_ground_vertical - work.y).abs() < 1e-3);
    assert!((ledger.w_ground_horizontal - work.x - work.z).abs() < 1e-3);
    assert!(ledger.w_continuous < -100.);
    assert!((ledger.kinetic_change() - (ledger.kinetic - initial)).abs() < 1e-3);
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

#[test]
fn free_strut_sweeps_panel_edge_only_while_intact() {
    // The tilted strut crosses the rim at z = -150 mm halfway through a
    // 20 mm step. Neither endpoint approaches the panel. Its signed gap
    // along the common normal must not invert. Check independently of CCD.
    for reverse in [false, true] {
        let mut wire = panel(0.);
        wire.triangles.clear();
        wire.nodes.truncate(2);
        for (n, dy) in wire.nodes.iter_mut().zip([-0.1, 0.1]) {
            n.pos = Vec3::new(0., 0.01 + dy, -0.15 + 2. * dy);
            n.vel = -40. * Vec3::Y;
            n.flags = NODE_CONTACTER | NODE_NO_GROUND;
        }
        let rest = wire.nodes[0].pos.distance(wire.nodes[1].pos);
        wire.beams.push(Beam::new(
            0,
            1,
            ExplicitKind::JbeamPlain,
            ExplicitType::Deformable,
            1000.,
            0.,
            rest,
            f32::INFINITY,
            f32::INFINITY,
            0.,
        ));
        wire.finish();
        for mode in ["intact", "broken", "retired", "off", "point only"] {
            let mut v = wire.clone();
            match mode {
                "broken" => v.beams[0].broken = true,
                "retired" => v.retired = vec![false, true],
                "off" => v.edge_contact = false,
                "point only" => v.nodes[1].flags = NODE_NO_GROUND,
                _ => {}
            }
            v.finish();
            let mut bodies = vec![panel(0.), v];
            if reverse {
                bodies.reverse();
            }
            let mut w = ExplicitBeamsWorld::new(bodies);
            let mut dat = Dat::new(0.08, 0.85);
            dat.velocity = true;
            dat.measure_energy = true;
            w.continuous = Some(dat);
            let momentum = |w: &ExplicitBeamsWorld| -> Vec3 {
                w.vehicles
                    .iter()
                    .flat_map(|v| &v.nodes)
                    .map(|n| n.mass * n.vel)
                    .sum()
            };
            let initial = momentum(&w);
            w.frame(1);
            let [a, b] = [
                &w.vehicles[reverse as usize],
                &w.vehicles[!reverse as usize],
            ];
            let edge = |v: &ExplicitBeams| v.nodes[1].pos - v.nodes[0].pos;
            let normal = edge(b).cross(edge(a)).normalize();
            let gap = normal.dot(b.nodes[0].pos - a.nodes[0].pos);
            let stats = &w.continuous.as_ref().unwrap().total;
            if mode == "intact" {
                assert!(gap >= 0., "strut crossed by {} m", -gap);
                assert_eq!(w.mesh_crossings(), 0);
                assert!(stats.ccd.hits > 0 && stats.ccd.unresolved == 0);
                assert!(momentum(&w).distance(initial) < 1e-4);
                // At midpoint each side has effective mass 2 kg, so
                // normal relative energy is 1/2 * 1 kg * (40 * 2/sqrt(5))².
                assert!((-640.001..=0.001).contains(&stats.contact_work));
            } else {
                assert!(gap < 0., "{mode}");
                assert_eq!(stats.ccd.hits, 0, "{mode}");
            }
        }
    }
}

// A candidate in the proximity band is not necessarily a collision.
// The free point starts 10 mm above the centroid. In one 0.5 ms step
// it can approach to 1 mm, coast parallel, withdraw, or cross. Uniform
// gravity cancels from the relative motion. Reverse the winding and
// boost both bodies so a test of absolute velocity cannot pass.
#[test]
fn near_contact_requires_closure() {
    for velocity in [false, true] {
        for reverse in [false, true] {
            for boost in [0., 32.] {
                for speed in [-40., -18., 0., 18.] {
                    let mut w = approach(NODE_CONTACTER, false, false, velocity, true);
                    if reverse {
                        w.vehicles[0].triangles[0].nodes.swap(0, 1);
                    }
                    for car in &mut w.vehicles {
                        for p in &mut car.nodes {
                            p.vel = Vec3::new(4., boost, -2.);
                        }
                    }
                    w.vehicles[1].nodes[3].vel.y += speed;
                    let mut free = w.clone();
                    free.continuous = None;
                    free.step();
                    w.step();
                    let work = w.continuous.as_ref().unwrap().total.contact_work;
                    let predicted = 0.01 + speed * STEP;
                    assert!((gap(&free) - predicted).abs() < 1e-7);
                    if predicted > 0. {
                        assert_eq!(work, 0.);
                        for (a, b) in w.vehicles.iter().zip(&free.vehicles) {
                            for (p, q) in a.nodes.iter().zip(&b.nodes) {
                                assert_eq!(p.vel, q.vel);
                                assert_eq!(p.pos, q.pos);
                            }
                        }
                    } else {
                        // A positive control excludes simply ignoring this pair.
                        // The 1 kg tip sees three equal 1 kg vertices at the
                        // centroid. At most 1/2 (3/4 kg) (40 m/s)^2 can be lost.
                        let dy = w.vehicles[1].positions()[3].y - w.vehicles[0].positions()[0].y;
                        eprintln!("near impact velocity={velocity} reversed={reverse} boost={boost} gap={dy} work={work} J");
                        assert!(dy >= -1e-7 && dy <= 0.01 + 1e-7);
                        let impulse = w.vehicles[1].nodes[3].vel - free.vehicles[1].nodes[3].vel;
                        // Relative speed must rise from -40 to at least -20
                        // to avoid a crossing. No restitution is requested.
                        // A two-ulp transverse error on the 0.3 m triangle,
                        // divided by the initial gap, tilts the normal.
                        let tilt = 2. * f32::EPSILON * 0.3 / 0.01;
                        assert!((15. - 1e-4..=30. + 1e-4).contains(&impulse.y));
                        assert!(impulse.reject_from_normalized(Vec3::Y).length() <= 30. * tilt);
                        for (p, q) in w.vehicles[0].nodes.iter().zip(&free.vehicles[0].nodes) {
                            assert!((p.vel - q.vel + impulse / 3.).length() < 1e-4);
                        }
                        assert!((-600.001..0.).contains(&work), "{work}");
                        let mut momentum = Vec3::ZERO;
                        let mut loss = 0.;
                        for (a, b) in w.vehicles.iter().zip(&free.vehicles) {
                            for (p, q) in a.nodes.iter().zip(&b.nodes) {
                                momentum += p.mass * (p.vel - q.vel);
                                loss += 0.5
                                    * f64::from(p.mass)
                                    * (p.vel.as_dvec3().length_squared()
                                        - q.vel.as_dvec3().length_squared());
                            }
                        }
                        assert!(momentum.length() < 1e-4);
                        assert!((work - loss).abs() < 1e-3);
                    }
                }
            }
        }
    }
}

#[test]
fn projected_envelope_never_masks_a_partner_or_explicit_point_contacts() {
    // Two parallel sheets, one free point crossing the lower sheet.
    // The projected envelope owns the sheet, never the partner's point.
    for (owner, velocity, full, offset, expected_hit) in [
        (0, false, false, true, true),
        (1, false, false, false, true),
        (1, false, true, true, true),
        (1, true, false, true, true),
        (1, false, false, true, false),
    ] {
        let mut world = approach(NODE_CONTACTER, false, full, velocity, true);
        let shell = &mut world.vehicles[owner];
        shell.projected_shell = true;
        if offset {
            shell.contact_offset = vec![0.001; shell.nodes.len()];
        }
        assert!(world.vehicles[1].contact_points.contains(&3));
        world.frame(1);
        let stats = world.continuous.as_ref().unwrap().total;
        assert_eq!(gap(&world) >= 0., expected_hit);
        assert_eq!(stats.pairs_vt > 0, expected_hit);
        assert!(stats.contact_de <= 0.001);
        assert_eq!(stats.ccd.unresolved, 0);
    }
}

#[test]
fn projected_shell_is_explicit_and_validated() {
    let load = |option: &str| {
        let source = format!(
            r#"{{"sample":{{"slotType":"main", {option}
            "nodes":[["id","posX","posY","posZ"],["a",0,0,0,{{"rubbleContactOffset":0.02}}]]
            }}}}"#
        );
        engine_softbody::jbeam::load_jbeam(&[("sample.jbeam", &source)], None)
    };
    assert!(!load("").unwrap().projected_shell);
    assert!(!load("").unwrap().wall_contact);
    let wall = load(r#""rubbleWallContact":true,"#).unwrap();
    assert!(wall.wall_contact && !wall.projected_shell);
    assert!(load(r#""rubbleWallContact":1,"#).is_err());
    assert!(
        load(r#""rubbleProjectedShell":true,"#)
            .unwrap()
            .projected_shell
    );
    assert!(load(r#""rubbleProjectedShell":"false","#).is_err());
}
