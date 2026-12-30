//! A load sliding along a tray must not stick when a corner meets a wall.
//! The two contact normals are perpendicular but share the tray's tip.
//! A rigid fallback joining all seven nodes welds the load to the wall.
use engine_softbody::explicit_beams::{
    ExplicitBeams, ExplicitBeamsSettings, Node, Triangle, NODE_CONTACTER, NODE_IMMOVABLE,
    NODE_NO_GROUND, STEP,
};
use engine_softbody::explicit_contact::{Dat, ExplicitBeamsWorld};
use glam::Vec3;
use serde_json::{json, Value};

// Exactly representable numerical contact distance. Both constraints
// start there, so neither has an approach phase before the impulse.
const GAP: f32 = 1. / 512.;
const MASS: f32 = 19.;
const DOWN: f32 = 4.;
const SLIDE: f32 = 26.;

fn body(points: &[Vec3], mass: f32, vel: Vec3, flags: u32) -> ExplicitBeams {
    let mut b = ExplicitBeams::empty(ExplicitBeamsSettings {
        fast_inv_sqrt: false,
        drag: false,
        turbulence: false,
        ..Default::default()
    });
    for &pos in points {
        b.nodes.push(Node {
            pos,
            vel,
            force: Vec3::ZERO,
            mass,
            friction: 1.,
            flags: flags | NODE_NO_GROUND | NODE_CONTACTER,
        });
    }
    if points.len() == 3 {
        b.triangles.push(Triangle {
            nodes: [0, 1, 2],
            wait: 0,
            idle: 0,
        });
    }
    b.surface_contact = true;
    b.edge_contact = true;
    b.finish();
    b
}

// Record both sides of the same impulse, including all seven original
// nodes. The side view projects Z horizontally and Y vertically.
fn observe(world: &ExplicitBeamsWorld) -> Value {
    Value::Array(
        world
            .vehicles
            .iter()
            .map(|v| {
                Value::Array(
                    v.nodes
                        .iter()
                        .map(|n| json!({"position":n.pos.to_array(),"velocity":n.vel.to_array()}))
                        .collect(),
                )
            })
            .collect(),
    )
}

fn simultaneous(rounds: Option<u32>, slide: f32, verify: bool) -> Value {
    // The point is directly over the centroid. The wall is a single
    // triangle perpendicular to the tray and its centroid faces the tip.
    let tray = body(
        &[
            Vec3::ZERO,
            Vec3::new(1., 0., -1.5),
            Vec3::new(-1., 0., -1.5),
        ],
        1.,
        Vec3::Z * slide,
        0,
    );
    let load = body(
        &[Vec3::new(0., GAP, -1.)],
        MASS,
        Vec3::new(0., -DOWN, slide),
        0,
    );
    let wall = body(
        &[
            Vec3::new(-2., -1., GAP),
            Vec3::new(2., -1., GAP),
            Vec3::new(0., 2., GAP),
        ],
        1.,
        Vec3::ZERO,
        NODE_IMMOVABLE,
    );
    let mut world = ExplicitBeamsWorld::new(vec![tray, load, wall]);
    let mut d = Dat::new(0.08, 0.85);
    d.velocity = true;
    d.measure_energy = true;
    d.min_gap = GAP;
    assert_eq!(d.velocity_restitution, 0.);
    if let Some(n) = rounds {
        d.verify_final_sweep(verify);
        d.ccd_rounds = n;
    }
    world.continuous = Some(d);
    world.enable_ledger();
    let before = observe(&world);
    let initial = world.ledger.as_ref().unwrap().kinetic;
    world.step();

    // The centroid impulse pushes each vertex equally. Three equal
    // 1 kg corners present 3 kg to the load. Only one corner stops
    // along Z. The two constraints have zero inverse-mass cross term.
    let common_y = -MASS * DOWN / (MASS + 3.);
    let reduced = 3. * f64::from(MASS) / f64::from(MASS + 3.);
    let loss = 0.5 * (reduced * f64::from(DOWN).powi(2) + f64::from(slide).powi(2));
    let d = world.continuous.as_ref().unwrap();
    let measured = world.ledger.as_ref().unwrap();
    let work = d.total.contact_work;
    let s = d.last.ccd;
    println!(
        "{} rounds, {slide} m/s, work {work:.6} J (rows {:.6}, zones {:.6}), expected {:.6} J",
        d.ccd_rounds, s.work_rows, s.work_zones, -loss
    );
    assert_eq!(s.unresolved, 0);
    // Roundoff in a sum/difference of f32 kinetic terms is scaled
    // by initial energy. Independently bound each velocity using the
    // contact solver's 1% gap allowance for a single drift.
    let joules = 8. * f64::from(f32::EPSILON) * initial;
    assert!(
        (work + loss).abs() <= joules,
        "work {work}, expected {}",
        -loss
    );
    assert!((measured.kinetic - initial + loss).abs() <= joules);
    assert!((measured.w_continuous - work).abs() <= joules);
    let dv = 0.01 * GAP / STEP;
    let point = &world.vehicles[1].nodes[0];
    assert!(point.vel.distance(Vec3::new(0., common_y, slide)) <= dv);
    for (i, node) in world.vehicles[0].nodes.iter().enumerate() {
        let z = if i == 0 { 0. } else { slide };
        assert!(node.vel.distance(Vec3::new(0., common_y, z)) <= dv);
        // A supporting plane at both ends bounds the entire linear sweep.
        assert!(node.pos.z <= 0.01 * GAP);
        assert!(point.pos.y - node.pos.y >= 0.99 * GAP);
    }
    for n in &world.vehicles[2].nodes {
        assert_eq!(n.vel, Vec3::ZERO);
        assert_eq!(n.pos.z, GAP);
    }
    json!({
        "before":before,"after":observe(&world),"rounds":d.ccd_rounds,"step":STEP,"gap":GAP,
        "mass":MASS,"work":work,"speedTolerance":dv,"workTolerance":joules,"kinetic":[initial,measured.kinetic],
        "expected":{"work":-loss,"vertical":common_y,"forward":slide,"tip":0.}
    })
}

fn replay(rounds: Option<u32>) {
    let rest = simultaneous(rounds, 0., true);
    let slide = simultaneous(rounds, SLIDE, true);
    if let Some(path) = std::env::var_os("RUBBLE_LAB_OUT") {
        let dir = std::path::PathBuf::from(path);
        std::fs::create_dir_all(&dir).unwrap();
        let data = serde_json::to_string(&[slide, rest]).unwrap();
        // Distinct destinations when Cargo runs both tests in parallel.
        let (page, record) = if rounds.is_some() {
            ("index.html", "tray.json")
        } else {
            ("default.html", "tray-default.json")
        };
        std::fs::write(dir.join(record), &data).unwrap();
        std::fs::write(
            dir.join(page),
            include_str!("tray_contact.html")
                .replace("__TRACE__", &data)
                .replace("__RECORD__", record),
        )
        .unwrap();
    }
}

#[test]
fn independent_normal_impulses() {
    replay(None);
}

#[test]
fn final_round_keeps_tangential_motion() {
    replay(Some(1));
}

// The tray initially moves AWAY from the stationary catcher. Only the
// striker hits in the free drift. With the tray sandwiched between two
// touching points the final scan must discover the second constraint.
// Move the catcher 2 mm farther away and the tray travels only 1 mm
// toward it even after the first impulse, so the catcher must stay put.
#[test]
fn final_round_rechecks_redirected_tray() {
    for clearance in [0., 0.002] {
        let tray = body(
            &[
                Vec3::new(-1., -1., 0.),
                Vec3::new(1., -1., 0.),
                Vec3::new(0., 2., 0.),
            ],
            1.,
            2. * Vec3::Z,
            0,
        );
        let striker = body(&[GAP * Vec3::Z], 3., -6. * Vec3::Z, 0);
        let catcher = body(&[-(GAP + clearance) * Vec3::Z], 3., Vec3::ZERO, 0);
        let mut world = ExplicitBeamsWorld::new(vec![tray, striker, catcher]);
        let mut d = Dat::new(0.08, 0.85);
        d.velocity = true;
        // The contact that velocity contact replaced (`Dat::velocity_laws`).
        d.velocity_laws = false;
        d.measure_energy = true;
        d.min_gap = GAP;
        d.verify_final_sweep(true);
        d.ccd_rounds = 1;
        assert_eq!(d.velocity_restitution, 0.);
        world.continuous = Some(d);
        world.enable_ledger();
        world.step();

        // Three equal 3 kg bodies. Initial momentum = -12 kg m/s.
        // Kinetic energy is 60 J initially, then 8 J with three equal
        // speeds or 12 J if only the first two bodies are moving.
        let (common, target, loss) = if clearance == 0. {
            (-4. / 3., -4. / 3., 52.)
        } else {
            (-2., 0., 48.)
        };
        let d = world.continuous.as_ref().unwrap();
        let measured = world.ledger.as_ref().unwrap();
        assert_eq!(d.last.ccd.unresolved, 0);
        let joules = 8. * f64::from(f32::EPSILON) * 60.;
        assert!((d.total.contact_work + loss).abs() <= joules);
        assert!((measured.kinetic - (60. - loss)).abs() <= joules);
        let striker = &world.vehicles[1].nodes[0];
        let catcher = &world.vehicles[2].nodes[0];
        let dv = 0.01 * GAP / STEP;
        assert!(catcher.vel.distance(Vec3::Z * target) <= dv);
        assert!(striker.vel.distance(Vec3::Z * common) <= dv);
        for node in &world.vehicles[0].nodes {
            assert!(node.vel.distance(Vec3::Z * common) <= dv);
            assert!(striker.pos.z - node.pos.z >= 0.99 * GAP);
            assert!(node.pos.z - catcher.pos.z >= 0.99 * GAP);
        }
    }
}

// The same strike as above with the catcher touching. The tray was leaving the catcher at 2 m/s, so
// a step earlier it was 1 mm nearer, and strict contact's laws let it back that far at no cost.
// It may go no nearer: the step after, all three share one speed and 52 J are gone.
#[test]
fn a_tray_struck_off_its_catcher_stops_against_it() {
    let tray = body(
        &[
            Vec3::new(-1., -1., 0.),
            Vec3::new(1., -1., 0.),
            Vec3::new(0., 2., 0.),
        ],
        1.,
        2. * Vec3::Z,
        0,
    );
    let striker = body(&[GAP * Vec3::Z], 3., -6. * Vec3::Z, 0);
    let catcher = body(&[-GAP * Vec3::Z], 3., Vec3::ZERO, 0);
    let mut world = ExplicitBeamsWorld::new(vec![tray, striker, catcher]);
    let mut d = Dat::new(0.08, 0.85);
    d.velocity = true;
    d.measure_energy = true;
    d.min_gap = GAP;
    world.continuous = Some(d);
    world.enable_ledger();
    let nearest = GAP - 2. * STEP;
    for (step, loss) in [(1, 48.), (2, 52.), (3, 52.)] {
        world.step();
        let d = world.continuous.as_ref().unwrap();
        assert_eq!((d.total.ccd.unresolved, d.total.ccd.zones), (0, 0));
        let joules = 8. * f64::from(f32::EPSILON) * 60.;
        assert!(
            (d.total.contact_work + loss).abs() <= joules,
            "step {step}: {} J",
            d.total.contact_work
        );
        let catcher = &world.vehicles[2].nodes[0];
        for node in &world.vehicles[0].nodes {
            assert!(node.pos.z - catcher.pos.z >= 0.99 * nearest, "step {step}");
            if step > 1 {
                assert!((node.vel.z + 4. / 3.).abs() < 0.001);
                assert!((catcher.vel.z + 4. / 3.).abs() < 0.001);
            }
        }
    }
}

// The normal rows have converged. Dropping the last sweep here used
// to turn a 358.73 J impact into a 7588 J stop against the support.
#[test]
fn anchored_last_round_does_not_lock_the_whole_assembly() {
    for speed in [0., SLIDE / 2., SLIDE] {
        simultaneous(Some(1), speed, false);
    }
}

// Exercise the actual beam pass, kick, drift, CCD and independent work
// ledger. A spring reversing tangential velocity is invisible to a
// frictionless plane. Repeat with no collision to isolate the integrator.
#[test]
fn spring_reversal_is_orthogonal_to_plane_impact() {
    use engine_softbody::explicit_beams::{Beam, ExplicitKind, ExplicitType};
    for sign in [-1., 1.] {
        for (speed, normal_out) in [(3., 0.), (-3., 3.)] {
            for rounds in [1, 8] {
                let start = GAP * Vec3::Z;
                let t = sign * Vec3::X;
                let mut tip = body(&[start, start + t], 2., -4. * t - speed * Vec3::Z, 0);
                tip.nodes[1].flags = NODE_NO_GROUND | NODE_IMMOVABLE;
                tip.nodes[1].vel = Vec3::ZERO;
                tip.beams.push(Beam::new(
                    0,
                    1,
                    ExplicitKind::Plain,
                    ExplicitType::Deformable,
                    128_000.,
                    0.,
                    0.75,
                    1e6,
                    1e6,
                    0.,
                ));
                tip.finish();
                tip.step_rest();
                // Hooke's law. 128 kN/m * 0.25 m * 0.5 ms / 2 kg = 8 m/s.
                // Fixed-point beam accumulation and the final f32 conversion.
                assert!(
                    tip.nodes[0].force.distance(32_000. * t) <= 2. * f32::EPSILON * 32_000.,
                    "beam force"
                );
                let wall = body(
                    &[-Vec3::X - Vec3::Y, Vec3::X - Vec3::Y, Vec3::Y],
                    1.,
                    Vec3::ZERO,
                    NODE_IMMOVABLE,
                );
                let mut world = ExplicitBeamsWorld::new(vec![tip, wall]);
                let mut dat = Dat::new(0.08, 0.85);
                dat.velocity = true;
                dat.ccd_rounds = rounds;
                dat.min_gap = GAP;
                dat.measure_energy = true;
                dat.trace_rigid_zones(true);
                world.continuous = Some(dat);
                world.enable_ledger();
                world.step();
                let dat = world.continuous.as_ref().unwrap();
                let node = &world.vehicles[0].nodes[0];
                let work = if speed > 0. { -9. } else { 0. };
                let v = 4. * t + normal_out * Vec3::Z;
                let dv = 8. * f32::EPSILON * 8.;
                assert!(
                    (node.vel - v).length() <= dv,
                    "kick + normal impulse: {:?}",
                    node.vel
                );
                assert!((node.pos - start - STEP * v).length() <= STEP * dv, "drift");
                assert!(node.pos.z >= GAP);
                assert_eq!(dat.last.ccd.unresolved, 0);
                assert!(
                    dat.rigid_zone_trace().is_empty(),
                    "unexpected rigid projection"
                );
                assert_eq!(dat.total.contact_work, work, "integrator work");
                assert_eq!(world.ledger.as_ref().unwrap().w_continuous, work, "ledger");
            }
        }
    }
}
