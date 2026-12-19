//! A loose rigid member striking a deformable panel, in isolation.
//! A smooth centred sphere has no spin coupling. Equal masses swap
//! normal velocities in a single elastic impact. Three relaxed axial
//! coupons behind the face measure local permanent damage on that step.
use super::*;
use engine_softbody::{
    explicit_beams::Triangle,
    explicit_contact::{Dat, ExplicitBeamsWorld},
};

const PANEL: f32 = 16.;
const R: f32 = 0.05;

fn setup(speed: f32, x: f32, mass: f32, gap: f32) -> ExplicitBeamsWorld {
    let mut panel = ExplicitBeams::empty(ExplicitBeamsSettings {
        fast_inv_sqrt: false,
        drag: false,
        turbulence: false,
        ..Default::default()
    });
    panel.ground = -100.;
    panel.surface_contact = true;
    panel.edge_contact = true;
    panel.two_body_contact = true;
    for z in [0., LENGTH] {
        for (a, b, mass) in [(-0.1, -0.1, 4.), (0.1, -0.1, 4.), (0., 0.1, 8.)] {
            panel.nodes.push(Node {
                mass,
                pos: Vec3::new(a, b, z),
                vel: Vec3::ZERO,
                force: Vec3::ZERO,
                friction: 0.,
                flags: 0,
            });
        }
    }
    for i in 0..3 {
        panel.beams.push(Beam::new(
            i,
            i + 3,
            ExplicitKind::Plain,
            ExplicitType::Deformable,
            K,
            0.,
            LENGTH,
            YIELD,
            90_000.,
            0.,
        ));
    }
    panel.triangles.push(Triangle {
        nodes: [0, 1, 2],
        wait: 0,
        idle: 0,
    });
    panel.finish();
    let mut set = ProxySet::default();
    set.bodies.push(RigidProxy {
        body: 0,
        pos: Vec3::new(x, 0., -R - gap),
        rot: Quat::IDENTITY,
        vel: speed * Vec3::Z,
        ang_vel: Vec3::ZERO,
        inv_mass: 1. / mass,
        inv_inertia: Vec3::splat(2.5 / (mass * R * R)),
        share: 1.,
        count: 0,
    });
    // A second collider on the same body. The CCD body index cannot
    // double as the stress shape index.
    set.shapes.push(ProxyShape::new(
        0,
        Vec3::X,
        Quat::IDENTITY,
        ProxyGeom::Box {
            half: Vec3::splat(0.01),
        },
        12,
        Some(8),
    ));
    set.shapes.push(ProxyShape::new(
        0,
        Vec3::ZERO,
        Quat::IDENTITY,
        ProxyGeom::Sphere { radius: R },
        42,
        Some(14),
    ));
    set.begin_window();
    panel.rigid = Some(Box::new(set));
    let mut world = ExplicitBeamsWorld::new(vec![panel]);
    let mut dat = Dat::new(0.08, 0.85);
    dat.measure_energy = true;
    dat.velocity = true;
    dat.velocity_restitution = 1.;
    world.continuous = Some(dat);
    world.enable_ledger();
    world
}

fn frame(w: &ExplicitBeamsWorld) -> serde_json::Value {
    let panel = &w.vehicles[0];
    let set = panel.rigid.as_ref().unwrap();
    let ball = &set.bodies[0];
    let sh = &set.shapes[1];
    serde_json::json!({
        "z":ball.pos.z,"x":ball.pos.x,"speed":ball.vel.z,"shape":sh.chunk,"reaction":sh.impulse.z,
        "face":panel.nodes.iter().map(|n| (n.pos+panel.origin).z).collect::<Vec<_>>(),
        "set":panel.beams.iter().map(|b|1000.*(LENGTH-b.rest)).collect::<Vec<_>>(),
        "momentum":panel.nodes.iter().map(|n|n.mass*n.vel.z).sum::<f32>(),
        "work":w.continuous.as_ref().unwrap().total.contact_work
    })
}

#[test]
fn rigid_strike_records_the_panel_reaction_once() {
    let mut runs = vec![];
    for (name, mass, speed, x) in [
        ("Hard hit", 16., 8., 0.),
        ("Delayed yield", 16., 2., 0.),
        ("Rebound", 8., 6., 0.),
        ("Miss", 16., 8., 0.35),
        ("Tap", 16., 1., 0.),
    ] {
        let mut world = setup(speed, x, mass, speed * STEP * 0.5);
        let mut frames = vec![frame(&world)];
        world.step();
        frames.push(frame(&world));
        let panel = &world.vehicles[0];
        let set = panel.rigid.as_ref().unwrap();
        let ball = &set.bodies[0];
        let shape = &set.shapes[1];
        let stats = &world.continuous.as_ref().unwrap().total;
        // 1-D elastic collision. The nose sees no spring force until
        // the following kick. Its relative drift drives the return map.
        let j = if x == 0. {
            2. * mass * PANEL * speed / (mass + PANEL)
        } else {
            0.
        };
        let u = j / PANEL;
        let dent = (u * STEP - YIELD / K).max(0.);
        let dp: Vec3 = panel.nodes.iter().map(|n| n.mass * n.vel).sum();
        eprintln!(
            "{name} panel {} N s, chunk {:?} {} N s, contact work {} J, set {} mm",
            dp.z,
            shape.chunk,
            shape.impulse.z,
            stats.contact_work,
            1000. * (LENGTH - panel.beams[0].rest)
        );
        assert_eq!(stats.ccd.unresolved, 0);
        assert!(
            (ball.vel - (speed - j / mass) * Vec3::Z).length() < 1e-5,
            "{ball:?} {:?}",
            stats.ccd
        );
        assert_eq!(ball.ang_vel, Vec3::ZERO);
        assert!((dp.z - j).abs() < 1e-4);
        assert_eq!((shape.collider, shape.chunk), (42, Some(14)));
        assert_eq!(set.shapes[0].impulse, Vec3::ZERO);
        assert_eq!(set.shapes[0].peak, 0.);
        assert!((shape.impulse + j * Vec3::Z).length() < 1e-4);
        assert!((shape.peak * STEP - j).abs() < 1e-4);
        assert!(shape.moment.length() < 1e-6);
        assert!(stats.contact_work.abs() < 1e-4);
        // The node ledger covers only the soft side. Independently
        // balance it against the rigid body's kinetic energy change.
        let loss = 0.5 * mass * (speed * speed - ball.vel.length_squared());
        assert!((world.ledger.as_ref().unwrap().w_continuous - f64::from(loss)).abs() < 1e-4);
        let ke = 0.5 * mass * ball.vel.length_squared()
            + panel
                .nodes
                .iter()
                .map(|n| 0.5 * n.mass * n.vel.z.powi(2))
                .sum::<f32>();
        assert!((ke - 0.5 * mass * speed * speed).abs() < 1e-4);
        for (i, n) in panel.nodes.iter().enumerate() {
            assert!((n.vel.z - if i < 3 { u } else { 0. }).abs() < 1e-5);
        }
        for b in &panel.beams {
            assert!(!b.broken && (LENGTH - b.rest - dent).abs() < 1e-6);
        }
        let impulse = shape.impulse;
        let velocity = ball.vel;
        world.step();
        frames.push(frame(&world));
        if dent == 0. {
            // Before yield the first force is K u h. The two equal
            // masses on each spring acquire opposite speed changes.
            for (b, m) in world.vehicles[0].beams.iter().zip([4., 4., 8.]) {
                let shortening = 2. * u * STEP - 2. * K * u * STEP.powi(3) / m;
                let expected = (shortening - YIELD / K).max(0.);
                assert!(!b.broken && (LENGTH - b.rest - expected).abs() < 1e-6);
            }
        }
        let set = world.vehicles[0].rigid.as_mut().unwrap();
        assert_eq!(set.shapes[1].impulse, impulse);
        assert_eq!(set.bodies[0].vel, velocity);
        set.begin_window();
        assert_eq!(set.shapes[1].impulse, Vec3::ZERO);
        assert_eq!(set.shapes[1].peak, 0.);
        runs.push(
            serde_json::json!({"name":name,"mass":mass,"j":j,"dent":1000.*dent,"frames":frames}),
        );
    }
    // Still half a millimetre clear at the end. Any force would be
    // a premature reaction, even inside the old 2 mm candidate margin.
    let mut free = setup(8., 0., 16., 8. * STEP + 0.0005);
    free.step();
    let set = free.vehicles[0].rigid.as_ref().unwrap();
    assert_eq!(set.bodies[0].vel, 8. * Vec3::Z);
    assert_eq!(set.shapes[1].impulse, Vec3::ZERO);
    assert!(free.vehicles[0].beams.iter().all(|b| !b.bent()));
    if let Some(dir) = std::env::var_os("RUBBLE_LAB_OUT") {
        let dir = std::path::PathBuf::from(dir);
        std::fs::create_dir_all(&dir).unwrap();
        let data = serde_json::to_string(&runs).unwrap();
        std::fs::write(dir.join("strike.json"), &data).unwrap();
        std::fs::write(
            dir.join("index.html"),
            include_str!("landing.html").replace("__STRIKE__", &data),
        )
        .unwrap();
    }
}

#[path = "offset.rs"]
mod offset;

#[path = "landing/film.rs"]
mod film;
