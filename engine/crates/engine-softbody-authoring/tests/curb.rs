//! V5 curb. A rolling cart slips laterally into a static curb. Each front
//! tyre carries a compliant physical side pad. A ray handles road load.
//! Compare an identical slip missing the curb, tap, hard and mirrored hits.
#[path = "hub_drive/fixture.rs"]
mod fixture;
mod invariants_common;
use engine_softbody::explicit_beams::{Triangle, NODE_CONTACTER, NODE_IMMOVABLE};
use engine_softbody::explicit_contact::{Dat, ExplicitBeamsWorld};
use engine_softbody::explicit_drive::DriveInput;
use glam::Vec3;
use serde_json::{json, Value};

fn setup(slip: f32, hit: usize, miss: bool) -> ExplicitBeamsWorld {
    let mut s = fixture::axle();
    let sign = if hit == 0 { 1. } else { -1. };
    for i in [0, 1] {
        let mut pad = s.nodes[i];
        pad.pos.x += if i == 0 { 0.1 } else { -0.1 };
        pad.mass = 3.;
        pad.flags |= NODE_CONTACTER;
        let end = s.nodes.len();
        s.nodes.push(pad);
        for j in [i, i + 2] {
            let len = pad.pos.distance(s.nodes[j].pos);
            let (k, c) = (1000000., 500.);
            s.beams.push(invariants_common::jplain(
                end as u32,
                j as u32,
                k,
                c,
                len,
                f32::INFINITY,
                f32::INFINITY,
            ));
        }
    }
    // Brace above and below the hub. One support alone lets the
    // pad fold behind the hub and invalidates the contact geometry.
    for dy in [-0.18, 0.18] {
        for i in [0, 1] {
            let mut support = s.nodes[i];
            support.pos.y += dy;
            support.mass = 10.;
            let end = s.nodes.len();
            s.nodes.push(support);
            for j in [i, 4, i + 2, 6 + i, 1 - i] {
                let len = support.pos.distance(s.nodes[j].pos);
                s.beams.push(invariants_common::jplain(
                    end as u32,
                    j as u32,
                    1e6,
                    500.,
                    len,
                    f32::INFINITY,
                    f32::INFINITY,
                ));
            }
        }
    }
    for n in &mut s.nodes {
        n.vel.x = sign * slip;
    }
    for n in &mut s.nodes[..2] {
        n.flags |= NODE_CONTACTER;
    }
    let x = if miss { 2. } else { 0.851 };
    let mut wall =
        engine_softbody::explicit_beams::ExplicitBeams::empty(invariants_common::exact());
    for (y, z) in [(0., -0.1), (0., 2.), (0.5, 2.), (0.5, -0.1)] {
        wall.nodes.push(invariants_common::node(
            Vec3::new(sign * x, y, z),
            1.,
            NODE_IMMOVABLE,
        ));
    }
    for nodes in [[0, 1, 2], [0, 2, 3]] {
        wall.triangles.push(Triangle {
            nodes,
            wait: 0,
            idle: 0,
        });
    }
    wall.finish();
    assert_eq!(s.nodes.iter().map(|n| n.mass).sum::<f32>(), 346.);
    s.surface_contact = true;
    s.finish();
    s.bind_drive_paths(4, &[(0, &[0]), (1, &[1])]).unwrap();
    let mut w = ExplicitBeamsWorld::new(vec![s, wall]);
    let mut dat = Dat::new(0.08, 0.85);
    dat.measure_energy = true;
    dat.velocity = true;
    w.continuous = Some(dat);
    w.enable_ledger();
    w
}
fn snapshot(w: &ExplicitBeamsWorld) -> Value {
    let s = &w.vehicles[0];
    let d = s.drive.as_ref().unwrap();
    let dat = w.continuous.as_ref().unwrap();
    assert!(dat.self_contact && dat.velocity && s.surface_contact);
    assert_eq!(dat.total.ccd.unresolved, 0);
    assert!(s.beams[2..].iter().all(|b| !b.broken));
    let p: Vec<_> = s
        .nodes
        .iter()
        .map(|n| (n.pos + s.origin).to_array())
        .collect();
    assert!(p.iter().all(|q| q[1] > 0.));
    assert!(p[2..4].iter().all(|q| q[2] < -0.4));
    let wall = w.vehicles[1].nodes[0].pos.x;
    assert!(p
        .iter()
        .all(|q| q[2] < -0.1 || q[0] * wall.signum() <= wall.abs()));
    let hubs = [0, 1].map(|i| {
        let h = &d.wheels[i];
        assert!((p[6 + i][0] - p[i][0]) * (1. - 2. * i as f32) > 0.);
        json!({"omega":h.omega,"motor":h.motor_torque,"contact":h.contact,"load":h.load,
          "up":h.up.to_array(),"axle":h.axle.to_array(),"velocity":s.nodes[i].vel.to_array(),
          "force":s.force_now(i).to_array()})
    });
    let shafts = [0, 1].map(|i| {
        let b = &s.beams[i];
        (b.a, b.b, b.force, b.broken)
    });
    let speed = s.nodes.iter().map(|n| n.mass * n.vel.z).sum::<f32>() / 346.;
    json!({"p":p,"hubs":hubs,"shafts":shafts,"speed":speed,"work":dat.total.contact_work,
        "contact":dat.retained_impulse_between(0,1),"structure":w.ledger.as_ref().unwrap().w_beams})
}
fn run(slip: f32, hit: usize, miss: bool) -> Value {
    let mut w = setup(slip, hit, miss);
    let mut impact = vec![snapshot(&w)];
    for _ in 0..264 {
        w.step();
        impact.push(snapshot(&w));
    }
    let mut forks = Vec::new();
    let cut = [0, 1].map(|i| i == hit && slip == 4. && !miss);
    let end = w.continuous.as_ref().unwrap();
    println!(
        "slip {slip} hub {hit} miss {miss} work {} J / {} J transverse, cuts {:?}",
        end.total.contact_work,
        173. * slip * slip,
        w.vehicles[0].beams[..2]
            .iter()
            .map(|b| b.broken)
            .collect::<Vec<_>>()
    );
    for (drive, brake) in [(0., 0.), (1., 0.), (0., 1.)] {
        let mut fork = w.clone();
        fork.vehicles[0].set_drive_input(DriveInput {
            forward: drive,
            brake,
            ..Default::default()
        });
        let mut frames = vec![snapshot(&fork)];
        for _ in 0..48 {
            fork.step();
            let s = &fork.vehicles[0];
            for (i, &broken) in cut.iter().enumerate() {
                let h = s.drive.as_ref().unwrap().wheels[i];
                assert!(h.contact && h.load > 0. && h.omega > 0.);
                assert_eq!(s.beams[i].broken, broken);
                assert_eq!(h.motor_torque, if broken { 0. } else { 100. * drive });
            }
            frames.push(snapshot(&fork));
        }
        forks.push(frames);
    }
    json!({"hit":hit,"slip":slip,"wall":w.vehicles[1].nodes[0].pos.x,"impact":impact,"forks":forks})
}
#[test]
fn curb() {
    let runs = [
        run(0.4, 0, false),
        run(4., 0, false),
        run(4., 1, false),
        run(4., 0, true),
    ];
    if let Some(dir) = std::env::var_os("RUBBLE_LAB_OUT") {
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            std::path::Path::new(&dir).join("curb.json"),
            serde_json::to_vec(&runs).unwrap(),
        )
        .unwrap();
    }
}
