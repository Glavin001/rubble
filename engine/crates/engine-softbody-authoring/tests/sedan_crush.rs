//! Generated sedan CPU diagnostic for V2. Fixed conditions per car, symmetric
//! pair and rigid face under the same continuous contact rule. Also check
//! a lighter wall arrival and a partial face reflected left and right.
mod invariants_common;
use engine_softbody::crash_reference::Template;
use engine_softbody::explicit_beams::{ExplicitBeams, Triangle, NODE_IMMOVABLE};
use engine_softbody::explicit_contact::{contact_surface_positions, Dat, ExplicitBeamsWorld};
use engine_softbody_authoring::crash_templates::template;
use glam::Vec3;
use invariants_common::{exact, node};
use serde_json::{json, Value};

fn face(side: i32) -> ExplicitBeams {
    let mut b = ExplicitBeams::empty(exact());
    let (x0, x1) = match side {
        -1 => (-2., -0.15),
        0 => (-2., 2.),
        1 => (0.15, 2.),
        _ => unreachable!(),
    };
    for (x, y) in [(x0, -1.), (x1, -1.), (x1, 3.), (x0, 3.)] {
        b.nodes.push(node(Vec3::new(x, y, 0.), 1., NODE_IMMOVABLE));
    }
    for nodes in [[0, 1, 2], [0, 2, 3]] {
        b.triangles.push(Triangle {
            nodes,
            wait: 0,
            idle: 0,
        });
    }
    b.finish();
    b
}
fn run(t: &Template, kmh: f32, pair: bool, side: i32) -> Value {
    let spawn = |sign: f32| {
        let mut desc = t.desc.clone();
        for n in &mut desc.nodes {
            n.position[0] *= sign;
            n.position[2] *= sign;
        }
        let (mut b, _) = ExplicitBeams::from_desc_jbeam_raycast(
            &desc,
            Vec3::ZERO,
            Vec3::Z * (sign * kmh / 3.6),
            t.settings,
        )
        .unwrap();
        // Tyre clearance matters. The lowest body node is above the tyre bottom.
        let bottom = b
            .drive
            .as_ref()
            .unwrap()
            .config
            .wheels
            .iter()
            .map(|w| {
                (b.nodes[w.node1 as usize].pos.y + b.nodes[w.node2 as usize].pos.y) * 0.5 - w.radius
            })
            .fold(f32::MAX, f32::min);
        // Measure from the physical contact skin. The foremost beam node
        // sits about 20 mm behind the leading bumper surface.
        let front = |b: &ExplicitBeams| {
            contact_surface_positions(b)
                .iter()
                .map(|p| sign * (p.z + b.origin.z))
                .fold(f32::MIN, f32::max)
        };
        let shift = sign * (front(&b) + 0.025);
        for n in &mut b.nodes {
            n.pos.y += 0.02 - bottom;
            n.pos.z -= shift;
        }
        b.surface_contact = true;
        b.edge_contact = true;
        let clearance = -front(&b);
        (b, clearance)
    };
    let (first, gap) = spawn(1.);
    let mut gaps = vec![gap];
    let other = if pair {
        let (second, gap) = spawn(-1.);
        gaps.push(gap);
        second
    } else {
        face(side)
    };
    let mut w = ExplicitBeamsWorld::new(vec![first, other]);
    let mut dat = Dat::new(0.08, 0.85);
    dat.measure_energy = true;
    dat.velocity = true;
    w.continuous = Some(dat);
    w.enable_ledger();
    let b = &w.vehicles[0];
    let count = if pair { 2 } else { 1 };
    let names = [
        "sh_a1_dl",
        "sh_a5_l",
        "sh_c1_1ol",
        "sh_c1_3ol",
        "bf_o24",
        "whefl_ai",
        "sh_a1_dr",
        "sh_a5_r",
        "sh_c1_1or",
        "sh_c1_3or",
        "bf_o22",
        "whefr_ai",
    ];
    let ids = names.map(|name| {
        t.desc
            .nodes
            .iter()
            .position(|n| n.name == name)
            .expect("generated gauges")
    });
    assert_eq!(b.nodes.len(), t.desc.nodes.len());
    let topology = [b.nodes.len(), b.beams.len(), b.triangles.len()];
    let kinetic = w.ledger.as_ref().unwrap().kinetic;
    let mut frames = Vec::new();
    for step in 0..=800 {
        if step > 0 {
            w.step()
        }
        let d = w.continuous.as_ref().unwrap();
        assert!(d.velocity && d.self_contact);
        let mut cars = Vec::new();
        for b in &w.vehicles[..count] {
            let mass: f32 = b.nodes.iter().map(|n| n.mass).sum();
            let momentum: f32 = b.nodes.iter().map(|n| n.mass * n.vel.z).sum();
            assert!(momentum.is_finite() && b.surface_contact && b.edge_contact);
            let p = ids.map(|i| (b.nodes[i].pos + b.origin).to_array());
            let broken = b.beams.iter().filter(|v| v.broken).count();
            cars.push(json!({"p":p,"mass":mass,"momentum":momentum,"broken":broken}));
        }
        frames.push(json!({"step":step,"cars":cars,"work":d.total.contact_work,"unresolved":d.total.ccd.unresolved,"load":d.retained_impulse_between(0,1)}));
    }
    println!(
        "{kmh} km/h pair {pair} side {side} contact {} J of {kinetic} J unresolved {}",
        w.continuous.as_ref().unwrap().total.contact_work,
        w.continuous.as_ref().unwrap().total.ccd.unresolved
    );
    json!({"kmh":kmh,"pair":pair,"side":side,"gaps":gaps,"frames":frames,"names":names,"ids":ids,"kinetic":kinetic,"topology":topology})
}
#[test]
#[ignore = "V2 full sedan diagnostic, run through tools/acceptance/sedan_crush.py"]
fn sedan_crush() {
    let t = template("sedan").unwrap();
    let dir =
        std::path::PathBuf::from(std::env::var_os("RUBBLE_LAB_OUT").expect("output directory"));
    std::fs::create_dir_all(&dir).unwrap();
    let mut tests = Vec::new();
    for (kmh, pair, side) in [
        (50., false, 0),
        (50., true, 0),
        (50., false, 1),
        (50., false, -1),
        (2., false, 0),
        (0., false, 0),
    ] {
        tests.push(run(&t, kmh, pair, side));
        std::fs::write(dir.join("sedan.json"), serde_json::to_vec(&tests).unwrap()).unwrap();
    }
}
