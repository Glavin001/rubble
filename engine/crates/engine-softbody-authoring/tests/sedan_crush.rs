//! Generated sedan CPU diagnostic for V2. Fixed conditions per car, symmetric
//! pair and rigid face under the same continuous contact rule. Also check
//! a lighter wall arrival and a partial face reflected left and right.
mod invariants_common;
use engine_softbody::crash_reference::{metrics::graph::components, Template};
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
#[path = "sedan_crush/boundary.rs"]
mod boundary;
fn launcher(t: &Template, kmh: f32, mirror: bool) -> impl Fn(f32) -> (ExplicitBeams, f32) + '_ {
    move |sign: f32| {
        let mut desc = t.desc.clone();
        for n in &mut desc.nodes {
            if !mirror {
                n.position[0] *= sign;
            }
            n.position[2] *= sign;
        }
        if mirror && sign < 0. {
            // Reverse winding so paint offsets still point outwards.
            // Swap edge bits 0 and 2 with their corresponding edges.
            for tri in &mut desc.triangles {
                tri.nodes.swap(1, 2);
                let m = tri.break_sides;
                tri.break_sides = ((m & 1) << 2) | (m & 2) | ((m & 4) >> 2);
            }
            let r = desc.refs.as_mut().unwrap();
            let mut left = desc.nodes[r.left as usize].position;
            // A reflection reverses handedness. Frame references on the
            // longitudinal axis stay fixed, the lateral reference switches.
            assert_eq!(desc.nodes[r.center as usize].position[0], 0.);
            assert_eq!(desc.nodes[r.back as usize].position[0], 0.);
            assert!(desc.elements.iter().all(|e| e.precompression_angle == 0.));
            left[0] = -left[0];
            r.left = desc.nodes.iter().position(|n| n.position == left).unwrap() as u32;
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
    }
}
fn run(t: &Template, kmh: f32, pair: bool, side: i32, mirror: bool) -> Value {
    let spawn = launcher(t, kmh, mirror);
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
    if pair {
        let x = if mirror { 1. } else { -1. };
        let a = contact_surface_positions(&w.vehicles[0]);
        let b = contact_surface_positions(&w.vehicles[1]);
        for (u, v) in a.iter().zip(b) {
            let p = *u + w.vehicles[0].origin;
            let q = v + w.vehicles[1].origin;
            assert!((q - p * Vec3::new(x, 1., -1.)).length() < 1e-6);
        }
    }
    let mut frames = Vec::new();
    let nsteps = if kmh == 50. && side == 0 && !mirror {
        1600
    } else {
        800
    };
    for step in 0..=nsteps {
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
            let drive = b.drive.as_ref().unwrap();
            let road: f32 = drive.wheels.iter().map(|h| h.load).sum();
            // An axial separating plane is sufficient to prove separation.
            // Include all nodes and the entire authored offset radius. A
            // nonpositive gap is inconclusive. Report the beam-connected
            // cabin component separately so loose parts cannot hide it.
            let (label, _) = components(
                b.nodes.len(),
                b.beams.iter().filter(|e| !e.broken).map(|e| (e.a, e.b)),
            );
            let sign = if cars.is_empty() { 1. } else { -1. };
            let extent = |i: usize| {
                sign * (b.nodes[i].pos.z + b.origin.z)
                    + b.contact_offset.get(i).copied().unwrap_or(0.).abs()
            };
            let lead = |core: bool| {
                (0..b.nodes.len())
                    .filter(|&i| !core || label[i] == label[ids[2]])
                    .max_by(|&i, &j| extent(i).total_cmp(&extent(j)))
                    .unwrap()
            };
            let tip = lead(false);
            let cabin = lead(true);
            let dead = b.tri_dead.iter().filter(|&&x| x).count();
            cars.push(json!({"dead":dead,"front":extent(tip),"tip":t.desc.nodes[tip].name,"core":extent(cabin),
                "lead":t.desc.nodes[cabin].name,"road":road,"p":p,"mass":mass,"momentum":momentum,"broken":broken}));
        }
        let l = w.ledger.as_ref().unwrap();
        let energy = json!({"kinetic":l.kinetic,"elastic":l.elastic,"gravity":l.w_gravity,
          "air":l.w_air,"ground":l.w_ground_horizontal + l.w_ground_vertical,
          "continuous":l.w_continuous,"beam":l.w_beams,"slides":l.w_slides,
          "self":l.w_self_contact,"contact":l.w_contact_normal+l.w_contact_friction,
          "discretisation":l.discretisation,"contact_de":d.total.contact_de});
        let crossings = pair.then(|| w.mesh_crossings());
        // Localise a large loss without attributing the world total
        // (other constraints, restitution and self contacts) to this row.
        let loss=d.last.ccd.largest_loss.map(|l| {
            let nodes=l.nodes.map(|(body,i)|if body==1 && !pair {format!("wall-{i}")}else{format!("{body}-{}", t.desc.nodes[i as usize].name)});
            json!({"nodes":nodes,"normal":l.normal,"pre":l.pre,"post":l.post,"prior":l.prior,"work":l.work,"impulse":l.impulse})
        });
        // Whole-step correction ledger. Individual impulses do not
        // account for a group fallback or a second pass on the same step.
        let response = json!({"rows":d.last.ccd.work_rows,"zones":d.last.ccd.work_zones,
                              "zone_nodes":d.last.ccd.zone_nodes});
        frames.push(json!({"step":step,"response":response,"loss":loss,"energy":energy,"crossings":crossings,"cars":cars,"work":d.total.contact_work,"unresolved":d.total.ccd.unresolved,"load":d.retained_impulse_between(0,1)}));
    }
    println!(
        "{kmh} km/h pair {pair} side {side} contact {} J of {kinetic} J unresolved {}",
        w.continuous.as_ref().unwrap().total.contact_work,
        w.continuous.as_ref().unwrap().total.ccd.unresolved
    );
    json!({"mirror":mirror,"kmh":kmh,"pair":pair,"side":side,"gaps":gaps,"frames":frames,"names":names,"ids":ids,"kinetic":kinetic,"topology":topology})
}
#[test]
#[ignore = "V2 full sedan diagnostic, run through tools/acceptance/sedan_crush.py"]
fn sedan_crush() {
    let t = template("sedan").unwrap();
    let dir =
        std::path::PathBuf::from(std::env::var_os("RUBBLE_LAB_OUT").expect("output directory"));
    std::fs::create_dir_all(&dir).unwrap();
    let mut tests = Vec::new();
    // Preserve the original six trials. Two supplementary controls:
    // 4x the lighter speed, and reflection instead of a half-turn.
    for (kmh, pair, side, mirror) in [
        (50., false, 0, false),
        (50., true, 0, false),
        (50., false, 1, false),
        (50., false, -1, false),
        (2., false, 0, false),
        (0., false, 0, false),
        (8., false, 0, false),
        (50., true, 0, true),
    ] {
        tests.push(run(&t, kmh, pair, side, mirror));
        std::fs::write(dir.join("sedan.json"), serde_json::to_vec(&tests).unwrap()).unwrap();
    }
}

#[path = "sedan_crush/pileup.rs"]
mod pileup;

#[path = "sedan_crush/crossover.rs"]
mod crossover;
