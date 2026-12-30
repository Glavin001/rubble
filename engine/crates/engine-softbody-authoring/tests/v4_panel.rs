//! V4. Two 320 × 200 mm skinned panels, linked by four breakaway studs.
//! The cover approaches a wall while the backing is pulled away. The
//! impact is normal to the paint. Only the starting speeds are prescribed.
mod invariants_common;
use engine_softbody::explicit_beams::{ExplicitBeams, Triangle, NODE_IMMOVABLE};
use engine_softbody::explicit_contact::{Dat, ExplicitBeamsWorld};
use engine_softbody_authoring::authoring::{
    panel_export::{export, Fastener, Panel},
    skin::{self, BeamState, ShowcaseVisual},
    Material, Skeleton,
};
use glam::{DMat3, DVec3, Vec3};
use invariants_common::{exact, node};
use serde_json::{json, Value};

// Real DAT contact skin is 0.5 mm. Give the paint a further 10 μm
// stand-off to exercise depth measurement around zero, starting clear.
const PAINT: f32 = 0.00051;
fn specimen(gap: f32) -> (ExplicitBeams, ShowcaseVisual, Vec<usize>) {
    let mut sk = Skeleton::new("Panel impact");
    sk.exact_lengths = true;
    sk.full_contact = true;
    let cover = sk.part("cover");
    let mut panels = Vec::new();
    for (part, z) in [(0, -0.2 - gap), (cover, -gap)] {
        let a = sk.nodes.len() as u32;
        for (x, y) in [(-0.16, -0.1), (0.16, -0.1), (0.16, 0.1), (-0.16, 0.1)] {
            let i = sk.node(Vec3::new(x, y, z), part);
            sk.nodes[i as usize].mass = 1.;
            for j in a..i {
                assert!(sk.beam(i, j, Material::new(100000., 0., 10000., 50000., 1.)));
            }
        }
        let collision = vec![[a, a + 1, a + 2], [a, a + 2, a + 3]];
        sk.collision.extend(&collision);
        panels.push(Panel {
            part,
            kg: 4.,
            centre_m: DVec3::Z * z as f64,
            inertia: DMat3::from_diagonal(DVec3::new(0.04, 0.1024, 0.1424)),
            collision,
        });
    }
    let mounts = (0..4)
        .map(|j| {
            assert!(sk.beam(j, j + 4, Material::new(20000., 0., 200., 200., 1.)));
            Fastener {
                ends: [j, j + 4],
                strength_n: 200.,
                stiffness_n_m: 10000.,
            }
        })
        .collect::<Vec<_>>();
    let rest = sk.nodes.iter().map(|n| n.p).collect::<Vec<_>>();
    let mut v = ShowcaseVisual {
        node_count: 8,
        node_rest: rest.iter().map(|p| p.to_array()).collect(),
        ..Default::default()
    };
    // Partition each physical face into four dense triangles with shared
    // midpoints. Bind each child vertex to its own physical face.
    for &t in &sk.collision {
        let [a, b, c] = t.map(|i| sk.pos(i));
        let base = v.positions.len() as u32;
        for point in [a, b, c, (a + b) * 0.5, (b + c) * 0.5, (a + c) * 0.5] {
            let p = point + Vec3::Z * PAINT;
            let (coord, normal) = skin::frame_coords(&rest, t, p, Vec3::Z);
            v.positions.push(p.to_array());
            v.normals.push(Vec3::Z.to_array());
            v.bind_nodes.push(t);
            v.bind_coords.push(coord);
            v.bind_normal.push(normal);
            v.bind_rest.push([a.distance(b), a.distance(c)]);
            v.part.push(sk.nodes[t[0] as usize].part);
            v.smooth.push(0);
        }
        for tri in [[0, 3, 5], [3, 1, 4], [5, 4, 2], [3, 4, 5]] {
            v.indices.extend(tri.map(|i| i + base));
        }
    }
    let out = export(&sk, &v, &panels, &mounts).unwrap();
    (out.solver, v, out.fasteners)
}

fn wall() -> ExplicitBeams {
    let mut b = ExplicitBeams::empty(exact());
    for (x, y) in [(-3., -2.), (3., -2.), (0., 2.)] {
        b.nodes.push(node(Vec3::new(x, y, 0.), 1., NODE_IMMOVABLE));
    }
    b.triangles.push(Triangle {
        nodes: [0, 1, 2],
        wait: 0,
        idle: 0,
    });
    b.finish();
    b
}

fn run(pull: f32, twist: f32, tip: f32) -> Value {
    let gap = 0.0005 + 0.8 * tip * 0.0005;
    let (mut s, v, fasteners) = specimen(gap);
    let mounts = fasteners
        .iter()
        .map(|&i| [s.beams[i].a, s.beams[i].b])
        .collect::<Vec<_>>();
    let tip_energy = 2. * f64::from(tip).powi(2);
    s.ground = -100.;
    s.surface_contact = true;
    s.edge_contact = true;
    for (i, n) in s.nodes.iter_mut().enumerate() {
        n.vel.z = if i < 4 {
            -pull + if i == 1 { twist } else { 0. }
        } else {
            tip
        };
    }
    let mut w = ExplicitBeamsWorld::new(vec![s, wall()]);
    let mut dat = Dat::new(0.08, 0.85);
    dat.measure_energy = true;
    dat.velocity = true;
    dat.pressure = true;
    w.continuous = Some(dat);
    w.enable_ledger();
    let launch = w.ledger.as_ref().unwrap().kinetic;
    let faces = w.vehicles[0]
        .triangles
        .iter()
        .map(|t| t.nodes)
        .collect::<Vec<_>>();
    let mut frames = Vec::new();
    for step in 0..=1000 {
        if step > 0 {
            w.step()
        }
        let s = &w.vehicles[0];
        let d = w.continuous.as_ref().unwrap();
        let p = s.positions();
        let state = s
            .beams
            .iter()
            .map(|b| BeamState {
                rest: b.rest,
                broken: b.broken,
            })
            .collect::<Vec<_>>();
        let (paint, normals) = skin::deform_beams(&v, &p, None, Some(&state));
        let lost = (0..faces.len())
            .filter(|&j| s.tri_torn(j) || s.tri_anti_only(j))
            .collect::<Vec<_>>();
        let x = fasteners
            .iter()
            .map(|&j| s.beams[j].broken)
            .collect::<Vec<_>>();
        assert!(lost.is_empty() && p.iter().all(|pt| pt.z <= 0.));
        assert!(s
            .beams
            .iter()
            .enumerate()
            .all(|(i, b)| !b.broken || fasteners.contains(&i)));
        assert!(d.total.contact_work >= -tip_energy - 1e-7 && d.total.contact_work <= 1e-7);
        if step == 1 {
            assert!(d.retained_impulse_between(0, 1) > 0.);
            assert!((paint[12].z - 0.00001).abs() < 1e-7);
        }
        assert!(d.self_contact && d.velocity && d.total.ccd.unresolved == 0);
        let coords = |ps: &[Vec3]| ps.iter().map(|p| p.to_array()).collect::<Vec<_>>();
        frames.push(json!({"step":step,"nodes":coords(&p),"paint":coords(&paint),"normals":coords(&normals),
            "broken":x,"lost":lost,"work":d.total.contact_work,"load":d.retained_impulse_between(0,1)}));
    }
    assert_eq!(
        fasteners
            .iter()
            .filter(|&&i| w.vehicles[0].beams[i].broken)
            .count(),
        if pull < 1. {
            0
        } else if twist > 0. {
            3
        } else {
            4
        }
    );
    let wall_points = w.vehicles[1]
        .positions()
        .iter()
        .map(|p| p.to_array())
        .collect::<Vec<_>>();
    println!(
        "pull {pull} twist {twist} contact {} J of tip {tip_energy} J, total {launch} J",
        w.continuous.as_ref().unwrap().total.contact_work
    );
    json!({"wall":wall_points,"mounts":mounts,"tip":tip,"pull":pull,"twist":twist,"kinetic":launch,"faces":faces,"binding":v.bind_nodes,"part":v.part,"indices":v.indices,"frames":frames})
}

#[test]
fn v4_panel() {
    // Size the wall witness to 1% of even the light pull’s energy.
    // Preserve the original faster tip as a separate dissipation diagnostic.
    let runs = [
        run(0.5, 0., 0.05),
        run(3., 0., 0.05),
        run(3., 0.75, 0.05),
        run(0.5, 0., 0.12),
    ];
    if let Some(dir) = std::env::var_os("RUBBLE_LAB_OUT") {
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            std::path::Path::new(&dir).join("panel.json"),
            serde_json::to_vec(&runs).unwrap(),
        )
        .unwrap();
    }
}
