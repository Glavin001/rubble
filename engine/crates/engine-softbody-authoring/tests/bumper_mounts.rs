//! V3. Replay the midsize's physical front cover under compliant pulls.
//! A fixture stroke specifies tool travel, never a prescribed vehicle pose.
use engine_softbody::{
    crash_reference::Extent,
    explicit_beams::{ExplicitBeams, ExplicitKind, Grab},
    explicit_contact::ExplicitBeamsWorld,
    explicit_surface::segment_kind,
};
use engine_softbody_authoring::crash_templates;
use glam::Vec3;
use serde_json::json;

#[test]
#[ignore = "full midsize export with trial cover. Use the V3 acceptance runner"]
fn bumper_mounts() {
    let t = crash_templates::template("kit_midsize").unwrap();
    let d = &t.desc;
    let cover = &d.part("kit_midsize_bumper_F").unwrap().nodes;
    let body = &d.part("kit_midsize_body").unwrap().nodes;
    let ext = Extent::of(d);
    let lift = -ext.wheel_low.unwrap_or(ext.lo.y).min(ext.lo.y);
    let mut runs = vec![];
    for (side, stroke) in [
        ("l", 0.),
        ("l", 0.1),
        ("r", 0.1),
        ("l", 2.),
        ("r", 2.),
        ("all", 2.),
    ] {
        let (mut car, _) =
            ExplicitBeams::from_desc_jbeam_raycast(d, lift * Vec3::Y, Vec3::ZERO, t.settings)
                .unwrap();
        car.surface_contact = true;
        car.edge_contact = true;
        car.series_bar = true;
        car.finish();
        let mut local = cover.clone();
        let mut links = vec![];
        let mut ids = vec![];
        for (j, b) in car.beams.iter().enumerate() {
            // The solver also stores each aerodynamic triangle as two beam
            // records. Its first endpoint pair can coincide with a broken
            // sheet edge. It must never restore a load path across the cut.
            if !segment_kind(b.kind) {
                continue;
            }
            if !cover.contains(&b.a) && !cover.contains(&b.b) {
                continue;
            }
            let (a, bp) = if cover.contains(&b.a) {
                (b.a, b.b)
            } else {
                (b.b, b.a)
            };
            if !local.contains(&bp) {
                local.push(bp);
            }
            let ends = [a, bp].map(|n| local.iter().position(|&i| i == n).unwrap());
            let group = b
                .group
                .unsigned_abs()
                .checked_sub(1)
                .map(|i| &d.break_groups[i as usize]);
            links.push(json!({"ends":ends,"site":group,"support":b.kind==ExplicitKind::JbeamSupport,"body":body.contains(&bp)}));
            ids.push(j);
        }
        let faces: Vec<_> = car
            .triangles
            .iter()
            .enumerate()
            .filter(|(_, t)| t.nodes.iter().all(|n| cover.contains(n)))
            .map(|(i, t)| {
                (
                    i,
                    t.nodes.map(|n| local.iter().position(|&p| p == n).unwrap()),
                )
            })
            .collect();
        assert!(!faces.is_empty());
        let rest: Vec<_> = local
            .iter()
            .map(|&i| car.origin + car.nodes[i as usize].pos)
            .collect();
        let grip: Vec<_> = if side == "all" {
            (0..cover.len()).collect()
        } else {
            ["bpf3", "bpf1"]
                .map(|s| {
                    cover
                        .iter()
                        .position(|&n| d.nodes[n as usize].name == format!("{s}{side}"))
                        .unwrap()
                })
                .to_vec()
        };
        let axis = if side == "all" {
            Vec3::Z
        } else {
            Vec3::X * rest[grip[0]].x.signum()
        };
        let mut world = ExplicitBeamsWorld::new(vec![car]);
        world.enable_ledger();
        let mut frames = vec![];
        let mut previous: Vec<usize> = vec![];
        for j in 0..=400 {
            if j > 0 {
                world.step();
            }
            let c = &mut world.vehicles[0];
            assert!(c
                .nodes
                .iter()
                .all(|n| n.pos.is_finite() && n.vel.is_finite()));
            let p: Vec<_> = local
                .iter()
                .map(|&i| (c.origin + c.nodes[i as usize].pos).to_array())
                .collect();
            let broken: Vec<_> = ids
                .iter()
                .enumerate()
                .filter_map(|(i, &k)| c.beams[k].broken.then_some(i))
                .collect();
            let lost: Vec<_> = faces
                .iter()
                .enumerate()
                .filter_map(|(j, &(i, _))| {
                    (c.tri_torn(i)
                        || c.tri_anti_only(i)
                        || c.triangles[i]
                            .nodes
                            .iter()
                            .any(|&n| c.is_retired(n as usize)))
                    .then_some(j)
                })
                .collect();
            if broken != previous {
                println!(
                    "{side} {stroke} step {j} new {:?}, {} faces lost",
                    broken
                        .iter()
                        .filter(|i| !previous.contains(i))
                        .map(|&i| &links[i]["site"])
                        .collect::<Vec<_>>(),
                    lost.len()
                );
                previous = broken.clone();
            }
            // kit_pull's 100 ms two-grip yoke, followed by 100 ms of free response.
            // For the uniform pull use one identical grip on every cover node.
            // Each force is staged for the NEXT step by the node pass convention.
            let mut forces = vec![];
            for &i in &grip {
                let n = &mut c.nodes[local[i] as usize];
                let g = Grab {
                    node: local[i],
                    target: rest[i] + axis * (stroke * (j as f32 / 200.)),
                    k: 50000.,
                    c: 50.,
                };
                let force = if j > 0 && j <= 200 && stroke > 0. {
                    g.force(c.origin + n.pos, n.vel)
                } else {
                    Vec3::ZERO
                };
                n.force += force;
                forces.push(force.to_array());
            }
            let loads: Vec<_> = ids
                .iter()
                .map(|&i| {
                    if c.beams[i].broken {
                        0.
                    } else {
                        c.beams[i].force
                    }
                })
                .collect();
            frames.push(
                json!({"j":j,"p":p,"broken":broken,"lost":lost,"forces":forces,"loads":loads}),
            );
        }
        let e = world.ledger.unwrap();
        println!(
            "{side} {stroke} selfJ={} groundJ={} shiftJ={}",
            e.w_self_contact,
            e.w_ground_vertical + e.w_ground_horizontal,
            e.w_contact_shift + e.w_ground_shift
        );
        runs.push(json!({"side":side,"stroke":stroke,"links":links,"faces":faces.iter().map(|x|x.1).collect::<Vec<_>>(),
            "cover":cover.len(),"grip":grip,"axis":axis.to_array(),"frames":frames,
            "names":local.iter().map(|&i|&d.nodes[i as usize].name).collect::<Vec<_>>()}));
    }
    let folder = std::env::var_os("RUBBLE_LAB_OUT")
        .map(std::path::PathBuf::from)
        .expect("set RUBBLE_LAB_OUT for bumper_mounts.py");
    std::fs::create_dir_all(&folder).unwrap();
    std::fs::write(
        folder.join("bumper_mounts.json"),
        serde_json::to_vec(&runs).unwrap(),
    )
    .unwrap();
}
