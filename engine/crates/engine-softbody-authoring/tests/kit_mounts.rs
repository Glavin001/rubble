//! Replay the stock midsize's opt-in physical mirrors from a fresh kit build.
//! The post geometry and pull stroke are the existing kit_mirror controls.
//! No prebuilt rig, forced beam breaks or target poses.
use engine_softbody::{
    crash_reference::Extent,
    explicit_beams::{ExplicitBeams, Grab, StaticShape, STEP},
    explicit_contact::ExplicitBeamsWorld,
};
use engine_softbody_authoring::crash_templates;
use glam::Vec3;
use serde_json::json;

#[test]
#[ignore = "builds full kit. Set FE_MIRRORS=1 or use the V3 acceptance runner"]
fn kit_mounts() {
    assert_eq!(std::env::var("FE_MIRRORS").as_deref(), Ok("1"));
    let t = crash_templates::template("kit_midsize").unwrap();
    let d = &t.desc;
    let id = |name: &str| d.nodes.iter().position(|n| n.name == name).unwrap();
    let ext = Extent::of(d);
    let lift = -ext.wheel_low.unwrap_or(ext.lo.y).min(ext.lo.y);
    let mut runs = vec![];
    for (side, sign) in [('l', 1.), ('r', -1.)] {
        let part = |s: char| (0..6).map(|i| id(&format!("m{s}{i}"))).collect::<Vec<_>>();
        let shell = part(side);
        let far = part(if side == 'l' { 'r' } else { 'l' });
        let carrier = ["0", "10", "s2", "rg1"].map(|suffix| id(&format!("df{side}{suffix}")));
        let local: Vec<_> = shell.iter().chain(&carrier).copied().collect();
        for (mode, offset) in [("miss", 1.30), ("clip", 1.12), ("peel", 0.)] {
            let pull = mode == "peel";
            let speed = if pull { 0. } else { 50. / 3.6 };
            let (mut car, _) = ExplicitBeams::from_desc_jbeam_raycast(
                d,
                lift * Vec3::Y,
                Vec3::Z * speed,
                t.settings,
            )
            .unwrap();
            car.surface_contact = true;
            car.edge_contact = true;
            car.series_bar = true;
            let center = Vec3::new(sign * offset, 1.5, ext.hi.z + 1.127);
            if !pull {
                car.shapes.push(StaticShape::cylinder(center, 0.127, 1.5));
            }
            car.finish();
            let start = car.origin + car.nodes[shell[3]].pos;
            let mut links = vec![];
            let mut mounts = vec![];
            let mut intact = vec![];
            for (j, b) in car.beams.iter().enumerate() {
                let pair = [b.a as usize, b.b as usize];
                let owners = pair.map(|n| shell.contains(&n));
                if owners[0] != owners[1] {
                    let i = usize::from(!owners[0]);
                    mounts.push(j);
                    links.push([pair[i], pair[1 - i]].map(|n| {
                        local
                            .iter()
                            .position(|&p| p == n)
                            .expect("mount outside carrier")
                    }));
                } else if owners[0] || pair.iter().any(|n| far.contains(n)) {
                    intact.push(j);
                }
            }
            assert_eq!(links.len(), 11);
            let faces: Vec<_> = car
                .triangles
                .iter()
                .enumerate()
                .filter(|(_, t)| t.nodes.iter().all(|&n| shell.contains(&(n as usize))))
                .map(|(i, t)| {
                    (
                        i,
                        t.nodes
                            .map(|n| shell.iter().position(|&p| p == n as usize).unwrap()),
                    )
                })
                .collect();
            assert_eq!(faces.len(), 8);
            let mut world = ExplicitBeamsWorld::new(vec![car]);
            world.enable_ledger();
            let mut frames = vec![];
            let mut previous = vec![];
            for j in 0..=if pull { 400 } else { 800 } {
                if j > 0 {
                    world.vehicles[0].grab = (pull && j <= 200).then_some(Grab {
                        node: shell[3] as u32,
                        target: start + Vec3::X * sign * 0.35 * (j as f32 * STEP / 0.1),
                        k: 100000.,
                        c: 100.,
                    });
                    world.step();
                }
                let c = &world.vehicles[0];
                let pos = |n: usize| c.origin + c.nodes[n].pos;
                let broken: Vec<_> = mounts
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &k)| c.beams[k].broken.then_some(i))
                    .collect();
                assert!(previous.iter().all(|i| broken.contains(i)));
                assert!(
                    intact.iter().all(|&i| !c.beams[i].broken),
                    "housing or opposite side failed"
                );
                assert!(
                    faces.iter().all(|&(i, _)| !c.tri_torn(i)
                        && !c.tri_anti_only(i)
                        && c.triangles[i]
                            .nodes
                            .iter()
                            .all(|&n| !c.is_retired(n as usize))),
                    "lost mirror face"
                );
                if !pull {
                    for i in 0..d.nodes.len() {
                        let rel = pos(i) - center;
                        if !shell.contains(&i) {
                            assert!(
                                rel.x.hypot(rel.z) - 0.127 > c.collision_range,
                                "non-mirror node reached post"
                            );
                        }
                    }
                }
                let xyz: Vec<_> = local.iter().map(|&i| pos(i).to_array()).collect();
                assert!(xyz.iter().flatten().all(|x| x.is_finite()));
                frames.push(json!({"j":j,"p":xyz,"broken":broken}));
                previous = broken;
            }
            let c = &world.vehicles[0];
            let e = world.ledger.unwrap();
            println!("{side} {mode} broken={previous:?} links={links:?}, selfJ={} groundAndStaticJ={} shiftJ={}",
                e.w_self_contact,e.w_ground_vertical+e.w_ground_horizontal,e.w_contact_shift+e.w_ground_shift);
            let failed: Vec<_> = previous.iter().map(|&i| links[i]).collect();
            match mode {
                "miss" => assert!(failed.is_empty()),
                "clip" => assert_eq!(failed, [[3, 8]]),
                _ => assert_eq!(failed.len(), 11),
            }
            runs.push(json!({"side":side,"mode":mode,"links":links,"faces":faces.iter().map(|x|x.1).collect::<Vec<_>>(),
                "frames":frames,"range":c.collision_range,"post":(!pull).then_some(center.to_array())}));
        }
    }
    if let Some(folder) = std::env::var_os("RUBBLE_LAB_OUT").map(std::path::PathBuf::from) {
        std::fs::create_dir_all(&folder).unwrap();
        std::fs::write(
            folder.join("kit_mounts.json"),
            serde_json::to_vec(&runs).unwrap(),
        )
        .unwrap();
    }
}
