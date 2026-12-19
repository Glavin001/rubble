//! V3. Exercise the same front corner under independent tool and post loads.
use engine_softbody::{
    crash_reference::Extent,
    explicit_beams::{ExplicitBeams, ExplicitKind, Grab, StaticShape},
    explicit_contact::ExplicitBeamsWorld,
    explicit_surface::segment_kind,
};
use engine_softbody_authoring::crash_templates;
use glam::Vec3;
use serde_json::json;
#[path = "bumper_mounts/pulls.rs"]
mod pulls;

#[test]
#[ignore = "builds full kit. Use the V3 acceptance runner"]
fn corner_mounts() {
    let t = crash_templates::template("kit_midsize").unwrap();
    let d = &t.desc;
    let ext = Extent::of(d);
    let lift = -ext.wheel_low.unwrap_or(ext.lo.y).min(ext.lo.y);
    let spawn = |speed| {
        ExplicitBeams::from_desc_jbeam_raycast(d, lift * Vec3::Y, Vec3::Z * speed, t.settings)
            .unwrap()
            .0
    };
    let mut car = spawn(0.);
    car.surface_contact = true;
    car.edge_contact = true;
    car.series_bar = true;
    car.finish();
    let id = |name: &str| d.nodes.iter().position(|n| n.name == name).unwrap() as u32;
    let mut local = vec![];
    let mut owners = vec![];
    for part in [
        "bumper_F",
        "bumper_beam_F",
        "headlamp_l",
        "headlamp_r",
        "hood",
        "mirror_l",
        "mirror_r",
    ] {
        let nodes = if let Some(side) = part.strip_prefix("mirror_") {
            (0..6).map(|i| id(&format!("m{side}{i}"))).collect()
        } else {
            d.part(&format!("kit_midsize_{part}"))
                .unwrap()
                .nodes
                .clone()
        };
        for n in nodes {
            assert!(!local.contains(&n));
            local.push(n);
            owners.push(part);
        }
    }
    let inside = local.len();
    let body = &d.part("kit_midsize_body").unwrap().nodes;
    let mut links = vec![];
    let mut ids = vec![];
    let mut sheet = vec![];
    for (i, b) in car.beams.iter().enumerate() {
        if !segment_kind(b.kind)
            || b.kind == ExplicitKind::JbeamSupport
            || ![b.a, b.b].iter().any(|n| local[..inside].contains(n))
        {
            continue;
        }
        let ends = [b.a, b.b].map(|n| {
            if !local.contains(&n) {
                local.push(n);
                owners.push(if body.contains(&n) { "body" } else { "other" });
            }
            local.iter().position(|p| *p == n).unwrap()
        });
        let site = b
            .group
            .unsigned_abs()
            .checked_sub(1)
            .map(|k| &d.break_groups[k as usize]);
        if owners[ends[0]] == owners[ends[1]] {
            if site.is_some_and(|s| s.starts_with("sheet_bumper_F_")) {
                sheet.push((i, ends));
            }
            continue;
        }
        links.push(json!({"ends":ends,"site":site}));
        ids.push(i);
    }
    let faces: Vec<_> = car
        .triangles
        .iter()
        .enumerate()
        .filter(|(_, f)| f.nodes.iter().all(|n| local[..inside].contains(n)))
        .map(|(k, f)| {
            (
                k,
                f.nodes.map(|n| local.iter().position(|p| *p == n).unwrap()),
            )
        })
        .collect();
    let capture = |j: usize, c: &ExplicitBeams| {
        assert!(c
            .nodes
            .iter()
            .all(|n| n.pos.is_finite() && n.vel.is_finite()));
        let p: Vec<_> = local
            .iter()
            .map(|&n| (c.origin + c.nodes[n as usize].pos).to_array())
            .collect();
        let broken: Vec<_> = ids
            .iter()
            .enumerate()
            .filter_map(|(i, &k)| c.beams[k].broken.then_some(i))
            .collect();
        let lost: Vec<_> = faces
            .iter()
            .enumerate()
            .filter_map(|(i, &(k, _))| {
                (c.tri_torn(k)
                    || c.tri_anti_only(k)
                    || c.triangles[k]
                        .nodes
                        .iter()
                        .any(|&n| c.is_retired(n as usize)))
                .then_some(i)
            })
            .collect();
        let torn: Vec<_> = sheet
            .iter()
            .enumerate()
            .filter_map(|(i, &(k, _))| c.beams[k].broken.then_some(i))
            .collect();
        json!({"j":j,"p":p,"broken":broken,"lost":lost,"torn":torn})
    };
    let mut panels = vec![vec![]; 6];
    let pulls = pulls::run(&t, |i, j, c| panels[i].push(capture(j, c)));
    let mut runs = vec![];
    for sign in [1., -1.] {
        for (stroke, offset) in [(0.15, 0.), (0.75, 0.), (0., 1.30), (0., 0.82)] {
            let post = offset > 0.;
            let mut c = spawn(if post { 50. / 3.6 } else { 0. });
            c.surface_contact = true;
            c.edge_contact = true;
            c.series_bar = true;
            let center = Vec3::new(offset * sign, 1.5, ext.hi.z + 1.127);
            if post {
                c.shapes.push(StaticShape::cylinder(center, 0.127, 1.5));
            }
            c.finish();
            let node = id("hd1c");
            let start = c.origin + c.nodes[node as usize].pos;
            let mut world = ExplicitBeamsWorld::new(vec![c]);
            world.enable_ledger();
            let mut frames = vec![];
            for j in 0..=if post { 800 } else { 600 } {
                if j > 0 {
                    world.vehicles[0].grab = (!post && j <= 400).then_some(Grab {
                        node,
                        target: start + Vec3::X * (sign * stroke * j as f32 / 400.),
                        k: 100000.,
                        c: 100.,
                    });
                    world.step();
                }
                frames.push(capture(j, &world.vehicles[0]));
            }
            let e = world.ledger.unwrap();
            let work = [
                e.w_self_contact,
                e.w_ground_vertical + e.w_ground_horizontal,
                e.w_contact_shift + e.w_ground_shift,
            ];
            println!("sign={sign} stroke={stroke} offset={offset} self, ground+static, shift (J)={work:?}");
            runs.push(json!({"sign":sign,"stroke":stroke,"post":post.then_some(center.to_array()),"work":work,"frames":frames}));
        }
    }
    let folder = std::path::PathBuf::from(std::env::var_os("RUBBLE_LAB_OUT").unwrap());
    std::fs::create_dir_all(&folder).unwrap();
    let trace = json!({"sheet":sheet.iter().map(|v|v.1).collect::<Vec<_>>(),"pulls":pulls,"panels":panels,"runs":runs,"range":car.collision_range,"names":local.iter().map(|&n|&d.nodes[n as usize].name).collect::<Vec<_>>(),"owners":owners,"links":links,"faces":faces.iter().map(|x|x.1).collect::<Vec<_>>()});
    std::fs::write(
        folder.join("corner_mounts.json"),
        serde_json::to_vec(&trace).unwrap(),
    )
    .unwrap();
}
