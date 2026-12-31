//! Reproduce the offset crash that drove the lower return of the painted bumper
//! through the block. Test exported weights on the deformed car, including trim.
//! No GPU, film files or local reference assets required.
//! Run from engine with cargo test --profile fast -p engine-softbody-authoring
//! --test kit_bumper -- --nocapture.
//! The V9 edge stretch guard includes the front cover on every stock export.
//! FE_BUMPER_BRACE=1 also checks the virtual brace in the 64 km/h offset test.
//! Pass KIT_CORNER_RIG to replay the full half-wall check on the exact
//! export, including all optical layers and the raw paint before tears.
//! FE_LINER_RETURN=1 checks both front returns on the exported bumper tray.
mod kit_corner_fixture;
#[path = "kit_bumper/cut.rs"]
mod cut;
use engine_softbody::crash_reference::{self as cr, Contact, CpuRunner, Jitter, Runner};
use engine_softbody_authoring::{authoring::fe_import::kit_car, crash_templates, flexskin, glb};
use glam::Vec3;

// V9 in fe_bind_check compares every triangle edge at least 0.1 mm long
// against its own rest length. A single spike can hide in an assembly's p99.
fn skin_stretch(
    mesh: &engine_softbody_authoring::flexmesh::DaeMesh,
    verts: &[flexskin::Vert],
    samples: &[(i32, Vec<Vec3>)],
) -> Result<(), String> {
    assert_eq!(mesh.pos.len(), verts.len());
    let mut worst = (0., 0, 0, 0);
    let mut pos = vec![Vec3::ZERO; verts.len()];
    for (ms, nodes) in samples {
        for (p, v) in pos.iter_mut().zip(verts) {
            *p = flexskin::eval(&v.w, v.off, v.nrm, nodes).0;
            assert!(p.is_finite(), "{}: non-finite vertex at {ms} ms", mesh.name);
        }
        for t in &mesh.tris {
            for k in 0..3 {
                let a = t[k] as usize;
                let b = t[(k + 1) % 3] as usize;
                let rest = mesh.pos[a].distance(mesh.pos[b]);
                if rest >= 1e-4 {
                    let ratio = pos[a].distance(pos[b]) / rest;
                    if ratio > worst.0 {
                        worst = (ratio, *ms, a, b);
                    }
                }
            }
        }
    }
    let (ratio, ms, a, b) = worst;
    assert!(ratio > 0., "{}: no measurable edges", mesh.name);
    println!(
        "{}: max stretch {ratio:.3} at {ms} ms, edge {a}-{b}",
        mesh.name
    );
    if ratio > 1.6 {
        return Err(format!("{}: V9 stretch {ratio} exceeds 1.6 at {ms} ms on {a}-{b}", mesh.name));
    }
    Ok(())
}

// S01 variation 5 swings the unmodified upper depth point into the barrier
// while the outer surface stays clear. Count every node, including points
// without contact. Reuse the generated template from the half-wall check.
fn check_offset_brace(templates: &cr::Templates, name: &str) {
    let scenario = cr::get("S01").unwrap();
    let (family, base) = scenario.family().unwrap();
    let values = family
        .parse_onto(base, &[("car".into(), name.into())])
        .unwrap();
    let scenario = scenario.with_values(&values).unwrap();
    for contact in [Contact::Continuous, Contact::Edge] {
        let mut built = scenario.build(templates, Jitter::run(5), contact).unwrap();
        built.fleet[0].series_bar = true;
        let (centre, half) = built.layout.boxes[0];
        let mut runner = CpuRunner::new(&built);
        let mut peak = 0.0_f32;
        // The baseline excursion peaks at 144 ms from launch.
        for _ in 0..100 {
            runner.frame(cr::SAMPLE_STEPS).unwrap();
            let sample = runner.sample().unwrap();
            for p in &sample.pos[0] {
                assert!(p.is_finite());
                peak = peak.max((half - (*p - centre).abs()).min_element());
            }
        }
        println!(
            "S01 run 5 {contact:?} peak {peak} m, contact work {:?} J",
            runner.contact_removed()
        );
        assert!(peak <= 0.05, "S01 run 5 {contact:?} node depth {peak} m");
    }
}

fn check_ownership(
    template: &cr::Template,
    skin: &flexskin::SkinBytes<'_>,
    name: &str,
    housing_depth: bool,
) {
    if template.desc.wall_contact {
        // The housing must depart with its own six nodes, leaving the base on the door.
        for (side, suffix) in [("l", "L"), ("r", "R")] {
            let housing = format!("kit_midsize_mirror_{side}");
            let part = template.desc.part(&housing).unwrap();
            assert_eq!(part.nodes.len(), 6);
            let faces = template.desc.triangles.iter()
                .filter(|t| t.collision && t.nodes.iter().all(|n| part.nodes.contains(n)))
                .count();
            assert_eq!(faces, 8, "{housing} lost collision coverage");
            for (mesh, owner) in [
                (format!("mirror_{suffix}"), housing),
                (format!("mirror_base_F{suffix}"), format!("kit_midsize_door_F{suffix}")),
            ] {
                let nodes = &template.desc.part(&owner).unwrap().nodes;
                let drawing = skin.mesh(&mesh).unwrap();
                assert!(!drawing.is_empty());
                for v in drawing.verts() {
                    assert!(!v.w.is_empty() && v.w.iter().all(|w| nodes.iter().any(|&n|
                        template.desc.nodes[n as usize].name == skin.nodes[w.0 as usize]
                    )), "{mesh} must follow {owner}");
                }
            }
        }
    }
    // A pull on the plastic cover must leave the brackets on the rails.
    let body = template.desc.part("kit_midsize_body").unwrap();
    let body_nodes: std::collections::HashSet<_> = body
        .nodes
        .iter()
        .map(|&i| &template.desc.nodes[i as usize].name)
        .collect();
    for name in ["bumper_beam_front_l", "bumper_beam_front_r"] {
        let mesh = skin.mesh(name).unwrap();
        assert!(!mesh.is_empty());
        for v in mesh.verts() {
            assert!(
                !v.w.is_empty()
                    && v.w
                        .iter()
                        .all(|w| body_nodes.contains(&skin.nodes[w.0 as usize])),
                "{name} must follow the body"
            );
        }
    }
    let web = template.desc.part("kit_midsize_bumper_beam_F").unwrap();
    let surface: std::collections::HashSet<_> = web
        .nodes
        .iter()
        .map(|&i| &template.desc.nodes[i as usize])
        .filter(|n| n.collision)
        .map(|n| &n.name)
        .collect();
    let beam = skin.mesh("bumper_beam_front_c").unwrap();
    assert!(!beam.is_empty());
    for v in beam.verts() {
        assert!(
            !v.w.is_empty()
                && v.w
                    .iter()
                    .all(|w| surface.contains(&skin.nodes[w.0 as usize])),
            "reinforcement must ride its contact surface"
        );
    }
    // On a car with independent lamp housings every optical layer must
    // travel with its own part, without extrapolating across a fold.
    for lamp in ["headlamp_l", "headlamp_r"] {
        let Some(part) = template.desc.part(&format!("{name}_{lamp}")) else {
            assert!(!housing_depth, "missing independent {lamp}");
            continue;
        };
        if housing_depth {
            assert_eq!(part.nodes.len(), 9);
            if template.desc.wall_contact {
                let faces: Vec<_> = template.desc.triangles.iter()
                    .filter(|t| t.collision && t.nodes.iter().all(|n| part.nodes.contains(n)))
                    .collect();
                assert!(faces.len() >= 8, "{lamp} lost its collision hull");
                let side = if lamp == "headlamp_l" { 1. } else { -1. };
                for (u, v) in [(0., 0.), (0., 1.), (1., 1.)] {
                    let tip = engine_vehiclegen::kit::coachwork::headlamp_lens(side, u, v);
                    assert!(faces.iter().any(|t| t.nodes.iter().any(|&i| {
                        let p = Vec3::from(template.desc.nodes[i as usize].position);
                        p.as_dvec3().distance(tip) <= 0.0001
                    })), "{lamp} has no collision face at {tip:?}");
                }
            }
            for &i in &part.nodes {
                let node = &template.desc.nodes[i as usize];
                assert!(node.collision, "{} has no contact", node.name);
            }
        }
        let members: std::collections::HashSet<_> = part
            .nodes
            .iter()
            .map(|&i| &template.desc.nodes[i as usize].name)
            .collect();
        for suffix in ["", "_bezel", "_projector", "_lens"] {
            let mesh = skin.mesh(&format!("{lamp}{suffix}")).unwrap();
            assert!(!mesh.is_empty());
            for v in mesh.verts() {
                assert!(
                    !v.w.is_empty()
                        && v.w
                            .iter()
                            .all(|w| w.1 >= 0.0 && members.contains(&skin.nodes[w.0 as usize])),
                    "{lamp}{suffix} must follow its housing with convex weights"
                );
            }
        }
    }
}

// The tray and its end panels use different materials and have duplicate
// vertices at hard edges. Check every copy by location in the exported GLB.
// Matching positions at rest alone misses a seam that opens during a crash.
fn check_return_seams(car: &cr::Template, skin: &flexskin::SkinBytes<'_>, drawing: &glb::Glb) {
    use std::collections::{BTreeMap, HashSet};
    let mut stations: BTreeMap<_, [Vec<_>; 2]> = BTreeMap::new();
    for (name, part) in [
        ("bumper_cover_front_c", "kit_midsize_bumper_F"),
        ("wheel_well_l", "kit_midsize_body"),
        ("wheel_well_r", "kit_midsize_body"),
    ] {
        let nodes: HashSet<_> = car
            .desc
            .part(part)
            .unwrap()
            .nodes
            .iter()
            .map(|&i| &car.desc.nodes[i as usize].name)
            .collect();
        let model = drawing.meshes.iter().find(|m| m.name == name).unwrap();
        let mut verts = skin.mesh(name).unwrap().verts();
        for prim in &model.prims {
            let material = &drawing.materials[prim.material].name;
            for &p in &prim.pos {
                let v = verts.next().unwrap();
                assert!(
                    !v.w.is_empty()
                        && v.w
                            .iter()
                            .all(|w| nodes.contains(&skin.nodes[w.0 as usize])),
                    "{name} at {p:?} must be carried exclusively by {part}"
                );
                let slot = match material.as_str() {
                    "trim_black" if part == "kit_midsize_bumper_F" => 0,
                    "rubber" => 1,
                    _ => continue,
                };
                stations.entry(p.map(f32::to_bits)).or_default()[slot].push((name, v));
            }
        }
        assert!(verts.next().is_none(), "{name} GLB/skin length mismatch");
    }
    let mut counts = [0; 2];
    for (key, [tray, rubber]) in stations {
        if tray.is_empty() || rubber.is_empty() {
            continue;
        }
        let p = key.map(f32::from_bits);
        counts[usize::from(p[0] > 0.)] += 1;
        let (owner, base) = &tray[0];
        for (name, v) in tray.iter().chain(&rubber) {
            assert_eq!(name, owner, "split ownership of tray seam at {p:?}");
            // Different normals are correct. Translation, both frame
            // gradients and the rotating offset must agree for any pose.
            assert_eq!(v.w, base.w, "different packed support at {p:?}");
            assert_eq!(v.off, base.off, "different tray offset at {p:?}");
        }
    }
    assert_eq!(counts, [6, 6], "missing or extra shared tray stations");
}

/// Run from engine with KIT_CORNER_RIG=$PWD/out/rig cargo test --profile fast
/// -p engine-softbody-authoring --test kit_bumper loaded_return_seams -- --ignored
#[test]
#[ignore = "requires a midsize export generated with FE_LINER_RETURN=1"]
fn loaded_return_seams() {
    let files = kit_corner_fixture::files();
    let file = |ext: &str| &files.iter().find(|(n, _)| n.ends_with(ext)).unwrap().1;
    let drawing = glb::read(file(".glb")).unwrap();
    let skin = flexskin::SkinBytes::parse(file(".rskin")).unwrap();
    let car = crash_templates::template_from_files("kit_midsize", &files).unwrap();
    check_return_seams(&car, &skin, &drawing);
}

#[test]
fn midsize_visual_penetration_stays_within_limits_at_108_kmh_half_wall() {
    if std::env::var_os("KIT_CORNER_RIG").is_some() {
        return check_half_wall(&kit_corner_fixture::files());
    }
    let name = "kit_midsize";
    let work = std::env::temp_dir().join(format!("kit-offset-{}", std::process::id()));
    let car = kit_car::build(name, "{}", &work);
    let _ = std::fs::remove_dir_all(&work);
    check_half_wall(&car.unwrap().files);
}

// Keep the exact CpuRunner frame boundary (wing check and origin rebase
// once per 4 ms). Inspect every physical step, including non-contact
// supports, while reading the complete painted pose only on run zero.
fn survey_wall(
    scenario: &cr::CrashScenario,
    templates: &cr::Templates,
    ids: &[usize],
    samples: &mut Vec<cut::Sample>,
    stock: bool,
    experimental: bool,
) -> (Vec3, Vec3) {
    assert_eq!(cr::DT, 0.0005);
    assert_eq!(cr::SAMPLE_STEPS, 8);
    let mut reference = None;
    let runs = if stock || experimental { 8 } else { 1 };
    for seed in 0..runs {
        let mut built = scenario.build(templates, Jitter::run(seed), Contact::Edge).unwrap();
        assert_eq!(built.fleet.len(), 1);
        let body = &mut built.fleet[0];
        body.series_bar = true;
        if stock {
            assert!(body.weighted_split && body.static_guard && body.budgeted_shift);
            assert_eq!(body.nodes.len(), 534);
        }
        let (centre, half) = built.layout.boxes[0];
        if seed == 0 {
            assert_eq!(built.layout.yaw_of(0), 0.);
            assert_eq!(built.layout.bodies[0].speed, 30.);
            assert_eq!(built.layout.impact_s, 0.1);
            reference = Some((centre, half));
        }
        let mut runner = CpuRunner::new(&built);
        assert!(runner.0.sleep.is_none());
        let mut peak = (f32::NEG_INFINITY, 0, 0);
        let mut step = 0;
        for ms in (-100..=400).step_by(4) {
            if seed == 0 {
                let frame = runner.sample().unwrap();
                let nodes: Vec<_> = ids.iter().map(|&j| frame.pos[0][j]).collect();
                assert!(nodes.iter().all(|p| p.is_finite()), "non-finite skin node at {ms} ms");
                samples.push((ms, nodes, frame.beams[0].iter().map(|b| b.broken).collect()));
            }
            if ms == 400 {
                break;
            }
            let body = &mut runner.0.vehicles[0];
            body.check_wings();
            body.rebase_origin();
            for _ in 0..cr::SAMPLE_STEPS {
                runner.0.step();
                step += 1;
                let body = &runner.0.vehicles[0];
                for (i, node) in body.nodes.iter().enumerate() {
                    let p = body.origin + node.pos;
                    assert!(p.is_finite() && node.vel.is_finite());
                    let depth = (half - (p - centre).abs()).min_element();
                    if depth > peak.0 {
                        peak = (depth, step, i);
                    }
                }
            }
        }
        let (depth, worst_step, node) = peak;
        println!("half wall run {seed} peak {depth} m at step {worst_step} node {node}, contact work {:?} J", runner.contact_removed());
        assert_eq!(step, 1000);
        if stock {
            assert!((-0.01..=0.).contains(&depth), "run {seed} {peak:?}");
        } else if experimental && seed > 0 {
            assert!((-0.01..0.001).contains(&depth), "run {seed} {peak:?}");
        }
    }
    reference.unwrap()
}

fn check_half_wall(files: &[(String, Vec<u8>)]) {
    let name = "kit_midsize";
    let template = crash_templates::template_from_files(name, files).unwrap();
    let bytes = &files.iter().find(|(p, _)| p.ends_with(".rskin")).unwrap().1;
    let skin = flexskin::SkinBytes::parse(bytes).unwrap();
    // Production selects its solver at export. A silently substituted
    // seven-point housing must fail even if this run misses the lamp.
    let trial = std::env::var_os("FE_HOUSING_DEPTH").is_some();
    let stock = template.desc.wall_contact;
    assert!(stock || trial, "stock kit lacks its wall contact settings");
    let housing_depth = stock || std::env::var("FE_HOUSING_DEPTH").as_deref() == Ok("1");
    check_ownership(&template, &skin, name, housing_depth);
    let ids: Vec<_> = skin
        .nodes
        .iter()
        .map(|n| {
            template
                .desc
                .nodes
                .iter()
                .position(|node| &node.name == n)
                .unwrap()
        })
        .collect();
    let s = cr::get("S11").unwrap();
    let (family, base) = s.family().unwrap();
    let values = family
        .parse_onto(
            base,
            &[
                ("car".into(), name.into()),
                ("speed".into(), "108".into()),
                ("overlap".into(), "0.5".into()),
            ],
        )
        .unwrap();
    let s = s.with_values(&values).unwrap();
    let templates = cr::Templates::from([(name.to_string(), template)]);
    if std::env::var("FE_BUMPER_BRACE").as_deref() == Ok("1") {
        check_offset_brace(&templates, name);
    }
    let experimental = std::env::var("FE_BUMPER_BRACE").as_deref() == Ok("1")
        && housing_depth && std::env::var("FE_LOCAL_HOOD_LATCH").as_deref() == Ok("1");
    let beams: Vec<_> = s.build(&templates, Jitter::run(0), Contact::Edge).unwrap().fleet[0].beams.iter().map(|b| [b.a, b.b]).collect();
    let mut samples = Vec::new();
    let (centre, half) = survey_wall(&s, &templates, &ids, &mut samples, stock, experimental);
    let depth = |p: Vec3| (half - (p - centre).abs()).min_element();
    let (node_peak, time, node) = samples
        .iter()
        .flat_map(|(ms, p, _)| p.iter().enumerate().map(move |(i, &p)| (depth(p), ms, i)))
        .max_by(|a, b| a.0.total_cmp(&b.0))
        .expect("recorded skin nodes");
    let poses: Vec<_> = samples.iter().map(|(ms, p, _)| (*ms, p.clone())).collect();
    let mut failures = Vec::new();
    // A virtual brace may enter the wall without taking the paint with it.
    // Keep the all-node requirement and report the drawing independently.
    if !(-0.01..0.001).contains(&node_peak) {
        let message = format!(
            "expected node depth in [-10, 1) mm, got {:.3} mm at {time} ms on {}",
            node_peak * 1000., skin.nodes[node]
        );
        println!("{message}");
        failures.push(message);
    }
    const COVER: &str = "bumper_cover_front_c";
    for name in [
        COVER,
        "bumper_cover_front_c_grille",
        "bumper_cover_front_c_grille_louvres",
        "radiator_support_c",
    ] {
        assert!(!skin.mesh(name).unwrap().is_empty(), "empty mesh {name}");
    }
    // Apply the whole-drawing limits in tools/vehicle-kit/impact/structure.py.
    // Count each time interval once even if several parts cross at the same time.
    let mut over_limit = vec![false; samples.len()];
    let drawing = glb::read(&files.iter().find(|(p, _)| p.ends_with(".glb")).unwrap().1).unwrap();
    if std::env::var("FE_LINER_RETURN").as_deref() == Ok("1") {
        check_return_seams(&templates[name], &skin, &drawing);
    }
    for mesh in &skin.meshes {
        let verts: Vec<_> = mesh.verts().collect();
        if mesh.name == COVER
            || mesh.name == "bumper_beam_front_c"
            || mesh.name.starts_with("headlamp_")
            || matches!(mesh.name.as_str(), "hood_outer_c" | "hood_inner_c")
        {
            let model = drawing.meshes.iter().find(|m| m.name == mesh.name).unwrap();
            let model = flexskin::glb_mesh(&drawing, model);
            let raw = skin_stretch(&model, &verts, &poses);
            if mesh.name.starts_with("hood_") || mesh.name == COVER {
                let cut::Drawn { worst: (ratio, ms, edge), over } = cut::stretch(&model, &verts, &ids, &beams, &samples, 1.6);
                println!("{}: on metal that holds, max stretch {ratio:.3} at {ms} ms, edge {edge:?}; {:.2} % of its area over a tear and past 1.6", mesh.name, over * 100.0);
                if ratio > 1.6 || over > cut::OVER {
                    failures.push(format!("{}: V9 stretch {ratio} (limit 1.6) at {ms} ms on {edge:?} where the metal holds, {:.2} % of its area (limit {:.0}) stretched over a tear", mesh.name, over * 100.0, cut::OVER * 100.0));
                }
            } else if let Err(failure) = raw {
                failures.push(failure);
            }
        }
        let amp = verts.iter().map(flexskin::amplification).fold(0., f64::max);
        let mut peak = (0., 0, 0);
        let mut late = 0.0_f32;
        let mut over = 0;
        for (k, (ms, nodes, _)) in samples.iter().enumerate() {
            let mut worst = 0.0_f32;
            for (i, v) in verts.iter().enumerate() {
                let (p, _) = flexskin::eval(&v.w, v.off, v.nrm, nodes);
                assert!(p.is_finite());
                let d = depth(p);
                worst = worst.max(d);
                if d > peak.0 {
                    peak = (d, *ms, i);
                }
            }
            if *ms >= 300 {
                late = late.max(worst);
            }
            if worst > 0.01 && *ms < 400 {
                over += 4;
                over_limit[k] = true;
            }
        }
        let row = format!(
            "{}: peak {:.1} mm at {} ms, vertex {}, late {:.1} mm, above 10 mm for {over} ms, max amplification {amp:.2}",
            mesh.name, peak.0 * 1000., peak.1, peak.2, late * 1000.
        );
        let front = mesh.name.starts_with("hood_")
            || mesh.name.starts_with(COVER)
            || mesh.name.starts_with("radiator_support_");
        if front || peak.0 > 0.01 {
            println!("{row}");
        }
        if peak.0 > 0.07 || late > 0.03 || over > 200 || (front && amp > 3.0) {
            failures.push(row);
        }
    }
    let duration = 4 * over_limit.iter().filter(|&&over| over).count();
    println!("whole skin above 10 mm for {duration} ms");
    assert!(
        failures.is_empty() && duration <= 200,
        "peak limit 70 mm, late limit 30 mm, front amplification limit 3, wall time {duration}/200 ms\n{}",
        failures.join("\n")
    );
}

/// Repeat V9 against an existing export, including both the moderate offset and
/// the faster half wall. This avoids a full regeneration during binding trials.
/// Run from engine with KIT_CORNER_RIG=$PWD/out/hood/rig DAT_ENERGY=1 cargo test
/// --profile fast -p engine-softbody-authoring --test kit_bumper cover_stretch_matrix
/// -- --ignored --nocapture
#[test]
#[ignore = "requires generated midsize export with independent front panels"]
fn cover_stretch_matrix() {
    let files = kit_corner_fixture::files();
    let file = |ext: &str| &files.iter().find(|(n, _)| n.ends_with(ext)).unwrap().1;
    let drawing = glb::read(file(".glb")).unwrap();
    let skin = flexskin::SkinBytes::parse(file(".rskin")).unwrap();
    let mut parts = vec![
        "bumper_cover_front_c",
        "bumper_cover_front_c_grille",
        "bumper_cover_front_c_grille_louvres",
        "bumper_beam_front_c",
    ];
    if std::env::var("FE_HOOD_TRIBUTARY").as_deref() == Ok("layers") {
        parts.extend(["hood_inner_c", "hood_outer_c"]);
    }
    let skins: Vec<_> = parts
        .into_iter()
        .map(|part| {
            let model = drawing.meshes.iter().find(|m| m.name == part).unwrap();
            let mesh = flexskin::glb_mesh(&drawing, model);
            let verts: Vec<_> = skin.mesh(part).unwrap().verts().collect();
            assert!(!mesh.tris.is_empty() && !verts.is_empty());
            (mesh, verts)
        })
        .collect();
    let name = "kit_midsize";
    let car = crash_templates::template_from_files(name, &files).unwrap();
    let ids: Vec<_> = skin
        .nodes
        .iter()
        .map(|n| car.desc.nodes.iter().position(|q| q.name == *n).unwrap())
        .collect();
    let templates = cr::Templates::from([(name.to_string(), car)]);
    for (id, contact) in [("S01", Contact::Continuous), ("S11", Contact::Edge)] {
        let scenario = cr::get(id).unwrap();
        let (family, base) = scenario.family().unwrap();
        let mut params = vec![("car".into(), name.into())];
        if id == "S11" {
            params.extend([
                ("speed".into(), "108".into()),
                ("overlap".into(), "0.5".into()),
            ]);
        }
        let values = family.parse_onto(base, &params).unwrap();
        let scenario = scenario.with_values(&values).unwrap();
        for run in 0..8 {
            let mut built = scenario
                .build(&templates, Jitter::run(run), contact)
                .unwrap();
            built.fleet[0].series_bar = true;
            let mut runner = CpuRunner::new(&built);
            let mut samples = Vec::new();
            // Sample the first half-second on the recorder's 4 ms grid.
            for ms in (0..=500).step_by(4) {
                let frame = runner.sample().unwrap();
                let nodes = ids.iter().map(|&i| frame.pos[0][i]).collect();
                samples.push((ms, nodes));
                if ms < 500 {
                    runner.frame(cr::SAMPLE_STEPS).unwrap();
                }
            }
            println!(
                "{id} run {run} {contact:?}, ms from launch, contact work {:?} J",
                runner.contact_removed()
            );
            for (mesh, verts) in &skins {
                skin_stretch(mesh, verts, &samples).unwrap();
            }
        }
    }
}

// Independent comparison for the Seals trial's S11 run 3 regression. Keep
// cover_stretch_matrix as the unconditional raw V9 gate. A face can stop
// carrying paint long before its original weights reach peak extension.
// Use the exact same physical frames even at a different observation rate.
#[derive(Default, Debug)]
struct PaintPeak {
    ratio: f32,
    step: u32,
    edge: [usize; 2],
}

impl PaintPeak {
    fn observe(&mut self, step: u32, a: usize, b: usize, pos: &[Vec3], rest: &[Vec3]) {
        let length = rest[a].distance(rest[b]);
        if length >= 1e-4 {
            let ratio = pos[a].distance(pos[b]) / length;
            assert!(ratio.is_finite());
            if ratio > self.ratio {
                *self = Self {
                    ratio,
                    step,
                    edge: [a, b],
                };
            }
        }
    }
    fn report(&self, label: &str) {
        assert!(self.ratio > 0.);
        println!(
            "{label}: {:.6} at {:.1} ms {:?}, exceeds V9: {}",
            self.ratio,
            self.step as f32 / 2.,
            self.edge,
            self.ratio > 1.6
        );
    }
}

fn require_cover_limits() -> bool {
    let require_v9 = std::env::var("KIT_REQUIRE_CARRY_V9").as_deref() == Ok("1");
    if require_v9 {
        assert_ne!(std::env::var("KIT_REPLAY_MICRO_FIT").as_deref(), Ok("1"));
        for key in [
            "RUBBLE_STATIC_GUARD",
            "RUBBLE_WEIGHTED_SPLIT",
            "RUBBLE_BUDGETED_SHIFT",
        ] {
            assert_eq!(std::env::var(key).as_deref(), Ok("1"), "{key}");
        }
    }
    require_v9
}

/// Reproduce the guarded wall fixture from engine/ with
/// RUBBLE_STATIC_GUARD=1 RUBBLE_WEIGHTED_SPLIT=1 RUBBLE_BUDGETED_SHIFT=1 \
/// KIT_CORNER_RIG=$PWD/out/rig KIT_PAINT_HZ=250 cargo test --profile fast \
/// -p engine-softbody-authoring --test kit_bumper cover_carry_trace -- --ignored --nocapture
/// Try 60 or 2000 for draw-cadence sensitivity. This is CPU sheet carry,
/// without optional local rim cuts, presentation interpolation or GPU shading.
/// KIT_REPLAY_MICRO_FIT=1 applies the opt-in cover refit in memory to an
/// existing FE_FRONT_FACE_FIT export, without re-exporting any physics.
/// By default, passing verifies split continuity and trace integrity only. Read the
/// four reported peaks independently of the raw cover_stretch_matrix gate.
/// Set KIT_REQUIRE_CARRY_V9=1 to require the finished export to meet
/// V9 on the entire cover before and after release.
#[test]
#[ignore = "requires a midsize export with a front cover"]
fn cover_carry_trace() {
    let require_v9 = require_cover_limits();
    use engine_softbody_authoring::fragment_skin::{FragmentSkin, SurfacePatches};
    let hz = std::env::var("KIT_PAINT_HZ").map_or(250, |s| s.parse::<u32>().unwrap());
    assert!(matches!(hz, 60 | 250 | 2000));
    let files = kit_corner_fixture::files();
    let file = |ext: &str| &files.iter().find(|(n, _)| n.ends_with(ext)).unwrap().1;
    let drawing = glb::read(file(".glb")).unwrap();
    let skin = flexskin::SkinBytes::parse(file(".rskin")).unwrap();
    let part = "bumper_cover_front_c";
    let model = drawing.meshes.iter().find(|m| m.name == part).unwrap();
    let mesh = flexskin::glb_mesh(&drawing, model);
    let mut verts: Vec<_> = skin.mesh(part).unwrap().verts().collect();
    let name = "kit_midsize";
    let car = crash_templates::template_from_files(name, &files).unwrap();
    let ids: Vec<_> = skin
        .nodes
        .iter()
        .map(|n| car.desc.nodes.iter().position(|q| q.name == *n).unwrap())
        .collect();
    let templates = cr::Templates::from([(name.to_string(), car)]);
    let scenario = cr::get("S11").unwrap();
    let (family, base) = scenario.family().unwrap();
    let values = family
        .parse_onto(
            base,
            &[
                ("car".into(), name.into()),
                ("speed".into(), "108".into()),
                ("overlap".into(), "0.5".into()),
            ],
        )
        .unwrap();
    let scenario = scenario.with_values(&values).unwrap();
    let mut built = scenario
        .build(&templates, Jitter::run(3), Contact::Edge)
        .unwrap();
    built.fleet[0].series_bar = true;
    let mut runner = CpuRunner::new(&built);
    assert!(runner.0.sleep.is_none());
    let doc: serde_json::Value = serde_json::from_slice(file("_bumper_F.jbeam")).unwrap();
    let data = &doc["kit_midsize_bumper_F"];
    let idx = |s: &str| skin.nodes.iter().position(|x| x == s).unwrap();
    let mut rest = vec![Vec3::ZERO; ids.len()];
    let mut local = std::collections::HashMap::new();
    for row in data["nodes"].as_array().unwrap().iter().skip(1) {
        let i = idx(row[0].as_str().unwrap());
        rest[i] = Vec3::from_array([1, 2, 3].map(|k| row[k].as_f64().unwrap() as f32));
        local.insert(ids[i] as u32, i as u32);
    }
    if std::env::var("KIT_REPLAY_MICRO_FIT").as_deref() == Ok("1") {
        use engine_softbody_authoring::authoring::fe_import::bind::micro;
        let n = micro::cover(&mut verts, &rest, &mesh.pos, &drawing, model, &|x| {
            Vec3::new(x.x, -x.z, x.y)
        })
        .unwrap();
        assert!(n > 0, "no sub-resolution groups refitted");
        println!("micro-fit repacked {n} cover vertices");
    }
    let faces: Vec<_> = data["triangles"]
        .as_array()
        .unwrap()
        .iter()
        .skip(1)
        .map(|r| [0, 1, 2].map(|i| idx(r[i].as_str().unwrap()) as u32))
        .collect();
    let links: Vec<_> = built.fleet[0]
        .beams
        .iter()
        .enumerate()
        .filter_map(|(k, b)| Some((k, *local.get(&b.a)?, *local.get(&b.b)?)))
        .collect();
    let patch = SurfacePatches::new(&rest, faces.clone()).unwrap();
    let mut islands = vec![0; ids.len()];
    let mut panel = FragmentSkin::new(verts.clone(), mesh.tris.clone(), ids.len()).unwrap();
    let mut broken = vec![false; links.len()];
    let mut raw = vec![Vec3::ZERO; verts.len()];
    let mut carried = raw.clone();
    let mut peaks: [PaintPeak; 4] = Default::default();
    let (a, b) = (17917, 17495);
    for i in [a, b] {
        let weights: Vec<_> = verts[i]
            .w
            .iter()
            .filter(|w| w.1 != 0.)
            .map(|w| (&skin.nodes[w.0 as usize], w.1))
            .collect();
        println!("vertex {i} {:?} position weights {weights:?}", mesh.pos[i]);
    }
    let adjacent = |t: &&[u32; 3]| t.contains(&(a as u32)) && t.contains(&(b as u32));
    assert_eq!(
        mesh.tris.iter().filter(adjacent).count(),
        2,
        "changed bumper witness"
    );
    let mut next = 0;
    for step in 0..=1000 {
        // frame(0) runs the wing and origin update once per original sample.
        if step > 0 {
            if (step - 1) % cr::SAMPLE_STEPS == 0 {
                runner.frame(0).unwrap();
            }
            runner.0.step();
        }
        if step * hz < next {
            continue;
        }
        next += 2000;
        let f = runner.sample().unwrap();
        let nodes: Vec<_> = ids.iter().map(|&i| f.pos[0][i]).collect();
        let mut changed = false;
        for (gone, &(k, x, y)) in broken.iter_mut().zip(&links) {
            if !*gone && f.beams[0][k].broken {
                *gone = true;
                changed = true;
                println!(
                    "{:.1} ms: observed {}–{} broken",
                    step as f32 / 2.,
                    skin.nodes[x as usize],
                    skin.nodes[y as usize]
                );
            }
        }
        if changed {
            let mut pieces: Vec<_> = (0..ids.len() as u32).collect();
            let mut dead = vec![false; faces.len()];
            for (&gone, &(_, x, y)) in broken.iter().zip(&links) {
                if gone {
                    for (d, t) in dead.iter_mut().zip(&faces) {
                        *d |= t.contains(&x) && t.contains(&y);
                    }
                } else {
                    let (l, r) = (pieces[x as usize], pieces[y as usize]);
                    for p in &mut pieces {
                        if *p == r {
                            *p = l;
                        }
                    }
                }
            }
            islands = patch.labels_after(&pieces, &dead, &islands).unwrap();
            let before = [a, b].map(|i| panel.eval(i, &nodes).0);
            let cut = panel.split(&nodes, &islands).unwrap();
            for (i, pos) in [a, b].into_iter().zip(before) {
                assert!(
                    panel.eval(i, &nodes).0.distance(pos) < 1e-5,
                    "release jump at {i}"
                );
            }
            println!(
                "{cut} triangles cut, {} witness faces retained",
                panel.draw().0.iter().filter(adjacent).count()
            );
        }
        for (i, v) in verts.iter().enumerate() {
            raw[i] = flexskin::eval(&v.w, v.off, v.nrm, &nodes).0;
            carried[i] = panel.eval(i, &nodes).0;
        }
        peaks[0].observe(step, a, b, &raw, &mesh.pos);
        if panel.draw().0.iter().any(|t| adjacent(&t)) {
            peaks[1].observe(step, a, b, &carried, &mesh.pos);
        }
        for (peak, positions, triangles) in [
            (2, &raw, mesh.tris.as_slice()),
            (3, &carried, panel.draw().0),
        ] {
            for t in triangles {
                for j in 0..3 {
                    peaks[peak].observe(
                        step,
                        t[j] as usize,
                        t[(j + 1) % 3] as usize,
                        positions,
                        &mesh.pos,
                    );
                }
            }
        }
    }
    println!(
        "S11 run 3 Edge {hz} Hz observations, contact work {:?} J",
        runner.contact_removed()
    );
    for (peak, name) in
        peaks
            .iter()
            .zip(["witness raw", "witness carry", "cover raw", "cover carry"])
    {
        peak.report(name);
    }
    if require_v9 {
        for (kind, peak) in ["raw", "carried"].iter().zip(&peaks[2..]) {
            assert!(
                peak.ratio <= 1.6,
                "{kind} cover exceeds V9 at {hz} Hz: {peak:?}"
            );
        }
    }
}
