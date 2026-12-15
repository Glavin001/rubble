//! Reproduce the offset crash that drove the lower return of the painted bumper
//! through the block. Test exported weights on the deformed car, including trim.
//! No GPU, film files or local reference assets required.
//! Run from engine with cargo test --profile fast -p engine-softbody-authoring
//! --test kit_bumper -- --nocapture.
//! FE_COVER_FIT=1 includes the front cover in the V9 edge stretch guard.
//! FE_BUMPER_BRACE=1 also checks the virtual brace in the 64 km/h offset test.
//! Pass KIT_CORNER_RIG to replay the full half-wall check on the exact
//! export, including all optical layers and the raw paint before tears.
//! FE_LINER_RETURN=1 checks both front returns on the exported bumper tray.
mod kit_corner_fixture;
use engine_softbody::crash_reference::{self as cr, Contact, CpuRunner, Jitter, Runner};
use engine_softbody_authoring::{authoring::fe_import::kit_car, crash_templates, flexskin, glb};
use glam::Vec3;

// V9 in fe_bind_check compares every triangle edge at least 0.1 mm long
// against its own rest length. A single spike can hide in an assembly's p99.
fn skin_stretch(
    mesh: &engine_softbody_authoring::flexmesh::DaeMesh,
    verts: &[flexskin::Vert],
    samples: &[(i32, Vec<Vec3>)],
) {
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
    assert!(
        ratio <= 1.6,
        "{}: V9 stretch {ratio} at {ms} ms on {a}-{b}",
        mesh.name
    );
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
        return check_half_wall(&kit_corner_fixture::files(), true);
    }
    let name = "kit_midsize";
    let work = std::env::temp_dir().join(format!("kit-offset-{}", std::process::id()));
    let car = kit_car::build(name, "{}", &work);
    let _ = std::fs::remove_dir_all(&work);
    check_half_wall(&car.unwrap().files, false);
}

fn check_half_wall(files: &[(String, Vec<u8>)], loaded: bool) {
    let name = "kit_midsize";
    let template = crash_templates::template_from_files(name, files).unwrap();
    let bytes = &files.iter().find(|(p, _)| p.ends_with(".rskin")).unwrap().1;
    let skin = flexskin::SkinBytes::parse(bytes).unwrap();
    let housing_depth = std::env::var("FE_HOUSING_DEPTH").as_deref() == Ok("1");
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
        if housing_depth && std::env::var("FE_LOCAL_HOOD_LATCH").as_deref() == Ok("1") {
            // Run 1 used to bury an internal lamp brace. Check every node,
            // including noncontact supports, not just the painted surface.
            for seed in 1..8 {
                let mut built = s
                    .build(&templates, Jitter::run(seed), Contact::Edge)
                    .unwrap();
                built.fleet[0].series_bar = true;
                let (centre, half) = built.layout.boxes[0];
                let mut runner = CpuRunner::new(&built);
                let mut peak = f32::NEG_INFINITY;
                for _ in 0..125 {
                    runner.frame(cr::SAMPLE_STEPS).unwrap();
                    for &p in &runner.sample().unwrap().pos[0] {
                        assert!(p.is_finite());
                        peak = peak.max((half - (p - centre).abs()).min_element());
                    }
                }
                println!(
                    "half wall run {seed} peak {peak} m, contact work {:?} J",
                    runner.contact_removed()
                );
                assert!(
                    (-0.01..0.001).contains(&peak),
                    "half wall run {seed} depth {peak} m"
                );
            }
        }
    }
    let mut built = s.build(&templates, Jitter::run(0), Contact::Edge).unwrap();
    built.fleet[0].series_bar = true;
    let (centre, half) = built.layout.boxes[0];
    assert_eq!(built.layout.yaw_of(0), 0.);
    assert_eq!(built.layout.bodies[0].speed, 30.);
    assert_eq!(built.layout.impact_s, 0.1);
    assert_eq!(cr::SAMPLE_STEPS as f32 * cr::DT, 0.004);
    let depth = |p: Vec3| (half - (p - centre).abs()).min_element();
    let mut runner = CpuRunner::new(&built);
    let mut samples = Vec::new();
    // Same 4 ms readback and 0.5 ms integration as the single-car GPU recorder.
    for ms in (-100..=400).step_by(4) {
        let frame = runner.sample().unwrap();
        let nodes: Vec<_> = ids.iter().map(|&j| frame.pos[0][j]).collect();
        samples.push((ms, nodes));
        if ms < 400 {
            runner.frame(cr::SAMPLE_STEPS).unwrap();
        }
    }
    match runner.contact_removed() {
        Some(joules) => println!("contact removed {joules} J"),
        None => println!("contact work unavailable for this contact mode"),
    }
    let node_peak = samples
        .iter()
        .flat_map(|(_, p)| p.iter())
        .map(|&p| depth(p))
        .fold(f32::NEG_INFINITY, f32::max);
    assert!(
        (-0.01..0.001).contains(&node_peak),
        "expected contact with negligible node penetration, signed depth {node_peak} m"
    );
    let mut failures = Vec::new();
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
    let cover_fit = loaded || std::env::var("FE_COVER_FIT").as_deref() == Ok("1");
    if std::env::var("FE_LINER_RETURN").as_deref() == Ok("1") {
        check_return_seams(&templates[name], &skin, &drawing);
    }
    for mesh in &skin.meshes {
        let verts: Vec<_> = mesh.verts().collect();
        if (cover_fit && mesh.name == COVER)
            || mesh.name == "bumper_beam_front_c"
            || mesh.name.starts_with("headlamp_")
            || matches!(mesh.name.as_str(), "hood_outer_c" | "hood_inner_c")
        {
            let model = drawing.meshes.iter().find(|m| m.name == mesh.name).unwrap();
            skin_stretch(&flexskin::glb_mesh(&drawing, model), &verts, &samples);
        }
        let amp = verts.iter().map(flexskin::amplification).fold(0., f64::max);
        let mut peak = (0., 0, 0);
        let mut late = 0.0_f32;
        let mut over = 0;
        for (k, (ms, nodes)) in samples.iter().enumerate() {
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
                skin_stretch(mesh, verts, &samples);
            }
        }
    }
}
