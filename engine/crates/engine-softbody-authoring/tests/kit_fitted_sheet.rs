//! Production import of a fitted compact before and after enabling
//! FE_HOOD_FRACTURE, FE_HOOD_PATCHES and FE_COVER_TEAR on FE_FITTED_CONTACT.
//! Prescribed extension checks that the imported links can actually tear.
//! It is a constitutive test, not a prediction of which links fail in a crash.
use engine_softbody::{
    desc::{SoftBeam, SoftVehicleDesc},
    explicit_beams::ExplicitBeams,
    jbeam::load_jbeam,
};
use engine_softbody_authoring::vehicle_compare::settings;
use glam::Vec3;
use std::{collections::BTreeSet, env, fs, path::PathBuf};

fn import(key: &str) -> SoftVehicleDesc {
    let root = PathBuf::from(env::var_os(key).unwrap_or_else(|| panic!("missing {key}")));
    let manifest: Vec<String> =
        serde_json::from_slice(&fs::read(root.join("files.json")).unwrap()).unwrap();
    let mut config = None;
    let mut parts = Vec::new();
    for name in manifest {
        if name.ends_with(".pc") {
            assert!(config
                .replace(fs::read_to_string(root.join(name)).unwrap())
                .is_none());
        } else if name.ends_with(".jbeam") {
            let text = fs::read_to_string(root.join(&name)).unwrap();
            parts.push((name, text));
        }
    }
    let files = parts
        .iter()
        .map(|(name, text)| (name.as_str(), text.as_str()))
        .collect::<Vec<_>>();
    load_jbeam(&files, Some(config.as_deref().unwrap())).unwrap()
}

fn groups(b: &SoftBeam) -> Vec<u32> {
    std::iter::once(b.break_group)
        .chain(b.jbeam.unwrap().extra_break_groups)
        .chain(b.passive_break_groups.iter().copied())
        .filter(|g| *g != 0)
        .collect()
}

// Numeric group IDs can move when new tear sites are inserted ahead of
// the mounts. Compare names in order as well as the full mechanical row.
fn normalized(b: &SoftBeam) -> SoftBeam {
    let mut row = b.clone();
    row.break_group = 0;
    row.jbeam.as_mut().unwrap().extra_break_groups = [0; 2];
    row.passive_break_groups.clear();
    row
}

fn inspect(d: &SoftVehicleDesc, sim: &ExplicitBeams, name: &str, limit: f32) -> BTreeSet<usize> {
    let members = &d.part(&format!("kit_midsize_{name}")).unwrap().nodes;
    let edge = |a: u32, b: u32| (a.min(b), a.max(b));
    let mut skin = BTreeSet::new();
    let mut faces = Vec::new();
    for (i, f) in sim.triangles.iter().enumerate() {
        if !sim.tri_anti_only(i) && f.nodes.iter().all(|n| members.contains(n)) {
            faces.push(i);
            for j in 0..3 {
                skin.insert(edge(f.nodes[j], f.nodes[(j + 1) % 3]));
            }
        }
    }
    assert!(!faces.is_empty(), "{name} has no physical faces");
    let nearest = |node: u32| {
        let pos = |i: u32| sim.nodes[i as usize].pos;
        let dist = |i: u32| pos(i).distance_squared(pos(node));
        faces
            .iter()
            .flat_map(|&i| sim.triangles[i].nodes)
            .min_by(|&a, &b| dist(a).total_cmp(&dist(b)))
            .unwrap()
    };
    let mut primary = BTreeSet::new();
    let mut followers = BTreeSet::new();
    let mut links = BTreeSet::new();
    let mut extension = 0.0_f32;
    for (i, b) in d.beams.iter().enumerate() {
        if !members.contains(&b.a) || !members.contains(&b.b) {
            continue;
        }
        links.insert(i);
        let j = b.jbeam.unwrap();
        assert!(j.break_at_expansion && !j.disable_triangle_breaking);
        assert_eq!(j.deform_limit_expansion, limit);
        let live = &sim.beams[i];
        assert_eq!((live.a, live.b), (b.a, b.b));
        assert!(live.tt.is_finite() && live.tt > 0. && live.strength.is_infinite());
        assert_eq!(live.long_bound, -(1. + limit) * live.rest0);
        extension = extension.max(limit + live.tt / (live.k * live.rest0));
        let refs = groups(b);
        if skin.remove(&edge(b.a, b.b)) {
            assert!(live.group > 0 && !b.break_group_passive);
            assert_eq!(refs, [live.group as u32]);
            assert!(primary.insert(b.break_group));
            assert!(
                d.break_groups[b.break_group as usize - 1].starts_with(&format!("sheet_{name}_"))
            );
        } else if !refs.is_empty() {
            assert!(live.group < 0 && b.break_group_passive);
            followers.extend(refs);
        } else {
            // A short tie through the panel thickness projects to one
            // vertex. Every brace spanning two sites needs a release path.
            assert_eq!(nearest(b.a), nearest(b.b), "ungrouped {name} brace {i}");
        }
    }
    assert!(skin.is_empty(), "missing {name} edges {skin:?}");
    assert!(!followers.is_empty() && followers.is_subset(&primary));

    // Stretch every strip equally about a fixed material point. At half
    // the plastic limit all must hold. Beyond the longest elastic allowance
    // plus the material limit all must release and invalidate their faces.
    assert!(extension.is_finite());
    for (strain, torn) in [(limit * 0.5, false), (extension * 1.01, true)] {
        let mut test = sim.clone();
        let center = test.nodes[members[0] as usize].pos;
        for &n in members {
            let p = &mut test.nodes[n as usize].pos;
            *p += (*p - center) * strain;
        }
        test.step_rest();
        for &idx in &links {
            assert_eq!(
                test.beams[idx].broken, torn,
                "{name} link {idx} at {strain}"
            );
        }
        // The beam pass retires faces from the preceding pass's breaks.
        // Hold the prescribed displacement across that boundary.
        test.step_rest();
        for &idx in &faces {
            assert_eq!(test.tri_dead[idx], torn, "{name} face {idx} at {strain}");
        }
    }
    println!(
        "{name}: {} links, {} release sites, {} faces",
        links.len(),
        primary.len(),
        faces.len()
    );
    links
}

#[test]
#[ignore = "requires fitted KIT_CORNER_RIG baseline and KIT_PAIR_TRIAL with both sheets enabled"]
fn fitted_sheets_rupture_after_import_without_remounting() {
    let base = import("KIT_CORNER_RIG");
    let d = import("KIT_PAIR_TRIAL");
    assert_eq!(
        base.nodes, d.nodes,
        "mass, node placement or collision flags changed"
    );
    assert_eq!(base.triangles, d.triangles, "collision topology changed");
    assert_eq!(base.wheels, d.wheels);
    assert_eq!(base.beams.len(), d.beams.len());
    let id = d.node_index();
    let z = |n: &str| d.nodes[id[n] as usize].position[2];
    assert!(
        (z("hub_fl_ai") - z("hub_rl_ai") - 2.539).abs() < 0.001,
        "expected compact wheelbase"
    );
    let sim = ExplicitBeams::from_desc_jbeam_raycast(&d, Vec3::ZERO, Vec3::ZERO, settings())
        .unwrap()
        .0;
    let mut links = inspect(&d, &sim, "hood", 0.32);
    links.extend(inspect(&d, &sim, "bumper_F", 0.25));
    let names = |car: &SoftVehicleDesc, b: &SoftBeam| {
        groups(b)
            .into_iter()
            .map(|i| car.break_groups[i as usize - 1].clone())
            .collect::<Vec<_>>()
    };
    for (i, (a, b)) in base.beams.iter().zip(&d.beams).enumerate() {
        let mut new = normalized(b);
        if links.contains(&i) {
            let old = a.jbeam.unwrap();
            assert!(!old.break_at_expansion && groups(a).is_empty());
            new.break_group_passive = a.break_group_passive;
            let j = new.jbeam.as_mut().unwrap();
            j.deform_limit_expansion = old.deform_limit_expansion;
            j.break_at_expansion = false;
        } else {
            assert_eq!(
                names(&base, a),
                names(&d, b),
                "mount or other group changed at {i}"
            );
        }
        assert_eq!(normalized(a), new, "unintended change at link {i}");
    }
}

/// Pull one grip at a time away from its steel receiver. Reuse the complete
/// imported network and actual failure laws. This is a prescribed extension,
/// not a drag or impact test. An authored tie can be declared on either end.
#[test]
#[ignore = "requires KIT_PAIR_TRIAL fitted compact with local reinforcement clips"]
fn fitted_cover_grips_release_independently() {
    use engine_softbody::desc::BeamKind;
    use std::collections::BTreeMap;
    let d = import("KIT_PAIR_TRIAL");
    let part = |p: &str| &d.part(&format!("kit_midsize_{p}")).unwrap().nodes;
    let cover = part("bumper_F");
    let module = part("bumper_beam_F");
    let fenders = [part("fender_L"), part("fender_R")];
    let sim = ExplicitBeams::from_desc_jbeam_raycast(&d, Vec3::ZERO, Vec3::ZERO, settings())
        .unwrap()
        .0;
    let mut sides = [false; 2];
    let mut clips = BTreeMap::new();
    for (i, b) in d.beams.iter().enumerate() {
        if b.kind == BeamKind::Support {
            continue;
        }
        let (grip, carrier) = match (cover.contains(&b.a), cover.contains(&b.b)) {
            (true, false) => (b.a, b.b),
            (false, true) => (b.b, b.a),
            _ => continue,
        };
        assert_eq!(b.kind, BeamKind::Normal);
        assert!(b.strength.is_finite() && b.strength > 0. && b.break_group > 0);
        if let Some(side) = fenders.iter().position(|nodes| nodes.contains(&carrier)) {
            sides[side] = true;
            continue;
        }
        assert!(
            module.contains(&carrier),
            "unexpected front cover carrier at {i}"
        );
        let name = &d.break_groups[b.break_group as usize - 1];
        assert!(name.starts_with("bumper_F_bolt_"));
        let j = b.jbeam.unwrap();
        assert!(j.break_at_expansion && j.deform_limit_expansion > 0.);
        clips
            .entry(name)
            .or_insert_with(Vec::new)
            .push((i, grip, carrier));
    }
    assert_eq!(sides, [true, true]);
    assert!(clips.len() >= 8, "missing original front clip sites");
    let position = |n: u32| sim.nodes[n as usize].pos;
    for (name, links) in &clips {
        for &(i, grip, carrier) in links {
            let live = &sim.beams[i];
            let axis = (position(grip) - position(carrier)).normalize();
            let stroke = live.rest0 * d.beams[i].jbeam.unwrap().deform_limit_expansion;
            // This is a fresh, stationary extension. The explicit solver tests
            // ultimate load after plastic return. Above proof, the force for
            // that first step is (k * extension + proof) / 2 until the travel
            // limit tears the strip. Strength / k alone is not a rupture stroke.
            assert!(live.tt > 0. && live.strength >= live.tt && live.plastic == 0.);
            let proof = live.tt / live.k;
            let travel = (proof + stroke).min((2. * live.strength - live.tt) / live.k);
            assert!(travel.is_finite() && travel > 0.);
            for (dist, should_break) in [(0., false), (proof * 0.5, false), (travel * 1.01, true)] {
                let mut trial = sim.clone();
                trial.nodes[grip as usize].pos += axis * dist;
                trial.step_rest();
                trial.step_rest();
                for (other, fan) in &clips {
                    for &(idx, _, _) in fan {
                        assert_eq!(
                            trial.beams[idx].broken,
                            should_break && name == other,
                            "pull {name} by {dist} m, checking {other} link {idx}"
                        );
                    }
                }
            }
        }
    }
    println!(
        "{} independent steel receiver sites, both fender attachments present",
        clips.len()
    );
}
