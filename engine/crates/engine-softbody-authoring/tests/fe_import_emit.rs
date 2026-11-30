//! FE import's back end on a hand-built coarse car (`fe_import_box`, our own content): the
//! coarse car validates, the fit keeps every node in its budget and the car under the step's
//! bound, the files are the same bytes twice, they load with the coarse car's counts and
//! mass, the lint has no hard failure, the car stands parked 1 s, and a 30 km/h wall creates
//! no energy and breaks nothing outside a break group. Every validation error has a case.
//!
//! `cargo test --release -p engine-softbody-authoring --test fe_import_emit -- --nocapture`

#[path = "fe_import_box/mod.rs"]
mod fe_import_box;

use engine_softbody::crash_reference::{
    self as cr, families, Contact, CpuRunner, Jitter, Templates,
};
use engine_softbody::explicit_beams::ExplicitBeams;
use engine_softbody_authoring::authoring::fe_import::{self, coarse::*, emit, fit, gate};
use engine_softbody_authoring::authoring::gen2::build;
use engine_softbody_authoring::authoring::lint::Level;
use engine_softbody_authoring::crash_templates;
use engine_softbody_authoring::vehicle_compare::{lowest_point, rigid_fit, settings};
use glam::Vec3;
use std::path::PathBuf;

const FIXTURE: &str = "tests/data/fe_import/box_coarse.json";

fn fixture_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(FIXTURE)
}

fn fixture() -> CoarseCar {
    let text = std::fs::read_to_string(fixture_path()).expect("the committed fixture");
    CoarseCar::from_json(&text).unwrap_or_else(|e| panic!("{FIXTURE}: {e}"))
}

/// The emitted folder under the test target dir (`<dir>/files.json`, `<dir>/fe_box/...`).
fn written(tag: &str) -> (CoarseCar, PathBuf, Vec<(String, Vec<u8>)>) {
    let cc = fixture();
    let files = emit::files(&cc, &fit::fit(&cc));
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("fe_import_{tag}"));
    for (p, bytes) in &files {
        let path = dir.join(p);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, bytes).unwrap();
    }
    (cc, dir, files)
}

fn load(dir: &std::path::Path, name: &str) -> engine_softbody::desc::SoftVehicleDesc {
    let files = engine_softbody::jbeam::read_vehicle_dir(dir, name).unwrap();
    let pc = std::fs::read_to_string(dir.join(name).join(format!("{name}.pc"))).ok();
    let refs: Vec<(&str, &str)> = files
        .iter()
        .map(|(a, b)| (a.as_str(), b.as_str()))
        .collect();
    engine_softbody::jbeam::load_jbeam(&refs, pc.as_deref()).unwrap()
}

#[test]
fn fixture_is_the_generators() {
    let text = fe_import_box::box_car().to_json();
    if std::env::var("FE_IMPORT_WRITE_FIXTURE").is_ok() {
        std::fs::create_dir_all(fixture_path().parent().unwrap()).unwrap();
        std::fs::write(fixture_path(), &text).unwrap();
    }
    assert_eq!(
        std::fs::read_to_string(fixture_path()).unwrap(),
        text,
        "{FIXTURE} is stale: FE_IMPORT_WRITE_FIXTURE=1 rewrites it"
    );
}

#[test]
fn the_box_car_validates() {
    let cc = fixture();
    println!(
        "{} nodes, {} beams, {} triangles, {} wheels, {:.1} kg",
        cc.nodes.len(),
        cc.beams.len(),
        cc.triangles.len(),
        cc.wheels.len(),
        cc.total_mass()
    );
    assert!(
        (60..=100).contains(&cc.nodes.len()),
        "{} nodes",
        cc.nodes.len()
    );
    assert_eq!(cc.wheels.len(), 4);
}

#[test]
fn fit_holds_the_step_and_every_node_budget() {
    let cc = fixture();
    let f = fit::fit(&cc);
    print!("{}", f.report.text());
    assert!(
        f.report.omega_h <= build::OMEGA_H + 1e-3,
        "omega h {}",
        f.report.omega_h
    );
    // Σk/m per node over the beams that share the budget (NORMAL), the hubs with their wheels
    let car = &f.rig.car;
    let mut s = vec![0.0f64; car.nodes.len()];
    for (j, b) in car.beams.iter().enumerate() {
        if matches!(cc.beams[j].kind, BeamKind::Normal) {
            s[b.a] += b.k as f64;
            s[b.b] += b.k as f64;
        }
    }
    for (i, n) in car.nodes.iter().enumerate() {
        let m = n.mass as f64 + f.hub_extra.get(&i).copied().unwrap_or(0.0) as f64;
        assert!(
            s[i] / m <= build::NODE_BUDGET as f64 * 1.0001,
            "{}: sum k/m {:.3e}",
            n.name,
            s[i] / m
        );
    }
    // every beam's damper at the generator's ratio (or above, for none)
    for (j, b) in car.beams.iter().enumerate() {
        let (ma, mb) = (f.rig.car.nodes[b.a].mass, f.rig.car.nodes[b.b].mass);
        let (ma, mb) = (
            ma + f.hub_extra.get(&b.a).copied().unwrap_or(0.0),
            mb + f.hub_extra.get(&b.b).copied().unwrap_or(0.0),
        );
        let zeta = b.c / (2.0 * (b.k * ma * mb / (ma + mb)).sqrt());
        assert!(
            (zeta - build::ZETA).abs() < 1e-3,
            "beam {j} {}-{}: zeta {zeta}",
            cc.beams[j].a,
            cc.beams[j].b
        );
    }
}

#[test]
fn emit_is_the_same_bytes_twice() {
    let cc = fixture();
    let a = emit::files(&cc, &fit::fit(&cc));
    let b = emit::files(&cc, &fit::fit(&cc));
    assert_eq!(a, b);
    let paths: Vec<&str> = a.iter().map(|(p, _)| p.as_str()).collect();
    for want in [
        "fe_box/fe_box.jbeam",
        "fe_box/fe_box.pc",
        "fe_box/crash.json",
        "files.json",
        "fe_box/fe_box_body.jbeam",
        "fe_box/fe_box_rails.jbeam",
    ] {
        assert!(paths.contains(&want), "no {want} in {paths:?}");
    }
    assert!(
        !a.iter()
            .any(|(p, t)| p.contains("gen2") || String::from_utf8_lossy(t).contains("gen2_")),
        "a gen2 name left"
    );
}

#[test]
fn the_folder_loads_with_the_coarse_cars_counts_and_mass() {
    let (cc, dir, _) = written("load");
    let d = load(&dir, &cc.name);
    assert_eq!(d.nodes.len(), cc.nodes.len());
    assert_eq!(d.beams.len(), cc.beams.len());
    assert_eq!(d.triangles.len(), cc.triangles.len());
    let total: f64 = d.nodes.iter().map(|n| n.mass as f64).sum::<f64>()
        + d.wheels.iter().map(|w| w.mass as f64).sum::<f64>();
    assert!(
        (total / cc.total_mass() - 1.0).abs() < 1e-3,
        "{total} kg against {}",
        cc.total_mass()
    );
    // each node where the coarse car puts it (0.1 mm), each wheel its mass, the rear driven
    for n in &cc.nodes {
        let l = d.nodes.iter().find(|x| x.name == n.name).unwrap();
        let off = Vec3::from_array(l.position).distance(Vec3::new(
            n.pos[0] as f32,
            n.pos[1] as f32,
            n.pos[2] as f32,
        ));
        assert!(off < 1e-4, "{}: {off} m", n.name);
    }
    assert_eq!(d.wheels.len(), 4);
    assert!(d
        .wheels
        .iter()
        .all(|w| (w.mass - 18.0).abs() < 1e-3 && (w.radius - 0.30).abs() < 1e-4));
    assert_eq!(d.wheels.iter().filter(|w| w.propulsion != 0).count(), 2);
    let zones: cr::ZoneMap =
        serde_json::from_slice(&std::fs::read(dir.join("fe_box/crash.json")).unwrap()).unwrap();
    assert_eq!(zones.gauges.len(), 7);
    assert_eq!(fe_import::emit::zone_map(&cc), zones);
}

#[test]
fn the_lint_has_no_hard_failure() {
    let (cc, _, files) = written("lint");
    let g = gate::gate(&cc, &files).unwrap();
    engine_softbody_authoring::authoring::lint::print("fe_box", &g.findings);
    print!("{}", g.summary(&cc));
    let hard: Vec<String> = g
        .findings
        .iter()
        .filter(|f| f.hard && f.level == Level::Fail)
        .map(|f| format!("{}: {} {:?}", f.rule, f.value, f.offenders))
        .collect();
    assert!(hard.is_empty(), "{hard:#?}");
    // the rules that need a render mesh or markers are not judged
    for r in gate::NEEDS_RENDER {
        assert!(
            g.findings
                .iter()
                .filter(|f| f.rule == *r)
                .all(|f| f.level == Level::Na),
            "{r}"
        );
    }
    assert!(g.omega_h <= engine_softbody_authoring::authoring::lint::OMEGA_H_PASS);
}

#[test]
fn it_stands_parked_for_1_s() {
    let (cc, dir, _) = written("park");
    let desc = load(&dir, &cc.name);
    let (mut sim, _) =
        ExplicitBeams::from_desc_jbeam_raycast(&desc, Vec3::ZERO, Vec3::ZERO, settings()).unwrap();
    sim.surface_contact = true;
    let nd = desc.nodes.len();
    let design: Vec<Vec3> = desc.nodes.iter().map(|n| Vec3::from(n.position)).collect();
    let low = lowest_point(&sim);
    for n in &mut sim.nodes {
        n.pos.y += 0.02 - low;
    }
    for _ in 0..2000 {
        sim.step();
    }
    let now: Vec<Vec3> = (0..nd).map(|i| sim.origin + sim.nodes[i].pos).collect();
    assert!(now.iter().all(|p| p.is_finite()));
    let ids: Vec<u32> = (0..nd as u32)
        .filter(|&i| !desc.nodes[i as usize].name.starts_with("hub"))
        .collect();
    let fit = rigid_fit(&design, &now, &ids);
    let (worst, at) = ids
        .iter()
        .map(|&i| {
            (
                (fit.to_rest(now[i as usize]) - design[i as usize]).length(),
                i,
            )
        })
        .fold((0.0f32, 0), |a, x| if x.0 > a.0 { x } else { a });
    let broken = sim.beams.iter().filter(|b| b.broken).count();
    let mut d: Vec<(f32, &str, Vec3)> = ids
        .iter()
        .map(|&i| {
            (
                (fit.to_rest(now[i as usize]) - design[i as usize]).length(),
                desc.nodes[i as usize].name.as_str(),
                fit.to_rest(now[i as usize]) - design[i as usize],
            )
        })
        .collect();
    d.sort_by(|a, b| b.0.total_cmp(&a.0));
    println!("largest drifts: {:?}", &d[..6.min(d.len())]);
    println!(
        "parked 1 s: worst drift {:.2} mm at {}, broken {broken}, lowest point {:.1} mm",
        worst * 1e3,
        desc.nodes[at as usize].name,
        lowest_point(&sim) * 1e3
    );
    assert_eq!(broken, 0);
    assert!(
        worst <= 0.005,
        "drift {:.2} mm at {}",
        worst * 1e3,
        desc.nodes[at as usize].name
    );
}

#[test]
fn a_30_kmh_wall_creates_no_energy_and_breaks_only_break_groups() {
    let (cc, dir, _) = written("wall");
    let design = local_design(&cc, &dir);
    let mut t = Templates::new();
    t.insert(design.clone(), crash_templates::template(&design).unwrap());
    let fam = &families::BLOCK;
    let sets = [
        ("car".to_string(), design.clone()),
        ("speed".to_string(), "30".to_string()),
    ];
    let v = fam
        .parse_onto(&fam.values(&Default::default()).unwrap(), &sets)
        .unwrap();
    let s = cr::family::scenario(fam, &v).unwrap();
    let built = s.build(&t, Jitter::run(0), Contact::Edge).unwrap();
    let mut runner = CpuRunner::new(&built);
    let report = cr::run(&s, &t, &built, 0, &mut runner, &mut |_| {}).unwrap();
    print!("{}", report.table());
    let m = |k: &str| report.metrics.get(k).copied().unwrap_or(f64::NAN);
    assert_eq!(m("all.finite"), 1.0);
    assert!(
        m("all.energy_gain_frac") <= 1e-3,
        "energy created: {} J ({} of the start)",
        m("all.energy_gain_j"),
        m("all.energy_gain_frac")
    );
    let veh = &runner.0.vehicles[0];
    let loose: Vec<String> = veh
        .beams
        .iter()
        .filter(|b| b.broken && b.group == 0)
        .map(|b| format!("{}-{}", b.a, b.b))
        .collect();
    let broken = veh.beams.iter().filter(|b| b.broken).count();
    println!("30 km/h wall: {broken} beams broken, {} outside a break group; energy gain {:.1} J ({:.5} of the start), crush peak {:.3} m, rebound {:.3}", loose.len(), m("all.energy_gain_j"), m("all.energy_gain_frac"), m("car.crush_peak"), m("car.rebound_ratio"));
    assert!(loose.is_empty(), "broken outside a break group: {loose:?}");
}

/// `local:<dir's name>/<pc>`, with `RUBBLE_LOCAL_MODS` at the test target dir (every test
/// sets it to the same value).
fn local_design(cc: &CoarseCar, dir: &std::path::Path) -> String {
    std::env::set_var("RUBBLE_LOCAL_MODS", env!("CARGO_TARGET_TMPDIR"));
    format!(
        "local:{}/{}",
        dir.file_name().unwrap().to_string_lossy(),
        emit::pc_path(cc)
    )
}

#[test]
fn a_local_template_reads_crash_json_and_works_without_one() {
    let (cc, dir, _) = written("local");
    let t = crash_templates::template(&local_design(&cc, &dir)).unwrap();
    assert_eq!(t.zones, emit::zone_map(&cc));
    assert_eq!(t.zones.gauges.len(), 7);
    assert_eq!(t.desc.nodes.len(), cc.nodes.len());
    // the same folder without crash.json in its list: no zones (a converted BeamNG car)
    let (_, bare, files) = written("bare");
    let list: Vec<&str> = files
        .iter()
        .map(|(p, _)| p.as_str())
        .filter(|p| !p.ends_with("crash.json") && *p != "files.json")
        .collect();
    std::fs::write(
        bare.join("files.json"),
        serde_json::to_string(&list).unwrap(),
    )
    .unwrap();
    let t = crash_templates::template(&local_design(&cc, &bare)).unwrap();
    assert_eq!(t.zones, cr::ZoneMap::default());
    assert_eq!(t.desc.nodes.len(), cc.nodes.len());
}

/// A fixture edit and the error it must give.
fn rejects(edit: impl Fn(&mut serde_json::Value), want: &str) {
    let mut v: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(fixture_path()).unwrap()).unwrap();
    edit(&mut v);
    match CoarseCar::from_json(&v.to_string()) {
        Ok(_) => panic!("accepted; wanted an error with `{want}`"),
        Err(e) => assert!(e.contains(want), "error `{e}` does not say `{want}`"),
    }
}

#[test]
fn each_validation_error() {
    use serde_json::json;
    rejects(|v| v["colour"] = json!(1), "unknown field `colour`");
    rejects(
        |v| v["nodes"][0]["colour"] = json!(1),
        "unknown field `colour`",
    );
    rejects(
        |v| v["beams"][0]["spring"] = json!(1),
        "unknown field `spring`",
    );
    rejects(|v| v["format"] = json!(2), "format 2");
    rejects(|v| v["name"] = json!("Fe Box"), "name `Fe Box`");
    rejects(|v| v["parts"] = json!([]), "no parts");
    rejects(
        |v| v["parts"][1]["name"] = json!("body"),
        "part `body` twice",
    );
    rejects(
        |v| v["parts"][0]["name"] = json!("gen2_body"),
        "without `gen2`",
    );
    rejects(
        |v| v["nodes"][1]["name"] = v["nodes"][0]["name"].clone(),
        "twice",
    );
    rejects(|v| v["nodes"][0]["part"] = json!("wing"), "no part `wing`");
    rejects(
        |v| v["nodes"][0]["mass"] = json!(0.0),
        "mass: 0 is not a positive number",
    );
    rejects(
        |v| v["nodes"][0]["mass"] = json!(-3.0),
        "mass: -3 is not a positive number",
    );
    rejects(
        |v| v["beams"][0]["b"] = json!("nowhere"),
        "no node `nowhere`",
    );
    rejects(|v| v["beams"][0]["part"] = json!("wing"), "no part `wing`");
    rejects(
        |v| v["beams"][0]["b"] = v["beams"][0]["a"].clone(),
        "zero length",
    );
    rejects(
        |v| {
            let p = v["nodes"][0]["pos"].clone();
            v["nodes"][1]["pos"] = p;
        },
        "zero length",
    );
    rejects(
        |v| {
            let mut b = v["beams"][0].clone();
            let (a, c) = (b["a"].clone(), b["b"].clone());
            b["a"] = c;
            b["b"] = a;
            v["beams"].as_array_mut().unwrap().push(b);
        },
        "the same pair as beam 0",
    );
    rejects(|v| v["beams"][0]["yield_n"] = json!(-1.0), "yield_n");
    rejects(|v| v["beams"][0]["break_n"] = json!(0.0), "break_n");
    rejects(
        |v| v["beams"][0]["k"] = json!(0.0),
        "k: 0 is not a positive number",
    );
    rejects(
        |v| v["beams"][0]["deform_limit"] = json!(1.5),
        "deform_limit",
    );
    rejects(
        |v| v["beams"][0]["kind"] = json!({"bounded": {"travel": 1.5}}),
        "bounded travel",
    );
    rejects(
        |v| v["beams"][0]["kind"] = json!("rope"),
        "unknown variant `rope`",
    );
    rejects(
        |v| v["triangles"][0]["nodes"][0] = json!("nowhere"),
        "no node `nowhere`",
    );
    rejects(
        |v| v["triangles"][0]["nodes"][1] = v["triangles"][0]["nodes"][0].clone(),
        "no area",
    );
    rejects(
        |v| {
            let t = v["triangles"][0].clone();
            v["triangles"].as_array_mut().unwrap().push(t);
        },
        "the same three nodes",
    );
    rejects(
        |v| v["wheels"][0]["hub"][0] = json!("nowhere"),
        "no hub node `nowhere`",
    );
    rejects(
        |v| v["wheels"][1]["hub"] = v["wheels"][0]["hub"].clone(),
        "another wheel's",
    );
    rejects(
        |v| v["wheels"][0]["mass"] = json!(0.0),
        "mass: 0 is not a positive number",
    );
    rejects(
        |v| v["wheels"][0]["center"][1] = json!(0.5),
        "from its hub nodes' midpoint",
    );
    rejects(
        |v| v["wheels"][2]["steered"] = json!(true),
        "steer the front axle only",
    );
    rejects(
        |v| v["wheels"][1]["name"] = v["wheels"][0]["name"].clone(),
        "names are unique",
    );
    rejects(
        |v| v["refs"]["up"] = json!("nowhere"),
        "refs.up: no node `nowhere`",
    );
    rejects(
        |v| v["gauges"][0]["b"] = json!("nowhere"),
        "no node `nowhere`",
    );
    rejects(
        |v| v["gauges"][1]["name"] = v["gauges"][0]["name"].clone(),
        "twice",
    );
    rejects(
        |v| v["expect"]["total_mass"] = json!(0.0),
        "expect.total_mass",
    );
    rejects(
        |v| v["parts"][0]["zone"] = json!("roof"),
        "unknown variant `roof`",
    );
}
