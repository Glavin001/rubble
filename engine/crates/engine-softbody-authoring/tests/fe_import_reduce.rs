//! The reduction (`fe_import::reduce`) on the committed box car summary
//! (`tests/data/fe_import/box_car/`, the reader's output for our synthetic deck, with its
//! exact values in `box_car.expected.json`): the classification finds the body, two doors,
//! the hood, the engine and four wheels; the mass is exact, the CG within 30 mm and the
//! inertia within 15 %; hinge and latch groups sit at the deck's join points (50 mm); no
//! free mechanism; the same bytes twice; the converted car has no hard lint failure, parks
//! 1 s within 5 mm with nothing broken, and a 30 km/h wall creates no energy and breaks
//! only break-group beams.
//!
//! `cargo test --release -p engine-softbody-authoring --test fe_import_reduce -- --nocapture`

use engine_softbody::crash_reference::{self as cr, families, Contact, CpuRunner, Jitter, Templates};
use engine_softbody::explicit_beams::ExplicitBeams;
use engine_softbody_authoring::authoring::fe_import::{self, classify::Class, emit, reduce, summary::Summary};
use engine_softbody_authoring::authoring::lint::Level;
use engine_softbody_authoring::crash_templates;
use engine_softbody_authoring::vehicle_compare::{lowest_point, rigid_fit, settings};
use glam::{DVec3, Vec3};
use std::path::PathBuf;
use std::sync::OnceLock;

fn summary() -> &'static Summary {
    static S: OnceLock<Summary> = OnceLock::new();
    S.get_or_init(|| Summary::load(&PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/fe_import/box_car")).unwrap())
}

fn reduced() -> &'static reduce::Reduced {
    static R: OnceLock<reduce::Reduced> = OnceLock::new();
    R.get_or_init(|| reduce::reduce(summary(), &reduce::Options::default()).unwrap())
}

fn expected() -> serde_json::Value {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/fe_import/box_car.expected.json");
    serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap()
}

#[test]
fn classification_finds_body_doors_hood_engine_and_wheels() {
    let r = reduced();
    let groups: Vec<&str> = r.report.groups.iter().map(|g| g.name.as_str()).collect();
    println!("groups {groups:?}");
    for want in ["body", "door_FL", "door_FR", "hood", "engine", "hub_fl", "hub_fr", "hub_rl", "hub_rr"] {
        assert!(groups.contains(&want), "no group {want} in {groups:?}");
    }
    assert_eq!(r.car.wheels.len(), 4);
    let e = expected();
    let class_of = |id: i64| r.report.decisions.iter().find(|d| d.id == id).unwrap();
    // by the expected file's names: every part of the deck, its class
    for (id, p) in e["parts"].as_object().unwrap() {
        let id: i64 = id.parse().unwrap();
        let name = p["name"].as_str().unwrap();
        let d = class_of(id);
        let want = if name.starts_with("front door") {
            Some((Class::Closure, if name.ends_with(" l") { "door_FL" } else { "door_FR" }))
        } else if name == "hood" {
            Some((Class::Closure, "hood"))
        } else if name == "engine block" {
            Some((Class::Lump, "engine"))
        } else if name.starts_with("tyre") {
            Some((Class::RunningGear, ""))
        } else if ["rail", "floor", "sill", "firewall", "pillar", "roof"].iter().any(|w| name.contains(w)) {
            Some((Class::Body, "body"))
        } else {
            None
        };
        if let Some((c, host)) = want {
            assert_eq!(d.class, c, "{id} {name}: {d:?}");
            if !host.is_empty() {
                assert_eq!(d.host, host, "{id} {name}: {d:?}");
            } else {
                assert!(d.host.starts_with("wheel "), "{id} {name}: {d:?}");
            }
        }
    }
}

#[test]
fn mass_is_exact_cg_and_inertia_close() {
    let r = reduced();
    let s = summary();
    let total = s.node_mass_total();
    let m = &r.report.mass;
    println!("mass {:.6} against {total:.6} (model.json {:.6}); CG error {:.1} mm; inertia error {:?}", m.coarse_kg, s.model.mass.total_kg, m.cg_error_mm, m.inertia_error);
    assert!((r.car.total_mass() - total).abs() <= 1e-6 * total);
    assert!((r.car.total_mass() - s.model.mass.total_kg).abs() <= 1e-6 * total);
    assert!((r.car.expect.total_mass - total).abs() <= 1e-6 * total);
    assert!(m.cg_error_mm <= 30.0, "CG {:.1} mm off", m.cg_error_mm);
    for (k, e) in m.inertia_error.iter().enumerate() {
        assert!(e.abs() <= 0.15, "inertia {k}: {:+.1} %", 100.0 * e);
    }
}

#[test]
fn hinges_and_latches_sit_at_the_decks_join_points() {
    let r = reduced();
    let c = &r.car;
    let pos = |n: &str| DVec3::from_array(c.nodes.iter().find(|x| x.name == n).unwrap().pos);
    for (door, s) in [("door_FL", 1.0), ("door_FR", -1.0)] {
        for (what, p) in [("hinge_u", DVec3::new(s * 0.83, 1.11, -0.695)), ("hinge_d", DVec3::new(s * 0.83, 0.56, -0.695)), ("latch", DVec3::new(s * 0.81, 0.835, -1.66))] {
            let g = format!("{door}_{what}");
            let beams: Vec<_> = c.beams.iter().filter(|b| b.break_group.as_deref() == Some(&g)).collect();
            assert!(!beams.is_empty(), "no break group {g}");
            let near = beams.iter().flat_map(|b| [pos(&b.a), pos(&b.b)]).map(|q| q.distance(p)).fold(f64::MAX, f64::min);
            println!("{g}: {} beams, nearest end {:.1} mm from the deck's join", beams.len(), near * 1e3);
            assert!(near <= 0.05, "{g}: nearest end {:.1} mm from {p:?}", near * 1e3);
        }
    }
}

#[test]
fn the_same_bytes_twice() {
    let a = reduce::reduce(summary(), &reduce::Options::default()).unwrap();
    let b = reduce::reduce(summary(), &reduce::Options::default()).unwrap();
    assert_eq!(a.car.to_json(), b.car.to_json());
    assert_eq!(serde_json::to_string(&a.report).unwrap(), serde_json::to_string(&b.report).unwrap());
}

/// The converted folder under the test target dir.
fn written(tag: &str) -> (PathBuf, fe_import::Converted) {
    let c = fe_import::convert(&reduced().car.to_json()).unwrap();
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("fe_reduce_{tag}"));
    for (p, bytes) in &c.files {
        let path = dir.join(p);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, bytes).unwrap();
    }
    (dir, c)
}

#[test]
fn the_converted_car_has_no_hard_lint_failure_and_no_free_mechanism() {
    let (_, c) = written("lint");
    engine_softbody_authoring::authoring::lint::print("fe_box_car", &c.gate.findings);
    print!("{}{}", c.fit.text(), c.gate.summary(&c.car));
    for x in &reduced().report.rules {
        println!("{} {}: {} (band {}) {:?}", x.id, x.quantity, x.value, x.band, x.pass);
    }
    let hard: Vec<String> = c.gate.findings.iter().filter(|f| f.hard && f.level == Level::Fail).map(|f| format!("{}: {} {:?}", f.rule, f.value, f.offenders)).collect();
    assert!(hard.is_empty(), "{hard:#?}");
    let fm = c.gate.findings.iter().find(|f| f.rule == "free_mechanism").unwrap();
    assert_eq!(fm.level, Level::Pass, "{}", fm.value);
}

fn load(dir: &std::path::Path, name: &str) -> engine_softbody::desc::SoftVehicleDesc {
    let files = engine_softbody::jbeam::read_vehicle_dir(dir, name).unwrap();
    let pc = std::fs::read_to_string(dir.join(name).join(format!("{name}.pc"))).ok();
    let refs: Vec<(&str, &str)> = files.iter().map(|(a, b)| (a.as_str(), b.as_str())).collect();
    engine_softbody::jbeam::load_jbeam(&refs, pc.as_deref()).unwrap()
}

#[test]
fn it_parks_for_1_s() {
    let (dir, c) = written("park");
    let desc = load(&dir, &c.car.name);
    let (mut sim, _) = ExplicitBeams::from_desc_jbeam_raycast(&desc, Vec3::ZERO, Vec3::ZERO, settings()).unwrap();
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
    let ids: Vec<u32> = (0..nd as u32).filter(|&i| !desc.nodes[i as usize].name.starts_with("hub")).collect();
    let fit = rigid_fit(&design, &now, &ids);
    let mut d: Vec<(f32, &str)> = ids.iter().map(|&i| ((fit.to_rest(now[i as usize]) - design[i as usize]).length(), desc.nodes[i as usize].name.as_str())).collect();
    d.sort_by(|a, b| b.0.total_cmp(&a.0));
    for (dd, n) in d.iter().take(6) {
        let i = desc.nodes.iter().position(|x| x.name == *n).unwrap();
        println!("  {n} at {:?}: moved {:?} ({:.1} mm)", design[i], fit.to_rest(now[i]) - design[i], dd * 1e3);
    }
    let broken = sim.beams.iter().filter(|b| b.broken).count();
    println!("parked 1 s: largest drifts {:?}, broken {broken}, lowest point {:.1} mm", &d[..6.min(d.len())], lowest_point(&sim) * 1e3);
    assert_eq!(broken, 0);
    assert!(d[0].0 <= 0.005, "drift {:.2} mm at {}", d[0].0 * 1e3, d[0].1);
}

/// Rulebook P16 on the box car: the 389 kg engine hangs on its four mounts alone. Its sag by
/// the static solve (`lump_sag`: the rigid lump's W / Σ k cos²θ, and the solve with its own
/// lattice) is under the limit; parked 1 s, the engine's centre node falls by no more than the
/// limit against its mounts' body nodes; no engine stop is compressed at rest (none carries).
#[test]
fn the_engine_hangs_on_its_mounts_and_no_stop_carries_at_rest() {
    use fe_import::lump_sag::SAG_MAX;
    let r = reduced();
    let e = r.report.lump_sag.iter().find(|x| x.group == "engine").expect("the engine's sag");
    println!("engine {:.1} kg: rigid {:.2} mm (Σk cos² {:.3e} N/m, {} links), solved {:.2} mm at {}, stops' margin {:.1} mm", e.kg, e.rigid_m * 1e3, e.k_vertical, e.links, e.sag_m * 1e3, e.at, e.stop_margin_m * 1e3);
    assert!(e.rigid_m <= e.sag_m + 1e-9 && e.sag_m <= SAG_MAX, "engine sag {:.2} mm (rigid {:.2})", e.sag_m * 1e3, e.rigid_m * 1e3);
    assert!(e.stop_margin_m > 0.0, "a stop closes at rest: {:.2} mm", e.stop_margin_m * 1e3);
    let (dir, c) = written("sag");
    let desc = load(&dir, &c.car.name);
    let id = |n: &str| desc.nodes.iter().position(|x| x.name == n).unwrap();
    let eng: Vec<usize> = c.car.nodes.iter().filter(|n| n.part == "engine").map(|n| id(&n.name)).collect();
    let centre = id(&c.car.nodes.iter().find(|n| n.part == "engine" && !n.contact).unwrap().name);
    let mut mounts: Vec<usize> = c
        .car
        .beams
        .iter()
        .filter(|b| b.part == "engine" && b.role == fe_import::coarse::BeamRole::Mount)
        .map(|b| if eng.contains(&id(&b.a)) { id(&b.b) } else { id(&b.a) })
        .collect();
    mounts.sort();
    mounts.dedup();
    let (mut sim, _) = ExplicitBeams::from_desc_jbeam_raycast(&desc, Vec3::ZERO, Vec3::ZERO, settings()).unwrap();
    sim.surface_contact = true;
    let low = lowest_point(&sim);
    for n in &mut sim.nodes {
        n.pos.y += 0.02 - low;
    }
    // the solver's springs on the engine's links are the formula's
    let kv: f64 = sim
        .beams
        .iter()
        .filter(|b| eng.contains(&(b.a as usize)) != eng.contains(&(b.b as usize)) && !matches!(b.kind, engine_softbody::explicit_beams::ExplicitKind::Support | engine_softbody::explicit_beams::ExplicitKind::JbeamSupport))
        .map(|b| {
            let u = (sim.nodes[b.b as usize].pos - sim.nodes[b.a as usize].pos).normalize();
            f64::from(b.k) * f64::from(u.y * u.y)
        })
        .sum();
    println!("the solver's engine links: Σk cos² {kv:.3e} N/m");
    assert!((kv - e.k_vertical).abs() <= 1e-3 * e.k_vertical, "the solver's Σk cos² {kv:.3e} against {:.3e}", e.k_vertical);
    for _ in 0..2000 {
        sim.step();
    }
    // the engine's centre against its mounts' body nodes as they moved (their rigid fit: the
    // car's own drop and pitch on its tyres taken out)
    let design: Vec<Vec3> = desc.nodes.iter().map(|n| Vec3::from(n.position)).collect();
    let now: Vec<Vec3> = (0..desc.nodes.len()).map(|i| sim.origin + sim.nodes[i].pos).collect();
    // (the two body nodes nearest each FE mount: the rails' own bending between the mounts is
    // the body's, not the mount's)
    let mut ids: Vec<u32> = Vec::new();
    for st in r.report.sites.iter().filter(|s| s.name.starts_with("engine_mount")) {
        let p = Vec3::from(st.to_at.map(|v| v as f32));
        let mut near: Vec<usize> = mounts.clone();
        near.sort_by(|&a, &b| design[a].distance(p).total_cmp(&design[b].distance(p)));
        ids.extend(near.iter().take(2).map(|&i| i as u32));
    }
    ids.sort();
    ids.dedup();
    let fit = rigid_fit(&design, &now, &ids);
    let measured = -f64::from((fit.to_rest(now[centre]) - design[centre]).y);
    println!("parked 1 s: the engine's centre {:.2} mm below where its {} mount nodes carry it (formula {:.2} mm)", measured * 1e3, ids.len(), e.sag_m * 1e3);
    assert!(measured <= SAG_MAX, "the engine sags {:.2} mm on its mounts", measured * 1e3);
    let mut open = f32::MAX;
    for b in desc.beams.iter().filter(|b| b.kind == engine_softbody::desc::BeamKind::Support) {
        let (a, bb) = (b.a as usize, b.b as usize);
        if !eng.contains(&a) && !eng.contains(&bb) {
            continue;
        }
        let pre = b.jbeam.map_or(b.precompression, |j| j.precompression);
        let rest = Vec3::from(desc.nodes[a].position).distance(Vec3::from(desc.nodes[bb].position)) * pre;
        open = open.min(sim.nodes[a].pos.distance(sim.nodes[bb].pos) - rest);
    }
    println!("engine stops: least opening at rest {:.1} mm", open * 1e3);
    assert!(open > 0.0, "an engine stop is compressed at rest ({:.2} mm)", open * 1e3);
}

#[test]
fn a_30_kmh_wall_creates_no_energy_and_breaks_only_break_groups() {
    let (dir, c) = written("wall");
    std::env::set_var("RUBBLE_LOCAL_MODS", env!("CARGO_TARGET_TMPDIR"));
    let design = format!("local:{}/{}", dir.file_name().unwrap().to_string_lossy(), emit::pc_path(&c.car));
    let mut t = Templates::new();
    t.insert(design.clone(), crash_templates::template(&design).unwrap());
    let fam = &families::BLOCK;
    let sets = [("car".to_string(), design.clone()), ("speed".to_string(), "30".to_string())];
    let v = fam.parse_onto(&fam.values(&Default::default()).unwrap(), &sets).unwrap();
    let s = cr::family::scenario(fam, &v).unwrap();
    let built = s.build(&t, Jitter::run(0), Contact::Edge).unwrap();
    let mut runner = CpuRunner::new(&built);
    let report = cr::run(&s, &t, &built, 0, &mut runner, &mut |_| {}).unwrap();
    print!("{}", report.table());
    let m = |k: &str| report.metrics.get(k).copied().unwrap_or(f64::NAN);
    assert_eq!(m("all.finite"), 1.0);
    let veh = &runner.0.vehicles[0];
    let loose: Vec<String> = veh.beams.iter().filter(|b| b.broken && b.group == 0).map(|b| format!("{}-{}", b.a, b.b)).collect();
    let broken = veh.beams.iter().filter(|b| b.broken).count();
    println!("30 km/h wall: {broken} beams broken, {} outside a break group; energy gain {:.1} J ({:.5} of the start), crush peak {:.3} m", loose.len(), m("all.energy_gain_j"), m("all.energy_gain_frac"), m("car.crush_peak"));
    assert!(m("all.energy_gain_frac") <= 1e-3, "energy created: {} J", m("all.energy_gain_j"));
    assert!(loose.is_empty(), "broken outside a break group: {loose:?}");
}

/// The box car is symmetric (`make_box_car.py`): every beam's mirror image exists and has the
/// same yield and spring (rulebook N13; the strength module's sharing is a function of the
/// geometry alone, ties shared equally).
#[test]
fn yields_and_springs_are_mirror_symmetric() {
    let c = &reduced().car;
    let key = |p: [f64; 3]| [(p[0] * 1e4).round() as i64, (p[1] * 1e4).round() as i64, (p[2] * 1e4).round() as i64];
    let at: std::collections::HashMap<[i64; 3], &str> = c.nodes.iter().map(|n| (key(n.pos), n.name.as_str())).collect();
    let pos: std::collections::HashMap<&str, [f64; 3]> = c.nodes.iter().map(|n| (n.name.as_str(), n.pos)).collect();
    let mirror = |n: &str| { let p = pos[n]; at.get(&key([-p[0], p[1], p[2]])).copied() };
    let pair = |a: &str, b: &str| if a < b { (a.to_string(), b.to_string()) } else { (b.to_string(), a.to_string()) };
    let beams: std::collections::HashMap<(String, String), &fe_import::coarse::CoarseBeam> = c.beams.iter().map(|b| (pair(&b.a, &b.b), b)).collect();
    let mut bad = Vec::new();
    for b in &c.beams {
        let (Some(ma), Some(mb)) = (mirror(&b.a), mirror(&b.b)) else { bad.push(format!("{}-{}: no mirrored node", b.a, b.b)); continue };
        let Some(m) = beams.get(&pair(ma, mb)) else { bad.push(format!("{}-{}: no mirror beam {ma}-{mb}", b.a, b.b)); continue };
        let close = |x: Option<f64>, y: Option<f64>| match (x, y) {
            (Some(x), Some(y)) => (x - y).abs() <= 1e-6 * x.abs().max(y.abs()).max(1.0),
            (None, None) => true,
            _ => false,
        };
        if !close(b.yield_n, m.yield_n) || !close(b.k, m.k) || !close(b.break_n, m.break_n) {
            bad.push(format!("{}-{} yield {:?} k {:?} against {ma}-{mb} yield {:?} k {:?}", b.a, b.b, b.yield_n, b.k, m.yield_n, m.k));
        }
    }
    for n in &c.nodes {
        let Some(m) = mirror(&n.name).and_then(|m| c.nodes.iter().find(|x| x.name == m)) else { bad.push(format!("{}: no mirrored node", n.name)); continue };
        if m.part == n.part && (n.mass - m.mass).abs() > 1e-6 * n.mass.max(1.0) {
            bad.push(format!("{} {:.4} kg against {} {:.4} kg", n.name, n.mass, m.name, m.mass));
        }
    }
    // the fitted springs, as the solver loads them
    let (dir, cv) = written("mirror");
    let desc = load(&dir, &cv.car.name);
    let dpos: Vec<[f64; 3]> = desc.nodes.iter().map(|n| [n.position[0] as f64, n.position[1] as f64, n.position[2] as f64]).collect();
    let dat: std::collections::HashMap<[i64; 3], u32> = dpos.iter().enumerate().map(|(i, p)| (key(*p), i as u32)).collect();
    let dm = |i: u32| { let p = dpos[i as usize]; dat.get(&key([-p[0], p[1], p[2]])).copied() };
    let dbeams: std::collections::HashMap<(u32, u32), &engine_softbody::desc::SoftBeam> = desc.beams.iter().map(|b| ((b.a.min(b.b), b.a.max(b.b)), b)).collect();
    for b in &desc.beams {
        let (Some(ma), Some(mb)) = (dm(b.a), dm(b.b)) else { continue };
        let Some(m) = dbeams.get(&(ma.min(mb), ma.max(mb))) else { bad.push(format!("loaded beam {}-{}: no mirror", b.a, b.b)); continue };
        let near = |x: f32, y: f32| (x - y).abs() <= 1e-4 * x.abs().max(y.abs()).max(1.0) || (x.is_infinite() && x == y);
        if !near(b.spring, m.spring) || !near(b.deform, m.deform) || !near(b.damp, m.damp) {
            bad.push(format!("loaded {}-{} spring {} deform {} against {} deform {}", desc.nodes[b.a as usize].name, desc.nodes[b.b as usize].name, b.spring, b.deform, m.spring, m.deform));
        }
    }
    for x in bad.iter().take(20) {
        println!("{x}");
    }
    assert!(bad.is_empty(), "{} beams or nodes differ from their mirror", bad.len());
}

/// The strength module (`fe_import::strength_wire`): yields come from the real sections
/// (each cut across the car partitioned among the chords crossing it, a member at its weakest
/// section over the chord's span), no beam keeps the placeholder, and at every station along
/// the whole box car (the members' ends reported apart) the coarse beams carry the real
/// members' force within Y1's band (rulebook §12).
#[test]
fn yields_come_from_the_real_sections() {
    let s = reduced().report.strength.as_ref().expect("the strength report");
    assert!(s.enabled);
    let n = |k: &str| s.counts.iter().filter(|(c, _)| c.contains(k)).map(|(_, v)| *v).sum::<usize>();
    let (mapped, fallback) = (n("chord from its steel"), n("placeholder"));
    println!("mapped {mapped}, on the placeholder {fallback}; counts {:?}", s.counts);
    assert!(mapped > 0 && fallback == 0, "{:?}", s.counts);
    assert!(s.stations.iter().any(|x| x.z_m > 0.4));
    for x in &s.stations {
        println!("z {:6.2} real {:7.1} kN (one cut {:.1}, no chord {:.1}) coarse {:7.1} kN (braces {:.1}) ratio {:.2} weakest {:.2}", x.z_m, x.real_n / 1e3, x.real_single_n / 1e3, x.real_unchorded_n / 1e3, x.coarse_n / 1e3, x.coarse_brace_n / 1e3, x.ratio, x.weakest_p50);
    }
    for x in s.stations.iter().filter(|x| x.real_n > 0.0 && x.weakest_p50 >= engine_softbody_authoring::authoring::fe_import::strength_wire::ENDS_WEAK) {
        assert!((0.75..=1.25).contains(&x.ratio), "station at z {}: ratio {}", x.z_m, x.ratio);
    }
}

/// A hat section's flanges 6 mm (mid-surface to mid-surface) over its closing plate, 0.2 m
/// along the car: its walls as a cut at z = 0 sees them, and welds at the flanges' middles
/// every 40 mm (gap 6 mm, the pair `weld_pair`, at `weld_y`).
fn hat_on_plate(weld_pair: [u32; 2], weld_z: f32) -> fe_import::cut::CutIndex {
    let hat = [[-0.06, 0.0], [-0.03, 0.0], [-0.03, 0.05], [0.03, 0.05], [0.03, 0.0], [0.06, 0.0]];
    let plate = [[-0.08, -0.006], [0.0, -0.006], [0.08, -0.006]];
    let mut m = fe_import::cut::CutMesh::default();
    for (part, line) in [(0u32, &hat[..]), (1u32, &plate[..])] {
        let base = m.positions.len() as u32;
        for p in line {
            m.positions.push([p[0], p[1], -0.1]);
            m.positions.push([p[0], p[1], 0.1]);
        }
        for k in 0..line.len() as u32 - 1 {
            let (a, b, c, d) = (base + 2 * k, base + 2 * k + 1, base + 2 * k + 2, base + 2 * k + 3);
            m.triangles.push([a, c, b]);
            m.triangles.push([b, c, d]);
            m.tri_part.push(part);
            m.tri_part.push(part);
        }
    }
    m.part_thickness_m = vec![0.0015; 2];
    m.part_flow_pa = vec![3.5e8; 2];
    m.part_yield_pa = vec![3.0e8; 2];
    m.part_e_pa = vec![2.1e11; 2];
    m.part_cs = vec![[0.0, 0.0]; 2];
    m.part_steel = vec![true; 2];
    for x in [-0.045f32, 0.045] {
        for k in 0..5 {
            m.welds.push(([x, -0.003, weld_z - 0.08 + 0.04 * k as f32], 0.006, weld_pair));
        }
    }
    fe_import::cut::CutIndex::new(m)
}

fn cells_at_z0(index: &fe_import::cut::CutIndex) -> usize {
    use fe_import::cut::{CutOptions, Plane, DEFAULT_TOL};
    let o = CutOptions { half: [0.2, 0.2], tol: DEFAULT_TOL, connected: false, parts: None };
    index.cut(&Plane::new(DVec3::ZERO, DVec3::Z), &o).graph.cells
}

/// Walls of two welded parts 6 mm apart (past the 4 mm every wall joins within) close into one
/// cell when the deck's welds join those two parts there, with the gap their welds span; not
/// when the welds join other parts, nor when the nearest weld of the pair is 0.3 m away
/// (rulebook 12.u).
#[test]
fn welded_walls_close_a_cell_within_their_own_weld_gap() {
    assert_eq!(cells_at_z0(&hat_on_plate([0, 1], 0.0)), 1, "a hat welded to its plate 6 mm away is a closed cell");
    assert_eq!(cells_at_z0(&hat_on_plate([0, 2], 0.0)), 0, "welds of another pair do not join these walls");
    assert_eq!(cells_at_z0(&hat_on_plate([0, 1], 0.3)), 0, "welds 0.3 m away do not join the walls here");
    let mut far = hat_on_plate([0, 1], 0.0).mesh;
    for w in &mut far.welds {
        w.1 = 0.004;
    }
    assert_eq!(cells_at_z0(&fe_import::cut::CutIndex::new(far)), 0, "welds spanning 4 mm do not join walls 6 mm apart");
}

/// A roof rail through a pillar's junction: a hat of gauge `t` along the car from z -0.5 to
/// 0.3, welded 6 mm over its closing plate from -0.5 to 0 (a closed cell there) and open from 0
/// to 0.3 (the junction, where the pillar's panels take the plate's place: strips only).
fn rail_through_junction(t: f32) -> fe_import::cut::CutIndex {
    let hat = [[-0.06, 0.0], [-0.03, 0.0], [-0.03, 0.05], [0.03, 0.05], [0.03, 0.0], [0.06, 0.0]];
    let plate = [[-0.08, -0.006], [0.0, -0.006], [0.08, -0.006]];
    let mut m = fe_import::cut::CutMesh::default();
    for (part, line, z1) in [(0u32, &hat[..], 0.3f32), (1u32, &plate[..], 0.0)] {
        let base = m.positions.len() as u32;
        for p in line {
            m.positions.push([p[0], p[1], -0.5]);
            m.positions.push([p[0], p[1], z1]);
        }
        for k in 0..line.len() as u32 - 1 {
            let (a, b, c, d) = (base + 2 * k, base + 2 * k + 1, base + 2 * k + 2, base + 2 * k + 3);
            m.triangles.push([a, c, b]);
            m.triangles.push([b, c, d]);
            m.tri_part.push(part);
            m.tri_part.push(part);
        }
    }
    m.part_thickness_m = vec![t; 2];
    m.part_flow_pa = vec![3.5e8; 2];
    m.part_yield_pa = vec![3.0e8; 2];
    m.part_e_pa = vec![2.1e11; 2];
    m.part_cs = vec![[0.0, 0.0]; 2];
    m.part_steel = vec![true; 2];
    for x in [-0.045f32, 0.045] {
        for k in 0..13 {
            m.welds.push(([x, -0.003, -0.48 + 0.04 * k as f32], 0.006, [0, 1]));
        }
    }
    fe_import::cut::CutIndex::new(m)
}

/// The member finder's sections at a cut normal to the car at `z`: the closed cells of 30 kN
/// or more, and the open sections (`members::open_sections`) of the rest.
fn member_sections(index: &fe_import::cut::CutIndex, z: f64) -> (Vec<fe_import::strength::Piece>, Vec<fe_import::strength::Piece>) {
    use fe_import::cut::{CutOptions, Plane, DEFAULT_TOL};
    let o = CutOptions { half: [0.2, 0.2], tol: DEFAULT_TOL, connected: false, parts: None };
    let ps = fe_import::strength::pieces(index, &index.cut(&Plane::new(DVec3::new(0.0, 0.0, z), DVec3::Z), &o));
    let (strong, rest): (Vec<_>, Vec<_>) = ps.into_iter().partition(|p| p.cell && p.force_n >= fe_import::strength_wire::MEMBER_CHORD_MIN);
    let open = fe_import::members::open_sections(&strong, rest);
    (strong, open)
}

/// A roof rail is a member along its whole length, its pillar junction included (rulebook
/// 12.t): where its closed cell is a member (z -0.25) its strips are that cell's; where it is
/// open (z 0.15, the junction) its steel of 30 kN or more is one open section, so the member
/// finder gives it stations and a chord there; a light open strip (0.4 mm) is a panel, not a
/// member.
#[test]
fn a_roof_rail_is_a_member_through_its_pillar_junction() {
    let rail = rail_through_junction(0.002);
    let (closed, open) = member_sections(&rail, -0.25);
    println!("closed part: cells {:?}, open {:?}", closed.iter().map(|p| p.force_n).collect::<Vec<_>>(), open.iter().map(|p| p.force_n).collect::<Vec<_>>());
    assert_eq!(closed.len(), 1, "the closed rail is one cell of 30 kN or more");
    assert!(open.is_empty(), "the closed cell's own strips are no open member");
    let (closed, open) = member_sections(&rail, 0.15);
    println!("junction: cells {}, open {:?}", closed.len(), open.iter().map(|p| (p.force_n, p.lo, p.hi)).collect::<Vec<_>>());
    assert!(closed.is_empty());
    assert_eq!(open.len(), 1, "the open rail is one section");
    let o = &open[0];
    assert!(o.force_n >= fe_import::strength_wire::MEMBER_CHORD_MIN);
    // its box is the hat's (0.12 m across, 0.05 m deep)
    let (a, b) = (o.hi[0] - o.lo[0], o.hi[1] - o.lo[1]);
    assert!((a.max(b) - 0.12).abs() < 0.01 && (a.min(b) - 0.05).abs() < 0.01, "{:?}-{:?}", o.lo, o.hi);
    let (_, open) = member_sections(&rail_through_junction(0.0004), 0.15);
    assert!(open.is_empty(), "a light strip is a panel: {:?}", open.iter().map(|p| p.force_n).collect::<Vec<_>>());
}

/// The box car's summary carries its welds (format 2): the rails' spot welds span the 5 mm the
/// deck builds them with, the sills' weld beams 2 mm.
#[test]
fn the_summary_carries_each_welds_gap() {
    let s = summary();
    assert_eq!(s.model.format, 2);
    let pi = |id: i64| s.part_index[&id] as u32;
    let gaps = |a: i64, b: i64| -> Vec<f32> {
        let key = [pi(a).min(pi(b)), pi(a).max(pi(b))];
        s.welds.iter().filter(|w| w.parts == key).map(|w| w.gap_m).collect()
    };
    let rail = gaps(101, 110);
    assert_eq!(rail.len(), 4);
    assert!(rail.iter().all(|g| (g - 0.005).abs() < 1e-6), "{rail:?}");
    let sill = gaps(110, 111);
    assert_eq!(sill.len(), 18);
    assert!(sill.iter().all(|g| (g - 0.002).abs() < 1e-6), "{sill:?}");
}

/// The reference nodes are the car's frame: `back` straight behind the origin, `left` straight
/// to its left, `up` straight above, each within 5 degrees. (Found on the page: chosen as the
/// nearest nodes to points 0.6 m away, the Camry's frame was 27 degrees off and the car drove
/// crabwise.)
#[test]
fn the_reference_nodes_are_the_cars_axes() {
    let car = &reduced().car;
    let p = |n: &str| DVec3::from_array(car.nodes.iter().find(|x| x.name == n).unwrap_or_else(|| panic!("no node {n}")).pos);
    let o = p(&car.refs.origin);
    for (name, node, axis) in [("back", &car.refs.back, DVec3::NEG_Z), ("left", &car.refs.left, DVec3::X), ("up", &car.refs.up, DVec3::Y)] {
        let v = p(node) - o;
        let deg = v.normalize().dot(axis).clamp(-1.0, 1.0).acos().to_degrees();
        println!("{name}: {node} {:.3} m from the origin, {deg:.1} degrees off its axis", v.length());
        assert!(v.length() >= 0.4 && deg <= 5.0, "{name} ({node}) is {deg:.1} degrees off its axis");
        if name == "back" {
            let yaw = (v.x.abs() / v.z.abs()).atan().to_degrees();
            assert!(yaw <= 0.5, "the heading (origin minus back) is {yaw:.2} degrees off straight ahead");
        }
    }
}

/// The box car's summary with parts added (each a line of nodes from `lo` to `hi`, its mass
/// spread on them, a metal shell like the rails) and joins added: synthetic layouts for the
/// classification's rules (no real model's data).
fn with_parts(add: &[(i64, &str, f64, [f64; 3], [f64; 3])], joins: &[(i64, i64, &str, [f64; 3])]) -> Summary {
    let base = summary();
    let mut model = base.model.clone();
    let mut nodes = base.nodes.clone();
    let proto = model.parts[base.part_index[&101]].clone();
    for &(id, name, kg, lo, hi) in add {
        let mut p = proto.clone();
        let n = 12;
        p.id = id;
        p.name = name.into();
        p.mass_kg = kg;
        p.added_mass_kg = 0.0;
        p.node_start = nodes.len();
        p.node_count = n;
        p.tri_start = base.tris.len();
        p.tri_count = 0;
        p.box_lo_m = Some(lo);
        p.box_hi_m = Some(hi);
        p.centroid_m = Some([0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2])]);
        p.area_m2 = None;
        for k in 0..n {
            let t = k as f64 / (n - 1) as f64;
            nodes.push([(lo[0] + t * (hi[0] - lo[0])) as f32, (lo[1] + t * (hi[1] - lo[1])) as f32, (lo[2] + t * (hi[2] - lo[2])) as f32, (kg / n as f64) as f32]);
        }
        model.mass.total_kg += nodes[p.node_start..].iter().map(|x| x[3] as f64).sum::<f64>();
        model.parts.push(p);
    }
    for &(a, b, kind, at) in joins {
        let mut j = model.joins[0].clone();
        (j.a, j.b, j.kind, j.count, j.points_m, j.joint) = (a, b, kind.into(), 1, vec![at], None);
        model.joins.push(j);
    }
    let mut s = Summary::new(model, nodes, base.tris.clone()).unwrap();
    s.welds = base.welds.clone();
    s
}

/// Rulebook W8: a hub carries what rides its wheel. The box car with a knuckle in the front
/// left wheel, an arm pinned to the body by a joint, a strut top mount bolted to the strut
/// tower, and an anti-roll bar across both front wheels bolted to the knuckle: the knuckle
/// and the arm are the hub's; the top mount rides the body; the bar spans both wheels and
/// rides neither hub; every part's mass lands on one group or wheel.
#[test]
fn a_hub_carries_only_what_rides_its_wheel() {
    use fe_import::classify::{classify, Hints, Host};
    let s = with_parts(
        &[
            (9001, "knuckle", 4.0, [0.62, 0.22, -0.08], [0.74, 0.44, 0.08]),
            (9002, "lower arm", 2.0, [0.40, 0.20, -0.10], [0.66, 0.24, 0.10]),
            (9003, "strut top mount", 1.0, [0.42, 0.66, -0.04], [0.47, 0.70, 0.04]),
            (9004, "anti-roll bar", 2.0, [-0.70, 0.26, -0.30], [0.70, 0.30, -0.26]),
        ],
        &[
            (9001, 9002, "spotweld", [0.64, 0.22, 0.0]),
            (9002, 155, "joint", [0.40, 0.25, -0.6]),
            (9001, 9003, "joint", [0.45, 0.66, 0.0]),
            (9003, 107, "rigid_body", [0.45, 0.67, 0.0]),
            (9004, 9001, "rigid_body", [0.66, 0.28, -0.27]),
        ],
    );
    let c = classify(&s, &Hints::default()).unwrap();
    let host = |id: i64| c.host[s.part_index[&id]];
    let fl = c.wheels.iter().position(|w| w.name == "FL").unwrap();
    assert_eq!(host(9001), Host::Hub(fl), "the knuckle rides its wheel");
    assert_eq!(host(9002), Host::Hub(fl), "the arm is the hub's link (its mass on the hub)");
    assert!(!matches!(host(9003), Host::Hub(_) | Host::Wheel(_)), "the strut's top mount is bolted to the body: {:?}", host(9003));
    assert!(!matches!(host(9004), Host::Hub(_) | Host::Wheel(_)), "the bar spans both wheels: {:?}", host(9004));
    for id in [9003, 9004] {
        assert!(matches!(host(id), Host::Group(_)), "{id} carried by a group: {:?}", host(id));
    }
}

/// Rulebook §12.t: a body on a ladder frame. The box car on two heavy rails welded into a
/// ladder under it (bolted to the cab), with a load bed behind the cab bolted to the rails:
/// the frame, the cab and the bed are three groups, the bed a frame-class part of its own,
/// the class reported with its evidence.
#[test]
fn a_ladder_frame_with_a_cab_and_a_bed_classifies_as_body_on_frame() {
    use fe_import::classify::{classify, Hints, Host};
    let s = with_parts(
        &[
            (9101, "frame rail l", 45.0, [0.40, 0.12, -5.20], [0.48, 0.20, 1.00]),
            (9102, "frame rail r", 45.0, [-0.48, 0.12, -5.20], [-0.40, 0.20, 1.00]),
            (9103, "frame cross member", 6.0, [-0.48, 0.12, -1.80], [0.48, 0.20, -1.72]),
            (9201, "bed floor", 30.0, [-0.70, 0.30, -5.20], [0.70, 0.32, -3.70]),
            (9202, "bed side l", 10.0, [0.68, 0.30, -5.20], [0.72, 0.80, -3.70]),
            (9203, "bed side r", 10.0, [-0.72, 0.30, -5.20], [-0.68, 0.80, -3.70]),
        ],
        &[
            (9101, 9103, "spotweld", [0.44, 0.16, -1.76]),
            (9102, 9103, "spotweld", [-0.44, 0.16, -1.76]),
            (9101, 110, "rigid_body", [0.44, 0.22, -1.0]),
            (9102, 110, "rigid_body", [-0.44, 0.22, -1.0]),
            (9101, 110, "rigid_body", [0.44, 0.22, -3.0]),
            (9102, 110, "rigid_body", [-0.44, 0.22, -3.0]),
            (9201, 9202, "spotweld", [0.69, 0.31, -4.5]),
            (9201, 9203, "spotweld", [-0.69, 0.31, -4.5]),
            (9201, 9101, "rigid_body", [0.44, 0.25, -4.0]),
            (9201, 9102, "rigid_body", [-0.44, 0.25, -4.0]),
            (9201, 9101, "rigid_body", [0.44, 0.25, -5.0]),
            (9201, 9102, "rigid_body", [-0.44, 0.25, -5.0]),
        ],
    );
    let c = classify(&s, &Hints::default()).unwrap();
    let bof = c.body_on_frame.as_ref().expect("a body on a frame");
    assert_eq!(bof.frame, "frame");
    assert_eq!(bof.cab, "body");
    assert_eq!(bof.bed.as_deref(), Some("bed"));
    let group = |id: i64| match c.host[s.part_index[&id]] {
        Host::Group(g) => c.groups[g].name.clone(),
        h => format!("{h:?}"),
    };
    for id in [9101, 9102, 9103] {
        assert_eq!(group(id), "frame");
    }
    for id in [9201, 9202, 9203] {
        assert_eq!(group(id), "bed");
    }
    assert_eq!(group(110), "body");
    // the box car itself is a unibody
    assert!(classify(summary(), &Hints::default()).unwrap().body_on_frame.is_none());
}

/// Rulebook §12.t: a waiver that names nodes covers its rule only while every node the
/// failing row names is one of them.
#[test]
fn a_waiver_naming_nodes_covers_only_those_nodes() {
    use fe_import::report::Rule;
    use fe_import::rule_gate::{judge, Waiver};
    let row = |v: &str| Rule { id: "B3".into(), quantity: "sheet nodes".into(), value: v.into(), band: "0".into(), pass: Some(false) };
    let w = Waiver { rule: "B3".into(), at: vec!["bs16r".into()], reason: "a test: one node's spread, stated".into(), ..Default::default() };
    let (failed, waived) = judge(&[row("1 (bs16r)")], std::slice::from_ref(&w)).unwrap();
    assert!(failed.is_empty() && waived.len() == 1);
    let (failed, _) = judge(&[row("2 (bs16r, b46r)")], std::slice::from_ref(&w)).unwrap();
    assert_eq!(failed.len(), 1, "another node's B3 is not waived");
    let (failed, _) = judge(&[row("9 (bs16r)")], std::slice::from_ref(&w)).unwrap();
    assert_eq!(failed.len(), 1, "a row listing fewer names than it counts is not waived");
}

/// Rulebook §12 "Parts bolted to a lump" (`FE_LUMP_BOLTS`, off by default). The box car with
/// a manifold bolted to the engine block and an exhaust pipe bolted to it, the pipe hung on
/// the floor by a spring (a discrete element), and an engine mount bracket bolted to the
/// block and to the left front rail: with the rule the manifold and the bracket are the
/// engine's own parts, the pipe is trim, not body, and the engine hangs on the bracket's bolt
/// to the rail but not on the exhaust. Off, the manifold is the body's, as before.
#[test]
fn parts_bolted_to_a_lump_are_its_own_and_an_exhaust_is_no_mount() {
    use fe_import::classify::{classify, Class, Classification, Hints, Host};
    use glam::DVec3;
    let s = with_parts(
        &[
            (9301, "manifold", 2.0, [0.30, 0.50, 0.20], [0.40, 0.60, 0.40]),
            (9302, "exhaust pipe", 6.0, [0.20, 0.24, -2.00], [0.26, 0.30, 0.20]),
            (9303, "engine mount bracket", 1.0, [0.30, 0.60, 0.45], [0.42, 0.66, 0.55]),
        ],
        &[
            (9301, 200, "rigid_body", [0.32, 0.55, 0.30]),
            (9301, 9302, "rigid_body", [0.24, 0.30, 0.20]),
            (9302, 110, "discrete", [0.23, 0.25, -1.80]),
            (9303, 200, "rigid_body", [0.31, 0.62, 0.50]),
            (9303, 101, "rigid_body", [0.41, 0.63, 0.50]),
        ],
    );
    let group = |c: &Classification, id: i64| match c.host[s.part_index[&id]] {
        Host::Group(g) => c.groups[g].name.clone(),
        h => format!("{h:?}"),
    };
    let class = |c: &Classification, id: i64| c.decisions[s.part_index[&id]].class;
    let off = classify(&s, &Hints::default()).unwrap();
    assert_eq!((class(&off, 9301), group(&off, 9301).as_str()), (Class::Body, "body"), "off: as before");
    let on = classify(&s, &Hints { lump_bolts: true, ..Default::default() }).unwrap();
    for id in [9301, 9303] {
        assert_eq!((class(&on, id), group(&on, id).as_str()), (Class::Lump, "engine"), "{id} bolted to the block");
    }
    assert_eq!(class(&on, 9302), Class::Trim, "the pipe hangs on a spring: not the body's");
    let sites = fe_import::hardware::sites(&s, &on);
    let eng: Vec<DVec3> = sites.iter().filter(|x| on.groups[x.g].name == "engine" && on.groups[x.to].name == "body").map(|x| DVec3::from_array(x.at)).collect();
    assert!(eng.iter().any(|p| p.distance(DVec3::new(0.41, 0.63, 0.50)) < 0.05), "a mount at the bracket's bolt to the rail: {eng:?}");
    assert!(eng.iter().all(|p| p.distance(DVec3::new(0.24, 0.30, 0.20)) > 0.1), "no mount on the exhaust: {eng:?}");
}

/// The box car's cut at `at` (normal +Z), a window `half` about it, every part's steel: the
/// closed cell whose mid-line box is `b` by `h` (m, either way round), at the crush and at the
/// collapse measure (rulebook Y1, Y4; `strength::Measure`).
fn box_cell(at: DVec3, half: f64, b: f64, h: f64) -> (fe_import::strength::Piece, fe_import::strength::Piece) {
    use fe_import::cut::{CutIndex, CutOptions, Plane, DEFAULT_TOL};
    use fe_import::strength::{pieces_at, Measure};
    let index = CutIndex::new(summary().cut_mesh());
    let o = CutOptions { half: [half; 2], tol: DEFAULT_TOL, connected: false, parts: None };
    let sec = index.cut(&Plane::new(at, DVec3::Z), &o);
    let find = |ps: Vec<fe_import::strength::Piece>| {
        let boxes: Vec<_> = ps.iter().filter(|p| p.cell).map(|p| (p.hi[0] - p.lo[0], p.hi[1] - p.lo[1])).collect();
        let fits = |p: &fe_import::strength::Piece| {
            let (x, y) = (p.hi[0] - p.lo[0], p.hi[1] - p.lo[1]);
            (x.max(y) - b.max(h)).abs() < 0.012 && (x.min(y) - b.min(h)).abs() < 0.012
        };
        ps.into_iter().find(|p| p.cell && fits(p)).unwrap_or_else(|| panic!("no {b} x {h} cell at {at}: cells {boxes:?}"))
    };
    let crush = find(pieces_at(&index, &sec, Measure::Crush, None));
    let hold = find(pieces_at(&index, &sec, Measure::Collapse, Some((&sec, [half; 2]))));
    (crush, hold)
}

/// A crush member's section force is its mean crush force and a holding member's its collapse
/// force, on the box car's known sections (`box_car.expected.json`, `make_box_car.py`): the
/// front rail (70 x 110 mm, 1.8 mm, σ_y 340 MPa, flow 482 MPa) at Abramowicz-Jones's
/// P_m = 13.06 σ₀ t^(5/3) C^(1/3); the sill (100 x 150 mm, 1.5 mm, its own steel) at
/// σ_y t Σ b ρ(b) over its four walls (Winter, both edges supported), over twice its P_m; in
/// bending, chords a truss depth apart carry 2 M_p / h, never above the squash load σ_y A and
/// never below the axial collapse.
#[test]
fn holding_members_at_their_collapse_force_crush_members_at_their_mean_crush_force() {
    use engine_vehiclegen::thin_wall::crush::{abramowicz_jones, winter_effective_width};
    let rail = &expected()["front_rail_section"];
    let (t, sy, flow) = (rail["thickness_m"].as_f64().unwrap(), rail["yield_pa"].as_f64().unwrap(), rail["flow_pa_mean_0_0p2"].as_f64().unwrap());
    let (ob, oh) = (rail["outer_mm"][0].as_f64().unwrap() * 1e-3, rail["outer_mm"][1].as_f64().unwrap() * 1e-3);
    // the front rail at z -0.5 (deck x 1400), section centre x 0.43, y 0.31
    let (crush, _) = box_cell(DVec3::new(0.43, 0.31, -0.5), 0.12, ob, oh);
    let pm = abramowicz_jones(flow, t, 0.5 * (ob + oh));
    println!("front rail: P_m {:.1} kN (formula {:.1} kN)", crush.force_n * 1e-3, pm * 1e-3);
    assert!((crush.force_n / pm - 1.0).abs() < 0.06, "the rail's crush force {} against P_m {}", crush.force_n, pm);
    // the sill at z -1.45 (deck x 2350), centre x 0.73, y 0.327: 100 x 150 mm, 1.5 mm, its own
    // part's steel (yield and modulus as the reader gives them)
    let (b, h) = (0.100, 0.150);
    let (crush, hold) = box_cell(DVec3::new(0.73, 0.327, -1.45), 0.15, b, h);
    let mesh = summary().cut_mesh();
    let (ts, sy, e) = (mesh.part_thickness_m[hold.part] as f64, mesh.part_yield_pa[hold.part] as f64, mesh.part_e_pa[hold.part] as f64);
    assert!((ts - 0.0015).abs() < 1e-6, "the sill is 1.5 mm: {ts}");
    let pc = sy * ts * 2.0 * (b * winter_effective_width(b, ts, e, sy) + h * winter_effective_width(h, ts, e, sy));
    let squash = sy * ts * 2.0 * (b + h);
    println!("sill: P_m {:.1} kN, collapse {:.1} kN (formula {:.1}), squash {:.1} kN (formula {:.1})", crush.force_n * 1e-3, hold.force_n * 1e-3, pc * 1e-3, hold.squash_n * 1e-3, squash * 1e-3);
    assert!((hold.force_n / pc - 1.0).abs() < 0.06, "the sill's collapse force {} against {}", hold.force_n, pc);
    assert!((hold.squash_n / squash - 1.0).abs() < 0.06);
    assert!(hold.force_n > 2.0 * crush.force_n, "collapse {} against P_m {}", hold.force_n, crush.force_n);
    // bending: two chords on the sill's opposite walls carry the couple 2 M_p / h
    let c = [0.5 * (hold.lo[0] + hold.hi[0]), 0.5 * (hold.lo[1] + hold.hi[1])];
    let d = [hold.hi[0] - hold.lo[0], hold.hi[1] - hold.lo[1]];
    let deep = if d[1] >= d[0] { [[c[0], hold.lo[1]], [c[0], hold.hi[1]]] } else { [[hold.lo[0], c[1]], [hold.hi[0], c[1]]] };
    let f2 = hold.force_for(&deep);
    println!("sill in bending, chords {:.3} m apart: {:.1} kN", d[0].max(d[1]), f2 * 1e-3);
    assert!(f2 > hold.force_n && f2 <= hold.squash_n + 1e-6, "bending {f2} outside ({}, {}]", hold.force_n, hold.squash_n);
    // chords 1 cm apart are one line (axial); chords close together never above the squash load
    assert_eq!(hold.force_for(&[c, [c[0] + 0.01, c[1]]]), hold.force_n);
    assert!(hold.force_for(&[[c[0], c[1] - 0.016], [c[0], c[1] + 0.016]]) <= hold.squash_n + 1e-6);
    // a crush member's cell has no bending enhancement
    assert_eq!(crush.force_for(&deep), crush.force_n);
}

/// The outstanding flange's effective width (EN 1993-1-5 §4.4, k_σ 0.43): fully effective up to
/// λ 0.748, below the both-edges value beyond, and its formula at one point.
#[test]
fn an_outstanding_flange_is_less_effective_than_a_supported_plate() {
    use engine_vehiclegen::thin_wall::crush::winter_effective_width;
    use fe_import::strength::winter_outstanding;
    let (e, sy) = (2.1e11, 3.4e8);
    assert_eq!(winter_outstanding(0.005, 0.0015, e, sy), 1.0);
    for b in [0.02, 0.05, 0.1, 0.2] {
        assert!(winter_outstanding(b, 0.0015, e, sy) < winter_effective_width(b, 0.0015, e, sy), "b {b}");
    }
    let (b, t): (f64, f64) = (0.1, 0.001);
    let lam = (sy / (0.43 * std::f64::consts::PI.powi(2) * e / (12.0 * (1.0 - 0.09)) * (t / b).powi(2))).sqrt();
    assert!((winter_outstanding(b, t, e, sy) - (lam - 0.188) / (lam * lam)).abs() < 1e-12);
}

/// The cabin's holding members begin at the box car's firewall (deck x 1500: z -0.60, its
/// largest steel panel across the car between the front axle and mid-wheelbase), and rule Y5
/// holds on the box car: each cabin station's capacity at least 1.25 × the front's peak crush
/// force × the mass share behind it. The station table is judged at each member's own measure
/// (`yields_come_from_the_real_sections`).
#[test]
fn the_cabin_holds_from_the_firewall_and_y5_holds() {
    use fe_import::strength::Measure;
    let r = &reduced().report;
    let s = r.strength.as_ref().unwrap();
    println!("cabin {:?}", s.cabin);
    assert!(s.cabin.front_from.starts_with("panel"), "{:?}", s.cabin);
    assert!((s.cabin.front_z + 0.60).abs() < 0.05, "{:?}", s.cabin);
    assert!(s.cabin.rear_z < -1.8 && s.cabin.rear_z > -3.0, "{:?}", s.cabin);
    assert!(s.stations.iter().filter(|x| x.measure == Measure::Collapse).count() >= 4);
    assert!(s.stations.iter().filter(|x| x.measure == Measure::Crush).count() >= 2);
    let y5: Vec<_> = r.rules.iter().filter(|x| x.id == "Y5" && x.pass.is_some()).collect();
    for x in &y5 {
        println!("{} {}: {} (band {})", x.id, x.quantity, x.value, x.band);
    }
    assert_eq!(y5.len(), 1);
    assert_eq!(y5[0].pass, Some(true));
}

/// The box car with a bumper at each end, each a steel beam bolted to the rails and a plastic
/// cover ahead of (behind) it, a foam absorber between the two joined to the beam only, and a
/// tow-hook bracket behind (ahead of) the beam joined to it: parts by kind and material set
/// here (no real model's data).
fn with_bumpers() -> Summary {
    let s = with_parts(
        &[
            (9401, "front bumper beam", 6.0, [-0.60, 0.30, 1.00], [0.60, 0.36, 1.00]),
            (9402, "front bumper cover", 4.0, [-0.80, 0.20, 1.10], [0.80, 0.50, 1.10]),
            (9403, "front foam absorber", 1.5, [-0.55, 0.33, 1.01], [0.55, 0.33, 1.06]),
            (9404, "front tow hook bracket", 0.5, [-0.10, 0.31, 0.93], [0.10, 0.31, 0.97]),
            (9411, "rear bumper beam", 6.0, [-0.60, 0.30, -3.65], [0.60, 0.36, -3.65]),
            (9412, "rear bumper cover", 4.0, [-0.80, 0.20, -3.75], [0.80, 0.50, -3.75]),
            (9413, "rear foam absorber", 1.5, [-0.55, 0.33, -3.66], [0.55, 0.33, -3.71]),
            (9414, "rear tow hook bracket", 0.5, [-0.10, 0.31, -3.58], [0.10, 0.31, -3.62]),
        ],
        &[
            (9401, 101, "rigid_body", [0.45, 0.31, 0.95]),
            (9401, 102, "rigid_body", [-0.45, 0.31, 0.95]),
            (9402, 9401, "rigid_body", [0.0, 0.33, 1.05]),
            (9403, 9401, "tied_contact", [0.0, 0.33, 1.01]),
            (9404, 9401, "rigid_body", [0.0, 0.31, 0.97]),
            (9411, 103, "rigid_body", [0.55, 0.31, -3.60]),
            (9411, 104, "rigid_body", [-0.55, 0.31, -3.60]),
            (9412, 9411, "rigid_body", [0.0, 0.33, -3.70]),
            (9413, 9411, "tied_contact", [0.0, 0.33, -3.66]),
            (9414, 9411, "rigid_body", [0.0, 0.31, -3.62]),
        ],
    );
    let mut model = s.model.clone();
    for p in model.parts.iter_mut() {
        if p.name.ends_with("bumper cover") {
            // a plastic sheet (polypropylene): not a metal shell, so a cover
            let mut m = p.mat();
            (m.model, m.density, m.e_pa, m.yield_pa, m.flow_pa) = ("PIECEWISE_LINEAR_PLASTICITY".into(), Some(950.0), Some(1.5e9), Some(2.0e7), None);
            p.material = Some(m);
            p.thickness_m = Some(0.003);
        }
        if p.name.ends_with("foam absorber") {
            p.kind = "solid".into();
            let mut m = p.mat();
            (m.model, m.density, m.e_pa, m.yield_pa, m.flow_pa) = ("LOW_DENSITY_FOAM".into(), Some(30.0), Some(1e7), None, None);
            p.material = Some(m);
        }
    }
    let mut out = Summary::new(model, s.nodes.clone(), s.tris.clone()).unwrap();
    out.welds = s.welds.clone();
    out
}

/// Rulebook §12.ag: trim at a car's end. A trim part whose carrier fewest joins away is a
/// bumper beam rides the end's cover when it lies out past the beam's outer wall (its FE nodes'
/// mass-weighted mean lead past the beam's front-most steel in their lateral strip, behind its
/// rear-most at the rear): the foam absorbers ride the covers, the tow-hook brackets behind
/// (ahead of) the beams stay on them, and each part's mass lands on the one group that carries it.
#[test]
fn a_trim_piece_ahead_of_a_bumper_beam_rides_the_cover() {
    use fe_import::classify::{classify, Hints, Host, Kind};
    let s = with_bumpers();
    let c = classify(&s, &Hints::default()).unwrap();
    let group = |id: i64| match c.host[s.part_index[&id]] {
        Host::Group(g) => c.groups[g].name.clone(),
        h => format!("{h:?}"),
    };
    for (end, beam, cover, foam, hook) in [("F", 9401, 9402, 9403, 9404), ("R", 9411, 9412, 9413, 9414)] {
        assert_eq!(group(beam), format!("bumper_beam_{end}"), "the beam");
        assert_eq!(group(cover), format!("bumper_{end}"), "the cover");
        let d = &c.decisions[s.part_index[&foam]];
        println!("{} -> {}: {}", d.name, d.host, d.reason);
        assert_eq!(group(foam), format!("bumper_{end}"), "the foam ahead of the beam is the car's face: {}", d.reason);
        assert!(d.reason.contains("12.ag"), "{}", d.reason);
        assert_eq!(group(hook), format!("bumper_beam_{end}"), "the bracket behind the beam's outer wall stays on it");
    }
    // every part's mass on the one group that carries it
    for (g, gr) in c.groups.iter().enumerate() {
        if matches!(gr.kind, Kind::Hub(_)) {
            continue;
        }
        let hosted: f64 = (0..s.model.parts.len()).filter(|&p| c.host[p] == Host::Group(g)).map(|p| s.model.parts[p].total_kg()).sum();
        assert!((hosted - gr.mass_kg).abs() < 1e-9, "{}: {} against {}", gr.name, gr.mass_kg, hosted);
    }
    let cover = c.groups.iter().find(|g| g.name == "bumper_F").unwrap();
    assert!(cover.mass_kg >= 4.0 + 1.5 - 1e-9, "the foam's mass on the cover: {}", cover.mass_kg);
}

/// The box car with a meshed front bumper beam: a closed box tube across the car (x -0.6 to
/// 0.6), its rear wall at z 0.95 and its front wall at z 1.05 (10 cm of depth), 0.12 m tall,
/// bolted to the rails' ends at its rear wall; nodes every 2 cm along it and 2.4 cm around it.
fn with_meshed_beam() -> Summary {
    let base = with_parts(&[], &[]);
    let mut model = base.model.clone();
    let (mut nodes, mut tris) = (base.nodes.clone(), base.tris.clone());
    let mut p = model.parts[base.part_index[&101]].clone();
    let ring: Vec<[f64; 2]> = {
        let c = [[0.28, 0.95], [0.40, 0.95], [0.40, 1.05], [0.28, 1.05]];
        (0..4).flat_map(|k| (0..5).map(move |j| (k, j))).map(|(k, j)| {
            let (a, b, t) = (c[k], c[(k + 1) % 4], j as f64 / 5.0);
            [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]
        }).collect()
    };
    let (nx, nr, kg) = (61usize, ring.len(), 6.0);
    p.id = 9501;
    p.name = "front bumper beam".into();
    p.mass_kg = kg;
    p.added_mass_kg = 0.0;
    p.node_start = nodes.len();
    p.node_count = nx * nr;
    p.tri_start = tris.len();
    for i in 0..nx {
        for q in &ring {
            nodes.push([(-0.6 + 0.02 * i as f64) as f32, q[0] as f32, q[1] as f32, (kg / (nx * nr) as f64) as f32]);
        }
    }
    for i in 0..nx - 1 {
        for j in 0..nr {
            let v = |i: usize, j: usize| (p.node_start + i * nr + j % nr) as u32;
            tris.push([v(i, j), v(i + 1, j), v(i + 1, j + 1)]);
            tris.push([v(i, j), v(i + 1, j + 1), v(i, j + 1)]);
        }
    }
    p.tri_count = tris.len() - p.tri_start;
    (p.box_lo_m, p.box_hi_m, p.centroid_m) = (Some([-0.6, 0.28, 0.95]), Some([0.6, 0.40, 1.05]), Some([0.0, 0.34, 1.0]));
    p.area_m2 = Some(1.2 * 0.44);
    model.mass.total_kg += kg;
    model.parts.push(p);
    for (x, rail) in [(0.45, 101), (-0.45, 102)] {
        let mut j = model.joins[0].clone();
        (j.a, j.b, j.kind, j.count, j.points_m, j.joint) = (9501, rail, "rigid_body".into(), 1, vec![[x, 0.31, 0.95]], None);
        model.joins.push(j);
    }
    let mut out = Summary::new(model, nodes, tris).unwrap();
    out.welds = base.welds.clone();
    out
}

/// Rulebook §12.ag: a bumper beam's nodes stand on its front wall where its section has depth
/// (the beam meets a barrier first, so its front face is where its nodes are), inside its N3
/// count, its bolt nodes at their FE joins on the rear wall and its rigidifiers behind.
#[test]
fn a_bumper_beams_nodes_are_on_its_front_wall() {
    let s = with_meshed_beam();
    let r = reduce::reduce(&s, &reduce::Options::default()).unwrap();
    let beam: Vec<&fe_import::coarse::CoarseNode> = r.car.nodes.iter().filter(|n| n.part == "bumper_beam_F").collect();
    assert!(!beam.is_empty(), "a bumper beam group");
    let bolts = [DVec3::new(0.45, 0.31, 0.95), DVec3::new(-0.45, 0.31, 0.95)];
    let mut front = 0;
    for n in &beam {
        let p = DVec3::from_array(n.pos);
        let rigid = n.name.contains("rg");
        let bolt = bolts.iter().any(|b| b.distance(p) < 0.06);
        println!("{} {:?}{}", n.name, n.pos, if rigid { " (rigidifier)" } else if bolt { " (bolt)" } else { "" });
        if rigid || bolt {
            continue;
        }
        assert!(p.z >= 1.05 - 0.02, "{} at z {:.3}: off the beam's front wall (1.05)", n.name, p.z);
        front += 1;
    }
    let units = beam.iter().filter(|n| !n.name.contains("rg")).count();
    assert!(units <= fe_import::bumper::BEAM_BAND[1] as usize, "N3: {units} beam nodes");
    assert!(front >= 4, "{front} nodes on the front wall");
}
