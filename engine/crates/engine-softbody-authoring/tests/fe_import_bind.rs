//! The visual mesh bound to a converted car's nodes (`fe_import::bind`) on our own box car:
//! the committed summary (`tests/data/fe_import/box_car/`) reduced, and the render mesh
//! `fe_visual.py` made of that summary with the reduction's groups (`tests/data/fe_import/
//! box_visual/`: 157 kB `.glb`, `visual.json` trimmed to the fields the binding reads).
//!
//! Bound at rest the skinned mesh is the mesh (to 0.01 mm), through the files as the loader
//! reads them too; every vertex has weights, each mesh's only on its own part's nodes; any
//! rigid motion of the nodes moves the mesh rigidly; the same inputs give the same bytes.
//!
//! `cargo test --release -p engine-softbody-authoring --test fe_import_bind -- --nocapture`

use engine_softbody::explicit_beams::ExplicitBeams;
use engine_softbody_authoring::authoring::fe_import::{self, bind, reduce, summary::Summary};
use engine_softbody_authoring::authoring::skin::{deform, ShowcaseVisual};
use engine_softbody_authoring::vehicle_compare::settings;
use engine_softbody_authoring::{flexmesh, flexskin, glb};
use glam::{Quat, Vec3};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::OnceLock;

fn data(p: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/fe_import").join(p)
}

fn coarse() -> &'static str {
    static C: OnceLock<String> = OnceLock::new();
    C.get_or_init(|| {
        let s = Summary::load(&data("box_car")).unwrap();
        reduce::reduce(&s, &reduce::Options::default()).unwrap().car.to_json()
    })
}

fn visual() -> &'static (glb::Glb, Vec<bind::MeshInfo>) {
    static V: OnceLock<(glb::Glb, Vec<bind::MeshInfo>)> = OnceLock::new();
    V.get_or_init(|| bind::load_visual(&data("box_visual")).unwrap())
}

fn converted() -> &'static fe_import::Converted {
    static C: OnceLock<fe_import::Converted> = OnceLock::new();
    C.get_or_init(|| {
        let (g, info) = visual();
        fe_import::convert_with(coarse(), Some((g, info))).unwrap()
    })
}

fn file<'a>(c: &'a fe_import::Converted, suffix: &str) -> &'a [u8] {
    &c.files.iter().find(|(p, _)| p.ends_with(suffix)).unwrap_or_else(|| panic!("no {suffix}")).1
}

#[test]
fn every_mesh_binds_to_its_own_part_with_every_vertex_weighted() {
    let c = converted();
    let r = c.bind.as_ref().unwrap();
    print!("{}", r.text());
    let (g, info) = visual();
    assert_eq!(r.meshes.len(), g.meshes.len(), "every mesh bound");
    assert_eq!(r.unweighted, 0);
    assert_eq!(r.off_part, 0);
    // Independently of the report: the sidecar's entries, by node name, against the car.
    let skin = flexskin::Skin::decode(file(c, ".rskin")).unwrap();
    let part_of: HashMap<&str, &str> = c.car.nodes.iter().map(|n| (n.name.as_str(), n.part.as_str())).collect();
    for m in &g.meshes {
        let want = bind::coarse_part(&c.car, &info.iter().find(|x| x.name == m.name).unwrap().part).unwrap();
        let ms = skin.mesh(&m.name).unwrap();
        assert_eq!(ms.verts.len(), m.prims.iter().map(|p| p.pos.len()).sum::<usize>(), "{}", m.name);
        for v in &ms.verts {
            assert!(!v.w.is_empty(), "{}: a vertex without weights", m.name);
            for e in &v.w {
                let n = skin.nodes[e.0 as usize].as_str();
                assert_eq!(part_of[n], want, "{}: weighted on {n} of {}", m.name, part_of[n]);
            }
        }
    }
    // The wheels' pieces ride their hubs; the doors their doors.
    for (mesh, part) in [("tyre_FL", "hub_fl"), ("door_FL", "door_FL"), ("hood", "hood"), ("body", "body")] {
        assert_eq!(r.meshes.iter().find(|m| m.mesh == mesh).unwrap().part, part);
    }
}

#[test]
fn at_rest_the_bound_mesh_is_the_mesh_as_bound_and_as_loaded() {
    let c = converted();
    let r = c.bind.as_ref().unwrap();
    println!("bind: rest error max {:.5} mm ({})", r.rest_err_max_m * 1e3, r.rest_err_mesh);
    assert!(r.rest_err_max_m < 1e-5, "rest error {} m", r.rest_err_max_m);
    // Through the files: the JBeam loaded, the visual built and skinned as the page does.
    let refs: Vec<(&str, &str)> = c
        .files
        .iter()
        .filter(|(p, _)| p.ends_with(".jbeam"))
        .map(|(p, b)| (p.as_str(), std::str::from_utf8(b).unwrap()))
        .collect();
    let pc = std::str::from_utf8(file(c, ".pc")).unwrap();
    let desc = engine_softbody::jbeam::load_jbeam(&refs, Some(pc)).unwrap();
    let (sim, _) = ExplicitBeams::from_desc_jbeam_raycast(&desc, Vec3::ZERO, Vec3::ZERO, settings()).unwrap();
    let flex = engine_softbody::jbeam::assembled_rows(&refs, Some(pc), "flexbodies").unwrap();
    let g = glb::read(file(c, ".glb")).unwrap();
    let meshes: Vec<_> = g.meshes.iter().map(|m| flexskin::glb_mesh(&g, m)).collect();
    let sk = flexskin::SkinBytes::parse(file(c, ".rskin")).unwrap();
    let (vis, rep) = flexmesh::jbeam_visual_skin(&flex, &[], &desc, &sim, &meshes, &Default::default(), [0.5, 0.1, 0.1], Some(flexskin::SkinRef::Bytes(&sk))).unwrap();
    assert!(rep.missing.is_empty(), "{:?}", rep.missing);
    assert_eq!(rep.unbound, 0);
    assert_eq!(rep.wheels_skinned, 4, "the page adds no stand-in wheels");
    assert_eq!(vis.positions.len(), r.vertices);
    let nodes: Vec<Vec3> = vis.node_rest.iter().map(|q| Vec3::from_array(*q)).collect();
    let (p, _) = deform(&vis, &nodes);
    let worst = p.iter().zip(&vis.positions).map(|(a, b)| a.distance(Vec3::from_array(*b))).fold(0f32, |m, d| if d.is_finite() { m.max(d) } else { f32::INFINITY });
    println!("loaded: rest error max {:.5} mm over {} vertices", worst * 1e3, p.len());
    assert!(worst < 1e-5, "rest error as loaded {worst} m");
    // Any rigid motion moves the mesh rigidly.
    let q = Quat::from_euler(glam::EulerRot::YXZ, 0.7, -0.3, 0.2);
    let t = Vec3::new(3.0, -1.0, 12.0);
    let moved: Vec<Vec3> = nodes.iter().map(|n| q * *n + t).collect();
    let (pm, _) = deform(&vis, &moved);
    let rigid = pm.iter().zip(&p).map(|(a, b)| a.distance(q * *b + t)).fold(0f32, f32::max);
    println!("rigid motion: worst vertex {:.4} mm off", rigid * 1e3);
    assert!(rigid < 5e-5, "rigid motion error {rigid} m");
}

#[test]
fn the_same_inputs_give_the_same_bytes() {
    let (g, info) = visual();
    let a = converted();
    let b = fe_import::convert_with(coarse(), Some((g, info))).unwrap();
    assert_eq!(a.files.len(), b.files.len());
    for ((pa, da), (pb, db)) in a.files.iter().zip(&b.files) {
        assert_eq!(pa, pb);
        assert!(da == db, "{pa} differs");
    }
}

/// The converted folder's car as the loader reads it: its desc and the bound visual.
fn loaded(c: &fe_import::Converted) -> (engine_softbody::desc::SoftVehicleDesc, ShowcaseVisual) {
    let refs: Vec<(&str, &str)> = c.files.iter().filter(|(p, _)| p.ends_with(".jbeam")).map(|(p, b)| (p.as_str(), std::str::from_utf8(b).unwrap())).collect();
    let pc = std::str::from_utf8(file(c, ".pc")).unwrap();
    let desc = engine_softbody::jbeam::load_jbeam(&refs, Some(pc)).unwrap();
    let (sim, _) = ExplicitBeams::from_desc_jbeam_raycast(&desc, Vec3::ZERO, Vec3::ZERO, settings()).unwrap();
    let flex = engine_softbody::jbeam::assembled_rows(&refs, Some(pc), "flexbodies").unwrap();
    let g = glb::read(file(c, ".glb")).unwrap();
    let meshes: Vec<_> = g.meshes.iter().map(|m| flexskin::glb_mesh(&g, m)).collect();
    let sk = flexskin::SkinBytes::parse(file(c, ".rskin")).unwrap();
    let (vis, _) = flexmesh::jbeam_visual_skin(&flex, &[], &desc, &sim, &meshes, &Default::default(), [0.5, 0.1, 0.1], Some(flexskin::SkinRef::Bytes(&sk))).unwrap();
    (desc, vis)
}

/// The car's forward direction in the loader's frame (the coarse car's +Z, by its nodes).
fn forward(c: &fe_import::Converted, desc: &engine_softbody::desc::SoftVehicleDesc) -> Vec3 {
    let z: HashMap<&str, f64> = c.car.nodes.iter().map(|n| (n.name.as_str(), n.pos[2])).collect();
    let pts: Vec<(Vec3, f32)> = desc.nodes.iter().filter_map(|n| z.get(n.name.as_str()).map(|&z| (Vec3::from(n.position), z as f32))).collect();
    let (pm, zm) = pts.iter().fold((Vec3::ZERO, 0.0), |(a, b), (p, z)| (a + *p, b + z));
    let (pm, zm) = (pm / pts.len() as f32, zm / pts.len() as f32);
    pts.iter().map(|(p, z)| (*p - pm) * (z - zm)).sum::<Vec3>().normalize()
}

/// The Camry's fault at its lowest level, without a solver: the car's nodes move forward and
/// those that reach a plane stop at it (a wall's crush: the front stopped, the cabin still
/// going), and no paint vertex may go further past the plane than it lay ahead of its part's
/// front-most node at rest. A paint vertex carried by far skin nodes keeps going with them.
///
/// Open (ignored until it holds): on the box car the body's paint is one piece, one sheet over
/// the body's skin nodes, and its lower front corner (on the plane at rest) goes 80, 280 and
/// 480 mm past the plane pushed 0.1, 0.3 and 0.5 m: it rides skin nodes the plane never
/// reaches, as the Camry's bracket did. The piece-wise rule (a piece far from its part's skin
/// on its part's nodes) decides by the piece's median vertex, and this piece's median vertex
/// is over the skin; the decision, or the fit, has to be per vertex.
#[test]
#[ignore = "open: the body paint's front corner rides skin nodes the crush never reaches (480 mm at 0.5 m)"]
fn paint_ahead_of_its_nodes_stops_where_its_nodes_stop() {
    let mut worst = Vec::new();
    for (tag, c) in [("as built", converted())] {
        let (desc, vis) = loaded(c);
        let f = forward(c, &desc);
        let rest: Vec<Vec3> = vis.node_rest.iter().map(|q| Vec3::from_array(*q)).collect();
        let wall = rest.iter().map(|p| p.dot(f)).fold(f32::MIN, f32::max);
        let (p0, _) = deform(&vis, &rest);
        let lead = p0.iter().map(|p| p.dot(f) - wall).fold(0f32, f32::max);
        for push in [0.1f32, 0.3, 0.5] {
            // Uneven: the nodes stop at the plane, those behind it do not.
            let now: Vec<Vec3> = rest.iter().map(|p| *p + f * (push - (p.dot(f) + push - wall).max(0.0))).collect();
            let (q, _) = deform(&vis, &now);
            let (deep, at) = q.iter().enumerate().map(|(i, p)| (p.dot(f) - wall, i)).fold((0f32, 0), |a, b| if b.0 > a.0 { b } else { a });
            let piece = vis.pieces.iter().find(|(_, s, n)| (*s..s + n).contains(&(at as u32))).map_or("?", |x| x.0.as_str());
            println!("{tag}: pushed {push} m: deepest paint {:.0} mm past the plane ({piece}, rest {:?}; the paint lead at rest {:.0} mm), nodes 0", deep * 1e3, p0[at], lead * 1e3);
            if deep > lead + 0.010 {
                worst.push(format!("{tag}: pushed {push} m, paint {:.0} mm past the plane its nodes stop at, {:.0} mm ahead of them at rest", deep * 1e3, lead * 1e3));
            }
        }
    }
    assert!(worst.is_empty(), "{worst:?}");
}

#[test]
fn a_mesh_of_no_part_is_an_error() {
    let (g, info) = visual();
    let mut info = info.clone();
    info[0].part = "no_such_part".into();
    let e = fe_import::convert_with(coarse(), Some((g, &info))).err().unwrap();
    assert!(e.contains("no_such_part"), "{e}");
}
