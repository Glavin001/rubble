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

/// The Camry's fault at its lowest level, without a solver: the car's nodes move toward a plane
/// and those that reach it stop at it (a wall's crush: the front stopped, the cabin still
/// going; and the same from the side), and no paint vertex may go further past the plane than
/// it led its own nodes at rest. The binding's rule (V10): a paint vertex the skin's nodes do
/// not reach rides the volume fit over all its part's nodes. Checked: the body's paint, front,
/// goes at most [`LEAD_TOL`] further past the plane than it leads its part's nodes at rest (its
/// distance from their hull, `bind::lme`); any vertex whose position weights are all at least 0
/// goes at most its offset (the convex bound, proved). Printed, not asserted (open): the
/// hood's front edge, an affine sheet within the skin's reach, goes 31 mm past its lead at a
/// 0.1 m push, and the side push's rear corner of the body (no node outboard of it) goes 108 mm
/// past its lead. The wheels' pieces (one frame on their hub) are reported apart.
///
/// Before V10 (one sheet over the body's skin nodes for the body's paint, affine weights of
/// both signs) the body's lower front corner, on the plane at rest and 54 mm ahead of its
/// part's front-most node, went 80, 280 and 480 mm past it at pushes of 0.1, 0.3 and 0.5 m:
/// it rode skin nodes 0.65 m behind it that the plane never reaches.
/// How much further than its part-lead a deforming vertex may go past the plane (m).
const LEAD_TOL: f32 = 0.020;

#[test]
fn paint_ahead_of_its_nodes_stops_where_its_nodes_stop() {
    let mut worst = Vec::new();
    let c = converted();
    let (desc, vis) = loaded(c);
    let r = c.bind.as_ref().unwrap();
    let fwd = forward(c, &desc);
    let side = fwd.cross(Vec3::Y).normalize();
    let rest: Vec<Vec3> = vis.node_rest.iter().map(|q| Vec3::from_array(*q)).collect();
    let (p0, _) = deform(&vis, &rest);
    let piece_of = |i: usize| vis.pieces.iter().position(|(_, s, n)| (*s..s + n).contains(&(i as u32))).unwrap();
    let rigid: Vec<bool> = (0..p0.len()).map(|i| matches!(r.meshes[piece_of(i)].method, bind::Method::Rigid | bind::Method::Frame)).collect();
    let off: Vec<f32> = (0..p0.len()).map(|i| Vec3::from_array(vis.wt_off[i]).length()).collect();
    // The vertices whose position weights are all at least 0 (V10's out-of-reach ones).
    let convex: Vec<bool> = (0..p0.len()).map(|i| !rigid[i] && vis.wt_w[vis.wt_start[i] as usize..vis.wt_start[i + 1] as usize].iter().all(|w| w[0] >= 0.0)).collect();
    println!("{} of {} deforming vertices on convex weights", convex.iter().filter(|&&c| c).count(), rigid.iter().filter(|&&r| !r).count());
    // How far each vertex leads its own part's nodes at rest: its distance from their convex
    // hull (the point `bind::lme` puts together, an independent solve of the hull's nearest point).
    let idx: HashMap<&str, usize> = desc.nodes.iter().enumerate().map(|(i, n)| (n.name.as_str(), i)).collect();
    let mut of_part: HashMap<&str, (Vec<u32>, Vec<glam::DVec3>)> = HashMap::new();
    for n in &c.car.nodes {
        if let Some(&i) = idx.get(n.name.as_str()) {
            let e = of_part.entry(n.part.as_str()).or_default();
            e.0.push(i as u32);
            e.1.push(rest[i].as_dvec3());
        }
    }
    let lead: Vec<f32> = (0..p0.len())
        .map(|i| {
            let (ids, pos) = &of_part[r.meshes[piece_of(i)].part.as_str()];
            let (_, px) = bind::lme(ids, pos, p0[i].as_dvec3());
            px.distance(p0[i].as_dvec3()) as f32
        })
        .collect();
    for (dir, f) in [("front", fwd), ("side", side)] {
        let wall = rest.iter().map(|p| p.dot(f)).fold(f32::MIN, f32::max);
        for push in [0.1f32, 0.3, 0.5] {
            // Uneven: the nodes stop at the plane, those behind it do not.
            let now: Vec<Vec3> = rest.iter().map(|p| *p + f * (push - (p.dot(f) + push - wall).max(0.0))).collect();
            let (q, _) = deform(&vis, &now);
            let past: Vec<f32> = q.iter().map(|p| p.dot(f) - wall).collect();
            let best = |keep: &dyn Fn(usize) -> bool, by: &dyn Fn(usize) -> f32| (0..q.len()).filter(|&i| keep(i)).map(|i| (by(i), i)).fold((f32::MIN, 0), |a, b| if b.0 > a.0 { b } else { a });
            let (deep, at) = best(&|i| !rigid[i], &|i| past[i]);
            let (over, ov) = best(&|i| convex[i], &|i| past[i] - off[i]);
            let (fascia, fa) = best(&|i| !rigid[i] && r.meshes[piece_of(i)].mesh == "body", &|i| past[i] - lead[i]);
            let (wheel, wh) = best(&|i| rigid[i], &|i| past[i]);
            let (over_lead, ol) = best(&|i| !rigid[i], &|i| past[i] - lead[i]);
            let name = |i: usize| r.meshes[piece_of(i)].mesh.clone();
            println!(
                "{dir} pushed {push} m: deepest deforming vertex {:.0} mm past the plane ({}, led its part {:.0} mm at rest); most past its proved bound {:.1} mm ({}); most past its part lead {:.0} mm ({}); wheels' pieces {:.0} mm ({}); nodes 0",
                deep * 1e3, name(at), lead[at] * 1e3, over * 1e3, name(ov), over_lead * 1e3, name(ol), wheel * 1e3, name(wh)
            );
            println!("  vertices on convex weights: most past their offset {:.1} mm ({}); the body's paint most past its own lead {:.0} mm", over * 1e3, name(ov), fascia * 1e3);
            if over > 0.001 {
                worst.push(format!("{dir} pushed {push} m: {} {:.1} mm further past the plane its nodes stop at than its offset off them (convex weights)", name(ov), over * 1e3));
            }
            if dir == "front" && fascia > LEAD_TOL {
                worst.push(format!("{dir} pushed {push} m: the body's paint ({}) {:.0} mm further past the plane than it led its part's nodes at rest", name(fa), fascia * 1e3));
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
