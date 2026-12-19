//! V8_CHAIN=/path/to/chain.jsonl cargo test -p engine-softbody-authoring
//!   --test chain_surface -- --include-ignored --nocapture
//! V8_OFFSET_REPORT=<path.json> writes per-sample counts, full geometry for
//! the earliest cuts, and a maximum plane straddle. V8_ENFORCE_OFFSET=1
//! makes any strict cut fail after the report is written.
//!
//! chain.jsonl saves vertex-normal offset positions, *not* render vertices
//! or the pair-normal shell used by the default DAT. Its retired list is
//! tri_dead. It omits pending group-break timing. Bound the additional
//! mask by dropping every face with a broken support, including those
//! which might remain collidable through the next tick. This eight-car
//! fixture has no node retirement pass. For new recordings prefer live().
mod invariants_common;
mod stock_kit;
#[path = "sedan_crush/chain_surface.rs"]
mod surface;
use engine_softbody::explicit_beams::{ExplicitBeams, Triangle};
use engine_softbody::explicit_contact::ExplicitBeamsWorld;
use engine_softbody_authoring::crash_templates::template;
use glam::Vec3;
use serde_json::{json, Value};
use surface::{Hit, Skin};

fn panel(p: [Vec3; 3], offset: f32) -> ExplicitBeams {
    let mut v = ExplicitBeams::empty(invariants_common::exact());
    v.nodes.extend(p.map(|x| invariants_common::node(x, 1., 0)));
    v.triangles.push(Triangle {
        nodes: [0, 1, 2],
        wait: 0,
        idle: 0,
    });
    v.contact_offset = vec![offset; 3];
    v.finish();
    v
}

#[test]
fn offset_alone_crosses() {
    let target = panel([Vec3::ZERO, Vec3::X, Vec3::Y], 0.25);
    let source = panel(
        [
            Vec3::new(0.25, 0.25, 0.125),
            Vec3::new(0.25, 0.25, 0.375),
            Vec3::new(2., 0.25, 0.125),
        ],
        0.,
    );
    let mut scene = ExplicitBeamsWorld::new(vec![source, target]);
    assert_eq!(scene.mesh_crossings(), 0);
    let hits = surface::live(&scene.vehicles);
    let h = hits
        .iter()
        .find(|h| h.source == 0 && h.edge == [0, 1])
        .unwrap();
    assert_eq!(h.straddle, 0.125);
    assert_eq!(h.point, glam::DVec3::splat(0.25));
    scene.vehicles[1].tri_dead = vec![true];
    assert!(surface::live(&scene.vehicles).is_empty());
    scene.vehicles[1].tri_dead.clear();
    for z in [0., 0.125, 0.5] {
        scene.vehicles[1].contact_offset.fill(z);
        assert!(surface::live(&scene.vehicles).is_empty());
    }
}

#[test]
#[ignore = "read the full V8 recorder output without simulating"]
fn replay() {
    use std::io::{BufRead, BufReader};
    let file = std::fs::File::open(std::env::var_os("V8_CHAIN").expect("chain.jsonl")).unwrap();
    let mut lines = BufReader::new(file).lines();
    let head: Value = serde_json::from_str(&lines.next().unwrap().unwrap()).unwrap();
    let faces: Vec<[u32; 3]> = serde_json::from_value(head["faces"].clone()).unwrap();
    let t = match head.get("design").and_then(Value::as_str) {
        Some("kit_midsize") => stock_kit::template(),
        Some("sedan") | None => template("sedan").unwrap(),
        other => panic!("unknown recording design {other:?}"),
    };
    assert!(t
        .desc
        .triangles
        .iter()
        .map(|f| f.nodes)
        .eq(faces.iter().copied()));
    let (vehicle, _) =
        ExplicitBeams::from_desc_jbeam_raycast(&t.desc, Vec3::ZERO, Vec3::ZERO, t.settings)
            .unwrap();
    let edges: Vec<[u32; 2]> = serde_json::from_value(head["edges"].clone()).unwrap();
    assert!(vehicle.beams.iter().map(|b| [b.a, b.b]).eq(edges));
    assert_eq!(vehicle.tri_breaks.len(), faces.len());
    let name = |i: usize| t.desc.nodes[i].name.as_str();
    let label = |step: usize, h: Hit| json!({"step":step,"from":h.source,"to":h.target,"edge":h.edge,"face":h.face,"nodes":h.nodes,"edge_names":h.edge.map(name),"face_names":h.nodes.map(name),"point":h.point.to_array(),"straddle_mm":h.straddle*1000.});
    let mut count = 0;
    let mut crossed = 0;
    let mut total = 0;
    let mut worst = None;
    let mut largest = Value::Null;
    let mut initial = Vec::new();
    let mut first = Vec::new();
    let mut steps = Vec::new();
    let mut certain_count = 0;
    let mut certain_samples = 0;
    let mut first_mm = None;
    let mut peak = (0, 0);
    let mut last = None;
    for (step, line) in lines.enumerate() {
        let row: Value = serde_json::from_str(&line.unwrap()).unwrap();
        assert_eq!(row["step"], step);
        let cars = row["cars"].as_array().unwrap();
        assert_eq!(cars.len(), 8);
        if cars[0]["mesh"].is_null() {
            assert!(step % 4 != 0 && row["new"].as_array().unwrap().is_empty());
            continue;
        }
        let mut skins = Vec::new();
        let mut strict = Vec::new();
        for car in cars {
            let mesh = &car["mesh"];
            let dead: Vec<usize> = serde_json::from_value(mesh["retired"].clone()).unwrap();
            let xyz: Vec<[f32; 3]> = serde_json::from_value(mesh["xyz"].clone()).unwrap();
            assert_eq!(xyz.len(), t.desc.nodes.len());
            let mut broken = vec![false; vehicle.beams.len()];
            for k in mesh["broken"].as_array().unwrap() {
                broken[k.as_u64().unwrap() as usize] = true;
            }
            let pos: Vec<_> = xyz.into_iter().map(Vec3::from_array).collect();
            let shown = faces
                .iter()
                .copied()
                .enumerate()
                .filter(|(i, _)| !vehicle.tri_anti_only(*i) && !dead.contains(i));
            strict.push(Skin::new(
                pos.clone(),
                shown.clone().filter(|(i, _)| {
                    vehicle.tri_breaks[*i]
                        .iter()
                        .all(|&j| j == u32::MAX || !broken[j as usize])
                }),
            ));
            skins.push(Skin::new(pos, shown));
        }
        let hits = surface::measure(&skins);
        let certain = surface::measure(&strict);
        certain_count += certain.len();
        certain_samples += usize::from(!certain.is_empty());
        if first_mm.is_none() {
            first_mm = certain
                .iter()
                .filter(|h| h.straddle >= 0.001)
                .max_by(|a, b| a.straddle.total_cmp(&b.straddle))
                .map(|&h| describe(label(step, h), h, &initial, &skins));
        }
        count += 1;
        last = Some(step);
        steps.push(json!({"step":step,"offset_hits":hits.len(),"without_pending":certain.len(),"structural_hits":row["crossings"]}));
        if step == 0 {
            assert!(hits.is_empty());
            initial = skins;
            continue;
        }
        if hits.is_empty() {
            continue;
        }
        if crossed == 0 {
            first = hits
                .iter()
                .map(|&h| describe(label(step, h), h, &initial, &skins))
                .collect();
            println!("first step {step}, {} crossings", first.len());
        }
        total += hits.len();
        crossed += 1;
        if hits.len() > peak.1 {
            peak = (step, hits.len());
        }
        for h in hits {
            // Independent projection witness for every reported crossing.
            let [a, b, c] = h.nodes.map(|k| skins[h.target].points[k]);
            let (closest, w) = closest_on_triangle(h.point, a, b, c);
            assert!(h.point.distance(closest) < 1e-10 && w.min_element() > 0.);
            if worst.is_none_or(|(_, prev): (usize, Hit)| h.straddle > prev.straddle) {
                largest = describe(label(step, h), h, &initial, &skins);
                worst = Some((step, h));
            }
        }
    }
    assert_eq!(head["end"], last.unwrap());
    let report = json!({"samples":count,"crossed_samples":crossed,
        "hits_without_pending":certain_count,"samples_without_pending":certain_samples,
        "first_one_mm_straddle":first_mm,"directed_hits":total,"peak_step":peak.0,
        "peak_count":peak.1,"hz":head["hz"],"first":first,"largest_straddle":largest,"steps":steps});
    if let Some(path) = std::env::var_os("V8_OFFSET_REPORT") {
        std::fs::write(path, serde_json::to_string_pretty(&report).unwrap()).unwrap();
    }
    println!("samples {count}, crossed {crossed}, hits {total}, peak {peak:?}, excluding pending {certain_count} cuts in {certain_samples} samples");
    println!("largest {}", report["largest_straddle"]);
    if std::env::var("V8_ENFORCE_OFFSET").as_deref() == Ok("1") {
        assert_eq!(total, 0, "offset surface crossings at recorded instants");
    }
}

use engine_softbody::explicit_ref::closest_on_triangle;
use glam::DVec3 as V;

// At launch the two bodies are disjoint. A closest pair is either an
// edge endpoint against the triangle, a corner against the segment, or
// an interior pair of points on nonparallel edges.
fn separated_pair([p, q]: [V; 2], [a, b, c]: [V; 3]) -> [V; 2] {
    let mut best = [p, a];
    let mut check = |x: V, y: V| {
        if x.distance_squared(y) < best[0].distance_squared(best[1]) {
            best = [x, y]
        }
    };
    let u = q - p;
    for x in [p, q] {
        check(x, closest_on_triangle(x, a, b, c).0);
    }
    for [x, y] in [[a, b], [b, c], [c, a]] {
        let v = y - x;
        check(
            p + u * ((x - p).dot(u) / u.length_squared()).clamp(0., 1.),
            x,
        );
        let n = u.cross(v);
        let d = n.length_squared();
        if d > 0. {
            let t = (x - p).cross(v).dot(n) / d;
            let s = (x - p).cross(u).dot(n) / d;
            if (0.0..=1.).contains(&t) && (0.0..=1.).contains(&s) {
                check(p + u * t, x + v * s);
            }
        }
    }
    best
}

fn describe(mut label: Value, hit: Hit, start: &[Skin], now: &[Skin]) -> Value {
    let segment = |s: &[Skin]| hit.edge.map(|i| s[hit.source].points[i]);
    let triangle = |s: &[Skin]| hit.nodes.map(|i| s[hit.target].points[i]);
    let [p, q] = separated_pair(segment(start), triangle(start));
    let geometry = |s: &[Skin]| {
        let [a, b, c] = triangle(s);
        let n = (b - a).cross(c - a).normalize();
        json!({"edge_xyz":segment(s).map(|p|p.to_array()),"face_xyz":triangle(s).map(|p|p.to_array()),"face_normal":n.to_array(),
            "signed_mm":segment(s).map(|p|1000.*n.dot(p-a)), "endpoint_to_triangle_mm":segment(s).map(|p|1000.*p.distance(closest_on_triangle(p,a,b,c).0))})
    };
    label["step0"] = geometry(start);
    label["step0"]["gap_mm"] = json!(p.distance(q) * 1000.);
    label["step0"]["closest_xyz"] = json!([p.to_array(), q.to_array()]);
    label["at_hit"] = geometry(now);
    label
}

#[test]
fn closest_is_between_edges() {
    let [p, q] = separated_pair(
        [V::new(0.5, -1., 0.5), V::new(0.5, 1., 0.5)],
        [V::ZERO, V::X, V::new(0.5, 0.5, -1.)],
    );
    assert_eq!(p, V::new(0.5, 0., 0.5));
    assert_eq!(q, V::X * 0.5);
}
