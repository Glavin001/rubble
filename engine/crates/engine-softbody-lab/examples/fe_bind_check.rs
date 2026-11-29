//! A converted car's bound visual mesh (`fe_convert --visual`, `fe_import::bind`) checked as
//! the loader draws it: the folder read from disk as the lab page reads it (its `.jbeam`
//! parts, `.pc`, `.glb` and `.rskin`), the visual built by `flexmesh::jbeam_visual_skin`
//! and skinned by `authoring::skin::deform` (the renderer's `weightedVertex()`).
//!
//! ```bash
//! cargo run --release -p engine-softbody-lab --example fe_bind_check -- CAR_DIR [--crash] [--film DIR] [--json FILE]
//! ```
//! `CAR_DIR` is `fe_convert --out`'s folder (its `files.json`). Prints:
//! - **rest**: the skinned mesh on the rest nodes against the `.glb` (worst vertex, p99);
//!   vertices the loader left unbound; entries on a node outside the piece's own JBeam part;
//! - with `--crash`: S11 (56.3 km/h, full rigid wall, CPU reference, edge contact) on the car
//!   (`local:<CAR_DIR's name>/<pc>`, `RUBBLE_LOCAL_MODS` set to CAR_DIR's parent), and at
//!   60 ms after impact and at the end each triangle's stretch (its longest edge over that
//!   edge at rest): p50, p99, max, how many past [`V9`] and [`LONG`], the worst pieces;
//! - `--film DIR`: the rest, 60 ms and end frames as `tools/vehicle-gen/render_film.py`
//!   reads a film (`mesh.bin`, `frame_000k.bin`, `scene.json`), for native stills:
//!   `Blender -b --python engine/tools/vehicle-gen/render_film.py -- DIR DIR/film.mp4 --stills DIR/stills`.
use engine_softbody::crash_reference::{self as cr, Contact, CpuRunner, Jitter};
use engine_softbody::explicit_beams::ExplicitBeams;
use engine_softbody_authoring::authoring::skin::{deform, mat, ShowcaseVisual};
use engine_softbody_authoring::{flexmesh, flexskin, glb};
use glam::Vec3;
use serde_json::json;
use std::path::{Path, PathBuf};

/// The film's frames when `FE_FILM_EVERY_MS` asks for a moving picture (node positions).
static MOVIE: std::sync::Mutex<Vec<Vec<Vec3>>> = std::sync::Mutex::new(Vec::new());

/// The rulebook's V9 stretch p99 bound after a 56 km/h wall.
const V9: f32 = 1.6;
/// A "long stretched" triangle: an edge three times its rest length.
const LONG: f32 = 3.0;

fn main() {
    if let Err(e) = run() {
        eprintln!("fe_bind_check: {e}");
        std::process::exit(1);
    }
}

struct Car {
    pc_path: String,
    desc: engine_softbody::desc::SoftVehicleDesc,
    vis: ShowcaseVisual,
    report: flexmesh::FlexReport,
}

fn load(dir: &Path) -> Result<Car, String> {
    let read = |f: &str| std::fs::read(dir.join(f)).map_err(|e| format!("{}: {e}", dir.join(f).display()));
    let list: Vec<String> = serde_json::from_slice(&read("files.json")?).map_err(|e| format!("files.json: {e}"))?;
    let mut refs = Vec::new();
    for f in list.iter().filter(|f| f.ends_with(".jbeam")) {
        refs.push((f.clone(), String::from_utf8(read(f)?).map_err(|e| e.to_string())?));
    }
    let pc_path = list.iter().find(|f| f.ends_with(".pc")).ok_or("no .pc")?.clone();
    let pc = String::from_utf8(read(&pc_path)?).map_err(|e| e.to_string())?;
    let glb_name = list.iter().find(|f| f.ends_with(".glb")).ok_or("no .glb: bind a visual first (fe_convert --visual)")?;
    let skin_name = list.iter().find(|f| f.ends_with(".rskin")).ok_or("no .rskin")?;
    let r: Vec<(&str, &str)> = refs.iter().map(|(a, b)| (a.as_str(), b.as_str())).collect();
    let desc = engine_softbody::jbeam::load_jbeam(&r, Some(&pc))?;
    let (probe, _) = ExplicitBeams::from_desc_jbeam_raycast(&desc, Vec3::ZERO, Vec3::ZERO, engine_softbody_authoring::vehicle_compare::settings())?;
    let flex = engine_softbody::jbeam::assembled_rows(&r, Some(&pc), "flexbodies")?;
    let g = glb::read(&read(glb_name)?)?;
    let meshes: Vec<_> = g.meshes.iter().map(|m| flexskin::glb_mesh(&g, m)).collect();
    let skin_bytes = read(skin_name)?;
    let skin = flexskin::SkinBytes::parse(&skin_bytes)?;
    let paint = glb::paint_of(&g).unwrap_or([0.5, 0.05, 0.04]);
    let (vis, report) = flexmesh::jbeam_visual_skin(&flex, &[], &desc, &probe, &meshes, &Default::default(), paint, Some(flexskin::SkinRef::Bytes(&skin)))?;
    Ok(Car { pc_path, desc, vis, report })
}

fn quantile(v: &mut [f32], f: f32) -> f32 {
    v.sort_by(f32::total_cmp);
    v.get(((v.len().max(1) - 1) as f32 * f) as usize).copied().unwrap_or(0.0)
}

/// Per vertex its piece's index.
fn piece_of(v: &ShowcaseVisual) -> Vec<usize> {
    let mut out = vec![usize::MAX; v.positions.len()];
    for (k, (_, first, count)) in v.pieces.iter().enumerate() {
        for i in *first..first + count {
            out[i as usize] = k;
        }
    }
    out
}

/// The rest checks: skinned rest against the mesh, entries off their part.
fn rest(car: &Car) -> serde_json::Value {
    let v = &car.vis;
    let nodes: Vec<Vec3> = v.node_rest.iter().map(|q| Vec3::from_array(*q)).collect();
    let (p, _) = deform(v, &nodes);
    let pieces = piece_of(v);
    let mut err: Vec<f32> = Vec::with_capacity(p.len());
    let (mut worst, mut at) = (0f32, String::new());
    let mut nan = 0usize;
    for (i, q) in p.iter().enumerate() {
        let e = q.distance(Vec3::from_array(v.positions[i]));
        let e = if e.is_finite() {
            e
        } else {
            nan += 1;
            if nan == 1 {
                println!("  not finite at rest: vertex {i} of {} ({:?})", v.pieces[pieces[i]].0, &v.wt_node[v.wt_start[i] as usize..v.wt_start[i + 1] as usize]);
            }
            f32::INFINITY
        };
        if e > worst {
            worst = e;
            at = v.pieces[pieces[i]].0.clone();
        }
        err.push(e);
    }
    let p99 = quantile(&mut err, 0.99);
    // Entries off the piece's JBeam part (its name before the ':').
    let mut off = 0usize;
    let mut unweighted = 0usize;
    for (k, (name, first, count)) in v.pieces.iter().enumerate() {
        let jpart = name.split(':').next().unwrap_or("");
        let own: std::collections::HashSet<u32> = car.desc.part(jpart).map(|x| x.nodes.iter().copied().collect()).unwrap_or_default();
        for i in *first..first + count {
            let (s, e) = (v.wt_start[i as usize] as usize, v.wt_start[i as usize + 1] as usize);
            if s == e {
                unweighted += 1;
            }
            for n in v.wt_node[s..e].iter().filter(|n| !own.contains(n)) {
                if off == 0 {
                    let d = &car.desc.nodes[*n as usize];
                    println!("  off its part: piece {name} vertex {i} on node {} ({} nodes in {jpart})", d.name, own.len());
                }
                off += 1;
            }
        }
        let _ = k;
    }
    println!(
        "REST {} vertices, {} triangles, {} pieces: skinned rest vs mesh max {:.4} mm ({at}), p99 {:.4} mm; unbound by the loader {}, unweighted {unweighted}, entries off their part {off}; missing {:?}; wheels skinned {}",
        v.positions.len(), v.indices.len() / 3, v.pieces.len(), worst * 1e3, p99 * 1e3, car.report.unbound, car.report.missing, car.report.wheels_skinned
    );
    json!({"vertices": v.positions.len(), "triangles": v.indices.len() / 3, "rest_max_m": worst, "rest_p99_m": p99, "rest_worst": at,
        "unbound": car.report.unbound, "unweighted": unweighted, "off_part": off, "missing": car.report.missing, "wheels_skinned": car.report.wheels_skinned})
}

/// Each triangle's stretch (longest edge over its rest length), and the summary.
fn stretch(v: &ShowcaseVisual, p: &[Vec3], label: &str) -> serde_json::Value {
    let pieces = piece_of(v);
    let rest = |i: u32| Vec3::from_array(v.positions[i as usize]);
    let mut all = Vec::new();
    let mut paint = Vec::new();
    let mut by_piece: std::collections::BTreeMap<String, (usize, f32)> = Default::default();
    let (mut worst, mut at, mut longest) = (0f32, String::new(), 0f32);
    for t in v.indices.chunks_exact(3) {
        let mut s = 0f32;
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            let l0 = rest(a).distance(rest(b));
            if l0 < 1e-4 {
                continue;
            }
            let l = p[a as usize].distance(p[b as usize]);
            s = s.max(l / l0);
            longest = longest.max(l);
        }
        if !s.is_finite() {
            continue;
        }
        let name = &v.pieces[pieces[t[0] as usize]].0;
        if s > worst {
            worst = s;
            at = name.clone();
        }
        if s > V9 {
            let e = by_piece.entry(name.clone()).or_default();
            e.0 += 1;
            e.1 = e.1.max(s);
        }
        all.push(s);
        if v.material[t[0] as usize] == mat::PAINT {
            paint.push(s);
        }
    }
    let n_v9 = all.iter().filter(|&&s| s > V9).count();
    let n_long = all.iter().filter(|&&s| s > LONG).count();
    let p_v9 = paint.iter().filter(|&&s| s > V9).count();
    let p_long = paint.iter().filter(|&&s| s > LONG).count();
    let (p50, p99) = (quantile(&mut all, 0.5), quantile(&mut all, 0.99));
    let (pp99, pmax) = (quantile(&mut paint, 0.99), quantile(&mut paint, 1.0));
    let mut top: Vec<(String, (usize, f32))> = by_piece.into_iter().collect();
    top.sort_by(|a, b| b.1 .0.cmp(&a.1 .0));
    top.truncate(8);
    println!(
        "STRETCH {label}: {} triangles: p50 {p50:.3}, p99 {p99:.3}, max {worst:.2} ({at}); past {V9}: {n_v9}, past {LONG}: {n_long}; paint p99 {pp99:.3} max {pmax:.2}, past {V9}: {p_v9}, past {LONG}: {p_long}; longest edge {longest:.3} m",
        all.len()
    );
    for (name, (n, s)) in &top {
        println!("  past {V9}: {name}: {n} triangles, worst {s:.2}");
    }
    json!({"label": label, "p50": p50, "p99": p99, "max": worst, "worst": at, "past_v9": n_v9, "past_long": n_long,
        "paint_p99": pp99, "paint_max": pmax, "paint_past_v9": p_v9, "paint_past_long": p_long, "longest_edge_m": longest,
        "pieces_past_v9": top.iter().map(|(n, (c, s))| json!({"piece": n, "triangles": c, "worst": s})).collect::<Vec<_>>()})
}

/// The deepest point of `p` inside any of the boxes (its distance to the nearest face; 0
/// outside them all).
fn depth_in(boxes: &[(Vec3, Vec3)], p: &[Vec3]) -> f32 {
    let mut d = 0f32;
    for q in p.iter().filter(|q| q.is_finite()) {
        for (c, h) in boxes {
            let r = (*q - *c).abs();
            if r.x < h.x && r.y < h.y && r.z < h.z {
                d = d.max((*h - r).min_element());
            }
        }
    }
    d
}

/// How far `q` is inside the boxes along the nearest face (negative: outside, the distance
/// to the nearest face's plane where only that axis is outside).
fn signed_depth(boxes: &[(Vec3, Vec3)], q: Vec3) -> f32 {
    boxes.iter().map(|(c, h)| (*h - (q - *c).abs()).min_element()).fold(f32::MIN, f32::max)
}

/// `--probe N`: for the N deepest pieces, their deepest vertex's skin: each entry's node, its
/// weight, where the node is at rest and now (and how deep in the wall), what the weights put
/// together (Σ A q) and what the frame's offset adds, and the piece's nearest nodes of any
/// part. This is how a paint vertex is carried past where its nodes go.
fn probe(car: &Car, boxes: &[(Vec3, Vec3)], now: &[Vec3], q: &[Vec3], n: usize) {
    let v = &car.vis;
    let rest: Vec<Vec3> = v.node_rest.iter().map(|r| Vec3::from_array(*r)).collect();
    let pieces = piece_of(v);
    let mut deep: std::collections::BTreeMap<usize, (f32, usize)> = Default::default();
    for (i, x) in q.iter().enumerate() {
        let d = signed_depth(boxes, *x);
        let e = deep.entry(pieces[i]).or_insert((f32::MIN, i));
        if d > e.0 {
            *e = (d, i);
        }
    }
    let mut by: Vec<(usize, (f32, usize))> = deep.into_iter().collect();
    by.sort_by(|a, b| b.1 .0.total_cmp(&a.1 .0));
    let name = |j: u32| car.desc.nodes.get(j as usize).map_or("?".to_string(), |d| d.name.clone());
    let f = |p: Vec3| format!("({:.3}, {:.3}, {:.3})", p.x, p.y, p.z);
    for (pc, (d, i)) in by.into_iter().take(n) {
        let (s, e) = (v.wt_start[i] as usize, v.wt_start[i + 1] as usize);
        let x0 = Vec3::from_array(v.positions[i]);
        println!("PROBE {} vertex {i}: {:.0} mm in the wall, rest {}, now {}", v.pieces[pc].0, d * 1e3, f(x0), f(q[i]));
        let (mut p0, mut p1, mut u0, mut u1) = (Vec3::ZERO, Vec3::ZERO, Vec3::ZERO, Vec3::ZERO);
        let mut amp = 0f32;
        let mut ents: Vec<(f32, u32)> = (s..e).map(|k| (v.wt_w[k][0], v.wt_node[k])).collect();
        for k in s..e {
            let j = v.wt_node[k] as usize;
            p0 += rest[j] * v.wt_w[k][0];
            p1 += now[j] * v.wt_w[k][0];
            u0 += rest[j] * v.wt_w[k][1];
            u1 += now[j] * v.wt_w[k][1];
            amp += v.wt_w[k][0].abs();
        }
        ents.sort_by(|a, b| b.0.abs().total_cmp(&a.0.abs()));
        let off = Vec3::from_array(v.wt_off[i]);
        let turn = u0.normalize().dot(u1.normalize()).clamp(-1.0, 1.0).acos().to_degrees();
        println!(
            "  {} entries, Σ|A| {amp:.2}; Σ A q at rest {} now {} (depth {:.0} mm); offset {:.0} mm, its frame turned {turn:.0}°",
            e - s, f(p0), f(p1), signed_depth(boxes, p1) * 1e3, off.length() * 1e3
        );
        for (a, j) in ents.iter().take(8) {
            let j = *j as usize;
            println!(
                "    {:<10} A {a:+.3}  rest {} now {} depth {:+.0} mm, {:.2} m from the vertex at rest",
                name(j as u32), f(rest[j]), f(now[j]), signed_depth(boxes, now[j]) * 1e3, rest[j].distance(x0)
            );
        }
        let mut near: Vec<(f32, usize)> = rest.iter().enumerate().map(|(j, p)| (p.distance(x0), j)).collect();
        near.sort_by(|a, b| a.0.total_cmp(&b.0));
        let line: Vec<String> = near.iter().take(4).map(|(dd, j)| format!("{} {:.2} m (depth now {:+.0} mm)", name(*j as u32), dd, signed_depth(boxes, now[*j]) * 1e3)).collect();
        println!("  nearest nodes of any part: {}", line.join(", "));
    }
}

/// The collision skin's own triangles' stretch (the physics the paint follows), the same
/// measure as [`stretch`].
fn skin_stretch(tris: &[[u32; 3]], rest: &[Vec3], now: &[Vec3], label: &str) -> serde_json::Value {
    let mut all: Vec<f32> = tris
        .iter()
        .map(|t| (0..3).map(|k| now[t[k] as usize].distance(now[t[(k + 1) % 3] as usize]) / rest[t[k] as usize].distance(rest[t[(k + 1) % 3] as usize]).max(1e-4)).fold(0.0, f32::max))
        .collect();
    let (n_v9, n_long) = (all.iter().filter(|&&s| s > V9).count(), all.iter().filter(|&&s| s > LONG).count());
    let (p99, max) = (quantile(&mut all, 0.99), quantile(&mut all, 1.0));
    println!("STRETCH {label}: {} triangles: p99 {p99:.3}, max {max:.2}; past {V9}: {n_v9}, past {LONG}: {n_long}", all.len());
    json!({"label": label, "p99": p99, "max": max, "past_v9": n_v9, "past_long": n_long})
}

/// S11 on the car (CPU reference, edge contact): its node positions at rest, 60 ms after
/// impact and at the end, and the wall's boxes.
fn crash(dir: &Path, car: &Car) -> Result<(Vec<(String, f32, Vec<Vec3>)>, Vec<(Vec3, Vec3)>, Vec<[u32; 3]>, serde_json::Value), String> {
    let abs = std::fs::canonicalize(dir).map_err(|e| e.to_string())?;
    let parent = abs.parent().ok_or("CAR_DIR has no parent")?;
    let folder = abs.file_name().and_then(|f| f.to_str()).ok_or("CAR_DIR name")?;
    std::env::set_var("RUBBLE_LOCAL_MODS", parent);
    let s = cr::get("S11").ok_or("no S11")?;
    let (f, base) = s.family().ok_or("S11 has no family")?;
    let v = f.parse_onto(base, &[("car".into(), format!("local:{folder}/{}", car.pc_path))])?;
    let s = s.with_values(&v)?;
    let templates = engine_softbody_authoring::crash_templates::templates_for(&s)?;
    let built = s.build(&templates, Jitter::run(0), Contact::Edge)?;
    if built.fleet[0].nodes.len() != car.vis.node_count as usize {
        return Err(format!("the crash's car has {} nodes, the visual {}", built.fleet[0].nodes.len(), car.vis.node_count));
    }
    let impact = built.layout.impact_s;
    let want = impact + 0.060;
    let mut frames: Vec<(String, f32, Vec<Vec3>)> = Vec::new();
    let mut best: Option<(f32, Vec<Vec3>)> = None;
    let mut last: Option<(f32, Vec<Vec3>)> = None;
    // `FE_FILM_EVERY_MS=N`: the film is a frame every N ms from 20 ms before impact to 200 ms
    // after it (a moving picture) instead of the three checked moments.
    let every = std::env::var("FE_FILM_EVERY_MS").ok().and_then(|v| v.parse::<f32>().ok()).map(|ms| ms * 1e-3);
    let mut next = impact - 0.020;
    let report = cr::run(&s, &templates, &built, 0, &mut CpuRunner::new(&built), &mut |x| {
        let p = x.pos[0].clone();
        if let Some(e) = every {
            if x.t >= next && x.t <= impact + 0.200 {
                MOVIE.lock().unwrap().push(p.clone());
                next += e;
            }
        }
        if x.t == 0.0 {
            frames.push(("rest".into(), 0.0, p.clone()));
        }
        if best.as_ref().is_none_or(|b| (b.0 - want).abs() > (x.t - want).abs()) {
            best = Some((x.t, p.clone()));
        }
        last = Some((x.t, p));
        if (x.t - want).abs() < 0.002 || x.t >= built.layout.impact_s + s.secs_after_impact - 0.002 {
            let mut parts: std::collections::BTreeMap<String, usize> = Default::default();
            for (j, b) in x.beams[0].iter().enumerate().filter(|(_, b)| b.broken) {
                let bm = &built.fleet[0].beams[j];
                let name = |i: u32| car.desc.nodes.get(i as usize).map_or("?".to_string(), |n| n.name.clone());
                *parts.entry(format!("{}-{}", name(bm.a), name(bm.b))).or_default() += 1;
            }
            println!("BROKEN at {:.3} s: {} beams {:?}", x.t, parts.len(), parts.keys().take(24).collect::<Vec<_>>());
        }
    })?;
    let (t60, p60) = best.ok_or("no samples")?;
    let (tend, pend) = last.ok_or("no samples")?;
    frames.push((format!("{:.0} ms after impact", (t60 - impact) * 1e3), t60, p60));
    frames.push((format!("end, {:.0} ms after impact", (tend - impact) * 1e3), tend, pend));
    let m = |k: &str| report.metrics.get(k).copied();
    let fails: Vec<String> = report.failures().iter().map(|r| r.name.clone()).collect();
    println!(
        "S11 on {folder}: impact at {impact:.3} s; crush peak {:?} m, residual {:?} m, COM restitution {:?}, energy created {:?} J; failing {fails:?}",
        m("car.crush_peak"), m("car.crush_residual"), m("car.com.restitution"), m("all.energy_gain_j")
    );
    let metrics = json!({"impact_s": impact, "failures": fails, "metrics": report.metrics});
    let tris = built.fleet[0].triangles.iter().map(|t| t.nodes).collect();
    Ok((frames, built.layout.boxes.clone(), tris, metrics))
}

/// A film for `render_film.py`: the visual's colours and triangles, one frame per entry.
fn film(out: &Path, v: &ShowcaseVisual, frames: &[Vec<Vec3>], boxes: &[(Vec3, Vec3)]) -> Result<(), String> {
    std::fs::create_dir_all(out).map_err(|e| e.to_string())?;
    let mut b: Vec<u8> = Vec::new();
    b.extend_from_slice(&(v.positions.len() as u32).to_le_bytes());
    b.extend_from_slice(&((v.indices.len() / 3) as u32).to_le_bytes());
    for c in &v.colors {
        for x in c {
            b.extend_from_slice(&x.to_le_bytes());
        }
    }
    for i in &v.indices {
        b.extend_from_slice(&i.to_le_bytes());
    }
    std::fs::write(out.join("mesh.bin"), b).map_err(|e| e.to_string())?;
    for (k, p) in frames.iter().enumerate() {
        let buf: Vec<u8> = p.iter().flat_map(|q| q.to_array()).flat_map(|x| if x.is_finite() { x } else { 0.0 }.to_le_bytes()).collect();
        std::fs::write(out.join(format!("frame_{k:04}.bin")), buf).map_err(|e| e.to_string())?;
    }
    let obstacles: Vec<serde_json::Value> = boxes.iter().map(|(c, h)| json!({"box": {"centre": c.to_array(), "half": h.to_array()}})).collect();
    let scene = json!({"scene": "wall", "design": "fe", "continuous": false, "dt": 0.0, "frames": frames.len(), "camera": "side", "obstacles": obstacles});
    std::fs::write(out.join("scene.json"), serde_json::to_string_pretty(&scene).unwrap()).map_err(|e| e.to_string())
}

fn run() -> Result<(), String> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let opt = |k: &str| a.iter().position(|x| x == k).and_then(|i| a.get(i + 1)).cloned();
    let dir = PathBuf::from(a.first().filter(|x| !x.starts_with("--")).ok_or("usage: fe_bind_check CAR_DIR [--crash] [--film DIR] [--json FILE]")?);
    let t0 = std::time::Instant::now();
    let car = load(&dir)?;
    println!("loaded {} in {:.1} s: {} flexbodies", dir.display(), t0.elapsed().as_secs_f32(), car.report.flexbodies);
    let mut out = json!({"rest": rest(&car)});
    if a.iter().any(|x| x == "--crash") || opt("--film").is_some() || opt("--skin-film").is_some() {
        let (frames, boxes, tris, metrics) = crash(&dir, &car)?;
        out["s11"] = metrics;
        let mut drawn = Vec::new();
        let mut st = Vec::new();
        for (label, t, p) in &frames {
            let (q, _) = deform(&car.vis, p);
            if label != "rest" {
                st.push(stretch(&car.vis, &q, &format!("{label} (t {t:.3} s)")));
                st.push(skin_stretch(&tris, &frames[0].2, p, &format!("collision skin, {label}")));
                let (dp, dn) = (depth_in(&boxes, &q), depth_in(&boxes, p));
                let pieces = piece_of(&car.vis);
                let mut deep: std::collections::BTreeMap<&str, (f32, usize)> = Default::default();
                for (i, x) in q.iter().enumerate() {
                    let d = depth_in(&boxes, std::slice::from_ref(x));
                    if d > 0.01 {
                        let e = deep.entry(car.vis.pieces[pieces[i]].0.as_str()).or_default();
                        if d > e.0 {
                            *e = (d, i);
                        }
                    }
                }
                // each piece's deepest vertex, and where it is at rest
                let at = |i: usize| car.vis.positions[i].map(|v| (v * 100.0).round() / 100.0);
                println!("DEPTH {label}: deepest paint vertex {:.1} mm into the wall, deepest node {:.1} mm; pieces past 10 mm: {:?}", dp * 1e3, dn * 1e3, deep.iter().map(|(k, (d, i))| format!("{k} {:.0} mm (rest {:?})", d * 1e3, at(*i))).collect::<Vec<_>>());
                // and in the JSON, deepest first: which piece leads the paint into the wall and
                // from where (the end nodes it needs)
                let mut by: Vec<(&&str, &(f32, usize))> = deep.iter().collect();
                by.sort_by(|x, y| y.1 .0.total_cmp(&x.1 .0));
                let pj: Vec<_> = by.iter().map(|(k, (d, i))| json!({"piece": k, "depth_m": d, "rest": at(*i)})).collect();
                st.push(json!({"label": format!("depth, {label}"), "paint_m": dp, "node_m": dn, "pieces": pj}));
                if let Some(n) = opt("--probe").and_then(|x| x.parse::<usize>().ok()) {
                    probe(&car, &boxes, p, &q, n);
                }
            }
            drawn.push(q);
        }
        out["stretch"] = json!(st);
        if let Some(f) = opt("--skin-film") {
            // The collision skin itself (the solver's triangles on its nodes), grey, for a look
            // at what the paint follows.
            let sk = ShowcaseVisual {
                positions: frames[0].2.iter().map(|p| p.to_array()).collect(),
                colors: vec![[0.6, 0.6, 0.6]; frames[0].2.len()],
                indices: tris.iter().flatten().copied().collect(),
                ..Default::default()
            };
            film(Path::new(&f), &sk, &frames.iter().map(|x| x.2.clone()).collect::<Vec<_>>(), &boxes)?;
        }
        if let Some(f) = opt("--film") {
            let movie: Vec<Vec<Vec3>> = MOVIE.lock().unwrap().iter().map(|p| deform(&car.vis, p).0).collect();
            film(Path::new(&f), &car.vis, if movie.is_empty() { &drawn } else { &movie }, &boxes)?;
            println!("film: {f} ({} frames: {:?})", drawn.len(), frames.iter().map(|f| f.0.clone()).collect::<Vec<_>>());
        }
    }
    if let Some(f) = opt("--json") {
        std::fs::write(&f, serde_json::to_string_pretty(&out).unwrap()).map_err(|e| format!("{f}: {e}"))?;
    }
    println!("done in {:.1} s", t0.elapsed().as_secs_f32());
    Ok(())
}
