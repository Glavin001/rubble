//! A converted car's bound visual mesh (`fe_convert --visual`, `fe_import::bind`) checked as
//! the loader draws it: the folder read from disk as the lab page reads it (its `.jbeam`
//! parts, `.pc`, `.glb` and `.rskin`), the visual built by `flexmesh::jbeam_visual_skin`
//! and skinned by `authoring::skin::deform` (the renderer's `weightedVertex()`).
//!
//! ```bash
//! cargo run --release -p engine-softbody-lab --example fe_bind_check -- CAR_DIR [--crash] [--film DIR] [--json FILE]
//! ```
//! For moving footage and a synchronized node-beam recording, e.g. from engine/:
//! ```bash
//! RUBBLE_SERIES_BAR=1 FE_FILM_SCENARIO=S01 FE_FILM_SET=speed=64 \
//! target/release/examples/fe_bind_check out/midsize/rig --continuous \
//!     --every-ms 4 --start-ms -100 --end-ms 400 --film out/film --json out/film/report.json
//! ```
//! `--run 0..7` selects a standard speed, lateral and yaw variation (default 0).
//! `--scenario S13` selects the scenario (or `FE_FILM_SCENARIO`, default S11).
//! `--continuous` selects continuous contact and reports the contact energy ledger.
//! `--every-ms` is a positive multiple of the 4 ms recorder interval. Start/end are
//! inclusive, relative to nominal impact (default −20 to +200 ms). `--film` keeps the
//! actual barrier boxes. `--skin-film DIR` writes the same moments on the collision skin.
//! Dense films add `nodes.bin` (frame-major little-endian f32 XYZ) and `beam_flags.bin`
//! (frame-major u8 per solver record, 1 broken or 2 bent). The frame stride is
//! `scene.beams.length`. Draw and count only entries with `beam_is_length[i]` set, since
//! aerodynamic and pressure records share the solver's array. `scene.json` carries topology, sampled
//! damage times and the authoritative timestamps (`times_ms` relative to impact, `times_s`
//! from the start). `wheel_spin_rad_s` is the sampled angular velocity in drive order.
//! The report's scenario key follows the preset (`s01`, `s11`, etc.). It includes the resolved
//! parameters and full-run metrics even for a shorter film window. Moving films also include
//! the standard crash time histories (`series`), synchronized by `series.t_ms`.
//! The default three stills preserve all panes for geometry inspection. In a moving
//! film, broken tempered panes drop out and broken laminated panes stay attached.
//! The film holds a pane's first damage trigger for the rest of the recording, even
//! if later strain falls back under the threshold. This is a diagnostic playback rule.
//! The live renderer recomputes damage every update. Neither rule changes the solver.
//!
//! `CAR_DIR` is `fe_convert --out`'s folder (its `files.json`). Prints:
//! - **rest**: the skinned mesh on the rest nodes against the `.glb` (worst vertex, p99);
//!   vertices the loader left unbound; entries on a node outside the piece's own JBeam part;
//! - with `--crash`: S11 (56.3 km/h, full rigid wall, CPU reference, edge contact) on the car
//!   (`local:<CAR_DIR's name>/<pc>`, `RUBBLE_LOCAL_MODS` set to CAR_DIR's parent), and at
//!   60 ms after impact and at the end each triangle's stretch (its longest edge over that
//!   edge at rest): p50, p99, max, how many past [`V9`] and [`LONG`], the worst pieces;
//! - depth into the wall at 60 ms and the end, by class of piece: `panels` (painted panels and
//!   trim: deforming meshes, the paint limit is judged on these; the JSON's `paint_m`),
//!   `glass`, `frames` (one frame for the piece: lamps, a lump's or a hub's meshes) and
//!   `wheels` (tyres, rims, brakes on their hub's frame: Rubble's raycast wheels have no wall
//!   contact, so a tyre reaching the wall plane is the wheel model's substitution, not a pass);
//!   classes from the folder's `bind_report.json` and the visual's `visual.json`
//!   (`--visual DIR`, default `CAR_DIR/../visual`);
//! - `FRAMES`: one-frame pieces (not wheels') reaching past [`FRAME_FAR`] from their nodes,
//!   with their FE parts (a grouping fault where a panel rides a hub's four nodes);
//! - `--film DIR`: the rest, 60 ms and end frames as `tools/vehicle-gen/render_film.py`
//!   reads a film (`mesh.bin`, `frame_000k.bin`, `scene.json`), for native stills:
//!   `Blender -b --python engine/tools/vehicle-gen/render_film.py -- DIR DIR/film.mp4 --stills DIR/stills`;
//!   `--film-front DIR` the same from the car's front-left three-quarter, the wall drawn as
//!   its footprint (the side camera sits behind the wall's edge and the wall hides the front).
use engine_softbody::crash_reference::{self as cr, Contact, CpuRunner, Jitter};
use engine_softbody::explicit_beams::ExplicitBeams;
use engine_softbody_authoring::authoring::skin::{self, deform, mat, ShowcaseVisual};
use engine_softbody_authoring::{flexmesh, flexskin, glb};
use glam::{Quat, Vec3};
use serde_json::json;
use std::path::{Path, PathBuf};

#[path = "fe_bind_check/record.rs"]
mod record;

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

pub struct Car {
    pc_path: String,
    desc: engine_softbody::desc::SoftVehicleDesc,
    vis: ShowcaseVisual,
    report: flexmesh::FlexReport,
    /// Per piece (the visual's order) what it is, for the depth rows.
    class: Vec<Class>,
    /// Per piece: its mesh's FE parts (`visual.json`'s `fe_parts`, when found), its binding's
    /// method and its largest offset off its nodes (`bind_report.json`).
    fe_parts: Vec<Vec<serde_json::Value>>,
    method: Vec<String>,
    lead: Vec<f64>,
}

/// What a piece is, for the depth rows: the paint limit is judged on `Panel` alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    /// A deforming mesh (sheet or volume: painted panels, trim, interior, underbody).
    Panel,
    /// A pane (the glass bound).
    Glass,
    /// One frame for the piece, not a wheel's (lamps, a lump's or a hub's meshes).
    Frame,
    /// A wheel's tyre, rim or brake: one frame on its hub (Rubble's raycast wheel has no wall
    /// contact, so these reach the wall plane by the wheel model, not the binding).
    Wheel,
}

impl Class {
    pub const ALL: [Class; 4] = [Class::Panel, Class::Glass, Class::Frame, Class::Wheel];
    pub fn name(self) -> &'static str {
        match self {
            Class::Panel => "panels",
            Class::Glass => "glass",
            Class::Frame => "frames",
            Class::Wheel => "wheels",
        }
    }
}

type Classes = (Vec<Class>, Vec<Vec<serde_json::Value>>, Vec<String>, Vec<f64>);

/// Each piece's class from the folder's `bind_report.json` (the binding's method) and the
/// visual's `visual.json` (its look: `visual` if given, else `CAR_DIR/../visual`), by the
/// piece's mesh (its name after the `:`). Without them: wheels by name (`tyre`, `rim`,
/// `brake`), the rest panels.
fn classify(dir: &Path, visual: Option<&Path>, vis: &ShowcaseVisual) -> Classes {
    let read = |p: PathBuf| std::fs::read(&p).ok().and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok());
    let br = read(dir.join("bind_report.json"));
    let vj = read(visual.map(Path::to_path_buf).unwrap_or_else(|| dir.join("../visual")).join("visual.json"));
    let find = |v: &Option<serde_json::Value>, mesh: &str| v.as_ref().and_then(|v| v["meshes"].as_array()).and_then(|ms| ms.iter().find(|m| m["mesh"] == mesh || m["name"] == mesh)).cloned();
    let mut out: Classes = Default::default();
    for (name, _, _) in &vis.pieces {
        let mesh = name.split_once(':').map_or(name.as_str(), |x| x.1);
        let b = find(&br, mesh);
        let m = find(&vj, mesh);
        let look = m.as_ref().and_then(|m| m["look"].as_str()).unwrap_or("").to_string();
        let method = b.as_ref().and_then(|b| b["method"].as_str()).unwrap_or("").to_string();
        let wheel = matches!(look.as_str(), "tyre" | "rim" | "brake") || (look.is_empty() && ["tyre", "rim", "brake"].iter().any(|w| mesh.starts_with(w)));
        let class = if wheel {
            Class::Wheel
        } else if method == "rigid" || method == "frame" {
            Class::Frame
        } else if method == "glass" || look == "glass" {
            Class::Glass
        } else {
            Class::Panel
        };
        out.0.push(class);
        out.1.push(m.as_ref().and_then(|m| m["fe_parts"].as_array().cloned()).unwrap_or_default());
        out.2.push(method);
        out.3.push(b.as_ref().and_then(|b| b["lead_max_m"].as_f64()).unwrap_or(0.0));
    }
    out
}

pub fn load(dir: &Path, visual: Option<&Path>) -> Result<Car, String> {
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
    let (class, fe_parts, method, lead) = classify(dir, visual, &vis);
    Ok(Car { pc_path, desc, vis, report, class, fe_parts, method, lead })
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

/// The same box, yaw and frame used by the physical obstacle.
struct Barrier {
    centre: Vec3,
    half: Vec3,
    yaw: f32,
    world_to_local: Quat,
}

impl Barrier {
    fn new(centre: Vec3, half: Vec3, yaw: f32) -> Self {
        Self { centre, half, yaw, world_to_local: Quat::from_rotation_y(-yaw) }
    }

    fn signed_depth(&self, world: Vec3) -> f32 {
        let local = self.world_to_local * (world - self.centre);
        (self.half - local.abs()).min_element()
    }
}

/// The deepest point of `p` inside any of the boxes (its distance to the nearest face; 0
/// outside them all).
fn depth_in(boxes: &[Barrier], p: &[Vec3]) -> f32 {
    p.iter().filter(|q| q.is_finite()).map(|&q| signed_depth(boxes, q)).fold(0., f32::max)
}

/// How deep the skinned mesh `q` and the nodes `p` are in the wall, by class ([`Class`]): the
/// deepest vertex of each class and its piece, the deepest node, and every piece past 10 mm.
/// `paint_m` is the panels' (the paint limit is judged on painted panels and trim); the wheels'
/// pieces ride their hub's frame and the raycast wheel has no wall contact (a substitution of
/// the wheel model, not a pass), the frames' their part's one frame.
fn depth_rows(car: &Car, boxes: &[Barrier], p: &[Vec3], q: &[Vec3], label: &str) -> serde_json::Value {
    let dn = depth_in(boxes, p);
    let pieces = piece_of(&car.vis);
    let ci = |c: Class| Class::ALL.iter().position(|&x| x == c).unwrap();
    let mut per: Vec<(f32, usize)> = vec![(0.0, usize::MAX); Class::ALL.len()];
    let mut deep: std::collections::BTreeMap<usize, (f32, usize)> = Default::default();
    for (i, x) in q.iter().enumerate() {
        let d = depth_in(boxes, std::slice::from_ref(x));
        let k = pieces[i];
        let c = ci(car.class[k]);
        if d > per[c].0 {
            per[c] = (d, i);
        }
        if d > 0.01 {
            let e = deep.entry(k).or_default();
            if d > e.0 {
                *e = (d, i);
            }
        }
    }
    let at = |i: usize| car.vis.positions[i].map(|v| (v * 100.0).round() / 100.0);
    let pname = |i: usize| if i == usize::MAX { "-".to_string() } else { car.vis.pieces[pieces[i]].0.clone() };
    let rows: Vec<String> = Class::ALL.iter().enumerate().map(|(c, k)| format!("{} {:.1} mm ({})", k.name(), per[c].0 * 1e3, pname(per[c].1))).collect();
    let mut by: Vec<(usize, (f32, usize))> = deep.into_iter().collect();
    by.sort_by(|x, y| y.1 .0.total_cmp(&x.1 .0));
    println!(
        "DEPTH {label}: {}; deepest node {:.1} mm; pieces past 10 mm: {:?}",
        rows.join(", "),
        dn * 1e3,
        by.iter().map(|(k, (d, i))| format!("{} [{}] {:.0} mm (rest {:?})", car.vis.pieces[*k].0, car.class[*k].name(), d * 1e3, at(*i))).collect::<Vec<_>>()
    );
    let pj: Vec<_> = by.iter().map(|(k, (d, i))| json!({"piece": car.vis.pieces[*k].0, "class": car.class[*k].name(), "depth_m": d, "rest": at(*i), "fe_parts": car.fe_parts[*k]})).collect();
    let mut o = json!({"label": format!("depth, {label}"), "paint_m": per[ci(Class::Panel)].0, "node_m": dn, "all_m": per.iter().map(|x| x.0).fold(0.0, f32::max), "pieces": pj});
    for (c, k) in Class::ALL.iter().enumerate() {
        o[format!("{}_m", k.name())] = json!(per[c].0);
        o[format!("{}_piece", k.name())] = json!(pname(per[c].1));
    }
    o
}

/// The one-frame pieces (not wheels') whose vertices reach far past the nodes their frame
/// rides (the farthest vertex's distance to the nearest of its own nodes, at rest): a lamp is
/// a few centimetres off its nodes; a panel grouped with a hub's four nodes is a grouping
/// fault of the structure (its FE parts belong to a part with nodes under them).
fn frame_reach(car: &Car) -> serde_json::Value {
    let v = &car.vis;
    let rest: Vec<Vec3> = v.node_rest.iter().map(|q| Vec3::from_array(*q)).collect();
    let mut out = Vec::new();
    for (k, (name, first, count)) in v.pieces.iter().enumerate().filter(|(k, _)| car.class[*k] == Class::Frame) {
        let mut reach = 0f32;
        for i in *first as usize..(first + count) as usize {
            let x = Vec3::from_array(v.positions[i]);
            let near = v.wt_node[v.wt_start[i] as usize..v.wt_start[i + 1] as usize].iter().map(|&j| rest[j as usize].distance(x)).fold(f32::MAX, f32::min);
            reach = reach.max(near);
        }
        out.push((reach, k, name.clone()));
    }
    out.sort_by(|a, b| b.0.total_cmp(&a.0));
    let far: Vec<_> = out.iter().filter(|x| x.0 > FRAME_FAR).collect();
    println!("FRAMES {} one-frame pieces (not wheels'); reaching past {FRAME_FAR} m from their nodes: {}", out.len(), far.len());
    for (r, k, n) in &far {
        println!("  {n}: {:.2} m ({}; FE parts {})", r, car.method[*k], car.fe_parts[*k].iter().map(|v| v.to_string()).collect::<Vec<_>>().join(" "));
    }
    json!(out.iter().map(|(r, k, n)| json!({"piece": n, "reach_m": r, "method": car.method[*k], "lead_m": car.lead[*k], "fe_parts": car.fe_parts[*k]})).collect::<Vec<_>>())
}

/// A one-frame piece reaching past this from its nodes is listed (m).
const FRAME_FAR: f32 = 0.30;

/// How far `q` is inside the boxes along the nearest face (negative: outside, the distance
/// to the nearest face's plane where only that axis is outside).
fn signed_depth(boxes: &[Barrier], q: Vec3) -> f32 {
    boxes.iter().map(|b| b.signed_depth(q)).fold(f32::MIN, f32::max)
}

/// `--probe N`: for the N deepest pieces, their deepest vertex's skin: each entry's node, its
/// weight, where the node is at rest and now (and how deep in the wall), what the weights put
/// together (Σ A q) and what the frame's offset adds, and the piece's nearest nodes of any
/// part. This is how a paint vertex is carried past where its nodes go.
fn probe(car: &Car, boxes: &[Barrier], now: &[Vec3], q: &[Vec3], n: usize) {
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
    let mut picks: Vec<(usize, f32, usize)> = by.into_iter().take(n).map(|(pc, (d, i))| (pc, d, i)).collect();
    // FE_PROBE_AT="x,y,z;x,y,z": also the vertex nearest each rest point (a place to compare
    // between two cars, deep in the wall or not).
    if let Ok(at) = std::env::var("FE_PROBE_AT") {
        for t in at.split(';') {
            let c: Vec<f32> = t.split(',').filter_map(|x| x.trim().parse().ok()).collect();
            if c.len() != 3 {
                continue;
            }
            let x = Vec3::new(c[0], c[1], c[2]);
            let i = (0..q.len()).min_by(|&a, &b| Vec3::from_array(v.positions[a]).distance(x).total_cmp(&Vec3::from_array(v.positions[b]).distance(x))).unwrap_or(0);
            picks.push((pieces[i], signed_depth(boxes, q[i]), i));
        }
    }
    let name = |j: u32| car.desc.nodes.get(j as usize).map_or("?".to_string(), |d| d.name.clone());
    let f = |p: Vec3| format!("({:.3}, {:.3}, {:.3})", p.x, p.y, p.z);
    for (pc, d, i) in picks {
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

struct Crash {
    frames: Vec<(String, f32, Vec<Vec3>)>,
    boxes: Vec<Barrier>,
    tris: Vec<[u32; 3]>,
    metrics: serde_json::Value,
    movie: record::Movie,
    id: String,
}

/// Run the CPU reference once. Keep the three checked moments plus any requested movie.
/// Backend injection keeps GPU dependencies out of the CPU authoring tools.
pub type Backend = fn(&cr::Built) -> Result<(Box<dyn cr::Runner>, serde_json::Value), String>;

fn crash(backend: Backend, dir: &Path, car: &Car, id: &str, contact: Contact, run: usize, window: Option<record::Window>) -> Result<Crash, String> {
    let abs = std::fs::canonicalize(dir).map_err(|e| e.to_string())?;
    let parent = abs.parent().ok_or("CAR_DIR has no parent")?;
    let folder = abs.file_name().and_then(|f| f.to_str()).ok_or("CAR_DIR name")?;
    std::env::set_var("RUBBLE_LOCAL_MODS", parent);
    // `FE_FILM_SCENARIO=S01` (or any scenario of one car against fixed boxes): that crash in
    // place of S11, for a film of it.
    let s = cr::get(id).ok_or_else(|| format!("no scenario {id}"))?;
    let (f, base) = s.family().ok_or_else(|| format!("{id} has no family"))?;
    // `FE_FILM_SET=speed=80,overlap=0.4`: the scenario's own parameters (crash_ref's --set).
    let mut set = vec![("car".to_string(), format!("local:{folder}/{}", car.pc_path))];
    if let Ok(more) = std::env::var("FE_FILM_SET") {
        for pair in more.split(',').filter(|kv| !kv.is_empty()) {
            let (k, v) = pair.split_once('=').ok_or_else(|| format!("FE_FILM_SET: expected key=value, got {pair}"))?;
            if k == "car" {
                return Err("FE_FILM_SET: the car must come from CAR_DIR".into());
            }
            set.push((k.to_owned(), v.to_owned()));
        }
    }
    let v = f.parse_onto(base, &set)?;
    let s = s.with_values(&v)?;
    let templates = engine_softbody_authoring::crash_templates::templates_for(&s)?;
    let built = s.build(&templates, Jitter::run(run), contact)?;
    if built.fleet.len() != 1 {
        return Err("film requires a one-car scenario".into());
    }
    let mut movie = record::Movie::new(window, &built);
    if built.fleet[0].nodes.len() != car.vis.node_count as usize {
        return Err(format!("the crash's car has {} nodes, the visual {}", built.fleet[0].nodes.len(), car.vis.node_count));
    }
    let impact = built.layout.impact_s;
    let want = impact + 0.060;
    let mut frames: Vec<(String, f32, Vec<Vec3>)> = Vec::new();
    let mut best: Option<(f32, Vec<Vec3>)> = None;
    let mut last: Option<(f32, Vec<Vec3>)> = None;
    // the damage units (deform groups: panes, lamps) as the loader judges them, when the
    // crash's solver has the probe's beams
    let same_beams = built.fleet[0].beams.len() == car.vis.beam_rest0.len();
    let mut first: Vec<Option<(f32, String)>> = vec![None; car.vis.units.len()];
    let (mut runner, mut provenance) = backend(&built)?;
    let report = cr::run(&s, &templates, &built, run, runner.as_mut(), &mut |x| {
        let p = x.pos[0].clone();
        let units = same_beams.then(|| {
            let bs: Vec<skin::BeamState> = x.beams[0].iter().map(|b| skin::BeamState { broken: b.broken, rest: b.rest }).collect();
            record::film_units(&car.vis, &bs, &first)
        });
        if let Some(u) = &units {
            for (k, st) in u.iter().enumerate() {
                if st.broken && first[k].is_none() {
                    // the beam that broke it: broken, else the most yielded
                    let u = &car.vis.units[k];
                    let yielded = |j: u32| (x.beams[0][j as usize].rest - car.vis.beam_rest0[j as usize]).abs() / car.vis.beam_rest0[j as usize].abs().max(1e-6);
                    let j = u.beams.iter().copied().max_by(|&a, &b| (x.beams[0][a as usize].broken, yielded(a)).partial_cmp(&(x.beams[0][b as usize].broken, yielded(b))).unwrap()).unwrap_or(0);
                    let bm = &built.fleet[0].beams[j as usize];
                    let name = |i: u32| car.desc.nodes.get(i as usize).map_or("?".to_string(), |n| n.name.clone());
                    let how = if x.beams[0][j as usize].broken { "broken".to_string() } else { format!("yielded {:.1} %", 100.0 * yielded(j)) };
                    first[k] = Some((x.t, format!("{}-{} {how}", name(bm.a), name(bm.b))));
                }
            }
        }
        // `FE_TRACE_NODES=i,j,...` (off): those nodes' positions every 4 ms from 20 ms before
        // impact to 200 ms after it, one `TRACE` line each
        if let Ok(ids) = std::env::var("FE_TRACE_NODES") {
            let k = ((x.t - impact) * 1e3).round();
            if (-20.0..=200.0).contains(&k) && k as i32 % 4 == 0 && ((x.t - impact) * 1e3 - k).abs() < 0.26 {
                for i in ids.split(',').filter_map(|s| s.parse::<usize>().ok()) {
                    let q = p[i];
                    println!("TRACE {k:.0} {i} {:.4} {:.4} {:.4}", q.x, q.y, q.z);
                }
            }
        }
        movie.sample(x, &built, units);
        if x.t == 0.0 {
            frames.push(("rest".into(), 0.0, p.clone()));
        }
        if best.as_ref().is_none_or(|b| (b.0 - want).abs() > (x.t - want).abs()) {
            best = Some((x.t, p.clone()));
        }
        last = Some((x.t, p));
        if (x.t - want).abs() < 0.002 || x.t >= built.layout.impact_s + s.secs_after_impact - 0.002 {
            let mut parts: std::collections::BTreeMap<String, usize> = Default::default();
            for (j, _) in x.beams[0].iter().enumerate().filter(|(_, b)| b.broken) {
                let bm = &built.fleet[0].beams[j];
                let name = |i: u32| car.desc.nodes.get(i as usize).map_or("?".to_string(), |n| n.name.clone());
                *parts.entry(format!("{}-{}", name(bm.a), name(bm.b))).or_default() += 1;
            }
            println!("BROKEN at {:.3} s: {} beams {:?}", x.t, parts.len(), parts.keys().take(24).collect::<Vec<_>>());
        }
    })?;
    if !same_beams {
        println!("UNITS: the crash's car has {} beams, the visual's {}: damage units not judged", built.fleet[0].beams.len(), car.vis.beam_rest0.len());
    }
    let mut damage = Vec::new();
    for (k, u) in car.vis.units.iter().enumerate() {
        let kind = ["tempered", "laminated", "lamp", "mirror"].get(u.kind as usize).unwrap_or(&"?");
        damage.push(json!({"name": u.name, "kind": kind, "judged": same_beams,
            "broken_ms": first[k].as_ref().map(|(t, _)| record::ms(t - impact)),
            "cause": first[k].as_ref().map(|(_, by)| by)}));
        match &first[k] {
            Some((t, by)) => println!("UNIT {} ({kind}, {} beams, trigger {}): broken at {:.1} ms after impact ({by})", u.name, u.beams.len(), u.strain, (t - impact) * 1e3),
            None => println!("UNIT {} ({kind}, {} beams, trigger {}): intact", u.name, u.beams.len(), u.strain),
        }
    }
    let (t60, p60) = best.ok_or("no samples")?;
    let (tend, pend) = last.ok_or("no samples")?;
    frames.push((format!("{:.0} ms after impact", (t60 - impact) * 1e3), t60, p60));
    frames.push((format!("end, {:.0} ms after impact", (tend - impact) * 1e3), tend, pend));
    let m = |k: &str| report.metrics.get(k).copied();
    let fails: Vec<String> = report.failures().iter().map(|r| r.name.clone()).collect();
    let (axis, peak, residual) = if id == "S13" {
        ("left side crush", m("car.side_crush_left_peak"), m("car.side_crush_left_residual"))
    } else {
        ("length loss", m("car.crush_peak"), m("car.crush_residual"))
    };
    println!(
        "{id} on {folder}: impact at {impact:.3} s; {axis} peak {peak:?} m, residual {residual:?} m, COM restitution {:?}, energy rise {:?} J at the 4 ms samples (check each step with energy_probe --match-recorder); failing {fails:?}",
        m("car.com.restitution"), m("all.energy_gain_j")
    );
    println!("contact {}: removed {:?} J, continuous engaged {:?}", contact.name(), m("all.contact_removed_j"), m("all.continuous_engaged"));
    let sim = &built.fleet[0];
    let design = Path::new(&car.pc_path).file_stem().and_then(|s| s.to_str()).unwrap_or(folder);
    provenance.as_object_mut().ok_or("expected executor metadata")?.extend(json!({
        "run": report.run, "design": design, "contact": contact,
        "dt_s": record::ms(cr::DT)/1000., "sample_ms": record::ms(cr::DT * cr::SAMPLE_STEPS as f32),
        "series_bar": sim.series_bar, "self_collision_nodes": sim.candidates.len(),
        "surface_contact": sim.surface_contact, "edge_contact": sim.edge_contact,
        "static_guard": sim.static_guard, "weighted_split": sim.weighted_split,
        "budgeted_shift": sim.budgeted_shift,
    }).as_object().unwrap().clone());
    let mut metrics = json!({
        "scenario": s.id, "speed_kmh": v.get("speed"), "design": design, "parameters": v, "provenance": provenance,
        "impact_s": record::ms(impact)/1000., "contact": report.contact, "units": damage,
        "continuous": m("all.continuous_engaged") == Some(1.0),
    });
    movie.finish(&built, metrics.clone(), &frames)?;
    movie.members(&built, &car.desc);
    metrics["failures"] = json!(fails);
    metrics["metrics"] = json!(report.metrics);
    metrics["notes"] = json!(report.notes());
    if !movie.frames.is_empty() {
        metrics["series"] = json!(report.series);
    }
    let tris = built.fleet[0].triangles.iter().map(|t| t.nodes).collect();
    let boxes = built.layout.boxes.iter().enumerate().map(|(i, &(c, h))| Barrier::new(c, h, built.layout.yaw_of(i))).collect();
    Ok(Crash { frames, boxes, tris, metrics, movie, id: s.id })
}

/// A film for `render_film.py`: the visual's colours and triangles, one frame per entry.
///
/// `front`: from the car's front-left three-quarter (`render_film.py`'s camera for a `pole`
/// scene, 6 m ahead and 6 m to the left of the car's start, which would be behind the wall), the
/// wall drawn as a 2 cm slab on the ground over its footprint, so its face is marked and the
/// car's front is seen against it.
fn film(out: &Path, v: &ShowcaseVisual, stills: &[Vec<Vec3>], crash: &Crash, front: bool, collision: bool) -> Result<(), String> {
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
    // Skin one sample at a time. Only the three checked stills need to stay resident.
    let n = if crash.movie.frames.is_empty() { stills.len() } else { crash.movie.frames.len() };
    for k in 0..n {
        let drawn;
        let p = match crash.movie.frames.get(k) {
            None => &stills[k],
            Some(frame) if collision => &frame.pos,
            Some(frame) => {
                drawn = skin::deform_beams(v, &frame.pos, frame.units.as_deref(), Some(&frame.beams)).0;
                &drawn
            }
        };
        // The page drops shattered tempered glass. Collapse its NaN vertices to degenerate triangles.
        let buf: Vec<u8> = p.iter().flat_map(|q| q.to_array()).flat_map(|x| if x.is_finite() { x } else { 0.0 }.to_le_bytes()).collect();
        std::fs::write(out.join(format!("frame_{k:04}.bin")), buf).map_err(|e| e.to_string())?;
    }
    crash.movie.write_physics(out)?;
    let obstacles: Vec<serde_json::Value> = crash.boxes
        .iter()
        .map(|b| {
            let (mut c, mut h) = (b.centre, b.half);
            if front && h.x.max(h.z) > 0.3 {
                c.y = 0.01;
                h.y = 0.01;
            }
            json!({"box": {"centre": c.to_array(), "half": h.to_array(), "yaw_rad": b.yaw}})
        })
        .collect();
    let sc = if front || crash.id == "S13" { "pole" } else { "wall" };
    let note = if front && crash.id != "S13" { "wall drawn as its footprint, 2 cm tall" } else { "" };
    let mut scene = json!({"scene": sc, "note": note, "frames": n, "camera": "side", "obstacles": obstacles, "pieces": v.pieces});
    scene.as_object_mut().unwrap().extend(crash.movie.metadata.as_object().unwrap().clone());
    std::fs::write(out.join("scene.json"), serde_json::to_string_pretty(&scene).unwrap()).map_err(|e| e.to_string())
}

fn run() -> Result<(), String> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    check(&a).map(|_| ())
}

/// The whole check on the arguments as the command line gives them (`CAR_DIR [--crash] ...`):
/// what `--json` writes.
pub fn check(a: &[String]) -> Result<serde_json::Value, String> {
    check_with(a, |built| Ok((Box::new(CpuRunner::new(built)), json!({"executor": "cpu-reference"}))))
}

pub fn check_with(a: &[String], backend: Backend) -> Result<serde_json::Value, String> {
    let opt = |k: &str| a.iter().position(|x| x == k).and_then(|i| a.get(i + 1)).cloned();
    let dir = PathBuf::from(a.first().filter(|x| !x.starts_with("--")).ok_or("usage: fe_bind_check CAR_DIR [--crash] [--film DIR] [--film-front DIR] [--visual DIR] [--json FILE]")?);
    let t0 = std::time::Instant::now();
    let car = load(&dir, opt("--visual").as_deref().map(Path::new))?;
    println!("loaded {} in {:.1} s: {} flexbodies", dir.display(), t0.elapsed().as_secs_f32(), car.report.flexbodies);
    let mut out = json!({"rest": rest(&car), "frames": frame_reach(&car)});
    if a.iter().any(|x| x == "--crash") || opt("--film").is_some() || opt("--film-front").is_some() || opt("--skin-film").is_some() {
        let contact = if a.iter().any(|x| x == "--continuous") { Contact::Continuous } else { Contact::Edge };
        let id = opt("--scenario").or_else(|| std::env::var("FE_FILM_SCENARIO").ok()).unwrap_or_else(|| "S11".into());
        let run = match a.iter().position(|v| v == "--run") {
            Some(i) => a.get(i + 1).and_then(|v| v.parse::<usize>().ok()).filter(|&k| k < 8)
                .ok_or("--run needs a jitter index from 0 through 7")?,
            None => 0,
        };
        let crash = crash(backend, &dir, &car, &id, contact, run, record::Window::parse(a)?)?;
        let Crash { frames, boxes, tris, .. } = &crash;
        let mut drawn = Vec::new();
        let mut st = Vec::new();
        for (label, t, p) in frames {
            let (q, _) = deform(&car.vis, p);
            if label != "rest" {
                st.push(stretch(&car.vis, &q, &format!("{label} (t {t:.3} s)")));
                st.push(skin_stretch(tris, &frames[0].2, p, &format!("collision skin, {label}")));
                st.push(depth_rows(&car, boxes, p, &q, label));
                if let Some(n) = opt("--probe").and_then(|x| x.parse::<usize>().ok()) {
                    probe(&car, boxes, p, &q, n);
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
            film(Path::new(&f), &sk, &frames.iter().map(|x| x.2.clone()).collect::<Vec<_>>(), &crash, false, true)?;
        }
        for (flag, front) in [("--film", false), ("--film-front", true)] {
            if let Some(f) = opt(flag) {
                film(Path::new(&f), &car.vis, &drawn, &crash, front, false)?;
                let n = if crash.movie.frames.is_empty() { drawn.len() } else { crash.movie.frames.len() };
                println!("film: {f} ({n} frames{})", if front { ", front-left three-quarter" } else { "" });
            }
        }
        out[crash.id.to_ascii_lowercase()] = crash.metrics;
    }
    if let Some(f) = opt("--json") {
        std::fs::write(&f, serde_json::to_string_pretty(&out).unwrap()).map_err(|e| format!("{f}: {e}"))?;
    }
    println!("done in {:.1} s", t0.elapsed().as_secs_f32());
    Ok(out)
}
