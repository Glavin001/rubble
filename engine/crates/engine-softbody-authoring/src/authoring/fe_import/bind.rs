//! The visual mesh (`fe_visual.py`'s `.glb` and `visual.json`) bound to a fitted coarse car's
//! nodes in the generated cars' format: a weighted skin per render vertex (`flexskin`, the
//! `.rskin` sidecar) and one flexbody row per mesh naming it, so the loader, the lab page and
//! the native tools draw a converted car exactly as they draw the generated sedan.
//!
//! Each mesh binds to the nodes of its own physics part only (rulebook V1): the part named by
//! its `visual.json` `part` (exact, else the one coarse part of that name in any case, the
//! visual tool's `hub_FL` for the reduction's `hub_fl`; `wheel_X` is the raycast wheel `X`,
//! whose pieces ride its hub's nodes). How, by the mesh's look and kind:
//!
//! | mesh | fit |
//! |---|---|
//! | `rigid` (lamps, tyres, rims, brakes), a lump's meshes when its own beams never yield or no fit within [`AMP_MAX`] exists (engine, seats, tank, subframes: V4), or a part of fewer than [`flexskin::MIN_NODES`] nodes (a hub's four) | one frame for the piece: [`flexskin::bind_rigid`], or on four nodes the affine field of their tetrahedron ([`frame_bind`]) |
//! | glass | [`flexskin::bind_with`] over its opening's ring nodes ([`super::glass`]) at the rulebook's glass bound (V3, [`gen3::GLASS_AMP_MAX`]); with no such fit, over its part's nodes; its flexbody row names its deform group (V5) |
//! | outer paint (look `paint`) | by its pieces ([`components`]): those over the part's skin ([`over_skin`]) a sheet over the part's nodes on the outer collision skin (V2, [`flexskin::bind_sheet`]) within [`AMP_MAX`]; where none exists (too few skin nodes, or a sheet that extrapolates past it), the volume fit below (reported); pieces far from the skin (V8's reach) the volume fit below; within a sheet, per vertex, the volume fit where the skin does not reach (V10, below) |
//! | the rest (jambs, trim, interior, underbody, structure) | the volume fit over the part's nodes within [`AMP_MAX`] ([`flexskin::bind_with`]); where none exists, without the bound (reported) |
//!
//! V10, per vertex: a sheet vertex the skin's nodes do not reach (its distance from their
//! convex hull, [`lme`], more than [`REACH_M`] beyond its distance from all its part's nodes'
//! hull; blended over [`REACH_BAND`] so the seam does not tear: a fascia ahead of the skin)
//! takes **the volume fit over all its part's nodes** (its affine weights and frame), so it
//! moves with the part's nodes nearest it, not with skin nodes the crush never reaches; within
//! the skin's reach the sheet's. The frame's first tangent is turned to the vertex's offset
//! ([`mix`]). No bound is proved for affine weights (a weight below 0 on a node behind a plane
//! carries the vertex past it); it is measured (`tests/fe_import_bind.rs`: the box car's
//! fascia stays within its rest lead over its part's nodes at every push). Convex weights
//! ([`lme`], `FE_BIND_CONVEX=1`) prove it (past any plane its nodes stay behind, a vertex goes
//! at most its offset) but were measured worse on the real models ([`convex`]).
//!
//! Every fit reproduces the rest pose exactly (its offset is measured with the quantised
//! weights) and any rigid motion of its nodes; [`BindReport`] says how exactly, how far each
//! mesh's vertices are from their nodes (V8) and how far the fits extrapolate.

mod fascia;
mod lip;
pub mod micro;

use super::bind_draw::{nearest_bumper, skin_distance, surface_reach};
pub use super::bind_draw::DrawOpts;
use super::coarse::{CoarseCar, PartClass};
use super::fit::{gen2_name, unit};
use crate::authoring::gen2::build::{Car, Part};
use crate::authoring::gen2::export::Flex;
use crate::authoring::gen2::gen3::GLASS_AMP_MAX;
use crate::flexskin::{self, MeshSkin, Skin, Vert};
use crate::glb::Glb;
use glam::{DMat3, DVec3, Vec3};
use serde::{Deserialize, Serialize};

/// A mesh's entry in `visual.json` (the fields the binding reads; the others are ignored).
#[derive(Clone, Debug, Deserialize)]
pub struct MeshInfo {
    pub name: String,
    /// Its physics part (the reduction's group).
    pub part: String,
    #[serde(default)]
    pub look: String,
    #[serde(default)]
    pub material: String,
    /// One frame for the piece (lamps, tyres, rims, brakes).
    #[serde(default)]
    pub rigid: bool,
    /// A pane (a deform group); a glass look or material is read as one too.
    #[serde(default)]
    pub glass: Option<serde_json::Value>,
}

impl MeshInfo {
    pub fn is_glass(&self) -> bool {
        self.glass.as_ref().is_some_and(|g| !g.is_null() && g != &serde_json::Value::Bool(false))
            || self.look == "glass"
            || self.material == "glass"
    }
}

/// `visual.json`'s meshes.
pub fn read_visual_json(text: &str) -> Result<Vec<MeshInfo>, String> {
    #[derive(Deserialize)]
    struct V {
        meshes: Vec<MeshInfo>,
    }
    serde_json::from_str::<V>(text)
        .map(|v| v.meshes)
        .map_err(|e| format!("visual.json: {e}"))
}

/// `fe_visual.py`'s output folder: its `visual.json` meshes and the `.glb` it names (`glb`,
/// beside it), read as `glb::read` reads it (every mesh in world space).
pub fn load_visual(dir: &std::path::Path) -> Result<(Glb, Vec<MeshInfo>), String> {
    let vj = dir.join("visual.json");
    let text = std::fs::read_to_string(&vj).map_err(|e| format!("{}: {e}", vj.display()))?;
    let name = serde_json::from_str::<serde_json::Value>(&text)
        .map_err(|e| format!("{}: {e}", vj.display()))?["glb"]
        .as_str()
        .ok_or_else(|| format!("{}: no `glb`", vj.display()))?
        .to_string();
    let path = dir.join(&name);
    let bytes = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok((crate::glb::read(&bytes)?, read_visual_json(&text)?))
}

/// How a mesh was bound.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Method {
    /// A sheet over its part's outer-skin nodes.
    Sheet,
    /// The volume fit over its part's nodes.
    Volume,
    /// The volume fit within the glass bound.
    Glass,
    /// One frame for the piece over its part's nodes.
    Rigid,
    /// One frame on its part's four nodes (their tetrahedron's affine field).
    Frame,
}

/// What [`bind`] did with one mesh.
#[derive(Clone, Debug, Serialize)]
pub struct MeshReport {
    pub mesh: String,
    /// The visual tool's part and the coarse part it binds to.
    pub fe_part: String,
    pub part: String,
    pub method: Method,
    /// Why another method than the look's own (a fallback), else empty.
    pub note: String,
    pub vertices: usize,
    pub triangles: usize,
    /// Nodes it may bind to, and the kernels' growth the fit needed (1: none).
    pub pool: usize,
    pub scale: f64,
    /// Rest pose: the worst vertex's distance from the mesh (m).
    pub rest_err_m: f64,
    /// The most a vertex amplifies its nodes' motion apart (Σ|A|, 1 interpolating).
    pub amp_max: f64,
    /// Distance to the third-nearest node of its part (V8): median and worst (m).
    pub near3_p50_m: f64,
    pub near3_max_m: f64,
    /// Vertices whose third-nearest node of their part is past [`FAR_M`].
    pub far: usize,
    /// Entries on a node of another part (0 by construction, checked).
    pub off_part: usize,
    /// The largest offset a vertex rides off what its weights put together (m): for a
    /// deforming mesh (V10: position weights at least 0) the most further than its nodes it
    /// can go past a plane they stop at, proved; for one frame, its pieces' reach.
    pub lead_max_m: f64,
}

/// The whole binding.
#[derive(Clone, Debug, Default, Serialize)]
pub struct BindReport {
    pub meshes: Vec<MeshReport>,
    pub vertices: usize,
    pub triangles: usize,
    pub entries: usize,
    /// Vertices with no weights (0 by construction, checked).
    pub unweighted: usize,
    pub rest_err_max_m: f64,
    pub rest_err_mesh: String,
    pub far: usize,
    pub off_part: usize,
    /// Each pane's ring and deform group ([`super::glass`]: V3, V5).
    pub glass: Vec<super::glass::Ring>,
}

/// The most a deforming (not rigid) vertex may amplify its nodes' motion apart
/// ([`flexskin::amplification`], Σ|Aⱼ|): the glass bound ([`GLASS_AMP_MAX`], V3) for every
/// mesh. A fit that extrapolates past it grows its kernels until the nodes on every side are
/// in reach; one that cannot binds as the next row of the module's table says. Measured on
/// the 2012 Camry in S11 (CPU reference): the body's paint as a sheet over its 56 outer-skin
/// nodes reaches Σ|A| 7.4 and stretches triangles 6.2× at 60 ms (568 past 3×); within this
/// bound no sheet exists, and the volume fit over its 243 nodes (Σ|A| 2.9) stretches 1.9× at
/// most (the collision skin itself 1.45×).
pub const AMP_MAX: f64 = GLASS_AMP_MAX;

/// The rulebook's V8 worst third-nearest node (m): a vertex past it is "far" from its part.
pub const FAR_M: f64 = 0.60;

/// A visual mesh bound: the render model as written (every mesh in world space, Rubble's
/// axes), its skins, the flexbody rows that name them, and the report.
pub struct Bound {
    pub glb: Glb,
    pub skin: Skin,
    pub flex: Vec<(Part, Flex)>,
    pub report: BindReport,
}

/// The coarse part a visual part binds to: the same name, else the one of that name in any
/// case, else for `wheel_X` the part of raycast wheel `X`'s hub.
pub fn coarse_part<'a>(cc: &'a CoarseCar, fe: &str) -> Option<&'a str> {
    if let Some(p) = cc.parts.iter().find(|p| p.name == fe) {
        return Some(&p.name);
    }
    let ci: Vec<&str> = cc.parts.iter().filter(|p| p.name.eq_ignore_ascii_case(fe)).map(|p| p.name.as_str()).collect();
    if let [p] = ci[..] {
        return Some(p);
    }
    let w = fe.strip_prefix("wheel_")?;
    let wh = cc.wheels.iter().find(|x| x.name.eq_ignore_ascii_case(w))?;
    cc.nodes.iter().find(|n| n.name == wh.hub[0]).map(|n| n.part.as_str())
}

/// The skin file's name in the car's folder.
pub fn skin_file(cc: &CoarseCar) -> String {
    format!("{}.rskin", cc.name)
}

/// The render model's file name in the car's folder.
pub fn glb_file(cc: &CoarseCar) -> String {
    format!("{}.glb", cc.name)
}

/// Bind every mesh of `glb` (as `glb::read` gives it: world space) described by `info` to
/// the fitted car `car` (`fit::fit(cc).rig.car`, nodes in `cc`'s order, JBeam frame;
/// `to_jbeam` its glTF-to-JBeam map). A mesh `info` does not name, or whose part is not the
/// car's, is an error naming it.
///
/// `rings`: each pane's ring ([`super::glass::ring_panes`], already given to `cc`'s beams): a
/// pane binds over its ring's nodes and its row names its deform group.
pub fn bind(cc: &CoarseCar, car: &Car, to_jbeam: &dyn Fn(Vec3) -> Vec3, glb: &Glb, info: &[MeshInfo], rings: &[super::glass::Ring], draw: &DrawOpts) -> Result<Bound, String> {
    let mut rings = rings.to_vec();
    let names: Vec<String> = car.nodes.iter().map(|n| n.name.clone()).collect();
    // The nodes where the JBeam puts them (the exporter writes 0.1 mm): the fit's offsets are
    // measured from the positions the loader reads, so the rest pose is exact as loaded.
    let file = |x: f32| (((x as f64) * 1e4).round() / 1e4) as f32;
    let rest: Vec<Vec3> = car.nodes.iter().map(|n| Vec3::new(file(n.p.x), file(n.p.y), file(n.p.z))).collect();
    let on_skin = outer_skin(cc);
    let skin_tris = outer_tris(cc);
    let mut unknown = Vec::new();
    let mut skin = Skin { nodes: names, meshes: Vec::new() };
    let mut flex = Vec::new();
    let mut rep = BindReport::default();
    for m in &glb.meshes {
        let Some(mi) = info.iter().find(|x| x.name == m.name) else {
            unknown.push(format!("{} (not in visual.json)", m.name));
            continue;
        };
        let Some(part) = coarse_part(cc, &mi.part) else {
            unknown.push(format!("{} (part {} is not the car's)", m.name, mi.part));
            continue;
        };
        let (mut vp, mut vn) = (Vec::new(), Vec::new());
        for p in &m.prims {
            vp.extend(p.pos.iter().map(|q| to_jbeam(Vec3::from_array(*q))));
            vn.extend(p.nrm.iter().map(|q| to_jbeam(Vec3::from_array(*q)) - to_jbeam(Vec3::ZERO)));
        }
        let section = fascia::section(draw.front_fascia, &m.name, part);
        let lamp = super::optics::group(cc, &m.name, part);
        let part = if section.is_some() || lamp.is_some() { part } else {
            nearest_bumper(cc, part, mi, &rest, &vp, draw.bind_nearest)
        };
        let pool = fascia::part_nodes(cc, part, section);
        // A lump whose own beams never yield moves as one piece: its meshes ride one frame.
        let class = cc.parts.iter().find(|p| p.name == part).map(|p| p.class);
        let stiff = cc.beams.iter().all(|b| b.part != part || b.yield_n.is_none());
        let tris: Vec<[usize; 3]> = skin_tris.iter().filter(|t| t.0 == part).map(|t| t.1).collect();
        let ring = rings.iter_mut().find(|r| r.mesh == m.name && mi.is_glass());
        let group = ring.as_ref().filter(|r| r.beams > 0).map(|r| r.group.clone()).or_else(|| lamp.map(str::to_string));
        // FE_SCREEN_SHEET=1 or a car's `Hints::screen_sheet` (off by default; a kit car's hints set
        // it): the laminated windscreen bound as the
        // painted body is, a sheet over its part's skin nodes, so its edges follow the pillars,
        // header and cowl drawn round it (bonded in, it bends and cracks with them); its ring
        // still carries its deform group. Bound on its ring alone (V3's glass bound, the ring's
        // 9-14 nodes) it keeps nearly flat and its edge lifts off a bent A-pillar
        let screen_sheet = (draw.screen_sheet || std::env::var("FE_SCREEN_SHEET").as_deref() == Ok("1")) && mi.is_glass() && m.name.contains("windshield");
        let ring = ring.filter(|_| !screen_sheet);
        let on_ring = ring.and_then(|r| {
            let (v, s) = super::glass::bind_pane(r, &rest, &vp, &vn)?;
            Some((v, Method::Glass, s, format!("on its opening's frame: {} nodes within {:.2} m ({} ring nodes)", r.bound_nodes, r.bound_reach_m, r.nodes.len()), r.bound_nodes))
        });
        let on_carrier = if let Some(section) = section {
            let (mut v, used) = fascia::front::bind_carrier((cc, part), section, &pool, &on_skin, &rest, &vp, &vn).map_err(|e| format!("{}: {e}", m.name))?;
            if matches!(section, fascia::Section::TearCover) && micro::enabled()? {
                micro::cover(&mut v, &rest, &vp, glb, m, to_jbeam)?;
            }
            Some((v, Method::Volume, 1., format!("bounded {section:?} field"), used))
        } else if draw.front_fascia && part.starts_with("headlamp_") && m.name.starts_with(part) {
            let (v, s) = super::bind_draw::housing_field(&pool, &rest, &vp, &vn, pool.iter().all(|&i| cc.nodes[i as usize].contact))?;
            Some((v, Method::Volume, s, "convex lamp housing".into(), pool.len()))
        } else {
            super::bind_draw::insert_field(&m.name, part, &rep.meshes, &pool, &rest, &vp, &vn)
                .map(|(v, s)| (v, Method::Volume, s, "cover field".into(), pool.len()))
        };
        let (verts, method, scale, note, used) = match on_ring.or(on_carrier) {
            Some(f) => f,
            None => {
                let as_paint = MeshInfo { look: "paint".into(), material: String::new(), glass: None, rigid: false, ..mi.clone() };
                let mi_b = if screen_sheet { &as_paint } else { mi };
                let (v, me, s, n, u) = bind_pieces(m, mi_b, class, stiff, &pool, &on_skin, &tris, &rest, &vp, &vn, draw.reach_surface).map_err(|e| format!("{}: {e}", m.name))?;
                (v, me, s, if mi.is_glass() { format!("no fit on its ring within the glass bound; {n}") } else { n }, u)
            }
        };
        let (verts, note, used) = if part == "hood"
            && matches!(m.name.as_str(), "hood_outer_c" | "hood_inner_c")
            && std::env::var("FE_HOOD_FACE_BIND").as_deref() == Ok("1")
        {
            let mut local = verts;
            lip::bind(&tris, &rest, &vp, &vn, &mut local)?;
            let count = local.iter().flat_map(|v| v.w.iter().map(|w| w.0))
                .collect::<std::collections::BTreeSet<_>>().len();
            (local, format!("local leading faces {note}"), count)
        } else {
            (verts, note, used)
        };
        // Projecting tips keep the offset in the moving local frame.
        let (verts, note) = if section.is_none() && draw.convex_reinforcement && mi.name.starts_with("bumper_beam_") && part.starts_with("bumper_beam_") && method == Method::Volume && !convex() {
            (lme_all(verts, &pool, &rest, &vp, &vn)?, format!("convex reinforcement {note}"))
        } else { (verts, note) };
        if let Some(k) = verts.iter().position(|v| v.off.iter().chain(&v.nrm).any(|x| !x.is_finite())) {
            return Err(format!("{}: vertex {k}'s skin is not finite ({:?} binding)", m.name, method));
        }
        let mut r = mesh_report(m, mi, part, method, scale, note, &pool, used, &rest, &vp, &verts);
        if let Some(name) = lamp {
            let count = cc.beams.iter().filter(|b| b.deform_group.as_ref().is_some_and(|g| g.name == name)).count();
            r.note += &format!(" lamp {name} on {count} local frame beams");
        }
        rep.vertices += r.vertices;
        rep.triangles += r.triangles;
        rep.entries += verts.iter().map(|v| v.w.len()).sum::<usize>();
        rep.unweighted += verts.iter().filter(|v| v.w.is_empty()).count();
        rep.far += r.far;
        rep.off_part += r.off_part;
        if r.rest_err_m > rep.rest_err_max_m || rep.rest_err_mesh.is_empty() {
            rep.rest_err_max_m = rep.rest_err_max_m.max(r.rest_err_m);
            rep.rest_err_mesh = r.mesh.clone();
        }
        rep.meshes.push(r);
        skin.meshes.push(MeshSkin { name: m.name.clone(), verts });
        let (p, sub) = unit(part);
        flex.push((
            p,
            Flex {
                mesh: m.name.clone(),
                groups: vec![gen2_name(part)],
                deform_group: group,
                skin: Some(skin_file(cc)),
                pos: None,
                owner: sub,
            },
        ));
    }
    if !unknown.is_empty() {
        return Err(format!("visual meshes with no part to bind to: {}", unknown.join(", ")));
    }
    skin.packable()?;
    rep.glass = rings;
    Ok(Bound { glb: glb.clone(), skin, flex, report: rep })
}

/// Per node: a corner of an outer (not inner) collision triangle.
fn outer_skin(cc: &CoarseCar) -> Vec<bool> {
    let at: std::collections::HashMap<&str, usize> = cc.nodes.iter().enumerate().map(|(i, n)| (n.name.as_str(), i)).collect();
    let mut on = vec![false; cc.nodes.len()];
    for t in cc.triangles.iter().filter(|t| !t.inner) {
        for n in &t.nodes {
            on[at[n.as_str()]] = true;
        }
    }
    on
}

/// The outer (not inner) collision triangles: (part, node indices).
fn outer_tris(cc: &CoarseCar) -> Vec<(&str, [usize; 3])> {
    let at: std::collections::HashMap<&str, usize> = cc.nodes.iter().enumerate().map(|(i, n)| (n.name.as_str(), i)).collect();
    cc.triangles
        .iter()
        .filter(|t| !t.inner)
        .map(|t| (t.part.as_str(), [0, 1, 2].map(|k| at[t.nodes[k].as_str()])))
        .collect()
}

/// The unit normal of the triangle of `tris` nearest `x` (None: no triangle with area).
fn skin_normal(tris: &[[usize; 3]], rest: &[Vec3], x: Vec3) -> Option<Vec3> {
    let mut best: Option<(f32, Vec3)> = None;
    for t in tris {
        let [a, b, c] = t.map(|i| rest[i]);
        let n = (b - a).cross(c - a);
        if n.length_squared() < 1e-12 {
            continue;
        }
        let d = crate::authoring::lint::tri_dist_pub(x, a, b, c);
        if best.is_none_or(|q| d < q.0) {
            best = Some((d, n.normalize()));
        }
    }
    best.map(|b| b.1)
}

/// A skin's rest normal coefficients for normal `n` (the frame its weights give at rest:
/// `flexskin::bind_vertex`'s), so the skinned normal is `n` at rest and turns with the frame.
fn renormal(v: &mut Vert, rest: &[Vec3], n: Vec3) {
    let (mut u, mut w) = (DVec3::ZERO, DVec3::ZERO);
    for &(j, _, a, b) in &v.w {
        let p = rest[j as usize].as_dvec3();
        u += p * a as f64;
        w += p * b as f64;
    }
    let e = DMat3::from_cols(u, w, u.cross(w).normalize());
    let c = e.transpose() * n.as_dvec3().normalize_or(DVec3::Y);
    v.nrm = [c.x as f32, c.y as f32, c.z as f32];
}

/// The sheet's reach (m): where the part's own nodes put a vertex's position weights' point
/// ([`lme`]) this much nearer to it than its skin nodes do, the vertex starts to take the
/// part's nodes, over [`REACH_BAND`] (a smooth blend, so the seam does not tear): V10.
/// Measured: at 5 cm a panel's own curvature over its skin (a door's bulge off the chords of
/// its skin nodes) counted as out of reach, 1,500 vertices a door on the 2001 Taurus, and the
/// seams stretched its paint 45x in S11; at 20 cm (full at 40) the box car's body paint went
/// 45 mm past its lead at a 0.5 m push; 10 cm (full at 25) holds the box car's plane test.
pub const REACH_M: f64 = 0.10;
pub const REACH_BAND: f64 = 0.15;

/// The locality of the position weights ([`lme`]): β = `LME_GAMMA` / h², h the vertex's mean
/// distance to its [`LME_NEAR`] nearest nodes; nodes past [`LME_CUT`] h are left out (their
/// weight below the sidecar's grid).
pub const LME_GAMMA: f64 = 1.0;
pub const LME_NEAR: usize = 5;
pub const LME_CUT: f64 = 3.5;
/// The regularisation of [`lme`] as a share of h²: the vertex's distance from its weights'
/// point is ε|λ|, a fraction of a millimetre inside its nodes' hull, its distance from the hull
/// outside it.
pub const LME_EPS: f64 = 1e-4;

/// Position weights at `x` over nodes `ids` (rest positions `pos`): local maximum entropy
/// (Arroyo and Ortiz), regularised. Aₐ ∝ exp(−β|x − pₐ|² + λ·(x − pₐ)), λ minimising the convex
/// log Σ exp(…) + ε|λ|²/2 (damped Newton), so Σ Aₐ(x − pₐ) = −ελ. Every weight is positive and
/// they sum to 1; inside the nodes' hull Σ Aₐpₐ is x (to ε|λ|), so the weights reproduce any
/// affine field there; outside, it is the hull's nearest point (about). Smooth in x. Returns
/// (node id, weight), the largest first, and Σ Aₐpₐ.
pub fn lme(ids: &[u32], pos: &[DVec3], x: DVec3) -> (Vec<(u32, f64)>, DVec3) {
    regularized_lme(ids, pos, x, LME_EPS)
}
pub(super) fn regularized_lme(ids: &[u32], pos: &[DVec3], x: DVec3, regularization: f64) -> (Vec<(u32, f64)>, DVec3) {
    let mut d: Vec<(f64, usize)> = pos.iter().enumerate().map(|(i, p)| (p.distance(x), i)).collect();
    d.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    let k = LME_NEAR.min(d.len());
    let h = (d[..k].iter().map(|e| e.0).sum::<f64>() / k as f64).max(0.02);
    let beta = LME_GAMMA / (h * h);
    let eps = regularization * h * h;
    let near: Vec<usize> = d.iter().take_while(|e| e.0 <= LME_CUT * h).map(|e| e.1).collect();
    let near = if near.len() < 4 { d.iter().take(4.min(d.len())).map(|e| e.1).collect() } else { near };
    let dx: Vec<DVec3> = near.iter().map(|&i| x - pos[i]).collect();
    let g0: Vec<f64> = dx.iter().map(|v| -beta * v.length_squared()).collect();
    // F(λ) and the weights at λ (log-sum-exp shifted).
    let eval = |l: DVec3| -> (f64, Vec<f64>) {
        let e: Vec<f64> = g0.iter().zip(&dx).map(|(g, v)| g + l.dot(*v)).collect();
        let m = e.iter().copied().fold(f64::MIN, f64::max);
        let w: Vec<f64> = e.iter().map(|v| (v - m).exp()).collect();
        let z: f64 = w.iter().sum();
        (m + z.ln() + 0.5 * eps * l.length_squared(), w.iter().map(|v| v / z).collect())
    };
    let mut l = DVec3::ZERO;
    let (mut f, mut w) = eval(l);
    for _ in 0..200 {
        let r: DVec3 = dx.iter().zip(&w).map(|(v, a)| *v * *a).sum::<DVec3>();
        let grad = r + l * eps;
        if grad.length() < 1e-10 {
            break;
        }
        let mut hm = DMat3::IDENTITY * eps;
        for (v, a) in dx.iter().zip(&w) {
            let c = *v - r;
            hm += DMat3::from_cols(c * c.x, c * c.y, c * c.z) * *a;
        }
        let step = -(hm.inverse() * grad);
        let mut t = 1.0;
        loop {
            let (f2, w2) = eval(l + step * t);
            if f2 <= f + 1e-4 * t * grad.dot(step) || t < 1e-8 {
                l += step * t;
                f = f2;
                w = w2;
                break;
            }
            t *= 0.5;
        }
    }
    let mut out: Vec<(u32, f64)> = near.iter().zip(&w).map(|(&i, &a)| (ids[i], a)).collect();
    out.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    let px = near.iter().zip(&w).map(|(&i, &a)| pos[i] * a).sum::<DVec3>();
    (out, px)
}

/// One vertex's skin: position weights `a` (each at least 0, summing to 1: [`lme`]'s) and the
/// frame's gradients (`∂A/∂T`, `∂A/∂B`) of the affine fits `fits` by their shares (they must
/// share tangents: one normal for the frame), quantised as the sidecar stores them, with the
/// offset and the normal (`n`) measured from the quantised values (rest exact). The vertex is
/// its offset from a point in the convex hull of its nodes, so past any plane its nodes stay
/// behind it is never further than the offset's length. None where the frame is degenerate.
pub(super) fn mix(a: &[(u32, f64)], fits: &[(&Vert, f64)], rest: &[Vec3], x: Vec3, n: Vec3) -> Option<Vert> {
    let mut acc: Vec<(u32, f64, f64, f64)> = a.iter().map(|&(j, w)| (j, w, 0.0, 0.0)).collect();
    for &(v, share) in fits {
        if share <= 0.0 {
            continue;
        }
        for &(j, _, da, db) in &v.w {
            let k = match acc.iter().position(|e| e.0 == j) {
                Some(k) => k,
                None => {
                    acc.push((j, 0.0, 0.0, 0.0));
                    acc.len() - 1
                }
            };
            acc[k].2 += share * da as f64;
            acc[k].3 += share * db as f64;
        }
    }
    acc.sort_by_key(|e| e.0);
    // The frame's first tangent turned (in its plane) to the offset's tangential part: the
    // offset then rides the material line it lies along (F·d: under a crush along it, it
    // shortens with it; across it, it stays across) instead of a fixed tangent's.
    let (mut p0, mut u0, mut v0) = (DVec3::ZERO, DVec3::ZERO, DVec3::ZERO);
    for &(j, a, da, db) in &acc {
        let q = rest[j as usize].as_dvec3();
        p0 += q * a;
        u0 += q * da;
        v0 += q * db;
    }
    let d0 = x.as_dvec3() - p0;
    let (uu, uv, vv0) = (u0.dot(u0), u0.dot(v0), v0.dot(v0));
    let det = uu * vv0 - uv * uv;
    if det > 1e-12 && !affine_only() {
        let (bu, bv) = (u0.dot(d0), v0.dot(d0));
        let (al, be) = ((vv0 * bu - uv * bv) / det, (uu * bv - uv * bu) / det);
        let r = (al * al + be * be).sqrt();
        if (u0 * al + v0 * be).length() > 1e-6 && r > 0.0 {
            let (c, s) = (al / r, be / r);
            for e in &mut acc {
                let (da, db) = (e.2, e.3);
                e.2 = c * da + s * db;
                e.3 = -s * da + c * db;
            }
        }
    }
    pack(&acc, rest, x, n)
}

/// Quantise before measuring the offset and normal so they follow the exported frame.
pub(super) fn pack(acc: &[(u32, f64, f64, f64)], rest: &[Vec3], x: Vec3, n: Vec3) -> Option<Vert> {
    let qa = flexskin::quantise(&acc.iter().map(|e| e.1).collect::<Vec<_>>(), flexskin::Q_A, 1.0)?;
    let qt = flexskin::quantise(&acc.iter().map(|e| e.2).collect::<Vec<_>>(), flexskin::Q_D, 0.0)?;
    let qb = flexskin::quantise(&acc.iter().map(|e| e.3).collect::<Vec<_>>(), flexskin::Q_D, 0.0)?;
    let w: Vec<(u32, f32, f32, f32)> = (0..acc.len()).filter(|&k| qa[k] != 0.0 || qt[k] != 0.0 || qb[k] != 0.0).map(|k| (acc[k].0, qa[k], qt[k], qb[k])).collect();
    let (mut p, mut u, mut vv) = (DVec3::ZERO, DVec3::ZERO, DVec3::ZERO);
    for &(j, a, da, db) in &w {
        let q = rest[j as usize].as_dvec3();
        p += q * a as f64;
        u += q * da as f64;
        vv += q * db as f64;
    }
    let c = u.cross(vv);
    if c.length() < 1e-9 || u.length() < 1e-9 {
        return None;
    }
    let wn = c.normalize();
    let un = u.normalize();
    let vn = wn.cross(un);
    let d = x.as_dvec3() - p;
    let mut out = Vert { w, off: [d.dot(un) as f32, d.dot(vn) as f32, d.dot(wn) as f32], nrm: [0.0; 3] };
    renormal(&mut out, rest, n);
    Some(out)
}

/// FE_BIND_REACH=0: a paint piece over the skin is one sheet over the skin's nodes, as before
/// V10 (for measuring it).
fn affine_only() -> bool {
    std::env::var("FE_BIND_REACH").is_ok_and(|v| v == "0")
}

/// FE_BIND_SHEET_AMP=x: the bound a painted mesh's sheet may take when none exists within
/// [`AMP_MAX`] (off: none, the volume fit).
fn sheet_amp() -> Option<f64> {
    std::env::var("FE_BIND_SHEET_AMP").ok().and_then(|v| v.parse().ok())
}

/// FE_BIND_CONVEX=1: every deforming vertex's position weights are [`lme`]'s (convex), the
/// frame the affine fits'. Measured and not the default (see `docs/fe-import.md`, "Binding the
/// visual mesh"): it proves the plane bound but keeps a vertex's whole rest lead where the
/// affine fit compresses it with its nodes, and it stretches the paint (the 2012 Camry's
/// deepest panel 117 mm against 77, stretch p99 1.72 against 1.20 at 60 ms in S11).
fn convex() -> bool {
    std::env::var("FE_BIND_CONVEX").is_ok_and(|v| v == "1")
}

/// Every vertex of a deforming fit `v` over `pool` with [`lme`]'s position weights and the
/// fit's frame ([`mix`]), its normal `vn`, under [`convex`]; else `v` as it is.
fn convex_all(v: Vec<Vert>, pool: &[u32], rest: &[Vec3], vp: &[Vec3], vn: &[Vec3]) -> Result<Vec<Vert>, String> {
    if !convex() {
        return Ok(v);
    }
    lme_all(v, pool, rest, vp, vn)
}

/// Every vertex of `v` on [`lme`]'s convex position weights over `pool`, the fit's frame.
fn lme_all(v: Vec<Vert>, pool: &[u32], rest: &[Vec3], vp: &[Vec3], vn: &[Vec3]) -> Result<Vec<Vert>, String> {
    let pos: Vec<DVec3> = pool.iter().map(|&i| rest[i as usize].as_dvec3()).collect();
    v.iter()
        .zip(vp.iter().zip(vn))
        .enumerate()
        .map(|(k, (x, (p, n)))| {
            let (a, _) = lme(pool, &pos, p.as_dvec3());
            mix(&a, &[(x, 1.0)], rest, *p, *n).ok_or_else(|| format!("vertex {k}: no frame"))
        })
        .collect()
}

/// The smooth step 0 → 1 over [0, 1].
fn smooth(t: f64) -> f64 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

type Fitted = (Vec<Vert>, Method, f64, String, usize);

/// One mesh's skins by its kind (the module's table), with the method, the kernels' scale,
/// a note on any fallback and the size of the pool it used.
#[allow(clippy::too_many_arguments)]
fn bind_mesh(mi: &MeshInfo, class: Option<PartClass>, stiff: bool, pool: &[u32], on_skin: &[bool], skin_tris: &[[usize; 3]], rest: &[Vec3], vp: &[Vec3], vn: &[Vec3], paint: bool, reach_surface: bool) -> Result<Fitted, String> {
    let at = |ids: &[u32]| ids.iter().map(|&i| rest[i as usize]).collect::<Vec<Vec3>>();
    let few = pool.len() < flexskin::MIN_NODES;
    let lump = class == Some(PartClass::Lump);
    let one_frame = |note: String| -> Result<Fitted, String> {
        if few {
            return Ok((frame_bind(pool, rest, vp, vn)?, Method::Frame, 1.0, note, pool.len()));
        }
        let (v, s) = flexskin::bind_rigid(pool, &at(pool), vp, vn)?;
        Ok((v, Method::Rigid, s, note, pool.len()))
    };
    if mi.rigid {
        return one_frame(String::new());
    }
    if few || class == Some(PartClass::Wheel) {
        return one_frame(format!("one frame: its part has {} nodes", pool.len()));
    }
    if lump && stiff {
        return one_frame("one frame: a lump whose own beams never yield".into());
    }
    let mut why = String::new();
    if mi.is_glass() {
        match flexskin::bind_with(pool, &at(pool), vp, vn, Some(GLASS_AMP_MAX)) {
            Ok((v, s)) => return Ok((v, Method::Glass, s, String::new(), pool.len())),
            Err(_) => why = "glass: no fit within the glass bound".into(),
        }
    }
    if paint {
        let sk: Vec<u32> = pool.iter().copied().filter(|&i| on_skin[i as usize]).collect();
        why = if sk.len() < flexskin::MIN_NODES {
            format!("{} of its {} nodes on the outer skin", sk.len(), pool.len())
        } else {
            // The frame's tangents in the skin's plane (the normal of the part's nearest outer
            // skin triangle), not the vertex's: a panel's edge wall faces along the sheet, and
            // a sheet fit has no gradient across the sheet, so tangents from its own normal
            // give a frame of zero area (a NaN at rest, a spike in a crash). The vertex's own
            // normal is put back after ([`renormal`]).
            let nf: Vec<Vec3> = vp.iter().zip(vn).map(|(x, n)| skin_normal(skin_tris, rest, *x).unwrap_or(*n)).collect();
            // FE_BIND_SHEET_AMP=x (off: AMP_MAX): a painted mesh with no sheet within AMP_MAX
            // tries its skin's sheet within x before the volume fit over all its part's nodes
            // (measuring: a crushed cover drawn on its skin, not extrapolated from its inner nodes)
            let sheet = flexskin::bind_sheet(&sk, &at(&sk), vp, &nf, Some(AMP_MAX)).or_else(|e| match sheet_amp() {
                Some(x) => flexskin::bind_sheet(&sk, &at(&sk), vp, &nf, Some(x)),
                None => Err(e),
            });
            match sheet {
                Ok((mut v, s)) => {
                    if affine_only() {
                        for (x, n) in v.iter_mut().zip(vn) {
                            renormal(x, rest, *n);
                        }
                        return Ok((v, Method::Sheet, s, String::new(), sk.len()));
                    }
                    // V10: the position weights over the skin's nodes, and over all the part's
                    // nodes where those put the vertex's point much nearer it (a vertex the
                    // skin does not reach: a fascia ahead of the skin); the frame from the two
                    // affine fits by the same shares, in the same tangents.
                    let vol = flexskin::bind_with(pool, &at(pool), vp, &nf, Some(AMP_MAX)).or_else(|_| flexskin::bind(pool, &at(pool), vp, &nf));
                    let skp: Vec<DVec3> = sk.iter().map(|&i| rest[i as usize].as_dvec3()).collect();
                    let alp: Vec<DVec3> = pool.iter().map(|&i| rest[i as usize].as_dvec3()).collect();
                    let mut out = Vec::with_capacity(vp.len());
                    let mut moved = 0usize;
                    let affine = |v: &Vert, s: f64| v.w.iter().map(|e| (e.0, e.1 as f64 * s)).collect::<Vec<(u32, f64)>>();
                    for k in 0..vp.len() {
                        let x = vp[k].as_dvec3();
                        let (a_s, p_s) = lme(&sk, &skp, x);
                        let mut a = if convex() { a_s.clone() } else { affine(&v[k], 1.0) };
                        let mut fits = vec![(&v[k], 1.0)];
                        if let Ok((vv, _)) = &vol {
                            let (a_v, p_v) = lme(pool, &alp, x);
                            let mut share = smooth((x.distance(p_s) - x.distance(p_v) - REACH_M) / REACH_BAND);
                            // Hints::reach_surface: the reach to the skin's surface, not its nodes' hull
                            if reach_surface {
                                let (m0, band) = surface_reach();
                                share = share.max(smooth((skin_distance(skin_tris, rest, vp[k]) - x.distance(p_v) - m0) / band));
                            }
                            if share > 0.0 {
                                moved += 1;
                                // Out of the skin's reach the part's nodes carry the vertex by
                                // the volume fit's own affine weights (not skin nodes the crush
                                // never reaches); the sheet's within, blended across the seam.
                                // FE_BIND_CONVEX=1: both convex (measuring).
                                let (pa, pb): (Vec<(u32, f64)>, Vec<(u32, f64)>) = if convex() {
                                    (a_s.iter().map(|&(j, w)| (j, w * (1.0 - share))).collect(), a_v.iter().map(|&(j, w)| (j, w * share)).collect())
                                } else {
                                    (affine(&v[k], 1.0 - share), affine(&vv[k], share))
                                };
                                a = pa;
                                for (j, w) in pb {
                                    match a.iter_mut().find(|e: &&mut (u32, f64)| e.0 == j) {
                                        Some(e) => e.1 += w,
                                        None => a.push((j, w)),
                                    }
                                }
                                fits = vec![(&v[k], 1.0 - share), (&vv[k], share)];
                            }
                        }
                        out.push(mix(&a, &fits, rest, vp[k], vn[k]).ok_or_else(|| format!("vertex {k}: no frame"))?);
                    }
                    let note = if moved > 0 { format!("{moved} vertices out of the skin's reach on the part's nodes (V10)") } else { String::new() };
                    return Ok((out, Method::Sheet, s, note, sk.len()));
                }
                Err(_) => format!("no sheet over its {} outer-skin nodes within Σ|A| {AMP_MAX}", sk.len()),
            }
        };
    }
    if let Ok((v, s)) = flexskin::bind_with(pool, &at(pool), vp, vn, Some(AMP_MAX)) {
        let note = if why.is_empty() { why } else { format!("{why}: the volume fit") };
        return Ok((convex_all(v, pool, rest, vp, vn)?, Method::Volume, s, note, pool.len()));
    }
    let why = if why.is_empty() { format!("no fit within Σ|A| {AMP_MAX}") } else { format!("{why}; no volume fit within Σ|A| {AMP_MAX}") };
    // A lump's pieces ride its frame rather than extrapolate from its eight nodes; the rest
    // take the unbounded fit, and one frame only where none is well posed.
    if lump {
        return one_frame(format!("{why}: one frame (a lump)"));
    }
    match flexskin::bind(pool, &at(pool), vp, vn) {
        Ok((v, s)) => Ok((convex_all(v, pool, rest, vp, vn)?, Method::Volume, s, why, pool.len())),
        Err(e) => one_frame(format!("{why}; {e}: one frame")),
    }
}

/// Per vertex of `m` its piece: the connected parts of its triangles, vertices at one position
/// (to 0.1 mm) joined, numbered in first-vertex order.
pub fn components(m: &crate::glb::Mesh) -> Vec<usize> {
    fn find(p: &mut [usize], mut i: usize) -> usize {
        while p[i] != i {
            p[i] = p[p[i]];
            i = p[i];
        }
        i
    }
    let n: usize = m.prims.iter().map(|p| p.pos.len()).sum();
    let mut parent: Vec<usize> = (0..n).collect();
    let join = |p: &mut Vec<usize>, a: usize, b: usize| {
        let (ra, rb) = (find(p, a), find(p, b));
        if ra != rb {
            p[ra.max(rb)] = ra.min(rb);
        }
    };
    let mut at: std::collections::HashMap<[i64; 3], usize> = Default::default();
    let mut base = 0;
    for pr in &m.prims {
        for t in pr.idx.chunks_exact(3) {
            join(&mut parent, base + t[0] as usize, base + t[1] as usize);
            join(&mut parent, base + t[0] as usize, base + t[2] as usize);
        }
        for (i, p) in pr.pos.iter().enumerate() {
            let k = p.map(|x| (x as f64 * 1e4).round() as i64);
            match at.get(&k) {
                Some(&j) => join(&mut parent, j, base + i),
                None => {
                    at.insert(k, base + i);
                }
            }
        }
        base += pr.pos.len();
    }
    let mut label = vec![usize::MAX; n];
    let mut out = vec![0; n];
    let mut next = 0;
    for i in 0..n {
        let r = find(&mut parent, i);
        if label[r] == usize::MAX {
            label[r] = next;
            next += 1;
        }
        out[i] = label[r];
    }
    out
}

/// Whether a piece of a paint mesh (its vertices `mem` of `vp`) binds to its part's outer-skin
/// nodes `skin` (V2) rather than to all its part's nodes `all`: unless the third-nearest skin
/// node of its median vertex is past V8's worst reach ([`FAR_M`]) and its part has nodes
/// nearer. A piece so far from its part's skin is not over it (the 2012 Camry's radiator
/// support bracket, in the body's paint mesh, 0.6 m ahead of the body's skin under the hood:
/// third-nearest skin node 1.0 m, part node 0.5 m) and a sheet over the skin carries it with
/// nodes the crush never reaches; on its part's nodes the nearest carry it.
fn over_skin(mem: &[usize], vp: &[Vec3], skin: &[Vec3], all: &[Vec3]) -> bool {
    if skin.len() < flexskin::MIN_NODES {
        return false;
    }
    let third = |x: Vec3, ps: &[Vec3]| {
        let mut d: Vec<f32> = ps.iter().map(|p| p.distance(x)).collect();
        d.sort_by(f32::total_cmp);
        d[2.min(d.len() - 1)]
    };
    let median = |ps: &[Vec3]| {
        let mut d: Vec<f32> = mem.iter().map(|&i| third(vp[i], ps)).collect();
        d.sort_by(f32::total_cmp);
        d[d.len() / 2]
    };
    let (s, a) = (median(skin), median(all));
    !(s as f64 > FAR_M && a < s)
}

/// [`bind_mesh`] for a paint mesh in two sets of its pieces ([`components`]): the pieces over
/// its part's skin ([`over_skin`]) as one sheet over the skin's nodes, the others as one volume
/// fit over all the part's nodes, each set's kernels grown for its own vertices. Every other
/// mesh binds whole. The report's method is the most vertices', its scale the largest a set
/// needed; the note counts the pieces.
#[allow(clippy::too_many_arguments)]
fn bind_pieces(m: &crate::glb::Mesh, mi: &MeshInfo, class: Option<PartClass>, stiff: bool, pool: &[u32], on_skin: &[bool], skin_tris: &[[usize; 3]], rest: &[Vec3], vp: &[Vec3], vn: &[Vec3], reach_surface: bool) -> Result<Fitted, String> {
    let paint = mi.look == "paint";
    let whole = mi.rigid
        || pool.len() < flexskin::MIN_NODES
        || class == Some(PartClass::Wheel)
        || (class == Some(PartClass::Lump) && stiff)
        || mi.is_glass()
        || std::env::var("FE_BIND_WHOLE").is_ok_and(|v| v == "1");
    if whole || !paint {
        return bind_mesh(mi, class, stiff, pool, on_skin, skin_tris, rest, vp, vn, paint, reach_surface);
    }
    let comps = components(m);
    let n = comps.iter().max().map_or(0, |c| c + 1);
    let mut members: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (i, &c) in comps.iter().enumerate() {
        members[c].push(i);
    }
    // Each piece over the skin or off it; then bound as two sets (each one field, its kernels
    // grown for its own vertices), or with FE_BIND_PIECES=1 piece by piece.
    let per_piece = std::env::var("FE_BIND_PIECES").is_ok_and(|v| v == "1");
    let all_pos: Vec<Vec3> = pool.iter().map(|&i| rest[i as usize]).collect();
    let skin_pos: Vec<Vec3> = pool.iter().filter(|&&i| on_skin[i as usize]).map(|&i| rest[i as usize]).collect();
    let mut sets: Vec<(Vec<usize>, bool, usize)> = Vec::new();
    let mut off_skin = (0usize, 0usize);
    for mem in &members {
        let over = over_skin(mem, vp, &skin_pos, &all_pos);
        if !over {
            off_skin.0 += 1;
            off_skin.1 += mem.len();
        }
        match sets.iter_mut().find(|s| !per_piece && s.1 == over) {
            Some(s) => {
                s.0.extend(mem);
                s.2 += 1;
            }
            None => sets.push((mem.clone(), over, 1)),
        }
    }
    let mut out: Vec<Vert> = vec![Vert::default(); vp.len()];
    let (mut scale, mut used) = (1.0f64, 0usize);
    let mut by: std::collections::BTreeMap<String, (usize, usize)> = Default::default();
    let mut notes: Vec<String> = Vec::new();
    for (mem, over, pieces) in &sets {
        let (mem, over) = (mem, *over);
        let pv: Vec<Vec3> = mem.iter().map(|&i| vp[i]).collect();
        let pn: Vec<Vec3> = mem.iter().map(|&i| vn[i]).collect();
        let (v, method, s, note, u) = bind_mesh(mi, class, stiff, pool, on_skin, skin_tris, rest, &pv, &pn, over, reach_surface)?;
        for (&i, x) in mem.iter().zip(v) {
            out[i] = x;
        }
        scale = scale.max(s);
        used = used.max(u);
        let e = by.entry(format!("{method:?}").to_lowercase()).or_default();
        e.0 += pieces;
        e.1 += mem.len();
        if !note.is_empty() && !notes.contains(&note) {
            notes.push(note);
        }
    }
    let method = match by.iter().max_by_key(|(_, c)| c.1).map(|(k, _)| k.as_str()) {
        Some("sheet") => Method::Sheet,
        Some("rigid") => Method::Rigid,
        Some("frame") => Method::Frame,
        _ => Method::Volume,
    };
    let mut note = format!("{n} pieces: {}", by.iter().map(|(k, c)| format!("{} {k} ({} vertices)", c.0, c.1)).collect::<Vec<_>>().join(", "));
    if off_skin.0 > 0 {
        note += &format!("; {} pieces ({} vertices) off the skin on the part's nodes", off_skin.0, off_skin.1);
    }
    if !notes.is_empty() {
        note += &format!("; {}", notes.join("; "));
    }
    if off_skin.0 == 0 && notes.is_empty() {
        note.clear();
    }
    Ok((out, method, scale, note, used))
}

/// A rigid piece on four nodes: every vertex takes the affine field of their tetrahedron at
/// the piece's centroid (its barycentric weights and their constant gradients), quantised as
/// the sidecar stores them, so the piece moves with the four nodes' rigid motion and never
/// warps; its offsets are measured with the quantised weights (rest exact).
pub fn frame_bind(ids: &[u32], rest: &[Vec3], verts: &[Vec3], nrms: &[Vec3]) -> Result<Vec<Vert>, String> {
    let [a, b, c, d] = ids[..] else {
        return Err(format!("one frame needs four nodes, the part has {}", ids.len()));
    };
    let p = [a, b, c, d].map(|i| rest[i as usize].as_dvec3());
    let e = DMat3::from_cols(p[1] - p[0], p[2] - p[0], p[3] - p[0]);
    if e.determinant().abs() < 1e-6 {
        return Err("its four nodes are coplanar".into());
    }
    let inv = e.inverse();
    let x = verts.iter().map(|v| v.as_dvec3()).sum::<DVec3>() / verts.len().max(1) as f64;
    let l = inv * (x - p[0]);
    let mut lam = [1.0 - l.x - l.y - l.z, l.x, l.y, l.z];
    // A piece centred well outside its tetrahedron (a seat a hub carries) is anchored at the
    // tetrahedron's centroid instead: the same rigid frame, weights within the sidecar's range.
    if lam.iter().any(|&a| !(-1.0..=2.0).contains(&a)) {
        lam = [0.25; 4];
    }
    let r = inv.transpose();
    let g = [-(r.x_axis + r.y_axis + r.z_axis), r.x_axis, r.y_axis, r.z_axis];
    let n0 = DVec3::Y;
    let t = n0.any_orthonormal_vector();
    let bb = n0.cross(t);
    let qa = flexskin::quantise(&lam, flexskin::Q_A, 1.0).ok_or_else(|| format!("weights {lam:?} out of the sidecar's range"))?;
    let qt = flexskin::quantise(&g.map(|v| v.dot(t)), flexskin::Q_D, 0.0).ok_or("gradients out of the sidecar's range")?;
    let qb = flexskin::quantise(&g.map(|v| v.dot(bb)), flexskin::Q_D, 0.0).ok_or("gradients out of the sidecar's range")?;
    let w: Vec<(u32, f32, f32, f32)> = (0..4).map(|k| (ids[k], qa[k], qt[k], qb[k])).collect();
    let (mut pp, mut u, mut v) = (DVec3::ZERO, DVec3::ZERO, DVec3::ZERO);
    for k in 0..4 {
        pp += p[k] * qa[k] as f64;
        u += p[k] * qt[k] as f64;
        v += p[k] * qb[k] as f64;
    }
    let wn = u.cross(v).normalize();
    let un = u.normalize();
    let vn = wn.cross(un);
    let basis = DMat3::from_cols(u, v, wn);
    Ok(verts
        .iter()
        .zip(nrms)
        .map(|(x, n)| {
            let dd = x.as_dvec3() - pp;
            let cn = basis.transpose() * n.as_dvec3().normalize_or(DVec3::Y);
            Vert {
                w: w.clone(),
                off: [dd.dot(un) as f32, dd.dot(vn) as f32, dd.dot(wn) as f32],
                nrm: [cn.x as f32, cn.y as f32, cn.z as f32],
            }
        })
        .collect())
}

/// The measures of one bound mesh (see [`MeshReport`]).
#[allow(clippy::too_many_arguments)]
fn mesh_report(m: &crate::glb::Mesh, mi: &MeshInfo, part: &str, method: Method, scale: f64, note: String, pool: &[u32], used: usize, rest: &[Vec3], vp: &[Vec3], verts: &[Vert]) -> MeshReport {
    let mut err: f64 = 0.0;
    let mut amp: f64 = 0.0;
    let mut off = 0;
    let mut near3 = Vec::with_capacity(vp.len());
    let pos: Vec<Vec3> = pool.iter().map(|&i| rest[i as usize]).collect();
    for (x, v) in vp.iter().zip(verts) {
        let (q, _) = flexskin::eval(&v.w, v.off, v.nrm, rest);
        let e = q.distance(*x) as f64;
        err = if e.is_finite() { err.max(e) } else { f64::INFINITY };
        amp = amp.max(flexskin::amplification(v));
        off += v.w.iter().filter(|e| !pool.contains(&e.0)).count();
        let mut d: Vec<f32> = pos.iter().map(|p| p.distance(*x)).collect();
        d.sort_by(f32::total_cmp);
        near3.push(d.get(2).or(d.last()).copied().unwrap_or(f32::MAX) as f64);
    }
    near3.sort_by(f64::total_cmp);
    let q = |f: f64| near3.get(((near3.len().max(1) - 1) as f64 * f) as usize).copied().unwrap_or(0.0);
    MeshReport {
        mesh: m.name.clone(),
        fe_part: mi.part.clone(),
        part: part.to_string(),
        method,
        note,
        vertices: vp.len(),
        triangles: m.prims.iter().map(|p| p.idx.len() / 3).sum(),
        pool: used,
        scale,
        rest_err_m: err,
        amp_max: amp,
        near3_p50_m: q(0.5),
        near3_max_m: q(1.0),
        far: near3.iter().filter(|&&d| d > FAR_M).count(),
        off_part: off,
        lead_max_m: verts.iter().map(|v| Vec3::from_array(v.off).length() as f64).fold(0.0, f64::max),
    }
}

impl BindReport {
    /// One line a mesh, then the totals.
    pub fn text(&self) -> String {
        let mut o = String::from("bind: mesh, part, method, vertices, pool, kernel scale, rest err mm, amp max, 3rd-nearest node p50/max m, far, lead mm, note\n");
        for r in &self.meshes {
            o += &format!(
                "  {:<28} {:<22} {:<6} {:>6} {:>4} {:>5.2} {:>7.4} {:>5.2} {:.3}/{:.3} {:>5} {:>4.0} {}\n",
                r.mesh, r.part, format!("{:?}", r.method).to_lowercase(), r.vertices, r.pool, r.scale, r.rest_err_m * 1e3, r.amp_max, r.near3_p50_m, r.near3_max_m, r.far, r.lead_max_m * 1e3, r.note
            );
        }
        o += &format!(
            "bind: {} meshes, {} vertices, {} triangles, {} entries; unweighted {}; entries off their part {}; rest error max {:.4} mm ({}); vertices past {FAR_M} m from their part's third-nearest node {}\n",
            self.meshes.len(), self.vertices, self.triangles, self.entries, self.unweighted, self.off_part, self.rest_err_max_m * 1e3, self.rest_err_mesh, self.far
        );
        o += &super::glass::text(&self.glass);
        o
    }
}
