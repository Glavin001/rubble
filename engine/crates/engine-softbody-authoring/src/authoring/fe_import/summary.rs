//! The neutral summary of a finite-element car (format 2, `engine/docs/fe-import.md` "The
//! neutral summary"): `model.json` (parts, materials, joins, axles, mass), `nodes.f32` (x, y,
//! z, mass per node, contiguous per part), `tris.u32` (three global node indices per
//! triangle, contiguous per part) and, from format 2, `welds.f32` / `welds.u32` (per weld its
//! point, the gap it spans, its two parts and kind: [`Weld`]). SI units, Rubble's axes.
//! Loaded whole: the 2012 Camry is 2.3 M nodes (37 MB) and 4 M triangles (48 MB). Format 1
//! (no weld files) still loads, with no welds: its cuts join walls within 4 mm only.

pub use super::cut::CutMesh;
use glam::DVec3;
use serde::Deserialize;
use std::collections::HashMap;
use std::ops::Range;
use std::path::Path;

/// `model.json`. Keys the reduction does not read are ignored (the reader may add more).
#[derive(Clone, Debug, Deserialize)]
pub struct Model {
    pub format: u32,
    #[serde(default)]
    pub name: String,
    pub mass: MassInfo,
    pub axles: Vec<Axle>,
    #[serde(default)]
    pub wheelbase_m: f64,
    #[serde(default)]
    pub length_m: f64,
    #[serde(default)]
    pub width_m: f64,
    #[serde(default)]
    pub height_m: f64,
    pub parts: Vec<FePart>,
    #[serde(default)]
    pub joins: Vec<Join>,
    #[serde(default)]
    pub notes: Vec<String>,
    /// Points that must keep a node of their own (a kit vehicle's hinges, latches, mounts and
    /// member joints, `engine_vehiclegen::kit::HardPoint`): seeds of the placement, so steel
    /// added elsewhere does not move them. A converted model has none.
    #[serde(default)]
    pub hard_points: Vec<HardPoint>,
}

/// One hard point: its name, the id of the part it is on, its place (m).
#[derive(Clone, Debug, Deserialize)]
pub struct HardPoint {
    pub name: String,
    pub part: i64,
    pub pos_m: [f64; 3],
}

#[derive(Clone, Debug, Deserialize)]
pub struct MassInfo {
    pub total_kg: f64,
    pub cg_m: [f64; 3],
    pub inertia_kgm2: Inertia,
}

/// About the CG, Rubble's axes; products are the tensor's (I_xy = -Σ m x y).
#[derive(Clone, Copy, Debug, Deserialize)]
pub struct Inertia {
    pub xx: f64,
    pub yy: f64,
    pub zz: f64,
    pub xy: f64,
    pub xz: f64,
    pub yz: f64,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Axle {
    pub z_m: f64,
    #[serde(default)]
    pub track_m: f64,
    pub wheel_centres_m: Vec<[f64; 3]>,
    pub tyre_radius_m: f64,
    #[serde(default)]
    pub how: String,
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct Material {
    #[serde(default)]
    pub model: String,
    #[serde(default)]
    pub density: Option<f64>,
    #[serde(default)]
    pub e_pa: Option<f64>,
    #[serde(default)]
    pub yield_pa: Option<f64>,
    #[serde(default)]
    pub flow_pa: Option<f64>,
    /// Cowper-Symonds C (1/s) and p.
    #[serde(default)]
    pub cs_c: Option<f64>,
    #[serde(default)]
    pub cs_p: Option<f64>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct FePart {
    pub id: i64,
    #[serde(default)]
    pub name: String,
    /// `shell`, `solid`, `beam`, `empty` ...
    pub kind: String,
    #[serde(default)]
    pub material: Option<Material>,
    #[serde(default)]
    pub thickness_m: Option<f64>,
    pub mass_kg: f64,
    #[serde(default)]
    pub added_mass_kg: f64,
    #[serde(default)]
    pub centroid_m: Option<[f64; 3]>,
    #[serde(default)]
    pub box_lo_m: Option<[f64; 3]>,
    #[serde(default)]
    pub box_hi_m: Option<[f64; 3]>,
    #[serde(default)]
    pub area_m2: Option<f64>,
    pub node_start: usize,
    pub node_count: usize,
    pub tri_start: usize,
    pub tri_count: usize,
    #[serde(default)]
    pub excluded: Option<String>,
    /// The part whose steel this part's is judged with as a member or a panel (a kit member's
    /// wall run names its member); none: its own.
    #[serde(default)]
    pub shape_of: Option<String>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Join {
    pub a: i64,
    pub b: i64,
    pub kind: String,
    #[serde(default)]
    pub count: u64,
    #[serde(default)]
    pub points_m: Vec<[f64; 3]>,
    #[serde(default)]
    pub joint: Option<JointInfo>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct JointInfo {
    #[serde(rename = "type")]
    pub ty: String,
    #[serde(default)]
    pub axis: Option<[f64; 3]>,
}

impl FePart {
    /// Element mass and added mass (kg).
    pub fn total_kg(&self) -> f64 {
        self.mass_kg + self.added_mass_kg
    }
    pub fn mat(&self) -> Material {
        self.material.clone().unwrap_or_default()
    }
    pub fn lo(&self) -> DVec3 {
        DVec3::from_array(self.box_lo_m.unwrap_or([0.0; 3]))
    }
    pub fn hi(&self) -> DVec3 {
        DVec3::from_array(self.box_hi_m.unwrap_or([0.0; 3]))
    }
    pub fn centroid(&self) -> DVec3 {
        self.centroid_m
            .map(DVec3::from_array)
            .unwrap_or(0.5 * (self.lo() + self.hi()))
    }
    /// A deformable metal sheet: a shell of steel or aluminium (density over 2,600 kg/m³,
    /// modulus over 50 GPa), not rigid, null or elastic.
    pub fn is_metal_shell(&self) -> bool {
        let m = self.mat();
        self.kind == "shell"
            && !matches!(m.model.as_str(), "RIGID" | "NULL" | "ELASTIC" | "")
            && m.density.unwrap_or(0.0) > 2600.0
            && m.e_pa.unwrap_or(0.0) > 5e10
    }
    /// Glass: a shell of 2,300-2,600 kg/m³ and 50-90 GPa.
    pub fn is_glass(&self) -> bool {
        let m = self.mat();
        let d = m.density.unwrap_or(0.0);
        let e = m.e_pa.unwrap_or(0.0);
        self.kind == "shell" && (2300.0..=2600.0).contains(&d) && (5e10..=9e10).contains(&e)
    }
}

/// One weld between two parts (format 2): a spot weld's node pair, a weld set's or nodal rigid
/// body's nearest pair of the two parts' nodes, a weld beam or hex end to end, a tied node to
/// its master node.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Weld {
    pub pos: [f32; 3],
    /// The gap it spans (m).
    pub gap_m: f32,
    /// The two parts (indices into `model.parts`, a < b).
    pub parts: [u32; 2],
    /// 0 spot weld, 1 nodal rigid body, 2 weld element, 3 tied contact.
    pub kind: u32,
}

/// The files, loaded.
pub struct Summary {
    pub model: Model,
    /// Every weld between two parts (empty for a format 1 summary).
    pub welds: Vec<Weld>,
    /// x, y, z (m), mass (kg) per summary node.
    pub nodes: Vec<[f32; 4]>,
    pub tris: Vec<[u32; 3]>,
    /// Each summary node's part (index into `model.parts`).
    pub node_part: Vec<u32>,
    /// Part id to index.
    pub part_index: HashMap<i64, usize>,
}

fn read_words(path: &Path) -> Result<Vec<[u8; 4]>, String> {
    let b = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if b.len() % 4 != 0 {
        return Err(format!("{}: {} bytes, not whole 4-byte words", path.display(), b.len()));
    }
    Ok(b.chunks_exact(4).map(|c| [c[0], c[1], c[2], c[3]]).collect())
}

impl Summary {
    /// Read `dir/model.json`, `dir/nodes.f32` and `dir/tris.u32`, and validate them.
    pub fn load(dir: &Path) -> Result<Summary, String> {
        let mj = dir.join("model.json");
        let text = std::fs::read_to_string(&mj).map_err(|e| format!("{}: {e}", mj.display()))?;
        let model: Model =
            serde_json::from_str(&text).map_err(|e| format!("{}: {e}", mj.display()))?;
        let w = read_words(&dir.join("nodes.f32"))?;
        if w.len() % 4 != 0 {
            return Err("nodes.f32: not whole (x, y, z, mass) records".into());
        }
        let nodes: Vec<[f32; 4]> = w
            .chunks_exact(4)
            .map(|c| [0, 1, 2, 3].map(|k| f32::from_le_bytes(c[k])))
            .collect();
        drop(w);
        let w = read_words(&dir.join("tris.u32"))?;
        if w.len() % 3 != 0 {
            return Err("tris.u32: not whole triangles".into());
        }
        let tris: Vec<[u32; 3]> = w
            .chunks_exact(3)
            .map(|c| [0, 1, 2].map(|k| u32::from_le_bytes(c[k])))
            .collect();
        drop(w);
        let format = model.format;
        let mut s = Summary::new(model, nodes, tris)?;
        if format >= 2 {
            let f = read_words(&dir.join("welds.f32"))?;
            let u = read_words(&dir.join("welds.u32"))?;
            if f.len() % 4 != 0 || u.len() % 3 != 0 || f.len() / 4 != u.len() / 3 {
                return Err(format!("welds.f32 ({} words) and welds.u32 ({} words): not one (x, y, z, gap) and one (a, b, kind) per weld", f.len(), u.len()));
            }
            let np = s.model.parts.len() as u32;
            for (a, b) in f.chunks_exact(4).zip(u.chunks_exact(3)) {
                let x = [0, 1, 2, 3].map(|k| f32::from_le_bytes(a[k]));
                let y = [0, 1, 2].map(|k| u32::from_le_bytes(b[k]));
                if !x.iter().all(|v| v.is_finite()) || x[3] < 0.0 || y[0] >= np || y[1] >= np || y[2] > 3 {
                    return Err(format!("weld {}: {x:?} {y:?} out of range", s.welds.len()));
                }
                s.welds.push(Weld { pos: [x[0], x[1], x[2]], gap_m: x[3], parts: [y[0].min(y[1]), y[0].max(y[1])], kind: y[2] });
            }
        }
        Ok(s)
    }

    /// The summary from its parts (validated).
    pub fn new(model: Model, nodes: Vec<[f32; 4]>, tris: Vec<[u32; 3]>) -> Result<Summary, String> {
        let mut part_index = HashMap::new();
        let mut node_part = vec![u32::MAX; nodes.len()];
        for (pi, p) in model.parts.iter().enumerate() {
            if part_index.insert(p.id, pi).is_some() {
                return Err(format!("part {} twice", p.id));
            }
            let (n, t) = (p.node_start..p.node_start + p.node_count, p.tri_start..p.tri_start + p.tri_count);
            if n.end > nodes.len() || t.end > tris.len() {
                return Err(format!(
                    "part {} ({}): nodes {n:?} or triangles {t:?} past the files ({} nodes, {} triangles)",
                    p.id,
                    p.name,
                    nodes.len(),
                    tris.len()
                ));
            }
            for i in n {
                if node_part[i] != u32::MAX {
                    return Err(format!("summary node {i} in two parts"));
                }
                node_part[i] = pi as u32;
            }
        }
        if let Some(i) = node_part.iter().position(|&p| p == u32::MAX) {
            return Err(format!("summary node {i} is in no part"));
        }
        let s = Summary {
            model,
            welds: Vec::new(),
            nodes,
            tris,
            node_part,
            part_index,
        };
        s.validate()?;
        Ok(s)
    }

    /// The format, finite positions and masses, triangle indices in range, the node masses'
    /// total against `mass.total_kg`, two wheels per axle.
    pub fn validate(&self) -> Result<(), String> {
        let m = &self.model;
        if !(1..=2).contains(&m.format) {
            return Err(format!("summary format {} (the reduction reads formats 1 and 2)", m.format));
        }
        if let Some((i, n)) = self
            .nodes
            .iter()
            .enumerate()
            .find(|(_, n)| !n.iter().all(|x| x.is_finite()) || n[3] < 0.0)
        {
            return Err(format!("summary node {i}: {n:?} is not finite or has negative mass"));
        }
        let nn = self.nodes.len() as u32;
        if let Some(t) = self.tris.iter().position(|t| t.iter().any(|&i| i >= nn)) {
            return Err(format!("triangle {t}: a node index past {nn}"));
        }
        let total = self.node_mass_total();
        if (total - m.mass.total_kg).abs() > 1e-4 * m.mass.total_kg.max(1.0) {
            return Err(format!(
                "node masses total {total:.4} kg against mass.total_kg {:.4}",
                m.mass.total_kg
            ));
        }
        if m.axles.len() < 2 || m.axles.iter().any(|a| a.wheel_centres_m.len() != 2) {
            return Err(format!(
                "{} axles with {:?} wheels: the reduction needs two axles of two wheels",
                m.axles.len(),
                m.axles.iter().map(|a| a.wheel_centres_m.len()).collect::<Vec<_>>()
            ));
        }
        Ok(())
    }

    pub fn pos(&self, i: usize) -> DVec3 {
        let n = self.nodes[i];
        DVec3::new(n[0] as f64, n[1] as f64, n[2] as f64)
    }
    pub fn mass(&self, i: usize) -> f64 {
        self.nodes[i][3] as f64
    }
    pub fn part_nodes(&self, pi: usize) -> Range<usize> {
        let p = &self.model.parts[pi];
        p.node_start..p.node_start + p.node_count
    }
    pub fn part_tris(&self, pi: usize) -> Range<usize> {
        let p = &self.model.parts[pi];
        p.tri_start..p.tri_start + p.tri_count
    }
    /// Σ node mass (kg), in f64.
    pub fn node_mass_total(&self) -> f64 {
        self.nodes.iter().map(|n| n[3] as f64).sum()
    }
    /// The part's node mass (kg) as the files hold it.
    pub fn part_node_mass(&self, pi: usize) -> f64 {
        self.part_nodes(pi).map(|i| self.mass(i)).sum()
    }

    /// The mesh as the strength module cuts it ([`CutMesh`]): a part's steel counts when it
    /// is a deformable metal shell, not excluded, with a gauge and a yield stress (its flow
    /// stress the yield where the deck gives no curve).
    pub fn cut_mesh(&self) -> CutMesh {
        let mut tri_part = vec![0u32; self.tris.len()];
        for pi in 0..self.model.parts.len() {
            for t in self.part_tris(pi) {
                tri_part[t] = pi as u32;
            }
        }
        let ps = &self.model.parts;
        let mat = |p: &FePart, f: fn(&Material) -> Option<f64>| f(&p.mat()).unwrap_or(0.0) as f32;
        let steel = |p: &FePart| {
            let m = p.mat();
            p.excluded.is_none() && p.is_metal_shell() && p.thickness_m.unwrap_or(0.0) > 0.0 && m.yield_pa.unwrap_or(0.0) > 0.0
        };
        CutMesh {
            positions: self.nodes.iter().map(|n| [n[0], n[1], n[2]]).collect(),
            triangles: self.tris.clone(),
            tri_part,
            part_thickness_m: ps.iter().map(|p| p.thickness_m.unwrap_or(0.0) as f32).collect(),
            part_flow_pa: ps.iter().map(|p| mat(p, |m| m.flow_pa.or(m.yield_pa))).collect(),
            part_yield_pa: ps.iter().map(|p| mat(p, |m| m.yield_pa)).collect(),
            part_e_pa: ps.iter().map(|p| mat(p, |m| m.e_pa)).collect(),
            part_cs: ps.iter().map(|p| [mat(p, |m| m.cs_c), mat(p, |m| m.cs_p)]).collect(),
            part_steel: ps.iter().map(steel).collect(),
            part_shape_of: ps.iter().enumerate().map(|(i, p)| p.shape_of.as_ref().and_then(|s| ps.iter().position(|q| &q.name == s)).unwrap_or(i) as u32).collect(),
            welds: self.welds.iter().map(|w| (w.pos, w.gap_m, w.parts)).collect(),
        }
    }
}

/// A uniform grid over points for neighbour queries.
pub struct Grid {
    inv: f64,
    map: HashMap<[i32; 3], Vec<u32>>,
    pub pts: Vec<DVec3>,
}

impl Grid {
    pub fn new(pts: Vec<DVec3>, cell: f64) -> Grid {
        let inv = 1.0 / cell;
        let mut map: HashMap<[i32; 3], Vec<u32>> = HashMap::new();
        for (i, p) in pts.iter().enumerate() {
            map.entry(Self::key(inv, *p)).or_default().push(i as u32);
        }
        Grid { inv, map, pts }
    }
    fn key(inv: f64, p: DVec3) -> [i32; 3] {
        [(p.x * inv).floor() as i32, (p.y * inv).floor() as i32, (p.z * inv).floor() as i32]
    }
    /// Every point within `r` of `p`, in a fixed order (cells by x, y, z; points by index).
    pub fn within(&self, p: DVec3, r: f64, mut f: impl FnMut(u32, f64)) {
        let lo = Self::key(self.inv, p - DVec3::splat(r));
        let hi = Self::key(self.inv, p + DVec3::splat(r));
        for x in lo[0]..=hi[0] {
            for y in lo[1]..=hi[1] {
                for z in lo[2]..=hi[2] {
                    if let Some(v) = self.map.get(&[x, y, z]) {
                        for &i in v {
                            let d = self.pts[i as usize].distance(p);
                            if d <= r {
                                f(i, d);
                            }
                        }
                    }
                }
            }
        }
    }
    /// The nearest point within `r` (ties: the lower index).
    pub fn nearest(&self, p: DVec3, r: f64) -> Option<(u32, f64)> {
        let mut best: Option<(u32, f64)> = None;
        self.within(p, r, |i, d| {
            if best.is_none_or(|(j, e)| d < e || (d == e && i < j)) {
                best = Some((i, d));
            }
        });
        best
    }
    /// The distance to the nearest point, at most `r` (r when none is nearer).
    pub fn dist(&self, p: DVec3, r: f64) -> f64 {
        self.nearest(p, r).map_or(r, |x| x.1)
    }
}
