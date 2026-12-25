//! Reads a car's drawing from the `.glb` the Kit exports: triangles with normals, colours and
//! materials. Only what that exporter writes is understood.

use glam::Vec3;
use serde_json::Value;

/// What a surface looks like.
#[derive(Clone, Debug, PartialEq)]
pub struct Look {
    pub name: String,
    pub color: [f32; 4],
    pub metallic: f32,
    pub rough: f32,
    /// How much clear lacquer lies on it.
    pub coat: f32,
    /// Seen through.
    pub clear: bool,
}

/// One corner of a drawing's triangle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Corner {
    pub at: Vec3,
    pub normal: Vec3,
    pub tint: [u8; 4],
}

#[derive(Clone, Debug)]
pub struct Drawn {
    pub name: String,
    pub corners: Vec<Corner>,
    pub tris: Vec<[u32; 3]>,
    /// Each triangle's look.
    pub look: Vec<u8>,
}

fn u32_at(b: &[u8], at: usize) -> Option<usize> {
    let four = b.get(at..at + 4)?;
    Some(u32::from_le_bytes(four.try_into().ok()?) as usize)
}

struct File<'a> {
    json: Value,
    bin: &'a [u8],
}

impl File<'_> {
    /// Accessor `k`: its numbers, and how many of them make one element.
    fn numbers(&self, k: &Value) -> Option<(Vec<f32>, usize)> {
        let a = &self.json["accessors"][k.as_u64()? as usize];
        let view = &self.json["bufferViews"][a["bufferView"].as_u64()? as usize];
        let of = |v: &Value, k: &str| v[k].as_u64().unwrap_or(0) as usize;
        let from = of(view, "byteOffset") + of(a, "byteOffset");
        let each = match a["type"].as_str()? {
            "SCALAR" => 1,
            "VEC2" => 2,
            "VEC3" => 3,
            "VEC4" => 4,
            _ => return None,
        };
        let size = match of(a, "componentType") {
            5121 => 1,
            5123 => 2,
            5125 | 5126 => 4,
            _ => return None,
        };
        let n = of(a, "count") * each;
        let packed = view["byteStride"].is_null() || of(view, "byteStride") == size * each;
        let bytes = self.bin.get(from..from + n * size).filter(|_| packed)?;
        let read = |b: &[u8]| match (b.len(), of(a, "componentType")) {
            (1, _) => b[0] as f32 / 255.0,
            (2, _) => u16::from_le_bytes([b[0], b[1]]) as f32,
            (_, 5126) => f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
            // Exact below 2^24: no mesh of a car has as many corners.
            _ => u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32,
        };
        Some((bytes.chunks_exact(size).map(read).collect(), each))
    }
}

/// Every mesh of the drawing, and the looks they share.
pub fn read(bytes: &[u8]) -> Result<(Vec<Drawn>, Vec<Look>), String> {
    let bad = |what: &str| format!("not a drawing of the Kit: {what}");
    let long = u32_at(bytes, 12).ok_or(bad("too short"))?;
    let text = bytes.get(20..20 + long).ok_or(bad("too short"))?;
    let json: Value = serde_json::from_slice(text).map_err(|e| bad(&e.to_string()))?;
    let bin = bytes.get(28 + long..).ok_or(bad("no data"))?;
    let f = File { json, bin };
    let list = |v: &Value| v.as_array().cloned().unwrap_or_default();
    let look = |m: &Value| {
        let p = &m["pbrMetallicRoughness"];
        let of = |v: &Value, d: f32| v.as_f64().map_or(d, |x| x as f32);
        let coat = &m["extensions"]["KHR_materials_clearcoat"]["clearcoatFactor"];
        Look {
            name: m["name"].as_str().unwrap_or("").into(),
            color: [0, 1, 2, 3].map(|c| of(&p["baseColorFactor"][c], 1.0)),
            metallic: of(&p["metallicFactor"], 1.0),
            rough: of(&p["roughnessFactor"], 1.0),
            coat: of(coat, 0.0),
            clear: m["alphaMode"] == "BLEND",
        }
    };
    let looks: Vec<Look> = list(&f.json["materials"]).iter().map(look).collect();
    if list(&f.json["nodes"]).iter().any(|n| {
        ["matrix", "scale", "rotation"]
            .iter()
            .any(|k| !n[k].is_null())
            && !n["mesh"].is_null()
    }) {
        return Err(bad("a mesh with a place of its own"));
    }
    let mut all = Vec::new();
    for m in list(&f.json["meshes"]) {
        let name = m["name"].as_str().unwrap_or("").to_string();
        let mut d = Drawn {
            name: name.clone(),
            corners: Vec::new(),
            tris: Vec::new(),
            look: Vec::new(),
        };
        for p in list(&m["primitives"]) {
            let get = |k: &Value, n: usize| {
                let got = f.numbers(k).filter(|g| g.1 == n);
                got.map(|g| g.0).ok_or(bad(&name))
            };
            let at = get(&p["attributes"]["POSITION"], 3)?;
            let normal = get(&p["attributes"]["NORMAL"], 3)?;
            let tint = f.numbers(&p["attributes"]["COLOR_0"]);
            let first = d.corners.len() as u32;
            for (i, (a, n)) in at.chunks(3).zip(normal.chunks(3)).enumerate() {
                let mut rgba = [255; 4];
                if let Some((t, each)) = &tint {
                    for (to, v) in rgba.iter_mut().zip(&t[i * each..(i + 1) * each]) {
                        *to = (v * 255.0).round() as u8;
                    }
                }
                d.corners.push(Corner {
                    at: Vec3::from_slice(a),
                    normal: Vec3::from_slice(n).normalize_or(Vec3::Y),
                    tint: rgba,
                });
            }
            let ids = get(&p["indices"], 1)?;
            let look = p["material"].as_u64().ok_or(bad("no material"))? as u8;
            for t in ids.chunks_exact(3) {
                d.tris.push([0, 1, 2].map(|c| first + t[c] as u32));
                d.look.push(look);
            }
        }
        all.push(d);
    }
    Ok((all, looks))
}
