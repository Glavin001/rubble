//! Recordings for the replay page (`tools/crash-replay`).

use engine_crash::{Ledger, Model, Sim};
use glam::DVec3;
use serde_json::{json, Value};

/// Positions, strain and energy at moments of a run.
pub struct Recording {
    title: String,
    /// One line on what is being shown.
    note: String,
    part_names: Vec<String>,
    tris: Vec<[u32; 3]>,
    part: Vec<u16>,
    t: Vec<f64>,
    x: Vec<Vec<DVec3>>,
    strain: Vec<Vec<f32>>,
    energy: Vec<Ledger>,
    /// Facts to print beside it.
    pub facts: Vec<(String, String)>,
}

impl Recording {
    pub fn new(title: &str, note: &str, m: &Model) -> Self {
        Recording {
            title: title.into(),
            note: note.into(),
            part_names: m.parts.clone(),
            tris: m.tris.iter().map(|t| t.v).collect(),
            part: m.tris.iter().map(|t| t.part).collect(),
            t: Vec::new(),
            x: Vec::new(),
            strain: Vec::new(),
            energy: Vec::new(),
            facts: Vec::new(),
        }
    }
    pub fn frame(&mut self, s: &Sim) {
        self.t.push(s.time);
        self.x.push(s.x.clone());
        self.strain.push(s.strain());
        self.energy.push(s.ledger);
    }
    pub fn fact(&mut self, name: &str, value: String) {
        self.facts.push((name.into(), value));
    }
    /// The page's format: whole numbers, positions in steps of the scene's size / 65535.
    pub fn json(&self) -> Value {
        let (lo, hi) = self
            .x
            .iter()
            .flatten()
            .fold((DVec3::MAX, DVec3::MIN), |(l, h), &p| (l.min(p), h.max(p)));
        let unit = (hi - lo).max_element() / 65535.0;
        let pos: Vec<u8> = self
            .x
            .iter()
            .flatten()
            .flat_map(|p| ((*p - lo) / unit).to_array())
            .flat_map(|v| (v.round() as u16).to_le_bytes())
            .collect();
        let strain: Vec<u8> = self
            .strain
            .iter()
            .flatten()
            .map(|s| (s.sqrt() * 255.0).min(255.0) as u8)
            .collect();
        let each = |f: fn(&Ledger) -> f64| {
            self.energy
                .iter()
                .map(|l| (f(l) * 10.0).round() / 10.0)
                .collect::<Vec<_>>()
        };
        json!({
            "title": self.title, "note": self.note, "parts": self.part_names, "facts": self.facts,
            "points": self.x[0].len(), "tris": self.tris.concat(), "part": self.part,
            "t": self.t.iter().map(|t| (t * 1e7).round() / 1e7).collect::<Vec<_>>(),
            "origin": lo.to_array(), "unit": unit, "pos": base64(&pos), "strain": base64(&strain),
            "energy": {
                "motion": each(|l| l.kinetic), "bending": each(|l| l.plastic), "springing": each(|l| l.elastic + l.pressed),
                "rubbing": each(|l| l.friction), "ringing": each(|l| l.damping), "contact": each(|l| l.contact),
            },
        })
    }
    pub fn save(&self, path: &std::path::Path) -> std::io::Result<()> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        std::fs::write(path, self.json().to_string())
    }
}

/// Write `list.json`, the page's menu, for every recording in a folder.
pub fn menu(dir: &std::path::Path) -> std::io::Result<()> {
    let mut all = Vec::new();
    for f in std::fs::read_dir(dir)? {
        let name = f?.file_name().to_string_lossy().into_owned();
        if name.ends_with(".json") && name != "list.json" {
            let v: Value = serde_json::from_str(&std::fs::read_to_string(dir.join(&name))?)?;
            all.push((name, v["title"].as_str().unwrap_or("").to_string()));
        }
    }
    all.sort();
    std::fs::write(dir.join("list.json"), json!(all).to_string())
}

fn base64(b: &[u8]) -> String {
    const A: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut s = String::with_capacity(b.len().div_ceil(3) * 4);
    for c in b.chunks(3) {
        let v = c.iter().fold(0u32, |v, &b| v << 8 | b as u32) << (8 * (3 - c.len()));
        for k in 0..4 {
            s.push(if k <= c.len() {
                A[(v >> (18 - 6 * k) & 63) as usize] as char
            } else {
                '='
            });
        }
    }
    s
}
