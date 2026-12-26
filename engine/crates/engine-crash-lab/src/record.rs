//! Recordings for the replay page (`tools/crash-replay`).

use engine_crash::{Ledger, Model, Sim};
use glam::DVec3;
use serde_json::{json, Value};

/// What the ground's part is called.
pub const GROUND: &str = "ground";
/// How far from its middle a recording follows things (m).
const FAR: f64 = 25.0;
/// The page has this many paints to tell parts apart, two of them for cars too; then come
/// concrete, tyres, glass, bare metal and the heavy things under the hood.
const PAINTS: usize = 7;

fn paint_of(part: &str, car: usize) -> u8 {
    let is = |names: &[&str]| names.iter().any(|n| part.starts_with(n));
    let painted = [
        "body_side_outer",
        "bumper_cover",
        "door_front_outer",
        "door_rear_outer",
        "fender",
        "hood_outer",
        "roof_panel",
        "trunk_outer",
        "a_pillar",
        "c_pillar",
        "roof_rail",
        "sill",
    ];
    if is(&painted) {
        [0, 1, 3, 4][car % 4]
    } else if is(&["wall", "pole", "barrier"]) {
        PAINTS as u8
    } else if is(&["wheel_"]) {
        PAINTS as u8 + 1
    } else if is(&["glass", "headlamp", "tail_lamp"]) {
        PAINTS as u8 + 2
    } else if is(&["lump_"]) {
        PAINTS as u8 + 4
    } else {
        PAINTS as u8 + 3
    }
}

/// Positions, strain and energy at moments of a run.
pub struct Recording {
    title: String,
    /// One line on what is being shown.
    note: String,
    part_names: Vec<String>,
    /// The triangles shown: all but those of the ground, for which the page has its own.
    shown: Vec<usize>,
    tris: Vec<[u32; 3]>,
    part: Vec<u16>,
    /// Which of the page's paints each part has.
    paint: Vec<u8>,
    /// Whether anything in it stands on the ground, at height 0.
    ground: bool,
    /// The first shown triangle of each car, for the page to dress it.
    pub cars: Vec<usize>,
    /// Parts that never move: the view is not made to fit them.
    still: Vec<usize>,
    t: Vec<f64>,
    x: Vec<Vec<DVec3>>,
    /// The points there are besides those of the model, each by the one it was torn off: until then
    /// it is where that is. So the triangles are what they are in the end from the start.
    torn: Vec<u32>,
    /// When each was (s).
    tore: Vec<f64>,
    strain: Vec<Vec<f32>>,
    /// The shown triangles of glass that broke, when (s), and whether they fell to dice.
    broke: Vec<(usize, f64, bool)>,
    energy: Vec<Ledger>,
    /// Facts to print beside it.
    pub facts: Vec<(String, String)>,
    /// Moments worth going to (s), and what happens from then on.
    marks: Vec<(f64, String)>,
    /// Where the page looks from at first, as it names that; nothing leaves it to the page.
    pub view: Value,
}

impl Recording {
    pub fn new(title: &str, note: &str, m: &Model) -> Self {
        let is_ground = |k: &usize| m.parts[m.tris[*k].part as usize] == GROUND;
        let shown: Vec<usize> = (0..m.tris.len()).filter(|k| !is_ground(k)).collect();
        let fixed = |i: u32| {
            let held = m.ties.iter().find(|t| t.point == i);
            held.map_or(m.fixed.contains(&i), |t| m.bodies[t.body as usize].fixed)
        };
        let first = |p: usize| m.tris.iter().find(|t| t.part as usize == p);
        let still = |p: &usize| first(*p).is_some_and(|t| t.v.iter().all(|&i| fixed(i)));
        Recording {
            title: title.into(),
            note: note.into(),
            part_names: m.parts.clone(),
            tris: shown.iter().map(|&k| m.tris[k].v).collect(),
            part: shown.iter().map(|&k| m.tris[k].part).collect(),
            ground: shown.len() < m.tris.len(),
            cars: Vec::new(),
            still: (0..m.parts.len()).filter(still).collect(),
            paint: (0..m.parts.len()).map(|p| (p % PAINTS) as u8).collect(),
            shown,
            t: Vec::new(),
            x: Vec::new(),
            torn: Vec::new(),
            tore: Vec::new(),
            strain: Vec::new(),
            broke: Vec::new(),
            energy: Vec::new(),
            facts: Vec::new(),
            marks: Vec::new(),
            view: json!({}),
        }
    }
    pub fn frame(&mut self, s: &Sim) {
        self.t.push(s.time);
        self.x.push(s.x.clone());
        if s.tears.all.len() > self.torn.len() {
            self.torn = s.tears.all.iter().map(|t| t.from).collect();
            self.tore = s.tears.all.iter().map(|t| t.time).collect();
            self.tris = self.shown.iter().map(|&k| s.tris[k].v).collect();
        }
        let strain = s.strain();
        self.strain
            .push(self.shown.iter().map(|&k| strain[k]).collect());
        let broke = self
            .shown
            .iter()
            .map(|&k| (s.panes.since[k], s.panes.fell(k)));
        let broke = broke.enumerate().filter(|(_, (at, _))| at.is_finite());
        self.broke = broke.map(|(k, (at, dice))| (k, at, dice)).collect();
        self.energy.push(s.ledger);
    }
    /// These points of the model are one car's.
    pub fn car(&mut self, points: &std::ops::Range<usize>) {
        let own = |t: &[u32; 3]| points.contains(&(t[0] as usize));
        self.cars.extend(self.tris.iter().position(own));
    }
    /// Paint cars like cars. Where a part's name comes again, the next car begins.
    pub fn paint_cars(&mut self) {
        let mut seen = std::collections::BTreeMap::new();
        for (p, name) in self.part_names.iter().enumerate() {
            let car = seen.entry(name).and_modify(|n| *n += 1).or_insert(0);
            self.paint[p] = paint_of(name, *car);
        }
    }
    pub fn fact(&mut self, name: &str, value: String) {
        self.facts.push((name.into(), value));
    }
    pub fn mark(&mut self, t: f64, name: &str) {
        self.marks.push((t, name.into()));
    }
    /// Where all points are at a moment, those that are not yet torn off too.
    fn whole(&self, x: &[DVec3]) -> Vec<DVec3> {
        let mut all = x.to_vec();
        for &from in &self.torn[all.len() - self.x[0].len()..] {
            all.push(all[from as usize]);
        }
        all
    }
    /// The room that all of what is shown needs, but no more than [`FAR`] from where it began: a
    /// door that flies off for a hundred metres would leave the cars steps of millimetres. What
    /// goes further stays at the edge.
    fn room(&self) -> (DVec3, DVec3) {
        let of = |x: &[DVec3]| {
            let all = self.tris.iter().flatten().map(|&i| x[i as usize]);
            all.fold((DVec3::MAX, DVec3::MIN), |(l, h), p| (l.min(p), h.max(p)))
        };
        let (l, h) = of(&self.whole(&self.x[0]));
        let (near, far) = ((l + h) / 2.0 - FAR, (l + h) / 2.0 + FAR);
        let all = self.x.iter().map(|x| of(&self.whole(x)));
        let (lo, hi) = all.fold((l, h), |a, b| (a.0.min(b.0), a.1.max(b.1)));
        (lo.max(near), hi.min(far))
    }
    /// The page's format: whole numbers, positions in steps of the scene's size / 65535.
    pub fn json(&self) -> Value {
        let (lo, hi) = self.room();
        let unit = (hi - lo).max_element() / 65535.0;
        // How far each has gone since the moment before, low bytes first and then high ones: that
        // packs to half the size.
        let step = |v: f64| v.round() as u16;
        let points = self.x[0].len() + self.torn.len();
        let mut last = vec![0u16; 3 * points];
        let mut pos = Vec::new();
        for x in &self.x {
            let now = self
                .whole(x)
                .into_iter()
                .flat_map(|p| ((p.clamp(lo, hi) - lo) / unit).to_array().map(step));
            let gone: Vec<[u8; 2]> = now
                .zip(&mut last)
                .map(|(now, last)| now.wrapping_sub(std::mem::replace(last, now)).to_le_bytes())
                .collect();
            pos.extend(gone.iter().map(|b| b[0]));
            pos.extend(gone.iter().map(|b| b[1]));
        }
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
            "title": self.title, "note": self.note, "parts": self.part_names, "facts": self.facts, "marks": self.marks, "view": self.view,
            "points": points, "torn": self.torn, "tore": self.tore.iter().map(|t| (t * 1e5).round() / 1e5).collect::<Vec<_>>(), "tris": self.tris.concat(), "part": self.part,
            "paint": self.paint, "still": self.still, "ground": self.ground, "cars": self.cars,
            "t": self.t.iter().map(|t| (t * 1e7).round() / 1e7).collect::<Vec<_>>(),
            "broke": self.broke.iter().map(|b| json!([b.0, (b.1 * 1e5).round() / 1e5, b.2 as u8])).collect::<Vec<_>>(),
            "origin": lo.to_array(), "unit": unit, "pos": packed(&pos), "strain": packed(&strain),
            "energy": {
                "motion": each(|l| l.kinetic), "bending": each(|l| l.plastic), "springing": each(|l| l.elastic + l.pressed),
                "denting": each(|l| l.dented), "rubbing": each(|l| l.friction), "ringing": each(|l| l.damping), "contact": each(|l| l.contact),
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
        if name.ends_with(".json") && name != "list.json" && name != "car.json" {
            let v: Value = serde_json::from_str(&std::fs::read_to_string(dir.join(&name))?)?;
            all.push((name, v["title"].as_str().unwrap_or("").to_string()));
        }
    }
    // By name, but 20 before 100.
    all.sort_by_key(|(name, _)| {
        let digits = |c: char| c.is_ascii_digit();
        let word = name.split(digits).next().unwrap_or("").to_string();
        let number: String = name.chars().filter(|&c| digits(c)).collect();
        (word, number.parse::<u64>().unwrap_or(0), name.clone())
    });
    std::fs::write(dir.join("list.json"), json!(all).to_string())
}

/// Deflated (zlib) and as text: a recording is mostly small numbers, and shrinks to under half.
fn packed(b: &[u8]) -> String {
    use std::io::Write;
    let mut z = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
    z.write_all(b).expect("memory takes it");
    base64(&z.finish().expect("memory takes it"))
}
pub fn base64(b: &[u8]) -> String {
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
