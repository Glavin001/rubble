//! Recordings for the replay page (`tools/crash-replay`).

use crate::paint::crumple::{self, Cell, Torn};
use engine_crash::model::{Tri, SKIN};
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
    /// How many points the model has.
    built: usize,
    /// The points there are besides those of the model, each by the one it was torn off: until then
    /// it is where that is. So the triangles are what they are in the end from the start.
    torn: Vec<u32>,
    /// When each was (s).
    tore: Vec<f64>,
    strain: Vec<Vec<f32>>,
    /// The shown triangles that broke, when (s), and how: glass that cracked (0) or fell to dice (1),
    /// and shreds of metal that were torn through (2).
    broke: Vec<(usize, f64, u8)>,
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
            built: 0,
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
        if self.x.is_empty() {
            self.built = s.x.len() - s.tears.all.len();
        }
        self.x.push(s.x.clone());
        if s.tears.all.len() > self.torn.len() {
            self.torn = s.tears.all.iter().map(|t| t.from).collect();
            self.tore = s.tears.all.iter().map(|t| t.time).collect();
            self.tris = self.shown.iter().map(|&k| s.tris[k].v).collect();
        }
        let strain = s.strain();
        self.strain
            .push(self.shown.iter().map(|&k| strain[k]).collect());
        let broke = self.shown.iter().enumerate();
        let broke = broke.filter(|(_, &k)| s.panes.since[k].is_finite());
        let how = |k: usize| match (s.panes.fell(k), s.is_metal(k)) {
            (false, _) => 0,
            (true, false) => 1,
            (true, true) => 2,
        };
        self.broke = broke.map(|(n, &k)| (n, s.panes.since[k], how(k))).collect();
        self.energy.push(s.ledger);
    }
    /// A moment of something else than the solver, that has moved the model's points to `x`. Those after
    /// them came off the ones that `torn` tells, and the triangles shown have the corners `tris`.
    pub fn moment(&mut self, t: f64, x: Vec<DVec3>, torn: &[u32], tris: Vec<[u32; 3]>) {
        if self.x.is_empty() {
            // Some may have come off at the first moment already.
            self.built = x.len() - torn.len();
        }
        self.tore.resize(torn.len(), t);
        self.torn = torn.to_vec();
        self.tris = tris;
        self.t.push(t);
        self.x.push(x);
        self.strain.push(vec![0.0; self.shown.len()]);
        self.energy.push(Ledger::default());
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
        for &from in &self.torn[all.len() - self.built..] {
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
        let points = self.built + self.torn.len();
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
            "broke": self.broke.iter().map(|b| json!([b.0, (b.1 * 1e5).round() / 1e5, b.2])).collect::<Vec<_>>(),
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

/// The numbers of a list.
fn numbers(v: &Value) -> Vec<f64> {
    let all = v.as_array().into_iter().flatten();
    all.filter_map(Value::as_f64).collect()
}

/// Puts the folds of the triangles that `on` says into a saved recording whose cars are all built as
/// `car` is, and tells how much that was.
pub fn fold(rec: &mut Value, car: &Model, on: &dyn Fn(&Tri) -> bool) -> String {
    let points = rec["points"].as_u64().expect("a recording") as usize;
    let whole = |k: &str| {
        numbers(&rec[k])
            .into_iter()
            .map(|v| v as u32)
            .collect::<Vec<_>>()
    };
    let (tris, from, cars) = (whole("tris"), whole("torn"), whole("cars"));
    let (t, when, unit) = (
        numbers(&rec["t"]),
        numbers(&rec["tore"]),
        rec["unit"].as_f64(),
    );
    let (unit, origin) = (
        unit.expect("a unit"),
        DVec3::from_slice(&numbers(&rec["origin"])),
    );
    let pos = unpacked(rec["pos"].as_str().expect("places"));
    let mut last = vec![0u16; 3 * points];
    let x: Vec<Vec<DVec3>> = pos
        .chunks(6 * points)
        .map(|f| {
            for (i, l) in last.iter_mut().enumerate() {
                *l = l.wrapping_add(u16::from_le_bytes([f[i], f[3 * points + i]]));
            }
            let at = |p: &[u16]| origin + DVec3::new(p[0] as f64, p[1] as f64, p[2] as f64) * unit;
            last.chunks(3).map(at).collect()
        })
        .collect();
    let own: Vec<&Tri> = car.tris.iter().collect();
    let first = cars.first().copied().unwrap_or(0) as usize;
    // Each triangle recorded is one of the car's, for all cars are built alike.
    let of = |k: usize| {
        let begin = cars.iter().rev().find(|&&c| c as usize <= k)?;
        own.get(k - *begin as usize).copied()
    };
    let none = &car.materials[0];
    let cells: Vec<Cell> = (0..tris.len() / 3)
        .map(|k| {
            let m = of(k).filter(|m| m.material != SKIN);
            Cell {
                v: [tris[3 * k], tris[3 * k + 1], tris[3 * k + 2]],
                thick: m.map_or(1e-3, |m| m.thick),
                metal: m.map_or(none, |m| &car.materials[m.material as usize]),
            }
        })
        .collect();
    let on: Vec<u32> = (first..cells.len())
        .filter(|&k| of(k).is_some_and(on))
        .map(|k| k as u32)
        .collect();
    let torn = Torn {
        first: points - from.len(),
        from: &from,
        when: &when,
    };
    let f = crumple::folds(&cells, &on, &x, &t, &torn);
    // In steps of a quarter of a millimetre, as places are.
    const FINEST: f64 = 0.25e-3;
    let mut last = vec![0u16; 3 * f.points];
    let mut shift = Vec::new();
    for m in &f.shift {
        let now = m
            .iter()
            .flat_map(|d| (*d / FINEST).to_array().map(|v| v.round() as i16 as u16));
        let gone: Vec<[u8; 2]> = now
            .zip(&mut last)
            .map(|(now, l)| now.wrapping_sub(std::mem::replace(l, now)).to_le_bytes())
            .collect();
        shift.extend(gone.iter().map(|b| b[0]));
        shift.extend(gone.iter().map(|b| b[1]));
    }
    let far = f
        .shift
        .iter()
        .flatten()
        .map(|d| d.length())
        .fold(0.0, f64::max);
    // As much more as has come off since the moment before.
    let mut had = vec![0u8; f.points];
    let worn = f.worn.iter().flat_map(|m| {
        let more: Vec<u8> = m.iter().zip(&had).map(|(w, h)| w - h).collect();
        had.copy_from_slice(m);
        more
    });
    let worn: Vec<u8> = worn.collect();
    let ids: Vec<u8> = f.ids.iter().flat_map(|i| i.to_le_bytes()).collect();
    let said = format!(
        "{} of {} cells have folds, up to {:.0} mm from flat",
        f.cells.len(),
        on.len(),
        1e3 * far
    );
    rec["folds"] = json!({"fine": crumple::FINE, "cells": f.cells, "points": f.points, "ids": packed(&ids), "unit": FINEST, "shift": packed(&shift), "worn": packed(&worn)});
    said
}

fn unpacked(text: &str) -> Vec<u8> {
    use std::io::Read;
    let six = |c: u8| match c {
        b'A'..=b'Z' => c - b'A',
        b'a'..=b'z' => c - b'a' + 26,
        b'0'..=b'9' => c - b'0' + 52,
        b'+' => 62,
        _ => 63,
    } as u32;
    let mut b = Vec::new();
    for c in text.trim_end_matches('=').as_bytes().chunks(4) {
        let v = c.iter().fold(0u32, |v, &c| v << 6 | six(c)) << (6 * (4 - c.len()));
        b.extend((0..c.len() - 1).map(|k| (v >> (16 - 8 * k)) as u8));
    }
    let mut out = Vec::new();
    let mut z = flate2::read::ZlibDecoder::new(&b[..]);
    z.read_to_end(&mut out).expect("packed by us");
    out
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

#[cfg(test)]
mod tests {
    use super::*;

    /// What comes off at the first moment already is no point of the model.
    #[test]
    fn what_is_torn_from_the_first_moment_on_is_counted_once() {
        let tri = engine_crash::model::Tri {
            v: [0, 1, 2],
            thick: 1e-3,
            material: 0,
            part: 0,
        };
        let m = Model {
            points: vec![[0.0; 3]; 3],
            parts: vec!["a".into()],
            tris: vec![tri],
            ..Default::default()
        };
        let mut rec = Recording::new("", "", &m);
        let x = |k: usize| (0..k).map(|i| DVec3::splat(i as f64)).collect::<Vec<_>>();
        rec.moment(0.0, x(4), &[2], vec![[0, 1, 3]]);
        rec.moment(1.0, x(5), &[2, 1], vec![[0, 4, 3]]);
        assert_eq!(rec.json()["points"], 5);
        assert_eq!(rec.whole(&rec.x[0])[4], DVec3::splat(1.0));
    }
}
