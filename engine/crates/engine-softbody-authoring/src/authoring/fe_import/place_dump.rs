//! The placement's dump (a measurement, off by default).
//!
//! `FE_PLACE_DUMP=FILE` writes each sheet group's placed structure nodes, its candidates, its
//! seeds and what each seed stands for (`reduce`'s tags), so two builds can be compared seed by
//! seed (`which seeds were taken, which were cut by the count`). It found that a twin's body is
//! all seeds (the weighted sample never runs) and that the seeds past the count were cut in list
//! order, members last: a part added at the front moved the cut and took the rear rails'
//! stations (`seed_takes::frame_short`, `FE_BODY_SEEDS`).

use super::nodes::Cands;
use glam::DVec3;
use serde::Serialize;
use std::collections::HashMap;
use std::sync::Mutex;

#[derive(Serialize, Default)]
struct Group {
    nodes: Vec<[f64; 3]>,
    cands: Vec<[f64; 3]>,
    /// the group's declared sites (what it was seeded with), for diagnosis
    seeds: Vec<[f64; 3]>,
    /// what each seed stands for (`reduce`'s tags)
    tags: Vec<String>,
}

static DUMP: Mutex<Option<HashMap<String, Group>>> = Mutex::new(None);

/// Record a group's placed nodes and candidates (`FE_PLACE_DUMP`).
pub fn record(name: &str, nodes: &[DVec3], seeds: &[DVec3], c: &Cands) {
    if std::env::var("FE_PLACE_DUMP").is_err() {
        return;
    }
    let g = Group { nodes: nodes.iter().map(|p| p.to_array()).collect(), cands: c.grid.pts.iter().map(|p| p.to_array()).collect(), seeds: seeds.iter().map(|p| p.to_array()).collect(), tags: Vec::new() };
    DUMP.lock().unwrap().get_or_insert_with(HashMap::new).insert(name.to_string(), g);
}

/// Write what [`record`] holds with each group's seed tags, after the car's placement (each
/// reduction overwrites the file: the last is the car's).
pub fn flush(tags: impl Iterator<Item = (String, Vec<String>)>) {
    let Ok(path) = std::env::var("FE_PLACE_DUMP") else { return };
    if let Some(m) = DUMP.lock().unwrap().as_mut() {
        for (name, t) in tags {
            if let Some(g) = m.get_mut(&name) {
                g.tags = t;
            }
        }
        if let Err(e) = std::fs::write(&path, serde_json::to_string(m).unwrap_or_default()) {
            eprintln!("FE_PLACE_DUMP {path}: {e}");
        }
    }
}
