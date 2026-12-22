//! A local cut of a body's seeds past its count (a measurement switch, off by default).
//!
//! A unibody's body is mostly seeds: its sites (hinges, latches, bolts, mounts, hub links), its
//! kit joints and its members' stations, more than its count holds. [`super::nodes::fps_in`]
//! takes them in list order and drops what passes the count, so the members, last, lose their
//! stations, and any seed added anywhere moves that cut: a twin's front subframe and fender
//! points took 5 stations off its rear rails (`place_dump`, `tools/vehicle-kit/place_takes.py`).
//!
//! `FE_SEED_CUT=dense`: the seeds before the members (`member_start`) are taken in order as
//! before; the members' stations are all accepted (each [`MIN_SEP`] from every node taken), then,
//! while the count is passed, the station nearest another node is dropped (the densest; ties the
//! later). The count is kept, and a seed added in one place costs a station where the stations
//! are densest, which is near it when it crowds them.

use super::nodes::{Cands, GROUND_CLEAR, MIN_SEP, SNAP};
use glam::DVec3;
use std::cell::Cell;
use std::sync::Mutex;

static MEMBER_START: Mutex<Vec<usize>> = Mutex::new(Vec::new());
thread_local! {
    static CURRENT: Cell<Option<usize>> = const { Cell::new(None) };
}

fn on() -> bool {
    std::env::var("FE_SEED_CUT").is_ok_and(|v| v == "dense")
}

/// Each group's seed count before its members' stations (`reduce::structure_seeds`).
pub fn set_member_start(starts: Vec<usize>) {
    *MEMBER_START.lock().unwrap() = starts;
}

/// The group being placed (`Some` only for a body with the switch on), for [`cut`].
pub fn set_current(g: Option<usize>) {
    CURRENT.with(|c| c.set(g.filter(|_| on())));
}

/// The seeds [`super::nodes::fps_in`] takes for `budget` units: unchanged with the switch off.
pub fn cut(c: &Cands, seeds: &[DVec3], budget: usize, mirror: bool) -> Vec<DVec3> {
    let Some(g) = CURRENT.with(|c| c.get()) else { return seeds.to_vec() };
    let Some(&start) = MEMBER_START.lock().unwrap().get(g) else { return seeds.to_vec() };
    let pts = &c.grid.pts;
    let image = |q: DVec3| DVec3::new(-q.x, q.y, q.z);
    let snap = |sd: DVec3| -> Option<DVec3> {
        let sd = if mirror { DVec3::new(sd.x.abs(), sd.y, sd.z) } else { sd };
        let (i, _) = c.grid.nearest(sd, 0.5)?;
        let p = pts[i as usize];
        if (mirror && p.x <= -SNAP) || p.y < GROUND_CLEAR {
            return None;
        }
        Some(if mirror && p.x.abs() < SNAP { DVec3::new(0.0, p.y, p.z) } else { p })
    };
    let units = |q: DVec3| if mirror && q.x != 0.0 { 2 } else { 1 };
    let gap = |q: DVec3, taken: &[DVec3]| taken.iter().map(|&t| q.distance(t).min(if mirror { q.distance(image(t)) } else { f64::MAX })).fold(f64::MAX, f64::min);
    // the sites and joints in order, as fps_in
    let (mut fixed, mut count) = (Vec::new(), 0usize);
    for &sd in &seeds[..start.min(seeds.len())] {
        let Some(q) = snap(sd) else { continue };
        if gap(q, &fixed) < MIN_SEP || count + units(q) > budget {
            continue;
        }
        count += units(q);
        fixed.push(q);
    }
    // the stations, every one that stands apart
    let mut rest: Vec<DVec3> = Vec::new();
    for &sd in seeds.iter().skip(start) {
        let Some(q) = snap(sd) else { continue };
        let all: Vec<DVec3> = fixed.iter().chain(&rest).copied().collect();
        if gap(q, &all) >= MIN_SEP {
            rest.push(q);
        }
    }
    // the densest dropped until the count holds
    while count + rest.iter().map(|&q| units(q)).sum::<usize>() > budget && !rest.is_empty() {
        let near = |k: usize| {
            let others: Vec<DVec3> = fixed.iter().copied().chain(rest.iter().enumerate().filter(|&(j, _)| j != k).map(|(_, &q)| q)).collect();
            gap(rest[k], &others).min(if mirror && rest[k].x != 0.0 { rest[k].distance(image(rest[k])) } else { f64::MAX })
        };
        let k = (0..rest.len()).min_by(|&a, &b| near(a).total_cmp(&near(b)).then(b.cmp(&a))).unwrap();
        rest.remove(k);
    }
    if std::env::var("FE_SEED_CUT_DEBUG").is_ok() {
        eprintln!("seed cut: budget {budget}, sites {} ({count} units), stations kept {}", fixed.len(), rest.len());
    }
    fixed.extend(rest);
    fixed
}
