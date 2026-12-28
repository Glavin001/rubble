//! Strips that stand for a hollow section, made into the members they are.
//!
//! The Kit fits one sheet to a part. Where the real part is a closed section a few centimetres
//! deep, as the frame round a door's window is, the fit is a strip through its middle, thickened
//! until it weighs what both walls do. A strip 2.4 mm thick bends sideways about a hundred times
//! more easily than a tube 23 mm deep does: the frames waved like ribbon.
//!
//! The Kit still knows both numbers. The strip is about twice as thick as the metal that was
//! measured, and the measured metal lies on both sides of it, as far as the walls are apart. So
//! such a strip becomes a tube along its middle, as wide as the strip and that deep, with the
//! strip's own mass in its walls.

use super::hollow::move_out;
use super::net::Mesh;
use super::parts::{Parts, Shape};
use engine_vehiclegen::kit::{asm::Swept, prim};
use glam::DVec3;
use std::collections::BTreeSet;

/// A sheet this many times as thick as measured stands for two walls.
const DOUBLE: f64 = 1.5;
/// A strip is at least this many times as long as it is wide: the Kit's frames are 30 to 40 times,
/// and what else is that thin, a stub at one end of the cowl, 8.
const LONG: f64 = 12.0;
/// How far apart its sections are (m).
const STEP: f64 = 0.04;
/// It gets a knot where it turns by more than this within its own width (rad).
const SHARP: f64 = 0.6;

/// Makes tubes of all such strips.
pub fn close(of: &mut Parts) {
    for k in 0..of.parts.len() {
        let p = &of.parts[k];
        let two = p.thin.is_some_and(|m| p.gauge > DOUBLE * m);
        let Some(deep) = p.deep.filter(|_| two && matches!(p.shape, Shape::Sheet)) else {
            continue;
        };
        let Some((path, walls)) = tube(&p.mesh, 2.0 * deep) else {
            continue;
        };
        let bends = bends(&path);
        let name = format!("{}_tube", p.name);
        move_out(of, k, name, &|_| true, &path, walls);
        if let Shape::Rod(r) = &mut of.parts[k].shape {
            r.bends = bends.iter().map(|&p| r.nearest(p)).collect();
        }
    }
}

/// The tube along a strip, `deep` through, and the area of its walls; none if it is no strip.
fn tube(m: &Mesh, deep: f64) -> Option<(Swept, f64)> {
    let mut m = m.clone();
    m.pack();
    let level = levels(&m)?;
    let slices: Vec<Slice> = {
        // Close enough that none of its length is lost between two.
        const FINE: usize = 200;
        (1..FINE)
            .filter_map(|i| slice(&m, &level, i as f64 / FINE as f64))
            .collect()
    };
    let mut kept: Vec<Slice> = Vec::new();
    for s in slices {
        if kept.last().is_none_or(|l| l.at.distance(s.at) >= STEP) {
            kept.push(s);
        }
    }
    let long: f64 = kept.windows(2).map(|w| w[0].at.distance(w[1].at)).sum();
    if kept.len() < 3 || long < LONG * m.area() / long {
        return None;
    }
    // Which way is out turns with the sheet and never flips.
    for i in 1..kept.len() {
        let (a, b) = (kept[i - 1].clone(), &mut kept[i]);
        if a.normal.dot(b.normal) < 0.0 {
            b.normal = -b.normal;
        }
    }
    let n = kept.len();
    let stations = (0..n).map(|i| {
        let s = &kept[i];
        let along = kept[(i + 1).min(n - 1)].at - kept[i.saturating_sub(1)].at;
        let v = s.normal.reject_from(along).normalize();
        prim::Station {
            at: s.at,
            u: along.cross(v).normalize(),
            v,
            ring: prim::rect(s.wide, deep),
        }
    });
    let stations: Vec<prim::Station> = stations.collect();
    let walls = kept.windows(2).map(|w| {
        let round = w[0].wide + w[1].wide + 2.0 * deep;
        w[0].at.distance(w[1].at) * round
    });
    let walls = walls.sum();
    let swept = Swept {
        stations,
        closed: true,
        sheets: 1.0,
    };
    Some((swept, walls))
}

/// Where a path turns sharply.
fn bends(s: &Swept) -> Vec<DVec3> {
    let at: Vec<DVec3> = s.stations.iter().map(|s| s.at).collect();
    let turn = |i: usize| {
        let way = |a: usize, b: usize| (at[b] - at[a]).normalize_or_zero();
        way(i - 2, i).angle_between(way(i, i + 2))
    };
    let all = 2..at.len().saturating_sub(2);
    let turns: Vec<(usize, f64)> = all.map(|i| (i, turn(i))).collect();
    let most = |&(k, &(_, t)): &(usize, &(usize, f64))| {
        let near = &turns[k.saturating_sub(2)..(k + 3).min(turns.len())];
        t > SHARP && near.iter().all(|n| n.1 <= t)
    };
    let sharp = turns.iter().enumerate().filter(most);
    sharp.map(|(_, &(i, _))| at[i]).collect()
}

#[derive(Clone)]
struct Slice {
    at: DVec3,
    wide: f64,
    normal: DVec3,
}

/// The points next to each. Where the strip has a gap, for the sheet it laps onto stands for it there,
/// the pieces go on into each other.
fn next(m: &Mesh) -> Vec<BTreeSet<usize>> {
    let n = m.x.len();
    let mut next = vec![BTreeSet::new(); n];
    let mut join = |i: usize, j: usize| {
        next[i].insert(j);
        next[j].insert(i);
    };
    let mut piece: Vec<usize> = (0..n).collect();
    let one = |piece: &mut Vec<usize>, i: usize, j: usize| {
        let (a, b) = (piece[i], piece[j]);
        piece.iter_mut().filter(|p| **p == a).for_each(|p| *p = b);
    };
    for t in &m.t {
        for (i, j) in [(0, 1), (1, 2), (2, 0)] {
            let (i, j) = (t[i] as usize, t[j] as usize);
            join(i, j);
            one(&mut piece, i, j);
        }
    }
    loop {
        let apart = (0..n).flat_map(|i| (0..i).map(move |j| (i, j)));
        let apart = apart.filter(|&(i, j)| piece[i] != piece[j]);
        let near = apart.map(|(i, j)| (m.x[i].distance(m.x[j]), i, j));
        let Some((_, i, j)) = near.min_by(|a, b| a.0.total_cmp(&b.0)) else {
            break;
        };
        join(i, j);
        one(&mut piece, i, j);
    }
    next
}

/// How far along a strip each of its points is, from 0 at one end to 1 at the other: what a
/// current through it would have, so that its level lines run square across.
fn levels(m: &Mesh) -> Option<Vec<f64>> {
    let n = m.x.len();
    let next = next(m);
    let far = |from: usize| {
        let mut d = vec![f64::MAX; n];
        d[from] = 0.0;
        let mut open = BTreeSet::from([(0u64, from)]);
        while let Some((_, i)) = open.pop_first() {
            for &j in &next[i] {
                let to = d[i] + m.x[i].distance(m.x[j]);
                if to < d[j] {
                    d[j] = to;
                    open.insert(((to * 1e9) as u64, j));
                }
            }
        }
        d
    };
    let last = |d: &[f64]| (0..n).max_by(|&i, &j| d[i].total_cmp(&d[j]));
    let from = far(last(&far(0))?);
    let to = far(last(&from)?);
    let long = from.iter().fold(0.0f64, |a, &b| a.max(b));
    let wide = m.area() / long;
    let fixed = |i: usize| match (from[i] < 0.5 * wide, to[i] < 0.5 * wide) {
        (true, _) => Some(0.0),
        (_, true) => Some(1.0),
        _ => None,
    };
    let fixed: Vec<Option<f64>> = (0..n).map(fixed).collect();
    let mut level: Vec<f64> = (0..n)
        .map(|i| fixed[i].unwrap_or(from[i] / (from[i] + to[i])))
        .collect();
    for _ in 0..20 * n {
        let mut most = 0.0f64;
        for i in (0..n).filter(|&i| fixed[i].is_none()) {
            let next = &next[i];
            let new = next.iter().map(|&j| level[j]).sum::<f64>() / next.len() as f64;
            // Leaps ahead of the mean, or it would take as many rounds as the square of its points.
            let new = level[i] + 1.9 * (new - level[i]);
            most = most.max((new - level[i]).abs());
            level[i] = new;
        }
        if most < 1e-7 {
            break;
        }
    }
    Some(level)
}

/// The level line at `s`: its middle, its length and the sheet's normal there.
fn slice(m: &Mesh, level: &[f64], s: f64) -> Option<Slice> {
    let (mut at, mut wide, mut normal) = (DVec3::ZERO, 0.0, DVec3::ZERO);
    for &t in &m.t {
        let cut = [(0, 1), (1, 2), (2, 0)].map(|(i, j)| {
            let (i, j) = (t[i] as usize, t[j] as usize);
            let (a, b) = (level[i] - s, level[j] - s);
            ((a < 0.0) != (b < 0.0)).then(|| m.x[i].lerp(m.x[j], a / (a - b)))
        });
        let mut ends = cut.into_iter().flatten();
        if let (Some(p), Some(q)) = (ends.next(), ends.next()) {
            let long = p.distance(q);
            at += 0.5 * (p + q) * long;
            wide += long;
            normal += m.normal(t).normalize_or_zero() * long;
        }
    }
    (wide > 0.0).then(|| Slice {
        at: at / wide,
        wide,
        normal: normal.normalize_or(DVec3::Y),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An angle cut from sheet, 1 m by 0.6 m and 5 cm wide, becomes a tube round its
    /// corner and over a gap.
    #[test]
    fn a_strip_with_a_corner_becomes_a_tube() {
        const D: f64 = 0.0125;
        let (mut x, mut t) = (Vec::new(), Vec::new());
        let mut id = std::collections::BTreeMap::new();
        for (i, j) in (0..80).flat_map(|i| (0..48).map(move |j| (i, j))) {
            // A gap across it, where it laps onto something.
            if i >= 4 && j >= 4 || (50..53).contains(&i) {
                continue;
            }
            let mut at = |i: i32, j: i32| {
                *id.entry((i, j)).or_insert_with(|| {
                    x.push(DVec3::new(i as f64 * D, j as f64 * D, 0.0));
                    x.len() as u32 - 1
                })
            };
            let [a, b, c, d] = [at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)];
            t.extend([[a, b, c], [a, c, d]]);
        }
        let m = Mesh { x, t };
        let (s, walls) = tube(&m, 0.024).expect("it is a strip");
        let long: f64 = s
            .stations
            .windows(2)
            .map(|w| w[0].at.distance(w[1].at))
            .sum();
        assert!((long - 1.5).abs() < 0.08, "{long}");
        assert!(
            (walls / long - 2.0 * 0.074).abs() < 0.01,
            "{}",
            walls / long
        );
        let bends = bends(&s);
        assert_eq!(bends.len(), 1);
        assert!(bends[0].distance(DVec3::new(0.025, 0.025, 0.0)) < 0.05);
        // A plate is no strip.
        let plate = Mesh {
            x: vec![DVec3::ZERO, DVec3::X, DVec3::X + DVec3::Y, DVec3::Y],
            t: vec![[0, 1, 2], [0, 2, 3]],
        };
        assert!(tube(&plate, 0.024).is_none());
    }
}
