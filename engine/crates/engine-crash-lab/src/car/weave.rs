//! Sheets that pushing each corner the short way left crossing: which side of each other they belong
//! on, and cutting what still crosses finer, so that little of it has to go.

use super::clear::apart;
use super::flaps::area;
use engine_crash::contact::shape::{near, Kind};
use engine_crash::crossing::standing;
use engine_crash::model::{Model, Tri, SKIN};
use glam::DVec3;
use std::collections::{BTreeMap, BTreeSet};

/// A corner may be put on its sheet's own side if that is no further than this share of a cell, as
/// when one corner is made of two.
pub const DRAWN: f64 = 0.2;
/// Two sheets lie to one side of each other if this share more of them does than does not.
const CLEAR: f64 = 0.5;

/// Parts sheets that pushing each corner the short way left woven through each other, by putting
/// each on its own side as a whole. Two that this would move a corner by further than `most` for meet
/// at an angle there: they stay as they are, and only they.
pub fn unweave(
    m: &Model,
    within: &BTreeMap<u32, DVec3>,
    still: &BTreeSet<u32>,
    most: f64,
    from: &[DVec3],
    x: &mut [DVec3],
) {
    let woven = left(m, within, x).len();
    let mut known = sides(m, within, from, x);
    while !known.is_empty() {
        let mut y = x.to_vec();
        apart(m, within, still, &known, &mut y);
        let gone = |i: usize| y[i].distance(x[i]);
        let far: Vec<usize> = (0..x.len()).filter(|&i| gone(i) > most).collect();
        if far.is_empty() {
            if left(m, within, &y).len() < woven {
                x.copy_from_slice(&y);
            }
            return;
        }
        // Whatever moved it moved something of its own nearby.
        let mut moved: BTreeMap<u16, BTreeSet<u32>> = BTreeMap::new();
        for t in &m.tris {
            let on = t.v.iter().filter(|&&i| gone(i as usize) > 0.0);
            moved.entry(t.part).or_default().extend(on);
        }
        let off = |p: DVec3, k: &[u16; 2]| {
            let all = k.iter().filter_map(|k| moved.get(k)).flatten();
            all.map(|&i| x[i as usize].distance(p))
                .fold(f64::INFINITY, f64::min)
        };
        let near = |&i: &usize| {
            let all = known.keys().map(|k| (off(x[i], k), *k));
            all.min_by(|a, b| a.0.total_cmp(&b.0))
                .expect("one is left")
                .1
        };
        let drop: BTreeSet<[u16; 2]> = far.iter().map(near).collect();
        known.retain(|&[a, b], _| !drop.contains(&[a, b]) && !drop.contains(&[b, a]));
    }
}

/// On which side of a part's sheet (1 along its normals, −1 against them) another part's is.
pub type Sides = BTreeMap<[u16; 2], f64>;

/// Sheets that still cross at `x`.
pub fn left(m: &Model, within: &BTreeMap<u32, DVec3>, x: &[DVec3]) -> Vec<[Tri; 2]> {
    let sheet = |t: &&Tri| !t.v.iter().any(|i| within.contains_key(i));
    let all: Vec<Tri> = m.tris.iter().filter(sheet).copied().collect();
    let tris: Vec<[u32; 3]> = all.iter().map(|t| t.v).collect();
    let bad = standing(&tris, x).into_iter();
    bad.map(|p| p.map(|k| all[k as usize])).collect()
}

/// The sides of the sheets that pushing each corner the short way leaves woven through each other,
/// some corners to one side and some to the other. Two sheets lie on the side of each other that
/// most of them was on at first (`from`), near where they cross.
fn sides(m: &Model, within: &BTreeMap<u32, DVec3>, from: &[DVec3], x: &[DVec3]) -> Sides {
    let mut on: BTreeMap<[u16; 2], [BTreeSet<[u32; 3]>; 2]> = BTreeMap::new();
    for [a, b] in left(m, within, x) {
        if a.part != b.part {
            for [a, b] in [[a, b], [b, a]] {
                let both = on.entry([a.part, b.part]).or_default();
                both[0].insert(a.v);
                both[1].insert(b.v);
            }
        }
    }
    let side = |[of, to]: &[BTreeSet<[u32; 3]>; 2]| {
        let (mut sum, mut all) = (0.0, 0.0);
        for t in of {
            for &i in t {
                let p = from[i as usize];
                let off = to.iter().map(|v| signed(p, v.map(|i| from[i as usize])));
                let near = off.min_by(|a, b| a.0.total_cmp(&b.0));
                let off = near.expect("it crosses one").1 * area(*t, from);
                (sum, all) = (sum + off, all + off.abs());
            }
        }
        sum / all
    };
    let all = on.iter().map(|(k, both)| (*k, side(both)));
    let all: Sides = all
        .filter(|s| s.1.abs() > CLEAR)
        .map(|(k, s)| (k, s.signum()))
        .collect();
    // Both have to know.
    let both = |k: &[u16; 2]| all.contains_key(&[k[1], k[0]]);
    all.iter()
        .filter(|s| both(s.0))
        .map(|(k, s)| (*k, *s))
        .collect()
}

/// How far a place is from a triangle, and how far along its normal.
fn signed(p: DVec3, t: [DVec3; 3]) -> (f64, f64) {
    let n = (t[1] - t[0]).cross(t[2] - t[0]).normalize_or_zero();
    let q = near(Kind::Face, &[p, t[0], t[1], t[2]]);
    (q.gap, (p - t[0]).dot(n))
}

/// Cuts each of these triangles into four, and what shares a side with one to fit, so that not all of
/// a triangle has to go where a corner of it is in the way: the end of a cowl went, and its welds.
pub fn finer(m: &mut Model, these: BTreeSet<[u32; 3]>, x: &mut Vec<DVec3>) {
    let sheet = |t: &Tri| t.material != SKIN;
    let mut mid: BTreeMap<[u32; 2], u32> = BTreeMap::new();
    for t in &these {
        for c in 0..3 {
            let (a, b) = (t[c], t[(c + 1) % 3]);
            mid.entry([a.min(b), a.max(b)]).or_insert_with(|| {
                let p = 0.5 * (x[a as usize] + x[b as usize]);
                x.push(p);
                m.point(p.to_array())
            });
        }
    }
    let mut out = Vec::new();
    for t in &m.tris {
        let [a, b, c] = t.v;
        let half = |a: u32, b: u32| mid.get(&[a.min(b), a.max(b)]).copied();
        let of = [half(a, b), half(b, c), half(c, a)];
        if !sheet(t) || of.iter().all(|h| h.is_none()) {
            out.push(*t);
            continue;
        }
        let new: Vec<[u32; 3]> = match of {
            [Some(p), Some(q), Some(r)] => vec![[a, p, r], [p, b, q], [r, q, c], [p, q, r]],
            [Some(p), Some(q), None] => vec![[p, b, q], [a, p, q], [a, q, c]],
            [None, Some(q), Some(r)] => vec![[r, q, c], [a, b, q], [a, q, r]],
            [Some(p), None, Some(r)] => vec![[a, p, r], [p, b, c], [p, c, r]],
            [Some(p), None, None] => vec![[a, p, c], [p, b, c]],
            [None, Some(q), None] => vec![[a, b, q], [a, q, c]],
            [None, None, Some(r)] => vec![[a, b, r], [r, b, c]],
            [None, None, None] => unreachable!(),
        };
        out.extend(new.into_iter().map(|v| Tri { v, ..*t }));
    }
    m.tris = out;
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A plate of 4 × 4 cells of 0.1 m, and a second as large, tilted through it by a millimetre.
    fn woven() -> Model {
        let mut m = Model::default();
        let mut plate = |part: u16, y: &dyn Fn(f64) -> f64| {
            let first = m.points.len() as u32;
            for k in 0..25 {
                let (i, j) = (k % 5, k / 5);
                let x = 0.1 * i as f64;
                m.point([x, y(x), 0.1 * j as f64 + 0.01 * part as f64]);
            }
            for k in 0..16 {
                let a = first + k / 4 * 5 + k % 4;
                for v in [[a, a + 1, a + 6], [a, a + 6, a + 5]] {
                    m.tris.push(Tri {
                        v,
                        part,
                        thick: 1e-3,
                        material: 0,
                    });
                }
            }
        };
        plate(0, &|_| 0.0);
        plate(1, &|x| 4e-3 - 0.0125 * x);
        m
    }
    fn at(m: &Model) -> Vec<DVec3> {
        m.points.iter().map(|&p| p.into()).collect()
    }

    /// Two plates that lie on each other but for a corner are put on their own sides, whole.
    #[test]
    fn plates_come_apart_whole() {
        let m = woven();
        let (none, from) = (BTreeMap::new(), at(&m));
        assert!(!left(&m, &none, &from).is_empty());
        let mut x = from.clone();
        unweave(&m, &none, &BTreeSet::new(), 0.05, &from, &mut x);
        assert!(left(&m, &none, &x).is_empty());
        let moved = x.iter().zip(&from).map(|(a, b)| a.distance(*b));
        assert!(moved.fold(0.0, f64::max) < 5e-3);
    }

    /// Cutting some triangles finer leaves no gap and the same area, each side used once each way.
    #[test]
    fn finer_is_whole() {
        let mut m = woven();
        let whole = |m: &Model| m.tris.iter().map(|t| area(t.v, &at(m))).sum::<f64>();
        let sides = |m: &Model| {
            let mut n: BTreeMap<[u32; 2], usize> = BTreeMap::new();
            for t in &m.tris {
                (0..3).for_each(|c| *n.entry([t.v[c], t.v[(c + 1) % 3]]).or_default() += 1);
            }
            assert!(n.values().all(|&n| n == 1), "a side is used twice one way");
            let rim = |s: &&[u32; 2]| !n.contains_key(&[s[1], s[0]]);
            n.keys()
                .filter(rim)
                .map(|s| at(m)[s[0] as usize].distance(at(m)[s[1] as usize]))
                .sum::<f64>()
        };
        let was = (whole(&m), sides(&m));
        let these = [3, 4, 9, 20].map(|k| m.tris[k].v).into();
        let mut x = at(&m);
        finer(&mut m, these, &mut x);
        assert!(m.tris.len() > 32 + 12 && x.len() == m.points.len());
        let now = (whole(&m), sides(&m));
        assert!(
            (now.0 - was.0).abs() < 1e-12 && (now.1 - was.1).abs() < 1e-12,
            "{was:?} {now:?}"
        );
    }
}
