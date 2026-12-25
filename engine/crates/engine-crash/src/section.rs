//! A member's cross-section: thin walls, cut into strips that each follow their own stress.

use crate::fold::{self, Law};
use crate::material::Material;
use crate::model::Section;
use glam::DVec2;

/// One strip of a section, running the length of the member.
#[derive(Clone, Copy, Debug)]
pub struct Strip {
    /// Where it is in the section (m), and its share of the area.
    pub at: DVec2,
    pub share: f64,
    /// Shear strain for a twist of 1 rad a metre (m); 0 off the closed cell.
    pub shear: f64,
    /// Folding inside it, and its wall's width between corners (m).
    pub law: Law,
    pub width: f64,
    /// How many folds long a stretch of it is.
    pub folds: f64,
}

#[derive(Clone, Debug)]
pub struct Shape {
    pub strips: Vec<Strip>,
    /// Area (m²) and its middle (m).
    pub area: f64,
    pub middle: DVec2,
    /// Second moments about the axis the member's stations lie on (m⁴): ∫z², ∫y², ∫yz.
    pub bend: [f64; 3],
    /// The part of the area that carries shear along y and along z (m²).
    pub shear: [f64; 2],
    /// Torsion constant of its walls in the closed cell, and of the walls' own thickness (m⁴).
    pub cell: f64,
    pub flat: f64,
}

/// Walls meeting at more than this hold each other straight (degrees): as between sheets.
const CORNER: f64 = 20.0;
/// Ends closer than this are one (m).
const SAME: f64 = 1e-6;

impl Shape {
    /// `length` of member stands behind each point at which the strips' stress is followed.
    pub fn new(section: &Section, m: &Material, length: f64) -> Shape {
        let own = section.walls.len();
        let walls: Vec<_> = section.walls.iter().chain(&section.others).collect();
        let mut nodes: Vec<DVec2> = Vec::new();
        let mut node = |p: [f64; 2]| {
            let p = DVec2::from(p);
            let old = nodes.iter().position(|q| q.distance(p) < SAME);
            old.unwrap_or_else(|| {
                nodes.push(p);
                nodes.len() - 1
            })
        };
        let ends: Vec<[usize; 2]> = walls.iter().map(|w| [node(w.from), node(w.to)]).collect();
        let ends = &ends[..];
        let along = |k: usize| (nodes[ends[k][1]] - nodes[ends[k][0]]).normalize();
        let at = |n: usize| (0..walls.len()).filter(move |&k| ends[k].contains(&n));
        // A node where the wall runs straight on is no corner; a free end is none either.
        let cos = CORNER.to_radians().cos();
        let smooth = |n: usize| {
            let who: Vec<usize> = at(n).collect();
            who.len() == 2 && along(who[0]).dot(along(who[1])).abs() > cos
        };
        let corner = |n: usize| at(n).count() > 1 && !smooth(n);
        let size = |k: usize| nodes[ends[k][0]].distance(nodes[ends[k][1]]);
        // How far along the wall the nearest corner is from an end, away from wall `k`.
        let reach = |k: usize, n: usize| {
            let (mut far, mut k, mut n) = (0.0, k, n);
            for _ in 0..walls.len() {
                if corner(n) {
                    return far;
                }
                let Some(next) = at(n).find(|&j| j != k) else {
                    break;
                };
                far += size(next);
                n = ends[next][(ends[next][0] == n) as usize];
                k = next;
            }
            f64::INFINITY
        };
        let ring = ring(ends, nodes.len());
        let twice: f64 = ring
            .iter()
            .map(|&(k, back)| {
                let [a, b] = ends[k].map(|n| nodes[n]);
                if back {
                    b.perp_dot(a)
                } else {
                    a.perp_dot(b)
                }
            })
            .sum();
        let round: f64 = ring.iter().map(|&(k, _)| size(k) / walls[k].thick).sum();
        let area: f64 = (0..own).map(|k| size(k) * walls[k].thick).sum();
        let mine = ring.iter().filter(|r| r.0 < own);
        let mine: f64 = mine.map(|&(k, _)| size(k) / walls[k].thick).sum();
        let mut s = Shape {
            strips: Vec::new(),
            area,
            middle: DVec2::ZERO,
            bend: [0.0; 3],
            shear: [0.0; 2],
            cell: if ring.is_empty() {
                0.0
            } else {
                twice * twice / round * (mine / round)
            },
            flat: 0.0,
        };
        for (k, w) in walls.iter().enumerate().take(own) {
            let (long, dir, from) = (size(k), along(k), nodes[ends[k][0]]);
            let before = reach(k, ends[k][0]);
            let after = reach(k, ends[k][1]);
            let near = |d: f64| (before + d).min(after + long - d);
            // A wall held along one edge only is half of one held along both. One with no corner
            // at all has only its hinge lines.
            let width = match (before + long + after, near(0.0).max(near(long))) {
                (c, _) if c.is_finite() => c,
                (_, far) if far.is_finite() => 2.0 * far,
                _ => 1e3,
            };
            let near = |d: f64| near(d).min(0.5 * width);
            let gauge = w.thick / w.sheets;
            // Two halves of two strips each, at Gauss's points: exact in the elastic range and,
            // about the wall's own middle, in the plastic one.
            for i in 0..4 {
                let d = long * (0.25 + 0.5 * (i / 2) as f64)
                    + 0.25 * long * [-1.0, 1.0][i % 2] / 3f64.sqrt();
                let spots: Vec<f64> = (0..8)
                    .map(|j| near(long * (i as f64 + (j as f64 + 0.5) / 8.0) / 4.0))
                    .collect();
                // However short its lengths, a member's walls never fold by themselves: folds as
                // long as they like to be.
                let mut law = Law::new(m, gauge, width, f64::INFINITY, &spots);
                // Metal the corners hold does not buckle before it yields.
                if law.peak >= m.flow.at(0.0).0 as f64 {
                    law.peak = f64::MAX;
                }
                let on_ring = ring.iter().any(|r| r.0 == k);
                s.strips.push(Strip {
                    at: from + dir * d,
                    share: 0.25 * long * w.thick / area,
                    shear: if on_ring {
                        twice.abs() / (round * w.thick)
                    } else {
                        0.0
                    },
                    law: Law {
                        peak: law.peak.max(law.mean),
                        ..law
                    },
                    width,
                    folds: (0.5 * length / fold::half(width, gauge)).max(1.0),
                });
            }
            s.shear[0] += long * w.thick * dir.x * dir.x;
            s.shear[1] += long * w.thick * dir.y * dir.y;
            s.flat += long * w.thick * gauge * gauge / 3.0;
        }
        for t in &s.strips {
            let (a, p) = (t.share * area, t.at);
            s.middle += p * t.share;
            s.bend[0] += a * p.y * p.y;
            s.bend[1] += a * p.x * p.x;
            s.bend[2] += a * p.x * p.y;
        }
        s
    }
}

/// The walls of the closed cell, in order, and whether each is walked from its end to its start.
/// A section without one gives none; one with several is refused.
fn ring(ends: &[[usize; 2]], nodes: usize) -> Vec<(usize, bool)> {
    let mut left: Vec<bool> = vec![true; ends.len()];
    // Take away walls with a free end until none is left.
    loop {
        let mut count = vec![0; nodes];
        for (e, _) in ends.iter().zip(&left).filter(|(_, l)| **l) {
            e.iter().for_each(|&n| count[n] += 1);
        }
        let loose = (0..ends.len()).find(|&k| left[k] && ends[k].iter().any(|&n| count[n] == 1));
        match loose {
            Some(k) => left[k] = false,
            None => {
                assert!(
                    count.iter().all(|&c| c == 0 || c == 2),
                    "a section with several closed cells is not modelled: split it into members"
                );
                break;
            }
        }
    }
    let mut out = Vec::new();
    let Some(first) = left.iter().position(|&l| l) else {
        return out;
    };
    let (mut k, mut n) = (first, ends[first][0]);
    loop {
        let back = ends[k][0] != n;
        out.push((k, back));
        left[k] = false;
        n = ends[k][!back as usize];
        match (0..ends.len()).find(|&j| left[j] && ends[j].contains(&n)) {
            Some(j) => k = j,
            None => break,
        }
    }
    assert!(
        !left.contains(&true),
        "a section with several closed cells is not modelled: split it into members"
    );
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::Wall;

    #[test]
    fn a_box_has_the_textbook_numbers() {
        let (b, h, t) = (0.06, 0.1, 1.5e-3);
        let s = Shape::new(&Section::boxed(b, h, t), &Material::mild(), 0.1);
        let close = |a: f64, b: f64| assert!((a / b - 1.0).abs() < 1e-9, "{a} {b}");
        close(s.area, 2.0 * (b + h) * t);
        close(s.bend[0], t * h * h * h / 6.0 + 2.0 * b * t * h * h / 4.0);
        close(s.bend[1], t * b * b * b / 6.0 + 2.0 * h * t * b * b / 4.0);
        close(s.cell, 2.0 * t * b * b * h * h / (b + h));
        // The plastic moment: flanges at full arm, webs at a quarter of their depth.
        let plastic: f64 = s
            .strips
            .iter()
            .map(|p| p.share * s.area * p.at.y.abs())
            .sum();
        close(plastic, b * t * h + t * h * h / 2.0);
        assert!(s.strips.iter().all(|p| p.width == b || p.width == h));
    }

    #[test]
    fn a_hat_with_flanges_knows_its_cell_and_its_free_edges() {
        let t = 1e-3;
        let mut hat = Section::boxed(0.08, 0.05, t);
        for y in [-1.0, 1.0] {
            hat.walls.push(Wall {
                from: [0.04 * y, -0.025],
                to: [0.055 * y, -0.025],
                thick: 2.0 * t,
                sheets: 1.0,
            });
        }
        let s = Shape::new(&hat, &Material::mild(), 0.1);
        assert_eq!(s.strips.iter().filter(|p| p.shear == 0.0).count(), 8);
        // A 15 mm flange with a free edge folds as half of a 30 mm wall.
        assert!((s.strips[16].width - 0.03).abs() < 1e-9);
        // Open it, and it twists like a ribbon.
        hat.walls.remove(0);
        assert_eq!(Shape::new(&hat, &Material::mild(), 0.1).cell, 0.0);
    }

    /// Its two halves add up to a section: metal, stiffness against bending and against twist.
    #[test]
    fn halves_are_as_stiff_as_the_whole() {
        let steel = Material::mild();
        let whole = Section::boxed(0.08, 0.05, 1e-3);
        let halves = whole.halves(&[true, true, false, false]).unwrap().0;
        let of = |s: &Section| {
            let s = Shape::new(s, &steel, 0.1);
            assert!(s.strips.iter().all(|p| p.shear > 0.0));
            [s.area, s.bend[0], s.bend[1], s.cell, s.shear[0], s.shear[1]]
        };
        let [one, other] = [of(&halves[0]), of(&halves[1])];
        for (k, w) in of(&whole).into_iter().enumerate() {
            let sum = one[k] + other[k];
            assert!((sum / w - 1.0).abs() < 1e-9, "{k}: {sum} {w}");
        }
    }
}
