//! The beams of a panel of the body carry its sheet's shear: on for a car whose hints ask for it, as the stock midsize
//! does, and `FE_SHEET_SHEAR=1` or `0` turns it on or off for any.
//!
//! The rules before this one read a panel by cuts across the car. That tells what it holds pressed
//! end-on, which for a sheet is little: a buckled roof 1 m wide holds 17 kN (Winter), and as the cut
//! shares that evenly among all twelve beams on it, those of its middle got 0.5 to 1.3 kN. But a
//! sheet also ties its middle to its edges, by shear, and that no cut across the car shows. So the
//! roof's middle, nodes of 4 to 7 kg on beams that gave way at under 1 kN, slid forward on its own weight as
//! the car stopped: in a half head-on at 56 km/h it was pressed 11 % shorter between two of them where
//! the crash solver's own sheet gives 1 to 2 %, and at a pole it was drawn 13 % longer.
//!
//! A thin sheet goes on carrying shear once it has buckled (Wagner's tension field): EN 1993-1-5
//! §5.3 gives `τ = χ f_y / √3`, `χ = 0.83 / λ`, `λ = (h / t) / (37.4 ε √k)`. The panel's nodes are
//! joined to triangles, each half a square bay of its size (`h = √(2 A)`, `k = 9.34`). Bars along the
//! sides of a triangle that stand for a sheet carry, whichever way the shear lies, at the most
//! `τ t L / (2 sin α)`, `α` the corner across from the side. A side takes that of the two
//! triangles that it has, and no more than the strip of sheet that it stands for yields at.
//!
//! It only ever raises a yield, and none along the panel's rim: there it is welded to a rail or a
//! header, whose own section tells. A side without a beam gets one first ([`lay`]), for the sheet runs
//! there too, and takes its yield by the rules that all beams do. The windscreen's header had none
//! from its corner to its middle, and the struck corner of the roof slid 20 % in along it.
use super::super::classify::{Classification, Kind};
use super::super::coarse::BeamRole;
use super::super::cut::CutIndex;
use super::super::draft::{DBeam, Draft};
use super::super::skin_checks::tri_dist;
use super::{part_shapes, PartShape, RUN_NEAR};
use glam::DVec3;
use std::collections::BTreeMap;

/// The middle of a side or a bay is on a sheet within this of its steel (m). A node is within [`RUN_NEAR`], as the
/// reduction puts them: those of a rail that the sheet is welded to are its rim.
const ON: f64 = 0.04;
/// A triangle flatter than this (its height by its longest side) is no bay: three nodes along a rim.
const FLAT: f64 = 0.1;
/// A bay's longest side at most (m): twice as far as a car's nodes are apart.
const BAY: f64 = 0.8;

fn on(cls: &Classification) -> bool {
    std::env::var("FE_SHEET_SHEAR").map_or(cls.sheet_shear, |v| v == "1")
}

/// A sheet's metal: how thick (m), its yield and its stiffness (Pa).
#[derive(Clone, Copy)]
struct Sheet {
    t: f64,
    fy: f64,
    e: f64,
}

impl Sheet {
    /// The shear that a square bay of side `h` carries once it has buckled (N/m).
    fn shear(self, h: f64) -> f64 {
        let slender =
            h / self.t / (37.4 * (235e6 / self.fy * self.e / 210e9).sqrt() * 9.34f64.sqrt());
        (0.83 / slender).min(1.0) * self.fy / 3f64.sqrt() * self.t
    }
}

/// A side of a sheet's bays: the most that a bar along it carries (N), and whether it lies inside the
/// sheet, a bay on both hands, or along its rim.
#[derive(Clone, Copy)]
struct Side {
    force: f64,
    inside: bool,
}

/// The sides of a sheet with nodes at `at`, seen along its normal: of the bays (Delaunay's triangles)
/// that `whole` finds steel in.
fn bars(
    at: &[[f64; 2]],
    sheet: Sheet,
    whole: impl Fn([usize; 3]) -> bool,
) -> BTreeMap<(usize, usize), Side> {
    let sub = |a: usize, b: usize| [at[b][0] - at[a][0], at[b][1] - at[a][1]];
    let cross = |u: [f64; 2], v: [f64; 2]| u[0] * v[1] - u[1] * v[0];
    // each side's bays, on its left and on its right: how many, what they ask for and how wide they are together
    let mut sides: BTreeMap<(usize, usize), [(usize, f64, f64); 2]> = BTreeMap::new();
    for i in 0..at.len() {
        for j in i + 1..at.len() {
            for k in j + 1..at.len() {
                let [u, v, w] = [sub(i, j), sub(i, k), sub(j, k)];
                let twice = cross(u, v);
                let long = [u, v, w]
                    .map(|d| d[0].hypot(d[1]))
                    .into_iter()
                    .fold(0.0, f64::max);
                if twice.abs() < FLAT * long * long || long > BAY {
                    continue;
                }
                let (uu, vv) = (u[0] * u[0] + u[1] * u[1], v[0] * v[0] + v[1] * v[1]);
                let o = [
                    (v[1] * uu - u[1] * vv) / (2.0 * twice),
                    (u[0] * vv - v[0] * uu) / (2.0 * twice),
                ];
                let r = o[0].hypot(o[1]);
                let inside = |n: usize| {
                    let d = sub(i, n);
                    (d[0] - o[0]).hypot(d[1] - o[1]) < r * (1.0 - 1e-6)
                };
                if (0..at.len()).any(|n| n != i && n != j && n != k && inside(n))
                    || !whole([i, j, k])
                {
                    continue;
                }
                let q = sheet.shear(twice.abs().sqrt());
                for (a, b, c) in [(i, j, k), (i, k, j), (j, k, i)] {
                    let (p, s) = (sub(c, a), sub(c, b));
                    let sine = twice.abs() / (p[0].hypot(p[1]) * s[0].hypot(s[1]));
                    let d = sub(a, b);
                    let left = usize::from(cross(d, sub(a, c)) > 0.0);
                    let one = &mut sides.entry((a, b)).or_default()[left];
                    one.0 += 1;
                    let long = d[0].hypot(d[1]);
                    one.1 += q * long / (2.0 * sine);
                    one.2 += twice.abs() / 2.0 / long;
                }
            }
        }
    }
    // four corners on one circle have both diagonals, and so twice as many bays: their mean
    let side = |s: [(usize, f64, f64); 2]| {
        let mean = |x: fn(&(usize, f64, f64)) -> f64| {
            s.iter().map(|b| x(b) / b.0.max(1) as f64).sum::<f64>()
        };
        let yields = sheet.fy * sheet.t * mean(|b| b.2);
        Side {
            force: mean(|b| b.1).min(yields),
            inside: s[0].0 > 0 && s[1].0 > 0,
        }
    };
    sides.into_iter().map(|(e, s)| (e, side(s))).collect()
}

/// The sides of the sheets of the body's panels: the group and the nodes of each.
fn sides(d: &Draft, cls: &Classification, index: &CutIndex) -> Vec<(usize, [usize; 2], Side)> {
    let m = &index.mesh;
    let corner = |i: u32| DVec3::from_array(m.positions[i as usize].map(f64::from));
    let shapes = part_shapes(index);
    let mut found = Vec::new();
    for (g, group) in cls
        .groups
        .iter()
        .enumerate()
        .filter(|(_, g)| g.kind == Kind::Body)
    {
        for &p in &group.parts {
            let PartShape::Panel(up) = shapes[p] else {
                continue;
            };
            if !m.part_steel[p] {
                continue;
            }
            let steel: Vec<[DVec3; 3]> = (m.triangles.iter().zip(&m.tri_part))
                .filter(|(_, &q)| q as usize == p)
                .map(|(t, _)| t.map(corner))
                .collect();
            let near =
                |x: DVec3, far: f64| steel.iter().any(|&[a, b, c]| tri_dist(x, a, b, c) < far);
            let nodes: Vec<usize> = d
                .of(g)
                .into_iter()
                .filter(|&i| !d.rigid.contains(&i) && near(d.p(i), RUN_NEAR))
                .collect();
            let u = up.any_orthonormal_vector();
            let v = up.cross(u);
            let at: Vec<[f64; 2]> = nodes
                .iter()
                .map(|&i| [d.p(i).dot(u), d.p(i).dot(v)])
                .collect();
            let whole = |t: [usize; 3]| {
                let [a, b, c] = t.map(|k| d.p(nodes[k]));
                [
                    (a + b + c) / 3.0,
                    (a + b) / 2.0,
                    (b + c) / 2.0,
                    (c + a) / 2.0,
                ]
                .into_iter()
                .all(|x| near(x, ON))
            };
            let sheet = Sheet {
                t: f64::from(m.part_thickness_m[p]),
                fy: f64::from(m.part_yield_pa[p]).max(1.0),
                e: f64::from(m.part_e_pa[p]).max(1.0),
            };
            found.extend(
                bars(&at, sheet, whole)
                    .into_iter()
                    .map(|((a, b), s)| (g, [nodes[a], nodes[b]], s)),
            );
        }
    }
    found
}

/// Lays a beam along each side of the body's panels that has none, before the yields are set.
pub(super) fn lay(
    d: &mut Draft,
    cls: &Classification,
    index: &CutIndex,
    counts: &mut BTreeMap<String, usize>,
) {
    if on(cls) {
        let first = d.beams.len();
        for (g, [a, b], _) in sides(d, cls, index) {
            d.plain(a, b, g, BeamRole::Panel, None);
        }
        d.mirror_beams(first);
        let laid = d.beams.len() - first;
        counts.insert("panel beam laid where its sheet runs".into(), laid);
    }
}

/// Raises the yields of the beams inside the body's panels to what their sheets carry in shear.
pub(super) fn raise(
    d: &mut Draft,
    cls: &Classification,
    index: &CutIndex,
    counts: &mut BTreeMap<String, usize>,
) {
    if !on(cls) {
        return;
    }
    let mut raised = 0;
    for (_, [a, b], side) in sides(d, cls, index).into_iter().filter(|x| x.2.inside) {
        let same = |x: &&mut DBeam| (x.a, x.b) == (a, b) || (x.a, x.b) == (b, a);
        let Some(beam) = d.beams.iter_mut().find(same) else {
            continue;
        };
        let holds = matches!(
            beam.role,
            BeamRole::Structure | BeamRole::Panel | BeamRole::Brace
        );
        if let Some(y) = beam.yield_n.as_mut().filter(|y| holds && **y < side.force) {
            if std::env::var("FE_CHORD_DEBUG").is_ok() {
                eprintln!(
                    "sheet_shear: {} {} {:.2} -> {:.2} kN",
                    d.nodes[a].name,
                    d.nodes[b].name,
                    1e-3 * *y,
                    1e-3 * side.force
                );
            }
            *y = side.force;
            raised += 1;
        }
    }
    counts.insert("panel beam raised to its sheet's shear".into(), raised);
}

#[cfg(test)]
mod tests {
    use super::*;

    const ROOF: Sheet = Sheet {
        t: 1e-3,
        fy: 240e6,
        e: 210e9,
    };

    /// EN 1993-1-5 by hand: a square bay of 0.4 m of 1 mm steel is 3.54 slender and holds 32.5 MPa.
    #[test]
    fn a_thin_bay_holds_what_the_code_gives() {
        assert!(
            (ROOF.shear(0.4) / 32.5e3 - 1.0).abs() < 0.01,
            "{}",
            ROOF.shear(0.4)
        );
        // one too small to buckle yields in shear
        assert!((ROOF.shear(0.01) / (240e3 / 3f64.sqrt()) - 1.0).abs() < 1e-9);
    }

    /// In a square bay with one diagonal the shear `q a` along a side is that bar's pull times
    /// cos 45°. Three by three nodes: the four diagonals, and the sides between bays, but not the rim.
    #[test]
    fn the_diagonals_of_square_bays_carry_the_shear() {
        let a = 0.4;
        let at: Vec<[f64; 2]> = (0..9)
            .map(|k| [a * f64::from(k % 3), a * f64::from(k / 3)])
            .collect();
        let bars = bars(&at, ROOF, |_| true);
        let q = ROOF.shear(a);
        assert!((bars[&(0, 4)].force / (2f64.sqrt() * q * a) - 1.0).abs() < 1e-6);
        assert!(bars[&(1, 4)].inside && !bars[&(0, 1)].inside && !bars.contains_key(&(0, 2)));
        // eight diagonals, as each square has both, the four sides that meet in the middle, the rim's eight
        assert_eq!(
            (bars.len(), bars.values().filter(|s| s.inside).count()),
            (20, 12)
        );
    }

    /// No bar over an opening.
    #[test]
    fn nothing_runs_over_a_hole() {
        let at: Vec<[f64; 2]> = (0..9)
            .map(|k| [0.4 * f64::from(k % 3), 0.4 * f64::from(k / 3)])
            .collect();
        let bars = bars(&at, ROOF, |t| t.contains(&0) || t.contains(&8));
        assert!(!bars.contains_key(&(2, 4)));
    }
}
