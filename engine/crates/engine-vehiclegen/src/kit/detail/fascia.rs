//! Trim follows the actual openings. Never span a solid divider between grille slots,
//! or run a lamp bezel outside its fitted housing.

use super::*;
use crate::kit::drawn_insert::seen;
use crate::mesh::closed_lathe;

/// A horizontal louvre every fourth 8 mm row across the recessed insert. Sample inside
/// the outer row so the rolled lip of the opening stays visible. The slats intersect
/// their backing, which at rest is recessed 20 mm behind the cover.
fn grille(insert: &Tri) -> Mesh {
    let mut m = Mesh::new();
    let rows = seen(insert, V::Z);
    let section = rrect(0.012, 0.009, 0.002, 1);
    let height = rows.first().map_or(0, Vec::len);
    for j in (3..height.saturating_sub(2)).step_by(4) {
        let mut run = Vec::new();
        for row in &rows {
            if let Some(p) = row[j].filter(|_| row[j - 1].is_some() && row[j + 1].is_some()) {
                run.push(p);
            } else {
                if run.len() >= 11 {
                    let path: Vec<_> = run
                        .windows(5)
                        .step_by(3)
                        .map(|w| w.iter().sum::<V>() / 5.0 + V::Z * 0.005)
                        .collect();
                    m.add(&orient_outward(sweep(
                        &path,
                        &section,
                        Mat::MetalBare,
                        &SweepOpts::default(),
                    )));
                }
                run.clear();
            }
        }
    }
    m
}

/// Find the front surface of a lamp at each sampled point using the same projection as
/// the cover. The stamp is relatively coarse, so fit the curved bezel to its surface
/// instead of letting an oblique flat disc poke out of the fender.
fn project(rows: &[Vec<Option<V>>], u0: V, pt: &mut V) -> Option<()> {
    let q = (*pt - u0) / crate::kit::drawn_insert::CELL + V::ONE;
    let i = q.x.floor() as usize;
    let j = q.y.floor() as usize;
    let depth = |x: usize, y: usize| Some(rows.get(x)?.get(y)?.as_ref()?.z);
    let t = q.x.fract();
    let at = |y| Some(depth(i, y)? * (1.0 - t) + depth(i + 1, y)? * t);
    pt.z += at(j)? * (1.0 - q.y.fract()) + at(j + 1)? * q.y.fract();
    Some(())
}

fn projectors(lamp: &Tri) -> (Mesh, Mesh) {
    let (mut bezels, mut lenses) = (Mesh::new(), Mesh::new());
    let (lo, hi) = bounds(&lamp.0);
    let size = hi - lo;
    if size.x < 0.22 || size.y < 0.08 {
        return (bezels, lenses);
    }
    let rows = seen(lamp, V::Z);
    let side = (lo.x + hi.x).signum();
    for (ratio, scale) in [(0.28, 0.80), (0.57, 1.0)] {
        let r = (size.x * 0.115).min(size.y * 0.252).min(0.055) * scale;
        let x = if side > 0.0 {
            lo.x + size.x * ratio
        } else {
            hi.x - size.x * ratio
        };
        let Some(column) =
            rows.get(((x - lo.x) / crate::kit::drawn_insert::CELL).round() as usize + 1)
        else {
            continue;
        };
        let (Some(start), Some(end)) = (
            column.iter().flatten().next(),
            column.iter().flatten().last(),
        ) else {
            continue;
        };
        let center = V::new(x, 0.5 * (start.y + end.y), 0.0);
        let mut bezel = closed_lathe(
            &[
                (0.64 * r, 0.001),
                (0.70 * r, 0.008),
                (0.88 * r, 0.012),
                (r, 0.006),
                (r, -0.003),
                (0.64 * r, -0.003),
            ],
            36,
            Mat::Chrome,
        );
        let mut lens = closed_lathe(
            &[
                (0.0, 0.014),
                (r * 0.32, 0.012),
                (r * 0.65, 0.006),
                (r * 0.68, -0.001),
                (0.0, -0.001),
            ],
            36,
            Mat::LampEmissive,
        );
        bezel.transform(Some(crate::parts::ax_to_z()), center);
        lens.transform(Some(crate::parts::ax_to_z()), center);
        if bezel
            .v
            .iter_mut()
            .chain(&mut lens.v)
            .all(|v| project(&rows, lo, v).is_some())
        {
            bezels.add(&bezel);
            lenses.add(&lens);
        }
    }
    (bezels, lenses)
}

pub(super) fn draw(a: &Assembly, out: &mut Vec<(String, Mesh)>) {
    for p in &a.pieces {
        if p.name.starts_with("bumper_cover_front") {
            if let Some(ins) = &p.insert {
                out.push((format!("{}_grille_louvres", p.name), grille(ins)));
            }
        } else if p.name == "headlamp_l" || p.name == "headlamp_r" {
            let (bezel, lens) = projectors(surface(p));
            out.push((format!("{}_bezel", p.name), bezel));
            out.push((format!("{}_projector", p.name), lens));
        }
    }
}
