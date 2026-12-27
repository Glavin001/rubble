//! What has weight has a surface. A car loses pieces, and one without a surface would go through
//! the road and everything else, and take along what it still hangs on.
//!
//! A bracket that only holds sheets has none, nor has a station whose skin had no room; and a
//! radiator's weight is far outside the skin of the bar that carries it. Each of those gets one
//! triangle where its weight is, to stand in once nothing else it moves with has a surface.

use super::clear::{free, Cleared};
use engine_crash::model::{Anchor, Model, Tie, Tri, SKIN};
use engine_crash::{model::Body, Material};
use glam::DVec3;
use std::collections::{BTreeMap, BTreeSet};

/// A weight further than this from its skin's outermost corners is outside of it (m).
const OUTSIDE: f64 = 0.02;
/// The smallest triangle worth having, and how thick they are (m).
const SMALL: f64 = 4e-3;
const THICK: f64 = 1e-3;
/// What resists being turned less than this share of a lump of steel of its weight is a line.
const LINE: f64 = 0.1;

/// Takes out the points that no triangle needs. Their mass goes to what they are tied to, or to
/// the nearest metal.
pub fn tidy(m: &mut Model) {
    let mut used = vec![false; m.points.len()];
    let sheet = m.tris.iter().filter(|t| t.material != SKIN);
    let metal: BTreeSet<u32> = sheet.flat_map(|t| t.v).collect();
    m.tris
        .iter()
        .flat_map(|t| t.v)
        .for_each(|i| used[i as usize] = true);
    for a in m.mounts.iter().flat_map(|h| h.ends) {
        if let Anchor::Point(i) = a {
            used[i as usize] = true;
        }
    }
    let on: BTreeMap<u32, u32> = m.ties.iter().map(|t| (t.point, t.body)).collect();
    let x = |i: u32| DVec3::from(m.points[i as usize]);
    let mut lumps = Vec::new();
    for &(i, kg) in &m.lumps {
        if used[i as usize] {
            lumps.push((i, kg));
        } else if let Some(&b) = on.get(&i) {
            m.bodies[b as usize].bear(x(i).to_array(), kg);
        } else {
            let far = |k: &&u32| x(**k).distance_squared(x(i));
            let near = metal.iter().min_by(|a, b| far(a).total_cmp(&far(b)));
            lumps.push((*near.expect("a car has some sheet"), kg));
        }
    }
    m.lumps = lumps;
    m.ties.retain(|t| used[t.point as usize]);
    m.fixed.retain(|&i| used[i as usize]);
    let mut n = 0;
    let to: Vec<u32> = used
        .iter()
        .map(|&u| {
            n += u as u32;
            n.wrapping_sub(1)
        })
        .collect();
    let keep = |all: &mut Vec<[f64; 3]>| {
        let mut u = used.iter();
        all.retain(|_| *u.next().unwrap());
    };
    keep(&mut m.points);
    keep(&mut m.velocity);
    let new = |i: &mut u32| *i = to[*i as usize];
    m.tris.iter_mut().flat_map(|t| &mut t.v).for_each(new);
    m.ties.iter_mut().for_each(|t| new(&mut t.point));
    m.lumps.iter_mut().for_each(|l| new(&mut l.0));
    m.fixed.iter_mut().for_each(new);
    for a in m.mounts.iter_mut().flat_map(|h| &mut h.ends) {
        if let Anchor::Point(i) = a {
            new(i);
        }
    }
}

/// How much each body resists being turned the way it does so least (kg m²), with what is tied to
/// it for good, and what all that weighs (kg).
fn least(m: &Model) -> Vec<(f64, f64)> {
    let mut kg = vec![0.0; m.points.len()];
    for t in m.tris.iter().filter(|t| t.material != SKIN) {
        let [a, b, c] = t.v.map(|i| DVec3::from(m.points[i as usize]));
        let of = 0.5 * (b - a).cross(c - a).length() * t.thick;
        let each = of * m.materials[t.material as usize].density / 3.0;
        t.v.iter().for_each(|&i| kg[i as usize] += each);
    }
    m.lumps.iter().for_each(|&(i, more)| kg[i as usize] += more);
    let mut all: Vec<Body> = m.bodies.clone();
    for t in m.ties.iter().filter(|t| t.hold.is_none()) {
        all[t.body as usize].bear(m.points[t.point as usize], kg[t.point as usize]);
    }
    let least = |b: &Body| {
        let [xx, yy, zz, xy, yz, zx] = b.inertia;
        let all = 0.5 * (xx + yy + zz);
        let det = xx * (yy * zz - yz * yz) - xy * (xy * zz - yz * zx) + zx * (xy * yz - yy * zx);
        // Exact for things in a line, which resist as much both other ways; for a lump half of it.
        det / (all * all).max(1e-300)
    };
    all.iter().map(|b| (least(b), b.mass)).collect()
}

/// Gives every body a surface where its weight is, if that is not within its own.
///
/// If all its weight is in a line it is as hard to turn as a lump of steel besides. One that only holds two
/// corners of sheet has all its weight in the line between them, and would not resist at all being
/// turned about that; what touches its surface, which is beside that line, set 13 g of a boot lid's
/// corner spinning at 50 million rad/s, with 50 kJ from nowhere.
pub fn cover(m: &mut Model, done: &mut Cleared) {
    let skin = m.tris.iter().filter(|t| t.material == SKIN);
    let skin: BTreeSet<u32> = skin.flat_map(|t| t.v).collect();
    let mut room = vec![(DVec3::MAX, DVec3::MIN); m.bodies.len()];
    // What may let go does not count.
    let firm = |t: &&Tie| t.hold.is_none() && skin.contains(&t.point);
    for t in m.ties.iter().filter(firm) {
        let (p, r) = (
            m.points[t.point as usize].into(),
            &mut room[t.body as usize],
        );
        *r = (r.0.min(p), r.1.max(p));
    }
    // The halves of a member have the skin between them.
    for w in &m.webs {
        let [a, b] = w.bodies.map(|b| room[b as usize]);
        let both = (a.0.min(b.0), a.1.max(b.1));
        w.bodies.iter().for_each(|&b| room[b as usize] = both);
    }
    let steel = Material::mild();
    let part = m.part("weight");
    m.stand_ins.push(part);
    let least = least(m);
    for (b, (lo, hi)) in room.into_iter().enumerate() {
        let at = DVec3::from(m.bodies[b].at);
        let bare = lo.x > hi.x || at.distance(at.clamp(lo, hi)) > OUTSIDE;
        if !bare || m.bodies[b].fixed {
            continue;
        }
        let side = (m.bodies[b].mass / steel.density).cbrt().max(SMALL);
        let Some(corners) = place(m, at, side) else {
            done.bare += 1;
            continue;
        };
        let (turns, kg) = least[b];
        let lump = kg * (kg / steel.density).cbrt().max(SMALL).powi(2) / 6.0;
        if turns < LINE * lump {
            let own = &mut m.bodies[b].inertia[..3];
            own.iter_mut().for_each(|i| *i += lump);
        }
        let v = corners.map(|p| m.point(p.to_array()));
        m.ties.extend(v.map(|i| Tie::new(i, b as u32)));
        m.tris.push(Tri {
            v,
            thick: THICK,
            material: SKIN,
            part,
        });
        if m.bodies[b].metal.is_none() {
            let known = m.materials.iter().position(|k| k.name == steel.name);
            let metal = known.map_or_else(|| m.material(steel.clone()), |k| k as u16);
            m.bodies[b].metal = Some(metal);
        }
        done.covered += 1;
    }
}

/// A triangle with sides of about `side`, or as large as there is room for, about `at` or next
/// to it.
fn place(m: &Model, at: DVec3, side: f64) -> Option<[DVec3; 3]> {
    let mut side = side;
    loop {
        // In the middle first, then to either side of a sheet that the weight is in.
        for off in [0.0, 1.0, -1.0, 2.0, -2.0, 4.0, -4.0] {
            for k in [1, 0, 2] {
                let axis = |k: usize| DVec3::AXES[k % 3];
                let middle = at + axis(k) * (off * SMALL);
                let corners = [0.0, 1.0, 2.0].map(|c: f64| {
                    let (s, c) = (c * std::f64::consts::TAU / 3.0).sin_cos();
                    middle + (axis(k + 1) * c + axis(k + 2) * s) * (side / 3f64.sqrt())
                });
                if free(m, &corners, THICK) {
                    return Some(corners);
                }
            }
        }
        if side <= SMALL {
            return None;
        }
        side = (0.7 * side).max(SMALL);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_crash::model::Tie as T;

    /// Two sheets, and a bracket without a weight of its own that holds a corner of each: it gets a
    /// surface, and turns no more easily about the line between them than a lump of its weight would.
    #[test]
    fn what_has_a_surface_resists_being_turned() {
        let mut m = Model::default();
        let steel = m.material(Material::mild());
        let part = m.part("sheet");
        let mut held = Vec::new();
        for z in [0.0, 0.022] {
            let corners = [[0.0, 0.0, z], [0.1, 0.0, z], [0.0, 0.1, z]];
            let v = corners.map(|p| m.point(p));
            held.push(v[0]);
            m.tris.push(Tri {
                v,
                thick: 1e-3,
                material: steel,
                part,
            });
        }
        m.bodies.push(Body {
            at: [0.0, 0.0, 0.011],
            ..Default::default()
        });
        m.ties.extend(held.iter().map(|&i| T::new(i, 0)));
        let (turns, kg) = least(&m)[0];
        assert!(kg > 0.02 && turns < 1e-12, "{turns} kg m² with {kg} kg");
        cover(&mut m, &mut Cleared::default());
        let (turns, lump) = (
            m.bodies[0].inertia[2],
            kg * (kg / 7850.0).cbrt().powi(2) / 6.0,
        );
        assert!((turns / lump - 1.0).abs() < 1e-9, "{turns} of {lump}");
        // Once is enough: a lump stays as it is.
        let had = m.bodies[0].inertia;
        cover(&mut m, &mut Cleared::default());
        assert_eq!(had, m.bodies[0].inertia);
    }
}
