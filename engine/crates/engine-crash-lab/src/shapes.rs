//! Plain things to crash into, and wheels.

use engine_crash::model::{Body, Tie, Tri, SKIN};
use engine_crash::Model;
use glam::DVec3;
use std::f64::consts::TAU;

/// Something that never moves.
pub fn slab(m: &mut Model, name: &str, at: [f64; 3], size: [f64; 3]) {
    let part = m.part(name);
    let (b, _) = m.block(at, size, 1.0, 1e-3, part);
    m.bodies[b as usize].fixed = true;
}

/// A body that never moves, without a surface yet.
pub fn anchor(m: &mut Model, at: DVec3) -> u32 {
    m.bodies.push(Body {
        at: at.into(),
        mass: 1.0,
        inertia: [1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
        fixed: true,
        ..Default::default()
    });
    m.bodies.len() as u32 - 1
}

/// A wall that never moves, facing -z at z = 0, its skin's points on these lines across and up.
pub fn wall(m: &mut Model, name: &str, across: &[f64], up: &[f64]) {
    let part = m.part(name);
    let body = anchor(m, DVec3::ZERO);
    let mut ids = Vec::new();
    for &y in up {
        // Seen from the front, so that its sheet faces that way.
        for &x in across.iter().rev() {
            ids.push(m.point([x, y, 0.0]));
        }
    }
    m.ties.extend(ids.iter().map(|&i| Tie::new(i, body)));
    let (n, k) = (across.len(), up.len());
    m.grid(&ids, n - 1, k - 1, false, 1e-3, SKIN, part);
}

/// A round post that never moves, its foot at `at`. Its skin has a ring of points at each of the
/// heights `rings`, the last at its top.
pub fn post(m: &mut Model, name: &str, at: DVec3, r: f64, rings: &[f64]) {
    /// So many sides that its flats are within a millimetre of round.
    const SIDES: usize = 32;
    let part = m.part(name);
    let body = anchor(m, at);
    let up: Vec<DVec3> = [&0.0]
        .into_iter()
        .chain(rings)
        .map(|&y| at + DVec3::Y * y)
        .collect();
    let mut point = |p: DVec3| {
        let id = m.point(p.into());
        m.ties.push(Tie::new(id, body));
        id
    };
    let round = |k: usize| {
        let (s, c) = (k as f64 / SIDES as f64 * TAU).sin_cos();
        DVec3::new(c, 0.0, s) * r
    };
    let ends = [up[0], up[rings.len()]].map(&mut point);
    let sides = |p: &DVec3| (0..SIDES).map(|k| point(*p + round(k))).collect();
    let ids: Vec<Vec<u32>> = up.iter().map(sides).collect();
    let mut all = Vec::new();
    for k in 0..SIDES {
        let next = (k + 1) % SIDES;
        for i in 0..rings.len() {
            let [a, b, c, d] = [ids[i][k], ids[i + 1][k], ids[i][next], ids[i + 1][next]];
            all.extend([[a, b, d], [a, d, c]]);
        }
        let top = &ids[rings.len()];
        all.extend([
            [ends[0], ids[0][k], ids[0][next]],
            [ends[1], top[next], top[k]],
        ]);
    }
    m.tris.extend(all.into_iter().map(|v| Tri {
        v,
        thick: 1e-3,
        material: SKIN,
        part,
    }));
}
