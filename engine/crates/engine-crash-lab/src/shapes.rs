//! Plain things to crash into, and wheels.

use engine_crash::model::{Body, Tie, Tri, SKIN};
use engine_crash::Model;
use glam::DVec3;
use std::f64::consts::{PI, TAU};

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

/// A round post that never moves, its foot at `at`.
pub fn post(m: &mut Model, name: &str, at: DVec3, r: f64, high: f64) {
    /// So many sides that its flats are within a millimetre of round.
    const SIDES: usize = 32;
    let part = m.part(name);
    let body = anchor(m, at);
    let ends = [0.0, high].map(|y| at + DVec3::Y * y);
    let mut ids: Vec<u32> = ends.iter().map(|&p| m.point(p.into())).collect();
    for k in 0..SIDES {
        let (s, c) = (k as f64 / SIDES as f64 * TAU).sin_cos();
        ids.extend(ends.map(|p| m.point((p + DVec3::new(c, 0.0, s) * r).into())));
    }
    m.ties.extend(ids.iter().map(|&p| Tie::new(p, body)));
    for k in 0..SIDES {
        let [a, b, c, d] = [0, 1, 2, 3].map(|i| ids[2 + (2 * k + i) % (2 * SIDES)]);
        let all = [[a, b, d], [a, d, c], [ids[0], a, c], [ids[1], d, b]];
        m.tris.extend(all.map(|v| Tri {
            v,
            thick: 1e-3,
            material: SKIN,
            part,
        }));
    }
}

/// Gives a body a tyre's skin: `r` big, `wide` along its axle, which is level and points along
/// `axle`.
pub fn tyre(m: &mut Model, wheel: u32, at: DVec3, axle: DVec3, r: f64, wide: f64, part: u16) {
    const N: usize = 16;
    let ahead = axle.cross(DVec3::Y);
    let half = 0.5 * wide;
    let mut ring = |x: f64, r: f64| -> Vec<u32> {
        let on = (0..N).map(|k| {
            let t = (k as f64 + 0.5) / N as f64 * TAU;
            let p = at + axle * x - DVec3::Y * (r * t.cos()) + ahead * (r * t.sin());
            let q = m.point(p.to_array());
            m.ties.push(Tie::new(q, wheel));
            q
        });
        on.collect()
    };
    // Its flats stand at the tyre's radius.
    let r = r / (PI / N as f64).cos();
    let rings = [
        ring(-half, 0.55 * r),
        ring(-half, r),
        ring(half, r),
        ring(half, 0.55 * r),
    ];
    for w in 0..rings.len() {
        let (p, q) = (&rings[w], &rings[(w + 1) % rings.len()]);
        for k in 0..N {
            let n = (k + 1) % N;
            let two = [[p[k], q[k], q[n]], [p[k], q[n], p[n]]];
            m.tris.extend(two.map(|v| Tri {
                v,
                thick: 5e-3,
                material: SKIN,
                part,
            }));
        }
    }
}
