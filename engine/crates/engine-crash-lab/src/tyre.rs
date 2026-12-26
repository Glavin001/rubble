//! A wheel with a tyre that squashes: a tread in staves, each end of one on a spring from the
//! rim.
//!
//! What a tyre does in a crash is give: about a tenth of a metre, at a few tens of kilonewtons,
//! before its rim is met. And it rolls: a rigid ring of flats would drum on the road with every
//! one of them.

use engine_crash::model::{Anchor, Mount, Tie, Tri, SKIN};
use engine_crash::Model;
use glam::DVec3;
use std::f64::consts::{PI, TAU};

pub struct Tyre {
    /// How high its axle stands (m), and its width.
    pub r: f64,
    pub wide: f64,
    /// What its tread and belts weigh (kg), and what it carries as it stands (N).
    pub kg: f64,
    pub load: f64,
}

/// The tread's and the belts' share of a wheel: two thirds of a tyre of 9 kg on a rim of 10.
pub const TREAD: f64 = 0.31;
/// A locked one's friction on dry concrete: 0.76 of its load in skid tests, and 0.6 to 0.8 in the
/// tables that crash investigators go by.
pub const RUBS: f64 = 0.75;
/// Staves round it.
const N: usize = 16;
/// A passenger car's tyre is this stiff under its load (N/m): by Rhyne's relation,
/// 0.00028·p·√(w·D) + 3.45 kg/mm, with 220 kPa, a footprint 0.17 m wide and 0.67 m across.
const STIFF: f64 = 237e3;
/// The rim, beside the height of its axle, and the room that the squashed tread takes on it (m).
const RIM: f64 = 0.6;
const FLAT: f64 = 0.02;
/// The share of its load that it answers with against its motion. Tyres that were struck lose 0.04 to
/// 0.08 (2.1 to 4.2 % of critical damping), and with this alone one resists rolling as they do, with a
/// hundredth of its load.
const LOSS: f64 = 0.05;
/// A real tread is a belt under tension, which leaves the road smoothly. A stave jumps off it and rings
/// by itself, so it has a damper too, of this many seconds times its stiffness. That is what keeps the
/// axle quiet, and half as much again to roll.
const QUIET: f64 = 1e-4;

/// Gives body `wheel` a tyre round `at`, on the ground below. Its axle is level and points along
/// `axle`.
pub fn tyre(m: &mut Model, wheel: u32, at: DVec3, axle: DVec3, t: &Tyre, part: u16) {
    if m.rough.iter().all(|r| r.0 != part) {
        m.rough.push((part, RUBS));
    }
    let ahead = axle.cross(DVec3::Y);
    let way = |k: usize| {
        let a = (k as f64 + 0.5) / N as f64 * TAU;
        ahead * a.sin() - DVec3::Y * a.cos()
    };
    // It stands on one stave, so four springs carry it.
    let stiff = STIFF / 4.0;
    let sunk = t.load / STIFF;
    let r = (t.r + sunk) / (PI / N as f64).cos();
    let rim = RIM * t.r;
    let mut bead = |side: f64| -> Vec<u32> {
        let on = (0..N).map(|k| {
            let q = m.point((at + axle * (0.45 * side * t.wide) + way(k) * rim).into());
            m.ties.push(Tie::new(q, wheel));
            q
        });
        on.collect()
    };
    let beads = [bead(-1.0), bead(1.0)];
    let mut tread = |side: f64| -> Vec<u32> {
        let on = (0..N).map(|k| {
            let out = way(k);
            let slack = at + axle * (0.5 * side * t.wide) + out * r;
            // What would be in the ground is pressed flat on it.
            let up = (at.y - t.r - slack.y).max(0.0);
            let q = m.point((slack + DVec3::Y * up).into());
            m.lumps.push((q, t.kg / (2 * N) as f64));
            let to = [axle, out, axle.cross(out)];
            let off = to.map(|a| -up * a.y);
            let f = Mount::FIRM;
            m.mounts.push(Mount {
                axes: [axle.into(), out.into()],
                loss: LOSS,
                drag: [0.0, stiff * QUIET, 0.0, 0.0, 0.0, 0.0],
                slack: [off[0], off[1], off[2], 0.0, 0.0, 0.0],
                travel: [f, r - rim - FLAT, f, f, f, f],
                ..Mount::rubber(
                    [Anchor::Body(wheel), Anchor::Point(q)],
                    (slack + DVec3::Y * up).into(),
                    stiff,
                    f,
                    f,
                )
            });
            q
        });
        on.collect()
    };
    let [left, right] = [tread(-1.0), tread(1.0)];
    let [inner, outer] = beads;
    let rings = [inner, left, right, outer];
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

/// Sets a wheel turning, its tread with it.
pub fn turn(m: &mut Model, wheel: u32, spin: DVec3) {
    let b = &mut m.bodies[wheel as usize];
    b.spin = spin.into();
    let (at, v) = (DVec3::from(b.at), DVec3::from(b.velocity));
    for h in &m.mounts {
        if let [Anchor::Body(b), Anchor::Point(q)] = h.ends {
            if b == wheel {
                let r = DVec3::from(m.points[q as usize]) - at;
                m.velocity[q as usize] = (v + spin.cross(r)).into();
            }
        }
    }
}
