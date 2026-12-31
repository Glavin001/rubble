//! How firm mounts may be.
//!
//! A step carries nothing that rings faster than a limit, and more than one thing pulls on a body.
//! Members take what they can use, and leave mounts a small share. A body without any has that room
//! to spare, less what its own sheets need: light things held by nothing but mounts, such as the
//! columns of a barrier's honeycomb, are held many times more firmly for it.
//!
//! Everything here is stiffness times the step's square. On a body of mass M (six by six) mounts
//! of stiffness k along u ring no faster than the greatest of M⁻¹·Σ 2k·u·uᵀ, as each mount's two
//! sides take at most twice what one would by itself.

use crate::frame::{Mass, Part};
use crate::model::Anchor;
use crate::mount::Held;
use crate::share::{across, Block};
use glam::{DMat3, DVec3};
use std::collections::BTreeMap;

/// Squared frequency times the step's square: what sheets and members may have, what mounts have
/// beside members, and what all may have together however far the two sides of a mount turn. A
/// step carries 4; contact needs some.
const METAL: f64 = crate::sim::RING * crate::sim::RING;
const SHARE: f64 = 0.2;
const TURNED: f64 = 2.0;
const ALL: f64 = 3.4;
/// What a stop has, as if it were the only thing there. It is struck, not held, and the firmer it
/// is the more the books miss in the step that meets it.
const STRUCK: f64 = 1.0 / 30.0;

/// What a mount asks for one way: how stiff it is, and whether it has a stop.
#[derive(Clone, Copy, Debug)]
pub struct Want {
    pub stiff: f64,
    pub stop: bool,
}

/// One way that a mount holds a body or a point: which, how that moves for a unit of push, as much
/// as a unit of its own motion weighs.
struct Use {
    mount: usize,
    way: usize,
    moves: [f64; 6],
}

/// A body or a point that mounts hold.
struct Thing {
    uses: Vec<Use>,
    /// For each mount: how far a unit of push, and of turning, moves it at most, whichever way.
    most: Vec<(usize, [f64; 2])>,
    /// What mounts may have of it as it stands, and turned.
    room: [f64; 2],
}

/// The greatest of a matrix that has none below 0, or a little more: no more than 6 %.
fn greatest(m: &Block) -> f64 {
    let trace = |m: &Block| {
        let t = |m: DMat3| m.x_axis.x + m.y_axis.y + m.z_axis.z;
        t(m.0[0][0]) + t(m.0[1][1])
    };
    let whole = trace(m);
    if whole.is_nan() || whole <= 0.0 {
        return 0.0;
    }
    let mut p = Block::NONE;
    p.add(m, 1.0 / whole);
    for _ in 0..5 {
        p = p.times(&p);
    }
    whole * trace(&p).powf(1.0 / 32.0)
}

/// How a body moves when it is pushed and turned about its middle; what cannot turn does not.
pub fn eases(p: &Part) -> (f64, DMat3) {
    let i = p.firm.inertia;
    let line = 1e-6 * (i.x_axis.x + i.y_axis.y + i.z_axis.z) + p.extra;
    let turns = (i + DMat3::from_diagonal(DVec3::splat(line))).inverse();
    let turns = if turns.is_finite() {
        turns
    } else {
        DMat3::ZERO
    };
    (1.0 / p.firm.kg, turns)
}

/// What its sheets have of a body without members.
fn sheets(p: &Part) -> f64 {
    let Mass { kg, at, inertia } = p.sheet;
    let r = across(at - p.firm.at) * kg;
    let own = inertia + crate::frame::spread(at - p.firm.at) * kg;
    let own = Block([[DMat3::IDENTITY * kg, r.transpose()], [r, own]]);
    let (light, turns) = eases(p);
    let ease = Block([[DMat3::IDENTITY * light, DMat3::ZERO], [DMat3::ZERO, turns]]);
    METAL * greatest(&ease.times(&own))
}

/// Lower triangular, times its own mirror image the matrix.
fn root(m: DMat3) -> DMat3 {
    let a = |i: usize, j: usize| m.col(j)[i];
    let part = |v: f64| v.max(0.0).sqrt();
    let over = |v: f64, by: f64| if by > 0.0 { v / by } else { 0.0 };
    let l00 = part(a(0, 0));
    let (l10, l20) = (over(a(1, 0), l00), over(a(2, 0), l00));
    let l11 = part(a(1, 1) - l10 * l10);
    let l21 = over(a(2, 1) - l20 * l10, l11);
    let l22 = part(a(2, 2) - l20 * l20 - l21 * l21);
    DMat3::from_cols_array(&[l00, l10, l20, 0.0, l11, l21, 0.0, 0.0, l22])
}

/// How stiff each mount may be each way, in a step of `dt`, if it asks for `want`. `members` says
/// which bodies have any.
pub fn fit(
    all: &[Held],
    want: &[[Want; 6]],
    parts: &[Part],
    members: &[bool],
    mass: &[f64],
    dt: f64,
) -> Vec<[f64; 6]> {
    let mut things: BTreeMap<(bool, u32), Thing> = BTreeMap::new();
    for (mount, h) in all.iter().enumerate() {
        let (body, other) = h.sides();
        for side in [Anchor::Body(body), other] {
            let (name, room, light, turns, arm) = match side {
                Anchor::Point(i) => {
                    let light = 1.0 / mass[i as usize];
                    ((true, i), [SHARE; 2], light, DMat3::ZERO, DVec3::ZERO)
                }
                Anchor::Body(b) => {
                    let p = &parts[b as usize];
                    if p.fixed {
                        continue;
                    }
                    let room = if members[b as usize] {
                        [SHARE, TURNED]
                    } else {
                        let own = sheets(p);
                        [METAL + SHARE - own, ALL - own]
                    };
                    let (light, turns) = eases(p);
                    ((false, b), room, light, turns, h.home() - p.firm.at)
                }
            };
            let t = things.entry(name).or_insert(Thing {
                uses: Vec::new(),
                most: Vec::new(),
                room,
            });
            let half = root(turns).transpose();
            for way in (0..6).filter(|&k| want[mount][k].stiff > 0.0 || want[mount][k].stop) {
                let a = h.axes().col(way % 3);
                let (v, w) = if way < 3 {
                    (a * light.sqrt(), half * arm.cross(a))
                } else {
                    (DVec3::ZERO, half * a)
                };
                t.uses.push(Use {
                    mount,
                    way,
                    moves: [v.x, v.y, v.z, w.x, w.y, w.z],
                });
            }
            let x = across(arm);
            let of = |m: DMat3| greatest(&Block([[m, DMat3::ZERO], [DMat3::ZERO; 2]]));
            let swing = of(x.transpose() * turns * x);
            t.most.push((mount, [light + swing, of(turns)]));
        }
    }
    // To begin with, as if each were the only one.
    let mut gives = vec![[0.0; 6]; all.len()];
    for u in things.values().flat_map(|t| &t.uses) {
        gives[u.mount][u.way] += u.moves.iter().map(|m| m * m).sum::<f64>();
    }
    let most: Vec<[f64; 6]> = (gives.iter().zip(want))
        .map(|(gives, want)| {
            std::array::from_fn(|k| {
                let (alone, own) = (1.0 / gives[k], want[k].stiff * dt * dt);
                match (gives[k] > 0.0, want[k].stop) {
                    (false, _) => 0.0,
                    (_, true) => own.max(STRUCK * alone),
                    _ => own,
                }
            })
        })
        .collect();
    let mut stiff: Vec<[f64; 6]> = (gives.iter().zip(&most))
        .map(|(g, m)| {
            std::array::from_fn(|k| {
                if g[k] > 0.0 {
                    m[k].min(1.0 / g[k])
                } else {
                    0.0
                }
            })
        })
        .collect();
    // Each way of each takes what is left of whichever side has less.
    const TRIES: usize = 30;
    for last in (0..TRIES).rev() {
        let mut by = vec![[f64::INFINITY; 6]; all.len()];
        for t in things.values() {
            let k = |u: &Use| stiff[u.mount][u.way];
            let turned = t.most.iter().map(|(m, most)| {
                let k = |w: std::ops::Range<usize>| {
                    stiff[*m][w].iter().fold(0.0, |a: f64, &k| a.max(k))
                };
                2.0 * (k(0..3) * most[0] + k(3..6) * most[1])
            });
            let turned = t.room[1] / turned.sum::<f64>();
            if last == 0 {
                // What holds for certain.
                let mut whole = Block::NONE;
                for u in &t.uses {
                    let [a, b, c, d, e, f] = u.moves;
                    let (v, w) = (DVec3::new(a, b, c), DVec3::new(d, e, f));
                    let by = |p: DVec3, q: DVec3| DMat3::from_cols(p * q.x, p * q.y, p * q.z);
                    let one = Block([[by(v, v), by(v, w)], [by(w, v), by(w, w)]]);
                    whole.add(&one, 2.0 * k(u));
                }
                let s = (t.room[0] / greatest(&whole)).min(turned).min(1.0);
                t.uses
                    .iter()
                    .for_each(|u| by[u.mount][u.way] = by[u.mount][u.way].min(s));
                continue;
            }
            for u in &t.uses {
                // How much there is in its own direction: two that pull alike are treated alike.
                let dot = |o: &Use| (0..6).map(|i| u.moves[i] * o.moves[i]).sum::<f64>();
                let there = t.uses.iter().map(|o| 2.0 * k(o) * dot(o).powi(2));
                let there = there.sum::<f64>() / dot(u);
                let s = (t.room[0] / there).min(turned);
                by[u.mount][u.way] = by[u.mount][u.way].min(s.sqrt());
            }
        }
        for ((k, by), most) in stiff.iter_mut().zip(&by).zip(&most) {
            for w in 0..6 {
                if k[w] > 0.0 {
                    k[w] = (k[w] * by[w]).min(most[w]);
                }
            }
        }
    }
    let each = stiff.iter().map(|k| k.map(|k| k / (dt * dt)));
    each.collect()
}
