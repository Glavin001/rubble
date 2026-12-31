//! Metal in mid-crash goes on with a step of another length.
//!
//! That can carry more or less of a triangle's stiffness than the last one could. What it holds
//! stays: a softer triangle springs further for the same energy, and pulls less. Only what it
//! would have to spring too far for goes, as heat. So a run may change its step whenever it likes.

use super::flow::{curl, drawn, holds, keep, measure, redraw, room};
use super::{mises2, squared, Block, Depth, NOTHING, WEIGHT, ZETA};
use crate::material::SPRINGY;
use crate::simd::{Plain, Wide, F8, V3};

/// How hard a strain (11, 22, 2·12) is on the metal: the stress it takes to yield over the
/// stiffness, squared.
fn hard(nu: Plain, e: [Plain; 3]) -> Plain {
    let (more, less) = (Plain::all(1.0) + nu, Plain::all(1.0) - nu);
    mises2(
        (e[0] + e[1]) * more,
        (e[0] - e[1]) * less,
        e[2] * less * 0.5,
    )
}

/// `edges`: two edges from the first corner, as they are now, and the `fold`s at its edges. The
/// rest as in [`super::flow::fit`]. The energy that each m³ let go of for it.
pub(super) fn refit(
    b: &mut Block,
    edges: [V3<Plain>; 2],
    fold: &[Plain; 3],
    sharp: Plain,
    most: f32,
) -> Plain {
    let (zero, one) = (Plain::zero(), Plain::all(1.0));
    let least = Plain::all(NOTHING);
    let load = |v: &[F8; 3]| v.each_ref().map(Plain::load);
    let shape = |b: &Block| b.q.each_ref().map(Plain::load);
    let strain = |b: &Block| {
        let c = squared(&shape(b), edges[0], edges[1]);
        [(c[0] - one) * 0.5, (c[1] - one) * 0.5, c[2] * 0.5]
    };
    let curved = |b: &Block| {
        let half = Plain::load(&b.half);
        curl(&shape(b), &load(&b.h), fold).map(|k| k * half)
    };
    // What the depths spring by for bending alone, and the most any of that is hard on the metal.
    let springs = |b: &Block, bent: [Plain; 3]| {
        let each = b.depth.iter().zip(ZETA);
        let each = each.map(|(d, zeta)| [0, 1, 2].map(|i| bent[i] * zeta - Plain::load(&d.ep[i])));
        <[_; 4]>::try_from(each.collect::<Vec<_>>()).unwrap()
    };
    let nu = Plain::load(&b.nu);
    let (c0, firm) = (Plain::load(&b.c), Plain::load(&b.firm));
    let (s0, e) = (c0 * firm, strain(b));
    let bends = springs(b, curved(b));

    let [c, s] = room(b, sharp, most);
    keep(b, c, s);
    let firm = Plain::load(&b.firm);
    // One torn through holds nothing, and neither does an empty lane.
    let root = |over: Plain, under: Plain| {
        Plain::pick(under.gt(least), (over / under.max(least)).sqrt(), one)
    };
    // No depth is strained past what it yields at, nor further than metal may spring, and none is
    // pressed into more folds: first by stretching, then by what bending adds to that.
    let far = Plain::all(SPRINGY) * firm;
    let limit = |d: &Depth| (Plain::load(&d.yield_pa) / c.max(least)).min(far);
    let mut by = root(s0, s);
    let mut pull = [e[0], e[1], e[2] + e[2]].map(|e| e * firm * by);
    let across = |a: Plain, b: Plain| (a * a + b * b).sqrt();
    let (sum, dif) = (
        (pull[0] + pull[1]) * (nu + 1.0),
        (pull[0] - pull[1]) * (one - nu),
    );
    let main = (sum.abs() + across(dif, pull[2] * (one - nu))) * 0.5;
    let over = main * c / Plain::load(&b.tucks.ease);
    let alone = hard(nu, pull).sqrt();
    let over = b
        .depth
        .iter()
        .fold(over.max(one), |x, d| x.max(alone / limit(d).max(least)));
    by = by / over;
    pull = pull.map(|p| p / over);
    let mut turn = root(c0, c);
    for (d, bend) in b.depth.iter().zip(&bends) {
        let (p, b) = (hard(nu, pull), hard(nu, *bend));
        let both = hard(nu, [0, 1, 2].map(|i| pull[i] + bend[i]));
        let with = (both - p - b) * 0.5;
        let room = (limit(d) * limit(d) - p).max(zero);
        let most = ((with * with + b * room).sqrt() - with) / b.max(least * least);
        turn = Plain::pick(b.gt(least * least), turn.min(most), turn);
    }
    // From the strain e to `by` times that: the shape at rest is drawn by √((1 + 2e)/(1 + 2·by·e)).
    let t = e.map(|e| e * by * 2.0);
    let (a, d) = (t[0] + one, t[1] + one);
    let det = (one - by) / (a * d - t[2] * t[2]);
    let further = [
        (e[0] * d - e[2] * t[2]) * det,
        (e[1] * a - e[2] * t[2]) * det,
        (e[2] * a - e[0] * t[2]) * det,
    ];
    let (q, _) = redraw(drawn(further), &shape(b), e);
    (0..4).for_each(|i| q[i].store(&mut b.q[i]));
    measure::<Plain>(b);
    let mut let_go = s0 * holds(nu, e) - s * holds(nu, strain(b));

    // Bending is about the mean, whatever that is,
    let bent = curved(b);
    for ((d, zeta), (e, w)) in (b.depth.iter_mut().zip(ZETA)).zip(bends.into_iter().zip(WEIGHT)) {
        for i in 0..3 {
            (bent[i] * zeta - e[i] * turn).store(&mut d.ep[i]);
        }
        let held = holds(nu, [e[0], e[1], e[2] * 0.5]) * w;
        let_go = let_go + held * (c0 - c * turn * turn);
    }
    // What was the stress a step ago is that of the metal as it is now.
    let less = s * by / s0.max(least);
    for v in b.tucks.last.iter_mut().chain(&mut b.ring.pull) {
        (Plain::load(v) * less).store(v);
    }
    Plain::pick(c0.gt(zero), let_go, zero)
}
