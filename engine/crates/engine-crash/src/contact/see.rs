//! The close pairs of two patches.
//!
//! First whether a plane parts them; then which of their edges, corners and triangles have boxes
//! near each other, which leaves few; then the distances of those, eight at a time.

use super::gap::{edge, face, SLOP};
use super::hull::apart;
use super::lie::Lie;
use super::patch::{lanes, Patch, EDGES};
use super::shape::Kind;
use crate::frame::FREE;
use crate::simd::{Wide, L, V3};

/// A patch with triangles as large as a wall's is measured no better than to this (m).
const COARSE: f32 = 1e-4;

/// How to look at two patches.
#[derive(Clone, Copy, Debug)]
pub struct Ask {
    /// They share points, or are one, so nothing keeps them apart as wholes; else the way they
    /// last were.
    pub joined: bool,
    pub way: [f32; 3],
    /// With more room between them than this they need no list (m).
    pub enough: f32,
    /// List what is closer than touching by this (m).
    pub margin: f32,
}

/// What looking at two patches showed.
#[derive(Clone, Copy, Debug)]
pub enum Seen {
    /// One thing carries both: nothing to see until they part.
    One,
    /// So much room between them along a way.
    Apart([f32; 3], f32),
    /// Their close pairs were found, and how far they can come together before there are more.
    Close(f32),
}

/// A pair closer than was asked: by how much its gap is over touching, its gap, and the gap at
/// which it touches (m); and the places of its points in their patches.
#[derive(Clone, Copy, Debug)]
pub struct Found {
    pub over: f32,
    pub gap: f32,
    pub touch: f32,
    pub at: [u8; 4],
    pub shape: Shape,
}

/// Which patch the points of a pair are of: the first two of each, or the corner of the first
/// and the triangle of the second, or the other way round.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Shape {
    Corner,
    Turned,
    Edges,
}

impl Shape {
    pub fn kind(self) -> Kind {
        match self {
            Shape::Edges => Kind::Edge,
            _ => Kind::Face,
        }
    }
}

/// The most pairs of a thing of one patch and a thing of another.
const PAIRS: usize = (EDGES * L) * (EDGES * L);

/// What is found, and pairs still to be measured: a thing of the one patch and one of the other.
#[derive(Clone, Debug)]
pub struct Sight {
    pub found: Vec<Found>,
    one: Vec<u8>,
    two: Vec<u8>,
    n: usize,
}

impl Default for Sight {
    fn default() -> Self {
        Sight {
            found: Vec::new(),
            one: vec![0; PAIRS + L],
            two: vec![0; PAIRS + L],
            n: 0,
        }
    }
}

impl Sight {
    #[inline(always)]
    fn push(&mut self, one: usize, two: usize) {
        (self.one[self.n], self.two[self.n]) = (one as u8, two as u8);
        self.n += 1;
    }
    /// Eight of the pairs from number `k` on; lanes left over repeat the last.
    #[inline(always)]
    fn eight(&self, k: usize) -> [[usize; 2]; L] {
        std::array::from_fn(|l| {
            let k = (k + l).min(self.n - 1);
            [self.one[k] as usize, self.two[k] as usize]
        })
    }
}

/// How far a row of eight things reaches along four axes, x, y, z and the way between the
/// patches: least and most.
#[derive(Clone, Copy)]
struct Reach<W>([W; 4], [W; 4]);

impl<W: Wide> Reach<W> {
    #[inline(always)]
    fn of<const N: usize>(c: [V3<W>; N], way: V3<W>) -> Self {
        let first = [c[0].x, c[0].y, c[0].z, c[0].dot(way)];
        let mut r = Reach(first, first);
        for v in &c[1..] {
            for (a, h) in [v.x, v.y, v.z, v.dot(way)].into_iter().enumerate() {
                r.0[a] = r.0[a].min(h);
                r.1[a] = r.1[a].max(h);
            }
        }
        r
    }
    /// How far each of these is from `b` at least.
    #[inline(always)]
    fn off(&self, b: &Reach<W>) -> W {
        let mut off = (self.0[0] - b.1[0]).max(b.0[0] - self.1[0]);
        for a in 1..4 {
            off = off.max(self.0[a] - b.1[a]).max(b.0[a] - self.1[a]);
        }
        off
    }
    /// Lane `l` in all lanes.
    #[inline(always)]
    fn lane(all: &[[[f32; L]; 4]; 2], l: usize) -> Self {
        let mut r = Reach([W::zero(); 4], [W::zero(); 4]);
        for a in 0..4 {
            r.0[a] = W::all(all[0][a][l]);
            r.1[a] = W::all(all[1][a][l]);
        }
        r
    }
    #[inline(always)]
    fn lanes(&self) -> [[[f32; L]; 4]; 2] {
        let mut r = [[[0.0; L]; 4]; 2];
        for a in 0..4 {
            r[0][a] = self.0[a].lanes();
            r[1][a] = self.1[a].lanes();
        }
        r
    }
    /// All eight as one.
    #[inline(always)]
    fn whole(&self) -> Self {
        let mut r = *self;
        for a in 0..4 {
            r.0[a] = W::all(self.0[a].least());
            r.1[a] = -W::all((-self.1[a]).least());
        }
        r
    }
}

/// A patch as it lies: its points and what is half its gauge at each.
type Laid<W> = (V3<W>, W);

/// What all pairs of two patches are asked.
#[derive(Clone, Copy)]
struct Look<W> {
    way: V3<W>,
    margin: f32,
    /// The most by which two touch, and how far apart two boxes may be for what is in them to
    /// matter.
    touch: f32,
    reach: f32,
    joined: bool,
    same: bool,
}

/// How two patches stand to each other. Finds the pairs of them that are closer than touching
/// and the margin asked, unless there is room enough between them.
#[inline(always)]
pub fn see<W: Wide>(two: [(&Patch, &Lie); 2], ask: &Ask, sight: &mut Sight) -> Seen {
    let [(a, la), (b, lb)] = two;
    sight.found.clear();
    if a.frame != FREE && a.frame == b.frame {
        return Seen::One;
    }
    let touch = a.thick + b.thick;
    let slop = if la.large || lb.large { COARSE } else { SLOP };
    let off = la.to(lb);
    let p: Laid<W> = (V3::load(&la.x), W::load(&a.half));
    let q: Laid<W> = (V3::load(&lb.x) + V3::all(off), W::load(&b.half));
    let mut way = ask.way;
    if ask.joined {
        way = [0.0; 3];
    } else {
        let moved = |v: [f32; 3]| [v[0] + off[0], v[1] + off[1], v[2] + off[2]];
        let qbox = (moved(lb.around.0), moved(lb.around.1));
        let enough = touch + slop + ask.margin.max(ask.enough);
        let room = apart((&p.0, &la.around), (&q.0, &qbox), &mut way, enough) - touch - slop;
        if room > ask.enough + slop {
            return Seen::Apart(way, room);
        }
    }
    let k = Look {
        way: V3::all(way),
        margin: ask.margin + slop,
        touch,
        reach: ask.margin + slop + touch,
        joined: ask.joined,
        same: std::ptr::eq(a, b),
    };
    let mut left = edges::<W>([a, b], [p, q], &k, sight);
    left = left.min(faces::<W>([a, b], [p, q], &k, Shape::Corner, sight));
    if !k.same {
        left = left.min(faces::<W>([b, a], [q, p], &k, Shape::Turned, sight));
    }
    sight.found.iter_mut().for_each(|f| f.over -= slop);
    Seen::Close(ask.margin.max(left - slop))
}

/// The edges of two patches, each with half its gauge. Returns how far over touching the gaps of
/// those that it did not find are at least.
#[inline(always)]
fn edges<W: Wide>([a, b]: [&Patch; 2], [p, q]: [Laid<W>; 2], k: &Look<W>, s: &mut Sight) -> f32 {
    let (all_p, all_q) = (
        Reach::of([p.0], k.way).whole(),
        Reach::of([q.0], k.way).whole(),
    );
    let reach = W::all(k.reach);
    let mut nearest = W::all(f32::MAX);
    let (n, m) = (a.n[0] as usize, b.n[0] as usize);
    let mut mine = [Reach([W::zero(); 4], [W::zero(); 4]); EDGES];
    let mut near = [0; EDGES];
    for (i, e) in a.edges[..n.div_ceil(L)].iter().enumerate() {
        mine[i] = Reach::of([W::turn(p, &e[0]).0, W::turn(p, &e[1]).0], k.way);
        let off = mine[i].off(&all_q);
        near[i] = W::bits(reach.gt(off)) & lanes(a.n[0], i);
        nearest = nearest.min(beyond(off, reach));
    }
    s.n = 0;
    for (j, f) in b.edges[..m.div_ceil(L)].iter().enumerate() {
        let theirs = Reach::of([W::turn(q, &f[0]).0, W::turn(q, &f[1]).0], k.way);
        let off = theirs.off(&all_p);
        nearest = nearest.min(beyond(off, reach));
        let mut left = W::bits(reach.gt(off)) & lanes(b.n[0], j);
        let each = theirs.lanes();
        while left != 0 {
            let l = left.trailing_zeros() as usize;
            left &= left - 1;
            let one = Reach::lane(&each, l);
            let t = f.map(|v| b.ids[v[l] as usize]);
            // Of one patch, each pair once.
            for i in if k.same { j } else { 0 }..n.div_ceil(L) {
                let off = mine[i].off(&one);
                let mut close = W::bits(reach.gt(off)) & near[i];
                nearest = nearest.min(beyond(off, reach));
                if k.same && i == j {
                    close &= !0 << (l + 1);
                }
                while close != 0 {
                    let m = close.trailing_zeros() as usize;
                    close &= close - 1;
                    if k.joined {
                        let s = a.edges[i].map(|v| a.ids[v[m] as usize]);
                        if s[0] == t[0] || s[0] == t[1] || s[1] == t[0] || s[1] == t[1] {
                            continue;
                        }
                    }
                    s.push(i * L + m, j * L + l);
                }
            }
        }
    }
    let mut over = W::all(f32::MAX);
    for at in (0..s.n).step_by(L) {
        let who = s.eight(at);
        let e = [0, 1].map(|c| who.map(|w| a.edges[w[0] / L][c][w[0] % L]));
        let f = [0, 1].map(|c| who.map(|w| b.edges[w[1] / L][c][w[1] % L]));
        let ((e0, h0), (e1, h1)) = (W::turn(p, &e[0]), W::turn(p, &e[1]));
        let ((f0, g0), (f1, g1)) = (W::turn(q, &f[0]), W::turn(q, &f[1]));
        let gap = edge(e1 - e0, f1 - f0, e0 - f0).sqrt();
        let touch = (h0 + h1 + g0 + g1) / W::all(2.0);
        over = over.min(beyond(gap - touch, W::all(k.margin)));
        keep(gap, touch, s.n - at, k, Shape::Edges, &mut s.found, |l| {
            let at = [e[0][l], e[1][l], f[0][l], f[1][l]];
            let on = |p: &Patch, i: u8| p.on[i as usize];
            (at, [on(a, at[0]), on(a, at[1]), on(b, at[2]), on(b, at[3])])
        });
    }
    (nearest.least() - k.touch).min(over.least())
}

/// Those of `off` that are no less than `reach`; the others are looked at more closely, or found.
#[inline(always)]
fn beyond<W: Wide>(off: W, reach: W) -> W {
    W::pick(reach.gt(off), W::all(f32::MAX), off)
}

/// The corners of the one patch against the triangles of the other.
#[inline(always)]
fn faces<W: Wide>(
    [a, b]: [&Patch; 2],
    [p, q]: [Laid<W>; 2],
    k: &Look<W>,
    shape: Shape,
    s: &mut Sight,
) -> f32 {
    let (at, thick) = W::turn(p, &a.corners);
    let mine = Reach::of([at], k.way);
    let (all_p, all_q) = (mine.whole(), Reach::of([q.0], k.way).whole());
    let reach = W::all(k.reach);
    let off = mine.off(&all_q);
    let near = W::bits(reach.gt(off)) & lanes(a.n[2], 0);
    let mut nearest = beyond(off, reach);
    if near == 0 {
        return nearest.least() - k.touch;
    }
    let m = b.n[1] as usize;
    s.n = 0;
    for (j, t) in b.faces[..m.div_ceil(L)].iter().enumerate() {
        let c = [
            W::turn(q, &t[0]).0,
            W::turn(q, &t[1]).0,
            W::turn(q, &t[2]).0,
        ];
        let theirs = Reach::of(c, k.way);
        let off = theirs.off(&all_p);
        nearest = nearest.min(beyond(off, reach));
        let mut left = W::bits(reach.gt(off)) & lanes(b.n[1], j);
        let each = theirs.lanes();
        while left != 0 {
            let l = left.trailing_zeros() as usize;
            left &= left - 1;
            let off = mine.off(&Reach::lane(&each, l));
            let mut close = W::bits(reach.gt(off)) & near;
            nearest = nearest.min(beyond(off, reach));
            while close != 0 {
                let m = close.trailing_zeros() as usize;
                close &= close - 1;
                let i = a.ids[a.corners[m] as usize];
                if k.joined && t.iter().any(|v| b.ids[v[l] as usize] == i) {
                    continue;
                }
                s.push(m, j * L + l);
            }
        }
    }
    let mut over = W::all(f32::MAX);
    for from in (0..s.n).step_by(L) {
        let who = s.eight(from);
        let i = who.map(|w| w[0] as u8);
        let t = [0, 1, 2].map(|c| who.map(|w| b.faces[w[1] / L][c][w[1] % L]));
        let (o, h) = W::turn((at, thick), &i);
        let (u, g0) = W::turn(q, &t[0]);
        let ((v, g1), (w, g2)) = (W::turn(q, &t[1]), W::turn(q, &t[2]));
        let gap = face(o - u, v - u, w - u).sqrt();
        let touch = h + (g0 + g1 + g2) / W::all(3.0);
        over = over.min(beyond(gap - touch, W::all(k.margin)));
        keep(gap, touch, s.n - from, k, shape, &mut s.found, |l| {
            let at = [a.corners[i[l] as usize], t[0][l], t[1][l], t[2][l]];
            let on = |i: u8| b.on[i as usize];
            (at, [a.on[at[0] as usize], on(at[1]), on(at[2]), on(at[3])])
        });
    }
    (nearest.least() - k.touch).min(over.least())
}

/// Keep those of the first `n` lanes that are closer than asked, unless one frame carries both.
#[inline(always)]
fn keep<W: Wide>(
    gap: W,
    touch: W,
    n: usize,
    k: &Look<W>,
    shape: Shape,
    found: &mut Vec<Found>,
    who: impl Fn(usize) -> ([u8; 4], [u32; 4]),
) {
    let over = gap - touch;
    let mut hits = W::bits(W::all(k.margin).gt(over)) & ((1 << n.min(L)) - 1);
    if hits == 0 {
        return;
    }
    let (over, gap, touch) = (over.lanes(), gap.lanes(), touch.lanes());
    while hits != 0 {
        let m = hits.trailing_zeros() as usize;
        hits &= hits - 1;
        let (at, on) = who(m);
        if on[0] != FREE && on == [on[0]; 4] {
            continue;
        }
        found.push(Found {
            over: over[m],
            gap: gap[m],
            touch: touch[m],
            at,
            shape,
        });
    }
}
