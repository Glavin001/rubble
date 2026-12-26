//! The metal of one length of member: what its shape costs.
//!
//! Its strips are followed at two places along it. Inside it nothing but the metal decides how
//! the shape is shared out, so four numbers are left to find each step, all at once, where
//! nothing gains by changing them (the least of one energy):
//!
//! - how much more one place stretches than the other, so that both carry the same pull. A hinge
//!   folds one side of the section and so shortens its middle; forced to share that with the
//!   rest, a hinge would spread along the whole length.
//! - how far the webs shear when it bends in an S, about each axis: the walls bend and the webs
//!   shear by as much as makes them push back alike.
//! - how far the spring in line with it gives: the softness a time step needs, if any.

use crate::fiber::{Answer, Now, Pose, Slice, Strips, MOST};
use crate::material::{Material, SPRINGY};
use crate::section::Shape;
use crate::simd::Wide;
use glam::{DMat3, DVec2, DVec3};

/// A length's six numbers: how long it is, its twist, and how far each end has turned from the
/// line between them, about y and z; or what they meet.
pub type Six = [f64; 6];
type Four = [f64; 4];

#[derive(Clone, Debug)]
pub struct Span {
    /// Length at rest (m), volume of metal (m³).
    pub length: f64,
    pub volume: f64,
    strips: Vec<Strips>,
    slices: [Slice; 2],
    /// Moduli (Pa), and how much of them, and of its stretching alone, the step can carry.
    pub young: f64,
    pub shear: f64,
    pub stiff: f64,
    pub firm: f64,
    /// Yield stress of new metal (Pa).
    limit: f64,
    /// ∫z², ∫y² of the section about its middle (m⁴), and that middle (z, y). The areas that shear
    /// when it bends about y and about z
    /// (m²), and the torsion constants of its cell and of its walls by themselves (m⁴).
    pub bend: [f64; 2],
    pub middle: [f64; 2],
    pub webs: [f64; 2],
    pub cell: f64,
    pub flat: f64,
    /// The section's mean of [1, z, y] ⊗ [1, z, y].
    moments: [[f64; 3]; 3],
    /// How much of its stiffness a step can carry as it is bent now (`left`), and how much of
    /// that when pushed sideways (`sway`). Folds spring more softly ([`crate::fiber`]): by the
    /// square of its shortest (`short`). All as last used are `worn`.
    pub left: f64,
    pub sway: f64,
    short: f64,
    worn: [f64; 3],
    /// The four numbers, and how far from the least energy they were left (J per unit).
    inside: Four,
    off: Four,
    /// The part of the webs' shear that yielded.
    slipped: [f64; 2],
    /// Where the spring in line with it and the walls' own twisting are slack: not at nothing once
    /// a step of another length has changed their stiffness.
    slack: f64,
    wound: f64,
    /// Both places' stretch and bending by the six numbers alone, and the twist, a step ago.
    outer: [[f64; 3]; 2],
    twist: f64,
    /// The spring's and webs' stiffness, and with springing walls the inverse of all four's.
    own: Four,
    solve: [Four; 4],
}

/// What a new shape would make of the strips at both places.
pub type Tried = [[Now; MOST]; 2];
pub const UNTRIED: Tried = [[Now::NONE; MOST]; 2];

/// A new shape: stretch and bending at both places by the six numbers alone, how much further it
/// twisted, and its moduli.
struct Shaped {
    outer: [[f64; 3]; 2],
    twist: f32,
    young: f32,
    shear: f32,
    worn: f32,
}

/// Where along the length the two places are: how much more an S bends it there (1/m, × length).
const SIDE: [f64; 2] = [-3.464_101_615_137_754_6, 3.464_101_615_137_754_6];
/// Which place the stretch goes to.
const LEAN: [f64; 2] = [1.0, -1.0];
/// Rounds in which flowing metal may settle, and what it may be off by (of its strength).
const TRIES: usize = 8;
const NEAR: f64 = 1e-3;
/// The least stiffness metal is reckoned with when looking for the answer, and the share the
/// step's spring may take at least.
const FLOWS: f64 = 1e-3;
const LEAST: f64 = 1e-6;

impl Span {
    pub fn new(shape: &Shape, m: &Material, material: u16, length: f64) -> Span {
        let strips = Strips::of(shape, 1.0 / length);
        let slice = Slice::new(shape, &strips, m, material, 0.5 * length);
        let mut moments = [[0.0; 3]; 3];
        for s in &shape.strips {
            let at = [1.0, s.at.y, s.at.x];
            for i in 0..3 {
                for j in 0..3 {
                    moments[i][j] += s.share * at[i] * at[j];
                }
            }
        }
        let middle = [shape.middle.y, shape.middle.x];
        let mut s = Span {
            length,
            volume: shape.area * length,
            slices: [slice.clone(), slice],
            strips,
            young: m.e,
            shear: m.e / (2.0 * (1.0 + m.nu)),
            stiff: 1.0,
            firm: 1.0,
            limit: m.flow.at(0.0).0 as f64,
            bend: [0, 1].map(|k| shape.bend[k] - shape.area * middle[k] * middle[k]),
            middle,
            webs: [shape.shear[1], shape.shear[0]],
            cell: shape.cell,
            flat: shape.flat,
            moments,
            left: 1.0,
            sway: 1.0,
            short: 1.0,
            worn: [1.0; 3],
            inside: [0.0; 4],
            off: [0.0; 4],
            slipped: [0.0; 2],
            slack: 0.0,
            wound: 0.0,
            outer: [[1.0, 0.0, 0.0]; 2],
            twist: 0.0,
            own: [0.0; 4],
            solve: [[0.0; 4]; 4],
        };
        s.soften(1.0, 1.0);
        s
    }

    /// The most any strip of it has flowed, and folded.
    pub fn strain(&self) -> [f32; 2] {
        let [a, b] = &self.slices;
        let flowed = a.strain(&self.strips).max(b.strain(&self.strips));
        [flowed, a.folded().max(b.folded())]
    }

    /// The middle of its section (y, z), the pull it takes, and how much it resists being turned
    /// about that middle as a joint of the same strength does (N m²), along it, y and z.
    pub fn strength(&self) -> (DVec2, f64, DMat3) {
        let firm = self.limit * self.volume / self.length;
        let [[_, z, y], [_, zz, zy], [_, _, yy]] = self.moments;
        let (zz, zy, yy) = (zz - z * z, zy - z * y, yy - y * y);
        let turning = DMat3::from_cols(
            DVec3::new(yy + zz, 0.0, 0.0),
            DVec3::new(0.0, zz, -zy),
            DVec3::new(0.0, -zy, yy),
        );
        (DVec2::new(y, z), firm, turning * firm)
    }

    /// Make it `stiff` times as stiff as its metal, and `firm` times that when stretched.
    pub fn soften(&mut self, stiff: f64, firm: f64) {
        (self.stiff, self.firm) = (stiff, firm);
        self.ready(1.0);
    }

    /// The same in mid-crash, for a step of another length, and what is `left` of that as it is
    /// bent. All that springs in it holds what it held, but for what it would have to spring too
    /// far for: that, and what they let go of as they find their balance again (J).
    pub fn refit(&mut self, [stiff, firm]: [f64; 2], [left, sway]: [f64; 2]) -> f64 {
        let u = self.inside;
        let (was, own) = ([self.stiff, self.left], self.own);
        let spring = own[1] * (u[1] - self.slack);
        let webs = [0, 1].map(|k| self.web(k, &u));
        (self.stiff, self.firm, self.left, self.sway) = (stiff, firm, left, sway);
        self.ready(self.outer[0][0]);
        self.worn = [self.left, self.short, self.sway];
        // What pulled `held`, as stiff as `then`, is as stiff as `now`.
        let back = |held: f64, then: f64, now: f64| held * (now / then).sqrt();
        self.slack = u[1] - back(spring, own[1], self.own[1]) / self.own[1];
        let mut let_go = 0.0;
        for k in 0..2 {
            let (held, then, now) = (webs[k], own[2 + k], self.own[2 + k]);
            let most = self.most_web(k);
            let pull = back(held, then, now).clamp(-most, most);
            self.slipped[k] = u[2 + k] - pull / now;
            let_go += 0.5 * (held * held / then - pull * pull / now);
        }
        let by = (was[0] * was[1] / (stiff * left)).sqrt();
        self.wound = self.twist - (self.twist - self.wound) * by;
        let shear = (self.shear / self.young) as f32;
        for s in &mut self.slices {
            let (stiff, left) = ([was[0], stiff], [was[1], left]);
            let gone = s.refit(&self.strips, stiff, left, self.short, shear);
            let_go += 0.5 * self.volume * self.young * gone;
        }
        // Not all of it changed alike, so it pulls on itself.
        let young = self.young * self.stiff;
        let at = self
            .slices
            .each_ref()
            .map(|s| s.stands(&self.strips, young));
        let own = [
            0.0,
            self.own[1] * (u[1] - self.slack),
            self.web(0, &u),
            self.web(1, &u),
        ];
        self.off = add(&self.felt(&at.map(|a| a.0)), &own, 1.0);
        let gives = inverse(self.together(&at.map(|a| a.1), self.own));
        let_go + 0.5 * dot(&self.off, &times(&gives, &self.off))
    }

    /// The parts' stiffness, and the walls' share in the answer while they spring.
    ///
    /// Pushed sideways, a length folded to a quarter would be 16 times as stiff as when it was
    /// straight, and no step could carry it. Its webs are folded too, so they take that up:
    /// with walls and webs in line it is never stiffer than it began, and `sway` of that.
    fn ready(&mut self, stretch: f64) {
        let now = (stretch * stretch).min(1.0);
        let walls = self.left * self.short;
        let web = [0, 1].map(|k| {
            let bend = 12.0 * self.young * self.bend[k] / self.length;
            let web = self.shear * self.webs[k] * self.length;
            let all = (1.0 / bend + 1.0 / web) / self.sway;
            self.stiff * walls / (all - now / bend)
        });
        let spring = self.firm / (1.0 - self.firm).max(LEAST);
        let young = self.young * self.stiff;
        self.own = [
            0.0,
            self.volume * young * spring * self.left,
            web[0],
            web[1],
        ];
        let walls = self.moments.map(|r| r.map(|m| m * young * walls));
        self.solve = inverse(self.together(&[walls; 2], self.own));
    }

    /// Where the place `k` is stretched and bent to when the four numbers are `u`.
    fn at(&self, outer: &[f64; 3], k: usize, u: &Four) -> [f64; 3] {
        let side = SIDE[k] / self.length;
        [
            outer[0] + LEAN[k] * u[0] - u[1],
            outer[1] - side * u[2],
            outer[2] + side * u[3],
        ]
    }
    /// What the four numbers feel of what each place answers.
    fn felt(&self, f: &[[f64; 3]; 2]) -> Four {
        let mut r = [0.0; 4];
        for k in 0..2 {
            let side = SIDE[k] / self.length;
            r[0] += LEAN[k] * f[k][0];
            r[1] -= f[k][0];
            r[2] -= side * f[k][1];
            r[3] += side * f[k][2];
        }
        r.map(|r| 0.5 * self.volume * r)
    }
    /// The four numbers' stiffness from the walls' at each place and their `own`.
    fn together(&self, walls: &[[[f64; 3]; 3]; 2], own: Four) -> [Four; 4] {
        let mut m = [[0.0; 4]; 4];
        for j in 0..4 {
            let mut u = [0.0; 4];
            u[j] = 1.0;
            let f = [0, 1].map(|k| {
                let x = self.at(&[0.0; 3], k, &u);
                walls[k].map(|r| r[0] * x[0] + r[1] * x[1] + r[2] * x[2])
            });
            let r = self.felt(&f);
            (0..4).for_each(|i| m[i][j] = r[i]);
            m[j][j] += own[j];
        }
        m
    }
    /// What each web pushes back with, slipped by `u`; no more than its yield.
    fn web(&self, k: usize, u: &Four) -> f64 {
        let most = self.most_web(k);
        (self.own[2 + k] * (u[2 + k] - self.slipped[k])).clamp(-most, most)
    }
    fn most_web(&self, k: usize) -> f64 {
        let yields = self.webs[k] * self.length * self.limit / 3f64.sqrt();
        yields.min(self.own[2 + k] * SPRINGY as f64)
    }

    /// Try the four numbers `u`: what each place answers, and how far `u` is from the least
    /// energy. Not a closure: those lose the instruction set their caller has.
    #[inline(always)]
    fn place<W: Wide>(&mut self, to: &Shaped, u: &Four, now: &mut Tried) -> ([Answer; 2], Four) {
        let mut each = [Answer::default(); 2];
        let mut f = [[0.0; 3]; 2];
        for k in 0..2 {
            let x = self.at(&to.outer[k], k, u);
            let pose = Pose {
                stretch: x[0] as f32,
                by_z: x[1] as f32,
                by_y: x[2] as f32,
                twist: to.twist,
                young: to.young,
                shear: to.shear,
                worn: to.worn,
            };
            let a = self.slices[k].try_out::<W>(&self.strips, &pose, &mut now[k]);
            (each[k], f[k]) = (a, [a.pull, a.by_z, a.by_y]);
        }
        let spring = self.own[1] * (u[1] - self.slack);
        let own = [0.0, spring, self.web(0, u), self.web(1, u)];
        (each, add(&self.felt(&f), &own, 1.0))
    }

    /// Bring the metal to a new shape: what the six numbers meet, the energy it holds and the
    /// heat it made on the way. `now` is to work in.
    #[inline(always)]
    pub(crate) fn answer<W: Wide>(
        &mut self,
        pose: &Six,
        materials: &[Material],
        dt: f64,
        now: &mut Tried,
    ) -> (Six, f64, f64) {
        let l0 = self.length;
        let [long, twist, a2, a3, b2, b3] = *pose;
        let stretch = long / l0;
        let (was, old) = (self.worn[0] * self.worn[1], self.own);
        self.short = self.short.min(stretch * stretch);
        let worn = [self.left, self.short, self.sway];
        if worn != self.worn {
            self.worn = worn;
            self.ready(stretch);
        }
        let worn = self.left * self.short;
        let (young, shear) = (self.young * self.stiff, self.shear * self.stiff);
        let (s, c) = ([0.5 * (a2 + b2), 0.5 * (a3 + b3)], [b2 - a2, b3 - a3]);
        let outer = SIDE.map(|side| {
            [
                stretch,
                (c[0] + side * s[0]) / l0,
                -(c[1] + side * s[1]) / l0,
            ]
        });
        // If nothing flows the walls spring, and this is the answer.
        let springs = young * worn;
        let more = [0, 1].map(|k| {
            let by = [0, 1, 2].map(|i| outer[k][i] - self.outer[k][i]);
            self.moments
                .map(|r| springs * (r[0] * by[0] + r[1] * by[1] + r[2] * by[2]))
        });
        let mut off = add(&self.off, &self.felt(&more), 1.0);
        let before = self.inside;
        let mut u = add(&before, &times(&self.solve, &off), -1.0);
        let to = Shaped {
            outer,
            twist: (twist - self.twist) as f32,
            young: young as f32,
            shear: shear as f32,
            worn: worn as f32,
        };
        let (mut each, r) = self.place::<W>(&to, &u, now);
        off = r;
        // Look on from there if something flows, or it is not the shape it was. The energy is all
        // but convex, so downhill leads there, and where a step goes past the lowest point along
        // its way it goes back.
        let force = self.volume * self.limit;
        let push = [0, 1].map(|k| self.webs[k] * l0 * self.limit);
        let small = [force, force, push[0], push[1]].map(|f| NEAR * f);
        let settled = |off: &Four| (0..4).all(|i| off[i].abs() <= small[i]);
        for _ in 0..TRIES {
            if settled(&off) {
                break;
            }
            let mut walls = [[[0.0; 3]; 3]; 2];
            for (w, now) in walls.iter_mut().zip(&*now) {
                *w = Slice::stiff::<W>(&self.strips, now, young as f32, FLOWS as f32);
            }
            let mut own = self.own;
            for k in 0..2 {
                if self.web(k, &u).abs() >= self.most_web(k) {
                    own[2 + k] *= FLOWS;
                }
            }
            let way = times(&inverse(self.together(&walls, own)), &off).map(|d| -d);
            let down = dot(&off, &way);
            let (from, mut by) = (u, 1.0);
            for _ in 0..TRIES {
                u = add(&from, &way, by);
                (each, off) = self.place::<W>(&to, &u, now);
                let up = dot(&off, &way);
                if up <= -0.3 * down || settled(&off) {
                    break;
                }
                // Where metal starts to flow the way turns sharply: well short of half way.
                by *= (down / (down - up)).clamp(0.05, 0.5);
            }
        }

        // What the step's spring lets go of as it softens, like the webs below.
        let mut heat = if self.own[1] != old[1] {
            0.5 * (old[1] - self.own[1]) * (before[1] - self.slack) * (u[1] - self.slack)
        } else {
            0.0
        };
        let web = [0, 1].map(|k| self.web(k, &u));
        for k in 0..2 {
            let (now, own) = (web[k], self.own[2 + k]);
            // What the web's softening since the last step lets go of, and what yields of it.
            let held = old[2 + k] * (before[2 + k] - self.slipped[k]);
            heat += 0.5 * (1.0 / own - 1.0 / old[2 + k]) * held * now;
            let by = u[2 + k] - self.slipped[k] - now / own;
            self.slipped[k] += by;
            heat += now * by;
        }
        let flat = shear * worn * self.flat / l0;
        let wound = twist - self.wound;
        let ribbon = 0.5 * flat * wound * wound;
        heat += ribbon * (was / worn - 1.0);
        let mut elastic = ribbon
            + 0.5 * self.own[1] * (u[1] - self.slack).powi(2)
            + 0.5
                * (0..2)
                    .map(|k| web[k] * web[k] / self.own[2 + k])
                    .sum::<f64>();
        let half = 0.5 * self.volume;
        for (slice, now) in self.slices.iter_mut().zip(&*now) {
            let (holds, made) = slice.settle::<W>(&self.strips, now, materials, dt as f32);
            elastic += holds * half;
            heat += made * half;
        }
        (self.inside, self.off) = (u, off);
        (self.outer, self.twist) = (outer, twist);

        let [g, h] = each;
        let to = half / l0;
        let c_push = [(g.by_z + h.by_z) * to, -(g.by_y + h.by_y) * to];
        let s_push = [
            0.5 * (h.by_z - g.by_z) * SIDE[1] * to,
            -0.5 * (h.by_y - g.by_y) * SIDE[1] * to,
        ];
        let push = [
            (g.pull + h.pull) * to,
            (g.twist + h.twist) * half + flat * wound,
            s_push[0] - c_push[0],
            s_push[1] - c_push[1],
            s_push[0] + c_push[0],
            s_push[1] + c_push[1],
        ];
        (push, elastic, heat)
    }
}

fn add(a: &Four, b: &Four, by: f64) -> Four {
    [0, 1, 2, 3].map(|i| a[i] + by * b[i])
}
fn dot(a: &Four, b: &Four) -> f64 {
    (0..4).map(|i| a[i] * b[i]).sum()
}
fn times(m: &[Four; 4], v: &Four) -> Four {
    m.map(|r| dot(&r, v))
}

/// The inverse of a positive matrix: Gauss and Jordan, without pivoting.
fn inverse(mut m: [Four; 4]) -> [Four; 4] {
    for i in 0..4 {
        let by = 1.0 / m[i][i];
        m[i][i] = 1.0;
        m[i] = m[i].map(|x| x * by);
        let row = m[i];
        for (j, r) in m.iter_mut().enumerate() {
            if j != i {
                let by = std::mem::replace(&mut r[i], 0.0);
                (0..4).for_each(|k| r[k] -= by * row[k]);
            }
        }
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::Section;
    use crate::simd::Plain;

    /// Whatever shape a length has been drawn or crushed to, as it rings there it holds and heats
    /// by what was done to it. Its two places share its shape out afresh every step; left even a
    /// little short of balance they feed the ringing, and a wreck shook for ever. Crushed flat and
    /// bent double, its inner strips are shorter than nothing by their place: one that pushes
    /// there and is not paid for it gave a wall crash 40 kJ.
    #[test]
    fn a_ringing_length_books_all_that_is_done_to_it() {
        let steel = [Material::steel("s", 340e6, 450e6)];
        let (dt, l) = (1.0 / 16e3, 0.12);
        let shape = Shape::new(&Section::boxed(0.06, 0.09, 1.6e-3), &steel[0], 0.5 * l);
        for (to, by) in [(0.6, 1.0), (0.9, 1.0), (1.1, 1.0), (1.3, 1.0), (0.2, 10.0)] {
            let mut s = Span::new(&shape, &steel[0], 0, l);
            // As a car's are, to be carried by its steps.
            s.soften(0.77, 0.15);
            let (mut was, mut met, mut held) = ([l, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0; 6], 0.0);
            let (mut off, mut turned, mut now) = (0.0, 0.0, UNTRIED);
            for i in 0..1200 {
                let (there, t) = ((i as f64 / 400.0).min(1.0), i as f64);
                let pose = [
                    l * (1.0 + (to - 1.0) * there + 0.004 * (1.1 * t).sin()),
                    0.2 * by * there + 0.01 * (0.7 * t).sin(),
                    0.1 * by * there + 0.004 * (0.9 * t).sin(),
                    0.004 * (1.3 * t).sin(),
                    -0.15 * by * there + 0.004 * (1.7 * t).sin(),
                    0.05 * by * there,
                ];
                let (push, holds, heat) = s.answer::<Plain>(&pose, &steel, dt, &mut now);
                let work = |k: usize| 0.5 * (push[k] + met[k]) * (pose[k] - was[k]);
                let done: f64 = (0..6).map(work).sum();
                if i > 400 {
                    off += holds - held + heat - done;
                    turned += done.abs();
                }
                (was, met, held) = (pose, push, holds);
            }
            let share = off / turned;
            println!("to {to}: {off:.2} J of {turned:.0} J from nowhere, {share:.1e}");
            assert!(share.abs() < 1e-3, "to {to}: {share}");
        }
    }

    #[test]
    fn an_inverse_undoes() {
        let m = [
            [4.0, 1.0, 0.5, 0.0],
            [1.0, 1e6, 0.0, 0.2],
            [0.5, 0.0, 2.0, 0.1],
            [0.0, 0.2, 0.1, 1.0],
        ];
        let i = inverse(m);
        for r in 0..4 {
            let mut e = [0.0; 4];
            e[r] = 1.0;
            let back = times(&m, &times(&i, &e));
            assert!((0..4).all(|k| (back[k] - e[k]).abs() < 1e-9), "{back:?}");
        }
    }
}
