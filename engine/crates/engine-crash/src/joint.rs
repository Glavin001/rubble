//! What holds things together, and when it lets go.
//!
//! Bodies welded together move as one frame, and a sheet's point tied to a body moves with it, so
//! holding costs nothing. What a joint carries is what it takes to make its two sides move alike:
//! mass times acceleration, less what else pushes on them. That load is shared out over the
//! joint's spots as bolts share it, and a spot lets go once the load beyond its strength has
//! drawn it open. The parts then move on as they were moving, so tearing makes and loses nothing.

use crate::frame::{groups, spread, Frames, FREE};
use crate::model::{Model, Spot};
use glam::{DMat3, DVec3};

/// A spot and how far it has opened.
#[derive(Clone, Copy, Debug)]
struct Grip {
    at: DVec3,
    normal: DVec3,
    pull: f64,
    shear: f64,
    open: f64,
    /// How fast it opens, and how far it has (m/s, m).
    speed: f64,
    gone: f64,
}

impl Grip {
    fn new(s: &Spot) -> Self {
        Grip {
            at: s.at.into(),
            normal: DVec3::from(s.normal).normalize(),
            pull: s.pull,
            shear: s.shear,
            open: s.open,
            speed: 0.0,
            gone: 0.0,
        }
    }
    /// Carry `f`, what the first side does to the second, and `pry`, its turning in the spot
    /// itself over half a flange (N), for `dt` between two sides that together weigh `kg` to it:
    /// whether it lets go. Beyond its strength it holds with that and no more, and the rest draws
    /// it open.
    fn carry(&mut self, f: DVec3, pry: DVec3, kg: f64, dt: f64) -> bool {
        let n = self.normal;
        let (along, about) = (f.dot(n), pry.dot(n));
        let pull = ((pry - n * about).length() - along).max(0.0);
        let shear = (f - n * along).length().hypot(about);
        let share = (pull / self.pull).hypot(shear / self.shear);
        if share <= 1.0 && self.speed == 0.0 {
            return false;
        }
        let size = pull.hypot(shear);
        let most = if share > 1e-6 {
            size / share
        } else {
            self.pull.min(self.shear)
        };
        self.speed = (self.speed + (size - most) / kg * dt).max(0.0);
        self.gone += self.speed * dt;
        self.gone > self.open
    }
}

/// Two bodies held together.
#[derive(Clone, Debug)]
pub struct Seam {
    pub bodies: [u32; 2],
    spots: Vec<Grip>,
    /// The middle of its spots, and the inverse of their spread about it.
    middle: DVec3,
    spread: DMat3,
    /// What the first body does to the second there (N, N m), in the world's axes.
    pub load: [DVec3; 2],
}

/// How far from a spot's middle it can still hold against prying (m): half a weld flange.
const FLANGE: f64 = 0.008;

impl Seam {
    /// Of its spots that still hold.
    fn settle(&mut self) {
        let n = self.spots.len().max(1) as f64;
        self.middle = self.spots.iter().fold(DVec3::ZERO, |a, s| a + s.at) / n;
        let own = DMat3::from_diagonal(DVec3::splat(FLANGE * FLANGE));
        let sum = |a: DMat3, s: &Grip| a + spread(s.at - self.middle) + own;
        self.spread = self.spots.iter().fold(DMat3::ZERO, sum).inverse();
    }
    pub fn holds(&self) -> usize {
        self.spots.len()
    }
}

/// A sheet's point tied to a body.
#[derive(Clone, Copy, Debug)]
struct Hold {
    point: u32,
    grip: Grip,
}

/// The joints of one frame.
#[derive(Clone, Debug, Default)]
struct Group {
    frame: u32,
    bodies: Vec<u32>,
    seams: Vec<u32>,
    /// What each seam carries of what each body needs: seam by seam, body by body.
    carries: Vec<f64>,
    /// Each point it carries, whose body it is tied to (its place in `bodies`), and its hold's
    /// place in the list, if it has one.
    points: Vec<(u32, u32, u32)>,
}

#[derive(Clone, Debug, Default)]
pub struct Joints {
    pub seams: Vec<Seam>,
    holds: Vec<Hold>,
    groups: Vec<Group>,
    /// Spots of seams, and points of sheets, that have let go so far.
    pub torn: [u32; 2],
    /// Seams that lost a spot in this step, and points that came free.
    hurt: Vec<u32>,
    loose: Vec<u32>,
    net: Vec<[DVec3; 2]>,
}

/// What the joints need to know of the points: the sheets' pull on them (N), what contact gave
/// them this step (N s), and their mass (kg).
pub struct Points<'a> {
    pub pull: &'a dyn Fn(usize) -> DVec3,
    pub given: &'a dyn Fn(usize) -> DVec3,
    pub mass: &'a [f64],
}

impl Joints {
    pub fn new(m: &Model, frames: &Frames) -> Self {
        let mut s = Joints {
            seams: m
                .welds
                .iter()
                .map(|w| {
                    assert!(!w.spots.is_empty(), "a weld without spots");
                    let mut s = Seam {
                        bodies: w.bodies,
                        spots: w.spots.iter().map(Grip::new).collect(),
                        middle: DVec3::ZERO,
                        spread: DMat3::ZERO,
                        load: [DVec3::ZERO; 2],
                    };
                    s.settle();
                    s
                })
                .collect(),
            holds: m
                .ties
                .iter()
                .filter_map(|t| {
                    t.hold.map(|h| Hold {
                        point: t.point,
                        grip: Grip::new(&h),
                    })
                })
                .collect(),
            ..Default::default()
        };
        s.regroup(frames);
        s
    }

    fn regroup(&mut self, frames: &Frames) {
        let mut seams = vec![Vec::new(); frames.all.len()];
        for (k, s) in self.seams.iter().enumerate() {
            if !s.spots.is_empty() {
                seams[frames.parts[s.bodies[0] as usize].frame as usize].push(k as u32);
            }
        }
        let mut hold = vec![FREE; frames.on.len()];
        for (k, h) in self.holds.iter().enumerate() {
            hold[h.point as usize] = k as u32;
        }
        self.groups.clear();
        for (f, (frame, seams)) in frames.all.iter().zip(seams).enumerate() {
            let held = |&i: &u32| hold[i as usize] != FREE;
            if seams.is_empty() && !frame.points.iter().any(held) {
                continue;
            }
            let place = |b: u32| frame.bodies.iter().position(|&o| o == b).unwrap();
            let ends: Vec<([usize; 2], f64)> = seams
                .iter()
                .map(|&s| {
                    let s = &self.seams[s as usize];
                    let most = s.spots.iter().map(|g| g.pull.min(g.shear)).sum();
                    (s.bodies.map(place), most)
                })
                .collect();
            self.groups.push(Group {
                frame: f as u32,
                bodies: frame.bodies.clone(),
                carries: carries(frame.bodies.len(), &ends),
                seams,
                points: frame
                    .points
                    .iter()
                    .map(|&i| (i, place(frames.by[i as usize]) as u32, hold[i as usize]))
                    .collect(),
            });
        }
    }

    /// What every joint carried over the step just taken, and what that did to it. Whether
    /// anything let go: then [`Joints::part`] is due.
    pub fn feel(&mut self, frames: &Frames, p: &Points, gravity: DVec3, dt: f64) -> bool {
        let Joints {
            seams,
            holds,
            groups,
            hurt,
            loose,
            net,
            torn,
        } = self;
        for g in groups.iter() {
            let f = &frames.all[g.frame as usize];
            // Everything in the frame's own axes, about its centre.
            let own = f.stands.transpose();
            let speed_up = own * ((f.v - f.was.0) / dt - gravity);
            let (spin, spin_up) = (
                own * (f.was.1 + f.spin) * 0.5,
                own * (f.spin - f.was.1) / dt,
            );
            let at = |r: DVec3| speed_up + spin_up.cross(r) + spin.cross(spin.cross(r));
            net.clear();
            for &b in &g.bodies {
                let b = &frames.parts[b as usize];
                let r = b.mass.at - f.home;
                let push = at(r) * b.mass.kg;
                let turn = b.mass.inertia * spin_up
                    + spin_up * b.extra
                    + spin.cross(b.mass.inertia * spin)
                    + r.cross(push);
                net.push([push - own * b.force, turn - own * b.torque]);
            }
            for &(i, body, hold) in &g.points {
                let i = i as usize;
                let (r, kg) = (frames.home[i] - f.home, p.mass[i]);
                let need = at(r) * kg - own * ((p.pull)(i) + (p.given)(i) / dt);
                net[body as usize][0] += need;
                net[body as usize][1] += r.cross(need);
                if hold != FREE && holds[hold as usize].grip.carry(need, DVec3::ZERO, kg, dt) {
                    loose.push(hold);
                    torn[1] += 1;
                }
            }
            // What holds a body still from outside carries whatever the others need.
            let still = |k: &usize| frames.parts[g.bodies[*k] as usize].fixed;
            let anchors = (0..g.bodies.len()).filter(still).count();
            if anchors > 0 {
                let moving = (0..g.bodies.len()).filter(|k| !still(k));
                let all = moving.fold([DVec3::ZERO; 2], |a, k| {
                    [a[0] + net[k][0], a[1] + net[k][1]]
                });
                for k in (0..g.bodies.len()).filter(still) {
                    net[k] = all.map(|v| -v / anchors as f64);
                }
            }
            for (k, &id) in g.seams.iter().enumerate() {
                let row = &g.carries[k * net.len()..][..net.len()];
                let mut load = [DVec3::ZERO; 2];
                for (n, &by) in net.iter().zip(row) {
                    load[0] += n[0] * by;
                    load[1] += n[1] * by;
                }
                let s = &mut seams[id as usize];
                let (force, turn) = (load[0], load[1] - (s.middle - f.home).cross(load[0]));
                s.load = [f.stands * force, f.stands * turn];
                let n = s.spots.len();
                let kg = s.bodies.map(|b| 1.0 / frames.parts[b as usize].mass.kg);
                let kg = 1.0 / ((kg[0] + kg[1]) * n as f64);
                let (each, twist, middle) = (force / n as f64, s.spread * turn, s.middle);
                let pry = twist * FLANGE;
                s.spots
                    .retain_mut(|g| !g.carry(each + twist.cross(g.at - middle), pry, kg, dt));
                if s.spots.len() < n {
                    torn[0] += (n - s.spots.len()) as u32;
                    hurt.push(id);
                }
            }
        }
        !hurt.is_empty() || !loose.is_empty()
    }

    /// Take apart what no longer holds together; freed points get their velocity in `v`.
    /// Returns those points.
    pub fn part(&mut self, frames: &mut Frames, v: &mut [DVec3]) -> Vec<u32> {
        let mut free = Vec::new();
        let mut frame: Vec<u32> = Vec::new();
        self.loose.sort_unstable();
        for h in self.loose.drain(..).rev() {
            let i = self.holds.swap_remove(h as usize).point;
            frame.push(frames.on[i as usize]);
            frames.by[i as usize] = FREE;
            free.push(i);
        }
        for s in self.hurt.drain(..) {
            let s = &mut self.seams[s as usize];
            s.settle();
            if s.spots.is_empty() {
                s.load = [DVec3::ZERO; 2];
                frame.push(frames.parts[s.bodies[0] as usize].frame);
            }
        }
        frame.sort_unstable();
        frame.dedup();
        for f in frame {
            let bodies = frames.all[f as usize].bodies.clone();
            let holding = self.seams.iter().filter(|s| !s.spots.is_empty());
            let pairs = holding.map(|s| s.bodies).filter(|b| bodies.contains(&b[0]));
            let into = groups(bodies.iter().copied(), pairs);
            frames.split(f, into, v);
        }
        self.regroup(frames);
        free
    }
}

/// What each seam carries when `n` bodies need to be pushed: what they need goes through the
/// seams as current through wires, each as good as it is strong. With no loops there is only one
/// way.
fn carries(n: usize, seams: &[([usize; 2], f64)]) -> Vec<f64> {
    // The seams' matrix, made invertible by the mean, which needs nothing.
    let mean = seams.iter().map(|s| s.1).sum::<f64>().max(1.0) / n as f64;
    let mut m = vec![vec![mean; n]; n];
    for &([a, b], w) in seams {
        m[a][a] += w;
        m[b][b] += w;
        m[a][b] -= w;
        m[b][a] -= w;
    }
    let mut inverse: Vec<Vec<f64>> = (0..n)
        .map(|i| (0..n).map(|j| f64::from(i == j)).collect())
        .collect();
    for i in 0..n {
        let by = 1.0 / m[i][i];
        for k in 0..n {
            m[i][k] *= by;
            inverse[i][k] *= by;
        }
        for j in (0..n).filter(|&j| j != i) {
            let by = m[j][i];
            for k in 0..n {
                m[j][k] -= by * m[i][k];
                inverse[j][k] -= by * inverse[i][k];
            }
        }
    }
    // From the first body to the second.
    seams
        .iter()
        .flat_map(|&([a, b], w)| {
            let (a, b) = (inverse[a].clone(), inverse[b].clone());
            (0..n).map(move |k| w * (b[k] - a[k]))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_take_the_only_way_there_is_and_share_a_loop() {
        // A chain of three: the last needs 1, the first gives it.
        let chain = carries(3, &[([0, 1], 2.0), ([1, 2], 5.0)]);
        let need = [-1.0, 0.0, 1.0];
        let load = |c: &[f64], s: usize| -> f64 { (0..3).map(|k| c[3 * s + k] * need[k]).sum() };
        assert!((load(&chain, 0) - 1.0).abs() < 1e-12);
        assert!((load(&chain, 1) - 1.0).abs() < 1e-12);
        // Joined both ways round, the short way takes two thirds.
        let ring = carries(3, &[([0, 1], 1.0), ([1, 2], 1.0), ([0, 2], 1.0)]);
        assert!((load(&ring, 2) - 2.0 / 3.0).abs() < 1e-12);
        assert!((load(&ring, 0) - 1.0 / 3.0).abs() < 1e-12);
    }
}
