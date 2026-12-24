//! What holds things together, and when it lets go.
//!
//! Bodies welded together move as one frame, and a sheet's point tied to a body moves with it, so
//! holding costs nothing. What a joint carries is what it takes to make its two sides move alike:
//! mass times acceleration, less what else pushes on them. That load is shared out over the
//! joint's spots as bolts share it, and a spot lets go once the load beyond its strength has
//! drawn it open. The parts then move on as they were moving, so tearing makes and loses nothing.

use crate::crew::{Crew, Split};
use crate::frame::{groups, spread, Frames, FREE};
use crate::model::{Model, Spot};
use crate::share::{Joint, Share, Six};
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
    /// The load that it surely carries, however that lies and pries: `carry` with less than this
    /// for |f| + |pry| does nothing.
    fn safe(&self) -> f64 {
        if self.speed == 0.0 {
            // It is drawn and sheared by no more than all of the load each.
            0.7 * self.pull.min(self.shear)
        } else {
            0.0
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
    /// How far the furthest is from the middle, and the load that every one of them surely
    /// carries (m, N).
    reach: f64,
    safe: f64,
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
        let far = |s: &Grip| s.at.distance(self.middle);
        self.reach = self.spots.iter().map(far).fold(0.0, f64::max);
        self.steady();
    }
    fn steady(&mut self) {
        self.safe = self.spots.iter().map(Grip::safe).fold(f64::MAX, f64::min);
    }
    pub fn holds(&self) -> usize {
        self.spots.len()
    }
}

/// Something that never lets go, between two bodies that a joint may hold together as well.
#[derive(Clone, Copy, Debug)]
pub struct Brace {
    pub bodies: [u32; 2],
    pub at: DVec3,
    /// As in [`Joint`].
    pub firm: f64,
    pub turning: DMat3,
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
    home: DVec3,
    bodies: Vec<u32>,
    seams: Vec<(u32, Joint)>,
    share: Share,
    /// Each point it carries, whose body it is tied to (its place in `bodies`), and its hold's
    /// place in the list, if it has one.
    points: Vec<(u32, u32, u32)>,
}

#[derive(Clone, Debug, Default)]
pub struct Joints {
    pub seams: Vec<Seam>,
    braces: Vec<Brace>,
    holds: Vec<Hold>,
    groups: Vec<Group>,
    /// Spots of seams, and points of sheets, that have let go so far.
    pub torn: [u32; 2],
    /// Seams that lost a spot in this step, and points that came free.
    hurt: Vec<u32>,
    loose: Vec<u32>,
    felt: Vec<Felt>,
}

/// What one core found of some groups' joints.
#[derive(Clone, Debug, Default)]
struct Felt {
    net: Vec<Six>,
    hurt: Vec<u32>,
    loose: Vec<u32>,
    spots: u32,
}

/// Groups that one core takes at a time.
const PIECE: usize = 6;

/// What the joints need to know of the points: the sheets' pull on them (N), what contact gave
/// them this step (N s), and their mass (kg).
pub struct Points<'a> {
    pub pull: &'a (dyn Fn(usize) -> DVec3 + Sync),
    pub given: &'a (dyn Fn(usize) -> DVec3 + Sync),
    pub mass: &'a [f64],
}

impl Joints {
    pub fn new(m: &Model, frames: &Frames, braces: Vec<Brace>) -> Self {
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
                        reach: 0.0,
                        safe: 0.0,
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
            braces,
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
        let mut braces = vec![Vec::new(); frames.all.len()];
        for b in &self.braces {
            let [f, g] = b.bodies.map(|b| frames.parts[b as usize].frame as usize);
            if f == g {
                braces[f].push(b);
            }
        }
        let mut hold = vec![FREE; frames.on.len()];
        for (k, h) in self.holds.iter().enumerate() {
            hold[h.point as usize] = k as u32;
        }
        let mut old = std::mem::take(&mut self.groups);
        for (f, (frame, seams)) in frames.all.iter().zip(seams).enumerate() {
            let held = |&i: &u32| hold[i as usize] != FREE;
            if seams.is_empty() && !frame.points.iter().any(held) {
                continue;
            }
            let place = |b: u32| frame.bodies.iter().position(|&o| o == b).unwrap();
            let joints = seams.iter().map(|&k| {
                let s = &self.seams[k as usize];
                let most = s.spots.iter().map(|g| g.pull.min(g.shear)).sum();
                let joint = Joint {
                    ends: s.bodies.map(place),
                    at: s.middle - frame.home,
                    firm: most,
                    turning: s.spread.inverse() * (most / s.spots.len() as f64),
                };
                (k, joint)
            });
            let seams: Vec<(u32, Joint)> = joints.collect();
            // What nothing happened to is as it was.
            let same = |g: &&mut Group| {
                g.home == frame.home && g.bodies == frame.bodies && {
                    let one = |s: &(u32, Joint)| (s.0, s.1.firm);
                    g.seams.iter().map(one).eq(seams.iter().map(one))
                }
            };
            let share = match old.iter_mut().find(same) {
                Some(g) => std::mem::take(&mut g.share),
                None => {
                    let still = |&b: &u32| frames.parts[b as usize].fixed;
                    let still: Vec<bool> = frame.bodies.iter().map(still).collect();
                    let braces = braces[f].iter().map(|b| Joint {
                        ends: b.bodies.map(place),
                        at: b.at - frame.home,
                        firm: b.firm,
                        turning: b.turning,
                    });
                    let joints: Vec<Joint> = seams.iter().map(|s| s.1).chain(braces).collect();
                    Share::new(&still, &joints)
                }
            };
            self.groups.push(Group {
                frame: f as u32,
                home: frame.home,
                bodies: frame.bodies.clone(),
                share,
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
    pub fn feel(
        &mut self,
        frames: &Frames,
        p: &Points,
        gravity: DVec3,
        dt: f64,
        crew: &Crew,
    ) -> bool {
        let (seams, holds) = (Split::new(&mut self.seams), Split::new(&mut self.holds));
        let one = |g: &Group, to: &mut Felt| {
            let Felt {
                net,
                hurt,
                loose,
                spots,
            } = to;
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
                if hold != FREE {
                    // A point is in one frame.
                    let hold_on = unsafe { &mut holds.at(hold as usize).grip };
                    if hold_on.carry(need, DVec3::ZERO, kg, dt) {
                        loose.push(hold);
                    }
                }
            }
            g.share.solve(net);
            for (id, joint) in &g.seams {
                let [force, turn] = joint.load(net);
                // So is a seam.
                let s = unsafe { seams.at(*id as usize) };
                s.load = [f.stands * force, f.stands * turn];
                let n = s.spots.len();
                let kg = s.bodies.map(|b| 1.0 / frames.parts[b as usize].firm.kg);
                let kg = 1.0 / ((kg[0] + kg[1]) * n as f64);
                let (each, twist, middle) = (force / n as f64, s.spread * turn, s.middle);
                let pry = twist * FLANGE;
                let turn = twist.length();
                if each.length() + turn * (s.reach + FLANGE) < s.safe {
                    continue;
                }
                s.spots
                    .retain_mut(|g| !g.carry(each + twist.cross(g.at - middle), pry, kg, dt));
                s.steady();
                if s.spots.len() < n {
                    *spots += (n - s.spots.len()) as u32;
                    hurt.push(*id);
                }
            }
        };
        let groups = &self.groups;
        let pieces = groups.len().div_ceil(PIECE);
        crew.desks(&mut self.felt, pieces, |k, to| {
            to.hurt.clear();
            to.loose.clear();
            to.spots = 0;
            let some = &groups[k * PIECE..((k + 1) * PIECE).min(groups.len())];
            some.iter().for_each(|g| one(g, to));
        });
        let Joints { hurt, loose, .. } = self;
        for f in &self.felt[..pieces] {
            hurt.extend_from_slice(&f.hurt);
            loose.extend_from_slice(&f.loose);
            self.torn[0] += f.spots;
            self.torn[1] += f.loose.len() as u32;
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
