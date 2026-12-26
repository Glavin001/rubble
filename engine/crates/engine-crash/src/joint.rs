//! What holds things together, and when it lets go.
//!
//! Bodies welded together move as one frame, and a sheet's point tied to a body moves with it, so
//! holding costs nothing. What a joint carries is what it takes to make its two sides move alike:
//! mass times acceleration, less what else pushes on them. What that does to its spots is in
//! [`crate::weld`]. Once they let go the parts move on as they were moving, so tearing makes and
//! loses nothing.

use crate::crew::{Crew, Split};
use crate::frame::{groups, Frame, Frames, FREE};
use crate::model::{Model, Tie};
use crate::share::{Joint, Share, Six};
use crate::weld::{Grip, Seam};
use glam::{DMat3, DVec3};
use std::collections::BTreeMap;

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
    /// The frame's bodies, or none of them if nothing there can let go.
    bodies: Vec<u32>,
    seams: Vec<(u32, Joint)>,
    braces: Vec<u32>,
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
    /// Each point's hold, or [`FREE`].
    hold: Vec<u32>,
    /// One for each frame.
    groups: Vec<Group>,
    /// Spots of seams, and points of sheets, that have let go so far.
    pub torn: [u32; 2],
    /// Seams that lost a spot in this step, and points that came free.
    hurt: Vec<u32>,
    pub loose: Vec<u32>,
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
        let hold = |t: &Tie| {
            t.hold.map(|h| Hold {
                point: t.point,
                grip: Grip::new(&h),
            })
        };
        let mut s = Joints {
            seams: m.welds.iter().map(|w| Seam::new(w, frames)).collect(),
            holds: m.ties.iter().filter_map(hold).collect(),
            hold: vec![FREE; frames.on.len()],
            braces,
            ..Default::default()
        };
        for (k, h) in (0..).zip(&s.holds) {
            s.hold[h.point as usize] = k;
        }
        let of = |b: u32| frames.parts[b as usize].frame as usize;
        let n = frames.all.len();
        let (mut seams, mut braces) = (vec![Vec::new(); n], vec![Vec::new(); n]);
        for (k, s) in (0..).zip(&s.seams) {
            seams[of(s.bodies[0])].push(k);
        }
        for (k, b) in (0..).zip(&s.braces) {
            if of(b.bodies[0]) == of(b.bodies[1]) {
                braces[of(b.bodies[0])].push(k);
            }
        }
        let all = seams.iter().zip(&braces).enumerate();
        s.groups = all.map(|(f, (w, b))| s.group(frames, f, w, b)).collect();
        s
    }

    /// The joints of frame `f`: these seams and braces between its bodies.
    fn group(&self, frames: &Frames, f: usize, seams: &[u32], braces: &[u32]) -> Group {
        let frame = &frames.all[f];
        let held = |&i: &u32| self.hold[i as usize] != FREE;
        if seams.is_empty() && !frame.points.iter().any(held) {
            return Group::default();
        }
        let place = |b: u32| frame.bodies.iter().position(|&o| o == b).unwrap();
        let joints = seams.iter().map(|&k| {
            let s = &self.seams[k as usize];
            let (at, firm, turning) = s.stiffness();
            let joint = Joint {
                ends: s.bodies.map(place),
                at: at - frame.home,
                firm,
                turning,
            };
            (k, joint)
        });
        let seams: Vec<(u32, Joint)> = joints.collect();
        let more = braces.iter().map(|&k| {
            let b = &self.braces[k as usize];
            Joint {
                ends: b.bodies.map(place),
                at: b.at - frame.home,
                firm: b.firm,
                turning: b.turning,
            }
        });
        let joints: Vec<Joint> = seams.iter().map(|s| s.1).chain(more).collect();
        let still = |&b: &u32| frames.parts[b as usize].fixed;
        let still: Vec<bool> = frame.bodies.iter().map(still).collect();
        let point = |&i: &u32| {
            let on = place(frames.by[i as usize]) as u32;
            (i, on, self.hold[i as usize])
        };
        Group {
            bodies: frame.bodies.clone(),
            share: Share::new(&still, &joints),
            seams,
            braces: braces.to_vec(),
            points: frame.points.iter().map(point).collect(),
        }
    }

    /// There is a new point, which goes free unless it is `free` already: with it goes what a
    /// tied one had of a sheet on its side of a tear.
    pub fn grow(&mut self, free: bool) {
        if !free {
            self.loose.push(self.hold.len() as u32);
        }
        self.hold.push(FREE);
    }
    /// Whether a point's tie never lets go.
    pub fn is_glued(&self, i: u32, frames: &Frames) -> bool {
        frames.by[i as usize] != FREE && self.hold[i as usize] == FREE
    }

    /// Whether anything let go: then [`Joints::part`] is due.
    pub fn is_due(&self) -> bool {
        !self.hurt.is_empty() || !self.loose.is_empty()
    }
    /// What every joint carried over the step just taken, and what that did to it.
    pub fn feel(&mut self, frames: &Frames, p: &Points, gravity: DVec3, dt: f64, crew: &Crew) {
        let (seams, holds) = (Split::new(&mut self.seams), Split::new(&mut self.holds));
        let one = |f: &Frame, g: &Group, to: &mut Felt| {
            let Felt {
                net,
                hurt,
                loose,
                spots,
            } = to;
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
                    if hold_on.carry(need, kg, dt) {
                        loose.push(i as u32);
                    }
                }
            }
            g.share.solve(net);
            for (id, joint) in &g.seams {
                let [force, turn] = joint.load(net);
                // So is a seam.
                let s = unsafe { seams.at(*id as usize) };
                s.load = [f.stands * force, f.stands * turn];
                let lost = s.carry([force, turn], dt);
                if lost > 0 {
                    *spots += lost;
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
            let own = k * PIECE..((k + 1) * PIECE).min(groups.len());
            let some = frames.all[own.clone()].iter().zip(&groups[own]);
            some.filter(|(_, g)| !g.bodies.is_empty())
                .for_each(|(f, g)| one(f, g, to));
        });
        let Joints { hurt, loose, .. } = self;
        for f in &self.felt[..pieces] {
            hurt.extend_from_slice(&f.hurt);
            loose.extend_from_slice(&f.loose);
            self.torn[0] += f.spots;
            self.torn[1] += f.loose.len() as u32;
        }
    }

    /// Take apart what no longer holds together; freed points get their velocity in `v`.
    /// Returns those points, and those that another frame carries now.
    pub fn part(&mut self, frames: &mut Frames, v: &mut [DVec3], crew: &Crew) -> Vec<u32> {
        let mut changed = Vec::new();
        // The frames whose joints changed, and whether they may have come apart.
        let mut hit = BTreeMap::new();
        for i in self.loose.drain(..) {
            hit.insert(frames.on[i as usize], true);
            (frames.by[i as usize], self.hold[i as usize]) = (FREE, FREE);
        }
        for s in self.hurt.drain(..) {
            let s = &mut self.seams[s as usize];
            s.settle(frames);
            let part = hit.entry(frames.parts[s.bodies[0] as usize].frame);
            *part.or_default() |= s.holds() == 0;
        }
        // The frames there are now whose joints must be reckoned anew.
        let mut anew = Vec::new();
        for (f, apart) in hit {
            let Group { seams, braces, .. } = std::mem::take(&mut self.groups[f as usize]);
            let mut seams: Vec<u32> = seams.into_iter().map(|s| s.0).collect();
            seams.retain(|&k| {
                let s = &mut self.seams[k as usize];
                if s.holds() == 0 {
                    s.load = [DVec3::ZERO; 2];
                }
                s.holds() > 0
            });
            let new = frames.all.len();
            if apart {
                let bodies = frames.all[f as usize].bodies.iter().copied();
                let pairs = seams.iter().map(|&k| self.seams[k as usize].bodies);
                let into = groups(bodies, pairs);
                frames.split(f, into, v, &mut changed);
            }
            for g in std::iter::once(f as usize).chain(new..frames.all.len()) {
                let on = |b: u32| frames.parts[b as usize].frame as usize == g;
                let own = |k: &u32| on(self.seams[*k as usize].bodies[0]);
                let seams: Vec<u32> = seams.iter().copied().filter(own).collect();
                let own = |k: &u32| self.braces[*k as usize].bodies.into_iter().all(on);
                let braces: Vec<u32> = braces.iter().copied().filter(own).collect();
                anew.push((g, seams, braces, Group::default()));
            }
        }
        let (own, frames) = (&*self, &*frames);
        crew.chunks(&mut anew, 1, |_, one| {
            let (g, seams, braces, group) = &mut one[0];
            *group = own.group(frames, *g, seams, braces);
        });
        self.groups.resize(frames.all.len(), Group::default());
        for (g, _, _, group) in anew {
            self.groups[g] = group;
        }
        changed
    }
}
