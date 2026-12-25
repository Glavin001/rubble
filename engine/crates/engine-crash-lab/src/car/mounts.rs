//! What holds a car's parts together but gives: hinges, latches, engine mounts, bolted blocks,
//! and the suspension.

use super::build::{mounted, Build, Grip};
use super::holds::fastener;
use super::parts::Shape;
use engine_crash::model::{Anchor, Mount, Tie, Tri, SKIN};
use engine_crash::Material;
use engine_vehiclegen::kit::asm::Axle;
use engine_vehiclegen::kit::join::JoinKind;
use glam::DVec3;

const F: f64 = Mount::FIRM;
/// What door hinges and latches must hold by law, and about what they do (N): FMVSS 206.
const DOOR: f64 = 11e3;
/// How far a door's hinge or latch, or a bolted bracket, is drawn before it lets go (m).
const DRAWN: f64 = 0.01;
/// An engine mount's stiffness each way (N/m): with four or five of them the engine bounces at
/// about 10 Hz, as they are chosen to.
const ENGINE: f64 = 200e3;
const ENGINE_PITCH: f64 = 10.0;
/// The share of its load that rubber answers with against its motion: its loss factor, 0.02 to 0.1
/// for a mount made to damp little and 0.15 to 0.4 for one made to damp.
const RUBBER_LOSS: f64 = 0.1;
/// Load at which its bracket gives, and the work of breaking it.
const ENGINE_MOST: f64 = 15e3;
const ENGINE_TOUGH: f64 = 300.0;

/// Ride: how fast a corner bounces on its spring (Hz), and its share of critical damping.
const BOUNCE: f64 = 1.3;
const DAMPED: f64 = 0.3;
/// How far a wheel goes up and down before its strut is at its end (m): as passenger cars do.
const TRAVEL: f64 = 0.1;
/// What an arm or a strut carries before it bends (N), and the work of tearing it off (J).
const ARM: f64 = 40e3;
const ARM_TOUGH: f64 = 3e3;

impl Build<'_> {
    /// Hinges, latches and what holds the blocks.
    pub fn mounts(&mut self) {
        let of = self.of;
        for j in of.joins.iter().filter(|j| mounted(of, j)) {
            let [a, b] = j.parts;
            let (p, q) = (&of.parts[a], &of.parts[b]);
            let engine = [p, q].iter().any(|p| p.name == "lump_powertrain");
            for &at in &j.points {
                let ends = [self.end(a, at), self.end(b, at)];
                let mount = match j.kind {
                    _ if engine => {
                        let lag = RUBBER_LOSS / (std::f64::consts::TAU * ENGINE_PITCH);
                        let c = ENGINE * lag;
                        Mount {
                            drag: [c, c, c, 0.0, 0.0, 0.0],
                            ..Mount::rubber(ends, at.to_array(), ENGINE, ENGINE_MOST, ENGINE_TOUGH)
                        }
                    }
                    JoinKind::Bolt => {
                        let most = fastener(j.kind, at, DVec3::Y, p, q).shear;
                        Mount::rubber(ends, at.to_array(), F, most, most * DRAWN)
                    }
                    _ => Mount::rubber(ends, at.to_array(), F, DOOR, DOOR * DRAWN),
                };
                self.m.mounts.push(mount);
            }
        }
    }
    /// What a joint at a place of a part takes hold of: one end of it has to be a body, so a
    /// sheet's corner that nothing rigid holds gets a plate behind it, as big as one triangle.
    fn end(&mut self, part: usize, at: DVec3) -> Anchor {
        let h = match self.grip(part, at) {
            Grip::Body(b) => return Anchor::Body(b),
            Grip::Hold(h) => h,
        };
        if let Some(b) = self.holds.body(h) {
            return Anchor::Body(b);
        }
        let point = self.held[h];
        let b = self.body(self.m.points[point as usize].into());
        let x = |i: u32| DVec3::from(self.m.points[i as usize]);
        let free = |i: u32| self.m.ties.iter().all(|t| t.point != i);
        let (cut, to) = self.cut[part].as_ref().expect("a sheet is cut");
        let here = cut.t.iter().map(|t| t.map(|c| to[c as usize]));
        let here = here.filter(|t| t.contains(&point));
        let how = |t: &[u32; 3]| {
            let held = t.iter().filter(|&&i| !free(i)).count();
            (
                held,
                (t.iter().map(|&i| x(i)).sum::<DVec3>() / 3.0).distance(at),
            )
        };
        let best = here.min_by(|s, t| how(s).partial_cmp(&how(t)).unwrap());
        let mut plate = best.unwrap_or([point; 3]).to_vec();
        plate.retain(|&i| i != point && free(i));
        plate.push(point);
        self.m.ties.extend(plate.iter().map(|&i| Tie::new(i, b)));
        self.holds.all[h].body = Some(b);
        Anchor::Body(b)
    }

    /// Hubs and wheels, on arms from the subframes and struts from the body.
    pub fn wheels(&mut self) {
        let of = self.of;
        // What each axle carries besides its own.
        let sprung: Vec<(DVec3, f64)> = self.masses();
        let kg: f64 = sprung.iter().map(|m| m.1).sum();
        let z = sprung.iter().map(|m| m.0.z * m.1).sum::<f64>() / kg;
        let (front, rear) = (of.axles[0].z, of.axles[1].z);
        let share = (z - rear) / (front - rear);
        for (a, share) in of.axles.iter().zip([share, 1.0 - share]) {
            for side in [1.0, -1.0] {
                self.wheel(a, side, 0.5 * share * kg);
            }
        }
    }
    fn wheel(&mut self, a: &Axle, side: f64, load: f64) {
        let name = format!(
            "wheel_{}{}",
            if a.z > -1.0 { "f" } else { "r" },
            if side > 0.0 { "l" } else { "r" }
        );
        let part = self.m.part(&name);
        let at = DVec3::new(0.5 * side * a.track, a.wheel_y, a.z);
        let (hub, wheel) = (self.body(at), self.body(at));
        // A hub's mass within a hand of its middle; a wheel's near its rim.
        for k in 0..6 {
            let mut off = DVec3::ZERO;
            off[k / 2] = if k % 2 == 0 { 0.1 } else { -0.1 };
            self.carry(hub, at + off, a.hub_kg / 6.0);
        }
        // As big as so much steel: without a surface a hub that lost its wheel would fall through
        // the road.
        let steel = Material::mild();
        let side_of = (a.hub_kg / steel.density).cbrt();
        let knuckle = self.m.part(&name.replace("wheel", "knuckle"));
        self.m
            .boxed(hub, at.to_array(), [side_of; 3], 1e-3, knuckle);
        self.m.bodies[hub as usize].metal = Some(self.stuff(steel));
        const N: usize = 12;
        for k in 0..N {
            let t = k as f64 / N as f64 * std::f64::consts::TAU;
            let out = DVec3::new(0.0, t.cos(), t.sin()) * 0.8 * a.tyre_r;
            self.carry(wheel, at + out, a.wheel_kg / N as f64);
        }
        self.tyre(wheel, at, a, part);
        let bearing = Mount {
            stiff: [F, F, F, 0.0, F, F],
            most: [80e3, 80e3, 80e3, F, 4e3, 4e3],
            tough: ARM_TOUGH,
            ..Mount::rubber(
                [Anchor::Body(hub), Anchor::Body(wheel)],
                at.to_array(),
                F,
                F,
                F,
            )
        };
        // The arm's ball joint, low and inboard: holds it across, along, and from steering.
        let low = at + DVec3::new(-0.08 * side, -0.12, 0.0);
        let frame = if a.z > -1.0 {
            "lump_subframe_front"
        } else {
            "lump_subframe_rear"
        };
        let arm = Mount {
            stiff: [F, 0.0, F, 0.0, F, 0.0],
            most: [ARM, F, ARM, F, ARM * 0.1, F],
            ..Mount::rubber(
                [Anchor::Body(hub), Anchor::Body(self.named(frame, low))],
                low.to_array(),
                F,
                F,
                ARM_TOUGH,
            )
        };
        // The strut, from the hub to its tower's top: the spring, and a slide that holds it
        // upright.
        let tower = if a.z > -1.0 {
            "strut_tower"
        } else {
            "rear_strut"
        };
        let tower = format!("{tower}_{}", if side > 0.0 { "l" } else { "r" });
        let k = self.of.parts.iter().position(|p| p.name == tower);
        let k = k.unwrap_or_else(|| panic!("the car has no {tower}"));
        let top = self.top(k);
        let plate = match self.plates.get(&k) {
            Some(&b) => Anchor::Body(b),
            None => self.end(k, top),
        };
        let rate = load * (std::f64::consts::TAU * BOUNCE).powi(2);
        let strut = Mount {
            stiff: [F, rate, F, 0.0, 0.0, 0.0],
            drag: [0.0, 2.0 * DAMPED * (rate * load).sqrt(), 0.0, 0.0, 0.0, 0.0],
            most: [ARM, ARM, ARM, F, F, F],
            travel: [F, TRAVEL, F, F, F, F],
            // The body stands lower than where its spring is slack.
            slack: [0.0, load * G / rate, 0.0, 0.0, 0.0, 0.0],
            ..Mount::rubber([Anchor::Body(hub), plate], top.to_array(), F, F, ARM_TOUGH)
        };
        self.m.mounts.extend([bearing, arm, strut]);
    }
    /// Where a strut meets its tower: the highest place it has a corner to hold by.
    pub fn top(&self, part: usize) -> DVec3 {
        let m = &self.of.parts[part].mesh;
        let high = m.x.iter().map(|p| p.y).fold(f64::MIN, f64::max);
        let near: Vec<DVec3> = m.x.iter().copied().filter(|p| p.y > high - 0.03).collect();
        near.iter().sum::<DVec3>() / near.len() as f64
    }
    fn named(&self, name: &str, p: DVec3) -> u32 {
        let k = self.of.parts.iter().position(|p| p.name == name);
        let k = k.unwrap_or_else(|| panic!("the car has no {name}"));
        assert!(matches!(self.of.parts[k].shape, Shape::Block));
        self.nearest(k, p)
    }
    fn tyre(&mut self, wheel: u32, at: DVec3, a: &Axle, part: u16) {
        const N: usize = 16;
        let half = 0.5 * a.tyre_w;
        let mut ring = |x: f64, r: f64| -> Vec<u32> {
            let on = (0..N).map(|k| {
                let t = (k as f64 + 0.5) / N as f64 * std::f64::consts::TAU;
                let p = at + DVec3::new(x, -r * t.cos(), r * t.sin());
                let q = self.m.point(p.to_array());
                self.m.ties.push(Tie::new(q, wheel));
                q
            });
            on.collect()
        };
        // Its flats stand at the tyre's radius.
        let r = a.tyre_r / (std::f64::consts::PI / N as f64).cos();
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
                self.m.tris.extend(two.map(|v| Tri {
                    v,
                    thick: 5e-3,
                    material: SKIN,
                    part,
                }));
            }
        }
    }
}

/// Free fall (m/s²).
pub const G: f64 = 9.81;
