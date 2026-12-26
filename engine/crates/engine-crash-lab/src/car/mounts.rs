//! What holds a car's parts together but gives: hinges, latches, engine mounts, bolted blocks,
//! and the suspension.

use super::build::{mounted, Build, Grip};
use super::holds::fastener;
use crate::tyre::{tyre, Tyre, TREAD};
use engine_crash::model::{Anchor, Mount, Tie};
use engine_crash::Material;
use engine_vehiclegen::kit::asm::Axle;
use engine_vehiclegen::kit::join::JoinKind;
use glam::DVec3;

const F: f64 = Mount::FIRM;
/// What a hinge holds (N): two M8 bolts of class 8.8 that are sheared, 17.6 kN each. Its straps
/// are stronger, 3 to 5 mm of high-strength steel 30 to 40 mm wide.
const HINGE: f64 = 35e3;
/// What a latch holds (N). By law 11 kN at the least (FMVSS 206), and its three M6 screws give at
/// 29. Between those it is assumed.
const LATCH: f64 = 18e3;
/// How far a bolted bracket is drawn before it lets go (m).
const DRAWN: f64 = 0.01;
/// Half of an M10 bolt's head, across its flats (m): what it clamps has this lever to turn on.
const HEAD: f64 = 8e-3;
/// And a door's hinge: its straps stand off their plates by about so much, and fold until they lie
/// in line with the pull before their bolts can shear. No hinge came out in NHTSA's side tests
/// 7517, 7523, 8558 and 8560.
const STRAP: f64 = 0.04;
/// And a latch: its striker is a loop of 7.5 mm wire, which stands about so far off its plate and
/// bends over before it breaks.
const LOOP: f64 = 0.025;
/// What a hinge's leaf, half a latch or a bracket weighs (kg), and how far from its middle that is
/// (m): 80 × 50 × 8 mm of steel. A plate with only the weight of the thin sheet round it spins
/// wildly when 35 kN pull at it.
const LEAF: f64 = 0.25;
const WIDE: f64 = 0.03;
/// An engine mount's stiffness each way (N/m): with four or five of them the engine bounces at
/// about 10 Hz, as they are chosen to.
const ENGINE: f64 = 200e3;
/// The share of its load that rubber answers with against its motion: its loss factor, 0.02 to 0.1
/// for a mount made to damp little and 0.15 to 0.4 for one made to damp.
const RUBBER_LOSS: f64 = 0.1;
/// Load at which its bracket gives, and the work of breaking it.
const ENGINE_MOST: f64 = 15e3;
const ENGINE_TOUGH: f64 = 300.0;

/// Ride: how fast a corner bounces on its spring (Hz), and its share of critical damping.
const BOUNCE: f64 = 1.3;
const DAMPED: f64 = 0.3;
/// The share of a wheel's load that its strut sticks with, in its seal and its guides: 2.8 N to 100 N
/// was measured on a car, and 75 to 350 N a wheel are given elsewhere.
const STICKS: f64 = 0.028;
/// How far a wheel goes up and down before its strut is at its end (m): as passenger cars do.
const TRAVEL: f64 = 0.1;
/// What an arm or a strut carries before it bends (N), and the work of tearing it off (J).
const ARM: f64 = 40e3;
const ARM_TOUGH: f64 = 3e3;

impl Build<'_> {
    /// Hinges, latches and what holds the blocks.
    pub fn mounts(&mut self) {
        let of = self.of;
        // What holds a part: fewer than three let it turn, but for what each clamps.
        let bolts = |k: usize| -> usize {
            let its = of
                .joins
                .iter()
                .filter(|j| mounted(of, j) && j.parts.contains(&k));
            its.map(|j| j.points.len()).sum()
        };
        for j in of.joins.iter().filter(|j| mounted(of, j)) {
            let [a, b] = j.parts;
            let (p, q) = (&of.parts[a], &of.parts[b]);
            let engine = [p, q].iter().any(|p| p.name == "lump_powertrain");
            let few = [a, b]
                .iter()
                .any(|&k| of.parts[k].name.starts_with("lump_") && bolts(k) < 3);
            for &at in &j.points {
                let ends = [self.end(a, at), self.end(b, at)];
                let mount = match j.kind {
                    _ if engine => Mount {
                        loss: RUBBER_LOSS,
                        ..Mount::rubber(ends, at.to_array(), ENGINE, ENGINE_MOST, ENGINE_TOUGH)
                    },
                    JoinKind::Bolt => {
                        let most = fastener(j.kind, at, DVec3::Y, p, q).shear;
                        let mut on = Mount::rubber(ends, at.to_array(), F, most, most * DRAWN);
                        if few {
                            // Clamped down with about what shears the bolt.
                            on.stiff = [F; 6];
                            on.most[3..].fill(most * HEAD);
                        }
                        on
                    }
                    _ => {
                        let (most, far) = match j.kind {
                            JoinKind::Hinge => (HINGE, STRAP),
                            _ => (LATCH, LOOP),
                        };
                        Mount::rubber(ends, at.to_array(), F, most, most * far)
                    }
                };
                self.m.mounts.push(mount);
            }
        }
    }
    /// Mass for a body, so far to all sides of a place.
    fn lump(&mut self, body: u32, at: DVec3, far: f64, kg: f64) {
        for k in 0..6 {
            let mut off = DVec3::ZERO;
            off[k / 2] = if k % 2 == 0 { far } else { -far };
            self.carry(body, at + off, kg / 6.0);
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
        // Of a small part, no more than a share: it may have two.
        let p = &self.of.parts[part];
        let kg = LEAF.min(0.3 * (p.mass + p.even));
        self.lump(b, at, WIDE, kg);
        *self.leaves.entry(part).or_default() += kg;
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
        self.lump(hub, at, 0.1, a.hub_kg);
        // As big as so much steel: without a surface a hub that lost its wheel would fall through
        // the road.
        let steel = Material::mild();
        let side_of = (a.hub_kg / steel.density).cbrt();
        let knuckle = self.m.part(&name.replace("wheel", "knuckle"));
        self.m
            .boxed(hub, at.to_array(), [side_of; 3], 1e-3, knuckle);
        self.m.bodies[hub as usize].metal = Some(self.stuff(steel));
        // The rim, the beads and the sidewalls; the tread goes its own ways.
        let tread = TREAD * a.wheel_kg;
        const N: usize = 12;
        for k in 0..N {
            let t = k as f64 / N as f64 * std::f64::consts::TAU;
            let out = DVec3::new(0.0, t.cos(), t.sin()) * 0.62 * a.tyre_r;
            self.carry(wheel, at + out, (a.wheel_kg - tread) / N as f64);
        }
        let on = Tyre {
            r: a.wheel_y,
            wide: a.tyre_w,
            kg: tread,
            load: (load + a.wheel_kg + a.hub_kg) * G,
        };
        tyre(&mut self.m, wheel, at, DVec3::X, &on, part);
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
            rubs: [0.0, STICKS * load * G, 0.0, 0.0, 0.0, 0.0],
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
        assert!(self.of.parts[k].rigid());
        self.nearest(k, p)
    }
}

/// Free fall (m/s²).
pub const G: f64 = 9.81;
