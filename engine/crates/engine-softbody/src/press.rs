//! A slow press, as in a scrapyard: a plate closes on a vehicle at a steady speed with whatever force
//! that takes, down onto the road or along the car against a fixed block. No crash and no luck of
//! where a blow lands: everything a car is made of has to give before the plates meet, so a body that
//! cannot give shows itself, as a force that no car takes or as a part left longer than the gap.
use crate::crash_reference::{Extent, Template};
use crate::explicit_beams::{ExplicitBeams, Node, StaticBox, Triangle, GRAVITY, NODE_NO_GROUND, STEP};
use crate::explicit_contact::{Dat, ExplicitBeamsWorld};
use glam::Vec3;

/// Which way the plate comes: down, or against the nose or the left side with a block behind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Way {
    Top,
    Nose,
    Side,
}

impl Way {
    pub fn axis(self) -> usize {
        match self {
            Way::Side => 0,
            Way::Top => 1,
            Way::Nose => 2,
        }
    }
}

/// The plate's mass (kg): so large that a step's push hardly slows it before its speed is set again.
const PLATE: f32 = 4.0e5;
/// How far the plates reach past the car (m): a bumper's corner torn off flew round the end of plates 2 m longer.
const PAST: f32 = 6.0;

pub struct Press {
    pub world: ExplicitBeamsWorld,
    pub way: Way,
    /// The car's size along the press at rest (m).
    pub size: f32,
    /// Where the fixed face is, and how fast the plate comes at it (m/s).
    pub face: f32,
    speed: f32,
    /// The mean force on the plate over the last [`Press::run`] (N), and the work it has done (J).
    pub force: f64,
    pub work: f64,
}

impl Press {
    pub fn new(t: &Template, way: Way, speed: f32) -> Result<Self, String> {
        let e = Extent::of(&t.desc);
        let low = e.wheel_low.map_or(e.lo.y, |w| w.min(e.lo.y));
        let (mut car, _) = ExplicitBeams::from_desc_jbeam_raycast(&t.desc, Vec3::Y * (0.02 - low), Vec3::ZERO, t.settings)?;
        (car.surface_contact, car.edge_contact) = (true, true);
        (car.weighted_split, car.static_guard, car.budgeted_shift) = (true, true, true);
        car.finish();
        let k = way.axis();
        let (mut lo, mut hi) = car.nodes.iter().map(|n| n.pos + car.origin).fold((Vec3::MAX, Vec3::MIN), |(l, h), p| (l.min(p), h.max(p)));
        lo.y = lo.y.min(0.0);
        let face = if way == Way::Top { 0.0 } else { lo[k] - 0.02 };
        if way != Way::Top {
            let (mut c, mut half) = ((lo + hi) * 0.5, (hi - lo) * 0.5 + PAST);
            (c[k], half[k]) = (face - 0.5, 0.5);
            car.boxes.push(StaticBox::centered(c, half));
        }
        let size = hi[k] - lo[k];
        let mut plate = ExplicitBeams::empty(t.settings);
        plate.ground = -1.0e3;
        let (u, v) = ((k + 1) % 3, (k + 2) % 3);
        for (a, b) in [(lo[u], lo[v]), (hi[u], lo[v]), (hi[u], hi[v]), (lo[u], hi[v])] {
            let mid = (lo + hi) * 0.5;
            let mut pos = Vec3::ZERO;
            (pos[k], pos[u], pos[v]) = (hi[k] + 0.02, a + PAST * (a - mid[u]).signum(), b + PAST * (b - mid[v]).signum());
            plate.nodes.push(Node { pos, vel: Vec3::ZERO, force: Vec3::ZERO, mass: PLATE / 4.0, friction: 1.0, flags: NODE_NO_GROUND });
        }
        // (wound to look at the car)
        plate.triangles.extend([[0, 2, 1], [0, 3, 2]].map(|nodes| Triangle { nodes, wait: 0, idle: 0 }));
        plate.finish();
        (plate.surface_contact, plate.edge_contact) = (true, true);
        let mut world = ExplicitBeamsWorld::new(vec![car, plate]);
        let mut dat = Dat::new(0.08, 0.85);
        (dat.velocity, dat.ground_guard) = (true, true);
        // A crash holds what its rounds leave unsettled rigid for the step. Here that stopped the plate dead (1,300 MN)
        // where a bonnet lay on an engine that stood on the ground, whatever either could carry.
        dat.solve_stalled_exactly(true);
        world.continuous = Some(dat);
        let mut press = Self { world, way, size, face, speed, force: 0.0, work: 0.0 };
        for n in &mut press.world.vehicles[1].nodes {
            n.vel[k] = -speed;
        }
        press.steady();
        (press.force, press.work) = (0.0, 0.0);
        Ok(press)
    }

    /// Give the plate the force that brings it back to its speed in the coming step; what it had lost is what the
    /// car pushed it with. A force, as a ram has: contact lets a pair go back to the gap its speeds say it held a step
    /// ago, so a speed set by hand here let the sheet under the plate lose ½gh² of its gap every step, down to none.
    fn steady(&mut self) -> f64 {
        let k = self.way.axis();
        let mut set = Vec3::ZERO;
        set[k] = -self.speed;
        let mut push = 0.0;
        for n in &mut self.world.vehicles[1].nodes {
            push += f64::from(n.vel[k] - set[k]) * f64::from(n.mass);
            n.force += (set - n.vel) * (n.mass / STEP) - Vec3::Y * (GRAVITY * n.mass);
        }
        push
    }

    /// The gap between the plates (m).
    pub fn gap(&self) -> f32 {
        let p = &self.world.vehicles[1];
        (p.nodes[0].pos + p.origin)[self.way.axis()] - self.face
    }

    /// `steps` steps of 0.5 ms.
    pub fn run(&mut self, steps: usize) {
        let mut push = 0.0;
        for _ in 0..steps {
            self.world.step();
            push += self.steady();
        }
        let secs = steps as f64 * f64::from(STEP);
        self.force = push / secs;
        self.work += push * f64::from(self.speed);
    }

    /// How far (m) the deepest colliding node of the car is past either plate.
    pub fn past(&self) -> f32 {
        let (k, gap) = (self.way.axis(), self.gap());
        let car = &self.world.vehicles[0];
        let own = car.nodes.iter().filter(|n| !n.has(NODE_NO_GROUND)).map(|n| (n.pos + car.origin)[k] - self.face);
        own.map(|s| (-s).max(s - gap)).fold(f32::MIN, f32::max)
    }
}
