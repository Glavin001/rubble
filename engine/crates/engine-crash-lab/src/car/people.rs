//! People in a car, with the sizes, masses and soft sides of crash-test dummies.
//!
//! In a side crash the doors meet them within 30 ms, and their weight pushes back: a car without
//! them is dented deeper than a tested one. Until then they stay where they are while the car goes
//! from under them, so it is quicker to move than its weight says.
//!
//! Each has a stiff trunk, and on either side of it a leg and an arm with ribs, which can be
//! pushed in at the load that the dummy's own checks ask for. Heads, and what bends within a trunk,
//! are left out, and so are the seats: how hard one is to push sideways is not published.

use engine_crash::model::{Anchor, Body, Model, Mount};
use glam::DVec3;

/// A dummy, sitting (m, kg, N).
pub struct Person {
    /// How wide its hips and its chest with both arms are.
    wide: [f64; 2],
    /// How high its hip joint and its shoulders are above the seat.
    high: [f64; 2],
    /// From the back of its buttocks to the hip joint, and from there to its knees.
    long: [f64; 2],
    /// Its chest from back to front.
    deep: f64,
    /// A leg, and an arm with half its ribs.
    side: [f64; 2],
    /// What pushes its hip in, and its shoulder, ribs and belly together.
    soft: [f64; 2],
    /// Its hips from the front axle.
    at: f64,
}

/// ES-2re, the man of NHTSA's side tests: sizes and masses by
/// [its maker](https://www.humaneticsgroup.com/sites/default/files/2020-11/es-2-tps.pdf), loads from
/// 49 CFR 572.184 to 572.188: 4.7 to 5.4 kN on the hip, and 1.7 to 2.4, 5.2 to 6.1 and 4.0 to 4.8 kN
/// on shoulder, ribs and belly. He sits 0.155 m behind her, half a seat's travel and a little.
const MAN: Person = Person {
    wide: [0.366, 0.470],
    high: [0.100, 0.565],
    long: [0.155, 0.451],
    deep: 0.267,
    side: [12.7, 3.0],
    soft: [5.0e3, 12.1e3],
    at: -1.155,
};
/// SID-IIs, a small woman, by [its maker](https://www.humaneticsgroup.com/sites/default/files/2020-06/sid-iis-tps.pdf).
/// Its maker measures her shoulders with one arm on, 0.349 m; the other adds 5 cm. Her loads are his by
/// her size. Her head is where NHTSA's pole strikes, 1.113 m behind the front
/// axle, and her hips 0.12 m ahead of it.
#[allow(clippy::approx_constant)] // Hips 0.318 m wide have nothing to do with 1/pi.
const WOMAN: Person = Person {
    wide: [0.318, 0.400],
    high: [0.084, 0.444],
    long: [0.146, 0.381],
    deep: 0.203,
    side: [7.2, 2.0],
    soft: [3.8e3, 9.1e3],
    at: -0.993,
};
/// Up to this heavy it is a small woman (kg).
const SMALL: f64 = 60.0;

/// How far from the car's middle people sit, how high above the ground the seat is that they press
/// down, and where the hips behind are (m). Assumed.
const ASIDE: f64 = 0.38;
const SEAT: f64 = 0.43;
const BEHIND: f64 = -2.2;
/// How far they lean back.
const LEAN: f64 = 0.38;
/// Seat cloth holds them sideways by friction alone. Assumed.
const SLIPS: f64 = 0.4;
/// How thick a leg's or an arm's plate is (m).
const PLATE: f64 = 0.02;

/// A place in a car.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Place {
    Left,
    Right,
    /// Behind the driver.
    Rear,
}

/// Seats someone, held by nothing yet; returns the body of their trunk and where that is.
pub fn sit(m: &mut Model, kg: f64, place: Place) -> (u32, DVec3) {
    let who = if kg < SMALL { &WOMAN } else { &MAN };
    let x = if place == Place::Right { -ASIDE } else { ASIDE };
    let z = if place == Place::Rear { BEHIND } else { who.at };
    let part = m.part("rider");
    let hip = DVec3::new(x, SEAT + who.high[0], z);
    let tall = who.high[1];
    let trunk = kg - 2.0 * (who.side[0] + who.side[1]);
    let at = hip + DVec3::new(0.0, 0.4 * tall, -0.4 * tall * LEAN);
    let turns = trunk * 0.2 * 0.2;
    m.bodies.push(Body {
        at: at.into(),
        mass: trunk,
        inertia: [turns, 0.5 * turns, turns, 0.0, 0.0, 0.0],
        ..Default::default()
    });
    let body = m.bodies.len() as u32 - 1;
    let core = 0.6 * who.wide[0];
    let back = |y: f64| -LEAN * (y - hip.y);
    let leaning = |m: &mut Model, on: u32, c: DVec3, size: [f64; 3]| {
        for i in m.boxed(on, c.into(), size, 1e-3, part) {
            let p = &mut m.points[i as usize];
            p[2] += back(p[1]) - back(c.y);
        }
    };
    let mid = SEAT + 0.5 * tall;
    leaning(
        m,
        body,
        DVec3::new(x, mid, z + back(mid)),
        [core, tall, 0.8 * who.deep],
    );
    for side in [-1.0, 1.0] {
        let [behind, ahead] = who.long;
        let thigh = [PLATE, 1.6 * who.high[0], behind + ahead];
        let chest = [PLATE, 0.55 * tall, 0.8 * who.deep];
        let y = SEAT + 0.72 * tall;
        for (k, (c, size)) in [
            (DVec3::new(0.0, hip.y, z + 0.5 * (ahead - behind)), thigh),
            (DVec3::new(0.0, y, z + back(y)), chest),
        ]
        .into_iter()
        .enumerate()
        {
            let out = 0.5 * (who.wide[k] - PLATE);
            let c = DVec3::new(x + side * out, c.y, c.z);
            let kg = who.side[k];
            let [a, b, d] = size.map(|s| s * s * kg / 12.0);
            m.bodies.push(Body {
                at: c.into(),
                mass: kg,
                inertia: [b + d, d + a, a + b, 0.0, 0.0, 0.0],
                ..Default::default()
            });
            let limb = m.bodies.len() as u32 - 1;
            if k == 0 {
                m.boxed(limb, c.into(), size, 1e-3, part);
            } else {
                leaning(m, limb, c, size);
            }
            const F: f64 = Mount::FIRM;
            // It goes in until it lies against the trunk.
            let room = out - 0.5 * (PLATE + core);
            let ends = [Anchor::Body(body), Anchor::Body(limb)];
            let hold = DVec3::new(x + side * 0.5 * core, c.y, if k == 0 { z } else { c.z });
            m.mounts.push(Mount {
                stiff: [F; 6],
                most: [who.soft[k], F, F, F, F, F],
                travel: [room, F, F, F, F, F],
                ..Mount::rubber(ends, hold.into(), F, F, F)
            });
        }
    }
    (body, at)
}

/// Sideways a seat holds `kg` with no more than this (N).
pub fn slips(kg: f64) -> f64 {
    SLIPS * kg * super::mounts::G
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_crash::sim::Sim;

    /// They weigh what the dummies do, and are as wide at the hips and the arms.
    #[test]
    fn people_are_as_wide_and_heavy_as_dummies() {
        for (kg, who) in [(72.4, &MAN), (44.1, &WOMAN)] {
            let mut m = Model::default();
            sit(&mut m, kg, Place::Right);
            assert!((m.bodies.iter().map(|b| b.mass).sum::<f64>() - kg).abs() < 1e-9);
            let of = |b: u32| m.ties.iter().filter(move |t| t.body == b);
            let x = |b: u32| of(b).map(|t| m.points[t.point as usize][0]);
            let out = |b: u32| x(b).map(|x| (x + ASIDE).abs()).fold(0.0, f64::max);
            for (limb, wide) in (1..5).zip(who.wide.repeat(2)) {
                assert!((2.0 * out(limb) - wide).abs() < 1e-9, "{limb} of {kg} kg");
            }
            let top = m.points.iter().map(|p| p[1]).fold(0.0, f64::max);
            assert!((top - SEAT - who.high[1]).abs() < 1e-9);
        }
    }

    /// A leg that is struck pushes the hip in with what the dummy's is checked with (49 CFR 572.188),
    /// 4.7 to 5.4 kN.
    #[test]
    fn a_hip_gives_way_as_the_dummys_does() {
        let mut m = Model::default();
        let (trunk, _) = sit(&mut m, 72.4, Place::Left);
        let leg = trunk as usize + 3;
        m.bodies[leg].velocity = [-4.0, 0.0, 0.0];
        let mut s = Sim::new(&m);
        let mut speed = |ms: f64| {
            while s.time < 1e-3 * ms {
                s.step(1.0 / 16e3);
            }
            s.frames.all[s.frames.parts[leg].frame as usize].v.x
        };
        let was = speed(1.0);
        let push = MAN.side[0] * (speed(5.0) - was) / 4e-3;
        assert!((4.7e3..5.4e3).contains(&push), "{push} N");
    }
}
