//! The sedan's outer panels, glass and covers: what is pressed or moulded to the shape of
//! [`super::shape`], each cut coarse for the solvers and fine to draw.

use super::shape::{Body, BUMPER, CHIN, DOOR, FOOT, FRONT, REAR, TURN};
use crate::kit::asm::{Assembly, Piece, Role};
use crate::kit::written::panel::{both, liner, piece, FINE, PANEL};
use crate::kit::written::patch::{hem, Hole, Patch};
use crate::kit::Material;
use glam::DVec3;

/// Half of a shut line (m).
const GAP: f64 = 0.0022;

/// How high up the nose a height is, in its middle.
pub fn up_nose(y: f64) -> f64 {
    TURN * (y - CHIN) / (0.768 - CHIN)
}
/// The foot of the cover behind.
pub const TAIL: f64 = 0.265;
pub fn up_tail(y: f64) -> f64 {
    (y - TAIL) / (BUMPER - TAIL)
}
/// The nose's openings: between the lamps, the wide one under the number plate, and the lamps themselves.
pub const GRILLE: Hole = Hole { u: [-0.345, 0.345], v: [0.640, 0.765] };
pub const MOUTH: Hole = Hole { u: [-0.560, 0.560], v: [0.130, 0.375] };
pub const LAMP: Hole = Hole { u: [0.420, 0.945], v: [0.655, 0.786] };
/// The lamp behind, in the quarter.
pub const BACK: Hole = Hole { u: [2.14, 2.985], v: [0.085, 0.400] };
/// A door's window in its frame.
pub const LIGHT: Hole = Hole { u: [0.045, 0.965], v: [0.0, 0.930] };

/// Every surface by its name. A left one is also there on the right.
pub struct Skin(pub Body);

impl Skin {
    pub fn fender(&self) -> Patch<'_> {
        let b = &self.0;
        Patch::new(&[-2.0, -1.0, 0.0], &[0.0, TURN, 0.995], |u, v| b.fender(-u, v))
    }
    pub fn door(&self) -> Patch<'_> {
        let b = &self.0;
        Patch::new(&[-DOOR[0], -DOOR[1]], &[0.0, 1.0], |u, v| {
            let up = b.belt(-u);
            b.on_side(FOOT + 0.004 + (up - FOOT - 0.004) * v, -u)
        })
    }
    pub fn last_door(&self) -> Patch<'_> {
        let b = &self.0;
        Patch::new(&[0.0, 1.0], &[0.0, 1.0], |u, v| {
            let y = FOOT + 0.004 + (b.belt(-0.7) - FOOT - 0.004) * v;
            let (first, last) = (DOOR[1] - 2.0 * GAP, b.last_door(y));
            let z = first + (last - first) * u;
            b.on_side(y + (b.belt(z) - b.belt(-0.7)) * v, z)
        })
    }
    /// A door's window: across it, and up it. The first goes along the screen's pillar.
    fn window(&self, last: bool, s: f64, v: f64) -> DVec3 {
        let b = &self.0;
        let up = 0.005 + 0.975 * v;
        let ends = if last {
            [b.along(DOOR[1] - 2.0 * GAP, up), b.last_frame(up)]
        } else {
            [b.along(DOOR[0] - 0.002, up).max(0.012), b.along(DOOR[1], up)]
        };
        b.cabin(ends[0] + (ends[1] - ends[0]) * s, up)
    }
    pub fn door_frame(&self, last: bool) -> Patch<'_> {
        let h = LIGHT;
        Patch::new(&[0.0, h.u[0], h.u[1], 1.0], &[0.0, h.v[1], 1.0], move |u, v| self.window(last, u, v)).open(h.u, [-1.0, h.v[1]])
    }
    pub fn door_glass(&self, last: bool) -> Patch<'_> {
        let h = LIGHT;
        Patch::new(&[h.u[0] - 0.012, h.u[1] + 0.012], &[-0.02, h.v[1] + 0.014], move |u, v| {
            let p = self.window(last, u, v.max(0.0));
            p + DVec3::new(-0.006, v.min(0.0), 0.0)
        })
    }
    pub fn quarter(&self) -> Patch<'_> {
        let b = &self.0;
        Patch::new(&[0.0, 1.0, 2.0, BACK.u[0], BACK.u[1], 3.0], &[0.0, BACK.v[0], BACK.v[1], 0.5, 0.985], |u, v| b.quarter(u, v))
    }
    pub fn hood(&self) -> Patch<'_> {
        let b = &self.0;
        Patch::new(&[-1.0, 0.0, 1.0], &[0.0, 1.0], |u, v| {
            // Its side follows the fender's: each row is as wide as the bonnet is there.
            let mut x = 0.68 * u;
            let mut z = 0.0;
            for _ in 0..12 {
                z = b.hood_front(x) + (b.hood_back(x) + 0.006 - b.hood_front(x)) * v;
                x = (b.hood_half(z) - GAP) * u;
            }
            DVec3::new(x, b.hood_y(x, z), z)
        })
    }
    pub fn roof(&self) -> Patch<'_> {
        let b = &self.0;
        Patch::new(&[-0.985, 0.0, 0.985], &[0.004, 0.992], |u, v| b.roof(u, v))
    }
    pub fn screen(&self) -> Patch<'_> {
        let b = &self.0;
        Patch::new(&[-0.968, 0.0, 0.968], &[0.0, 0.985], |u, v| b.screen(u, v))
    }
    pub fn back_glass(&self) -> Patch<'_> {
        let b = &self.0;
        Patch::new(&[-0.968, 0.0, 0.968], &[0.0, 0.985], |u, v| b.back(-u, v))
    }
    pub fn lid(&self) -> Patch<'_> {
        let b = &self.0;
        Patch::new(&[-1.0, 0.0, 1.0], &[0.0, 0.4, 0.55, 1.0], |u, v| b.lid(-u, 1.0 - v))
    }
    pub fn front(&self) -> Patch<'_> {
        let b = &self.0;
        let (g, m, w) = (GRILLE, MOUTH, LAMP);
        let u = [-1.0, -w.u[1], m.u[0], -w.u[0], g.u[0], 0.0, g.u[1], w.u[0], m.u[1], w.u[1], 1.0];
        let mut p = Patch::new(&u, &[0.0, m.v[0], m.v[1], g.v[0], w.v[0], g.v[1], w.v[1], TURN, 0.99], |u, v| b.front(u, v));
        p.holes.extend([g, m]);
        p
    }
    pub fn rear(&self) -> Patch<'_> {
        let b = &self.0;
        Patch::new(&[-1.0, 0.0, 1.0], &[0.0, 1.0], |u, v| b.rear(-u, TAIL + (BUMPER - TAIL) * v))
    }
    pub fn skirt(&self) -> Patch<'_> {
        let b = &self.0;
        let ends = [FRONT - 0.372, REAR + 0.372];
        Patch::new(&[-ends[0], -ends[1]], &[0.0, 0.70, 0.80, 1.0], |u, v| {
            let out = 0.010 * (1.0 - v);
            b.on_side(0.185 + (FOOT - 0.189) * v, -u) + DVec3::X * out
        })
    }
    /// The lamps: a case set in behind the lens.
    pub fn headlamp(&self) -> Patch<'_> {
        let b = &self.0;
        Patch::new(&[LAMP.u[0], LAMP.u[1]], &[LAMP.v[0], LAMP.v[1]], |u, v| b.front(u, v) - DVec3::new(0.40, 0.0, 1.0).normalize() * 0.055)
    }
    pub fn tail_lamp(&self) -> Patch<'_> {
        let b = &self.0;
        Patch::new(&[BACK.u[0], BACK.u[1]], &[BACK.v[0], BACK.v[1]], |u, v| b.quarter(u, v) + DVec3::new(-0.30, 0.0, 1.0).normalize() * 0.030)
    }
}

/// The outer panels, what is pressed behind them, and the glass, all but the right side's.
pub fn add(a: &mut Assembly, s: &Skin) {
    use Role::{Body as Welded, Bolted, Closure};
    let (glass, plastic) = (Material::Glass, Material::Plastic);
    let mut put = |p: Piece, rides: f64, painted: bool| {
        a.add(Piece { mass: rides, outer: painted, ..p });
    };
    // (the solvers have the lamps' openings closed: drawn, they are open)
    let cut = |mut p: Patch, holes: &[Hole]| {
        p.holes.extend(holes);
        Some(hem(&p.cut(FINE), 0.009))
    };
    let side = piece("body_side_outer_l", Welded, PANEL, 0.75e-3, &s.quarter());
    put(Piece { drawn: cut(s.quarter(), &[BACK]), ..side }, 1.5, true);
    put(piece("roof_panel_c", Welded, PANEL, 0.7e-3, &s.roof()), 3.0, true);
    put(piece("fender_l", Bolted, PANEL, 0.7e-3, &s.fender()), 0.6, true);
    for (end, door) in [("front", s.door()), ("rear", s.last_door())] {
        put(piece(&format!("door_{end}_outer_l"), Closure, PANEL, 0.7e-3, &door), 1.5, true);
        put(Piece::sheet(format!("door_{end}_inner_l"), Closure, PANEL, 0.8e-3, liner(&door, 0.055)), 9.0, false);
    }
    put(piece("hood_outer_c", Closure, PANEL, 0.7e-3, &s.hood()), 1.0, true);
    put(Piece::sheet("hood_inner_c", Closure, PANEL, 0.6e-3, liner(&s.hood(), 0.022)), 1.0, false);
    put(piece("trunk_outer_c", Closure, PANEL, 0.7e-3, &s.lid()), 0.8, true);
    put(Piece::sheet("trunk_inner_c", Closure, PANEL, 0.6e-3, liner(&s.lid(), 0.022)), 2.5, false);
    let cover = piece("bumper_cover_front_c", Bolted, plastic, 2.6e-3, &s.front());
    put(Piece { drawn: cut(s.front(), &both(LAMP)), ..cover }, 1.6, true);
    put(piece("bumper_cover_rear_c", Bolted, plastic, 2.6e-3, &s.rear()), 1.2, true);
    put(piece("skirt_l", Bolted, plastic, 2.6e-3, &s.skirt()), 0.3, true);
    put(piece("headlamp_l", Bolted, plastic, 3.0e-3, &s.headlamp()), 2.4, false);
    put(piece("tail_lamp_l", Bolted, plastic, 3.0e-3, &s.tail_lamp()), 1.0, false);
    put(piece("glass_windshield_c", Welded, glass, 5.0e-3, &s.screen()), 0.6, false);
    put(piece("glass_rear_c", Welded, glass, 3.5e-3, &s.back_glass()), 0.4, false);
    put(piece("glass_door_front_l", Closure, glass, 3.5e-3, &s.door_glass(false)), 0.2, false);
    put(piece("glass_door_rear_l", Closure, glass, 3.2e-3, &s.door_glass(true)), 0.2, false);
}
