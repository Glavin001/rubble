//! The rally car's outer panels, glass and covers: what is pressed or moulded to the shape of
//! [`super::shape`], each cut coarse for the solvers and fine to draw.

use super::patch::{flip, hem, off, Hole, Patch};
use super::shape::{Body, AXLE, DOOR, HOOD, SEAM};
use crate::kit::asm::{Assembly, Piece, Role};
use crate::kit::shape::Tri;
use crate::kit::Material;
use crate::structure::Grade;
use glam::DVec3;

/// How fine a panel is for the solvers and as drawn (m).
pub const COARSE: f64 = 0.045;
pub const FINE: f64 = 0.0140;
/// Half of a shut line (m).
const GAP: f64 = 0.0022;

pub const ALU: Material = Material::Metal { density: 2700.0, e_pa: 70e9, yield_pa: 130e6, flow_pa: 180e6 };
pub const PANEL: Material = Material::Steel(Grade::Bh);

/// How high up the nose a height is.
pub fn up_nose(y: f64) -> f64 {
    Body::TURN * (y - 0.215) / (0.735 - 0.215)
}
pub fn up_tail(y: f64) -> f64 {
    (y - 0.25) / 0.39
}
/// The nose's openings: its grille, the duct at each side, and the band with the lamps.
pub const GRILLE: Hole = Hole { u: [-0.47, 0.47], v: [0.123, 0.480] };
pub const DUCT: Hole = Hole { u: [0.61, 0.85], v: [0.139, 0.430] };
pub const VISOR: Hole = Hole { u: [-0.935, 0.935], v: [0.594, 0.752] };
/// The tail's opening, over the diffuser; and the windows.
pub const TUNNEL: Hole = Hole { u: [-0.44, 0.44], v: [0.0, 0.30] };
pub const BACK: Hole = Hole { u: [-0.875, 0.875], v: [0.54, 0.955] };
pub const SIDE: Hole = Hole { u: [0.17, 0.66], v: [0.555, 0.925] };
/// The door's window in its frame.
pub const LIGHT: Hole = Hole { u: [0.055, 0.965], v: [0.03, 0.930] };

fn both(h: Hole) -> [Hole; 2] {
    [h, Hole { u: [-h.u[1], -h.u[0]], v: h.v }]
}

/// Every surface by its name. A left one is also there on the right.
pub struct Skin(pub Body);

impl Skin {
    pub fn fender(&self) -> Patch<'_> {
        let b = &self.0;
        Patch::new(&[GAP - SEAM, 0.404 - AXLE, -DOOR[0] - 2.0 * GAP], &[0.0, Body::TURN, 0.995], |u, v| b.fender(-u, v))
    }
    pub fn door(&self) -> Patch<'_> {
        let b = &self.0;
        Patch::new(&[-DOOR[0], -DOOR[1]], &[0.0, 1.0], |u, v| {
            let up = b.belt(-u);
            b.on_side(0.368 + (up - 0.368) * v, -u)
        })
    }
    /// The door's window: across it, from the screen's pillar to the latch, and up it.
    fn window(&self, s: f64, v: f64) -> DVec3 {
        let b = &self.0;
        let (first, last) = (0.012, b.along(DOOR[1] + GAP, v));
        b.cabin(first + (last - first) * s, 0.005 + 0.975 * v)
    }
    pub fn door_frame(&self) -> Patch<'_> {
        let h = LIGHT;
        Patch::new(&[0.0, h.u[0], h.u[1], 1.0], &[0.0, h.v[1], 1.0], |u, v| self.window(u, v)).open(h.u, [-1.0, h.v[1]])
    }
    pub fn door_glass(&self) -> Patch<'_> {
        let h = LIGHT;
        Patch::new(&[h.u[0] - 0.012, h.u[1] + 0.012], &[-0.02, h.v[1] + 0.014], |u, v| {
            let p = self.window(u, v.max(0.0));
            p + DVec3::new(-0.006, v.min(0.0), 0.0)
        })
    }
    pub fn quarter(&self) -> Patch<'_> {
        let b = &self.0;
        let at = |z: f64| (z - DOOR[1] + 0.006) / (-1.752 - DOOR[1] + 0.006);
        let marks = [0.0, SIDE.u[0], at(0.404 - AXLE), SIDE.u[1], at(-SEAM + 0.004), at(-SEAM - 0.004), 1.0];
        Patch::new(&marks, &[0.0, 0.5, SIDE.v[0], SIDE.v[1], 0.985], |u, v| b.quarter(u, v)).open(SIDE.u, SIDE.v)
    }
    pub fn quarter_glass(&self) -> Patch<'_> {
        let (b, h) = (&self.0, SIDE);
        Patch::new(&[h.u[0] - 0.012, h.u[1] + 0.012], &[h.v[0] - 0.010, h.v[1] + 0.010], |u, v| b.quarter(u, v) - DVec3::X * 0.006)
    }
    pub fn hood(&self) -> Patch<'_> {
        let b = &self.0;
        Patch::new(&[-1.0, 0.0, 1.0], &[0.0, 1.0], |u, v| {
            let x = (HOOD - GAP) * u;
            let z = b.hood_front(x) + (b.hood_back(x) + 0.006 - b.hood_front(x)) * v;
            DVec3::new(x, b.hood_y(x, z), z)
        })
    }
    pub fn roof(&self) -> Patch<'_> {
        let b = &self.0;
        Patch::new(&[-0.985, 0.0, 0.985], &[0.004, 0.988], |u, v| b.roof(u, v))
    }
    pub fn screen(&self) -> Patch<'_> {
        let b = &self.0;
        Patch::new(&[-0.968, 0.0, 0.968], &[0.0, 0.985], |u, v| b.screen(u, v))
    }
    pub fn hatch(&self) -> Patch<'_> {
        let b = &self.0;
        Patch::new(&[-1.0, BACK.u[0], 0.0, BACK.u[1], 1.0], &[0.0, 0.5, BACK.v[0], BACK.v[1], 1.0], |u, v| b.hatch(-u, v)).open(BACK.u, BACK.v)
    }
    pub fn back_glass(&self) -> Patch<'_> {
        let (b, h) = (&self.0, BACK);
        Patch::new(&[h.u[0] - 0.015, 0.0, h.u[1] + 0.015], &[h.v[0] - 0.010, h.v[1] + 0.012], |u, v| b.hatch(-u, v) + DVec3::Z * 0.006)
    }
    pub fn front(&self) -> Patch<'_> {
        let b = &self.0;
        let (g, d, w) = (GRILLE, DUCT, VISOR);
        let u = [-1.0, w.u[0], -d.u[1], -d.u[0], g.u[0], 0.0, g.u[1], d.u[0], d.u[1], w.u[1], 1.0];
        let mut p = Patch::new(&u, &[0.0, g.v[0], d.v[0], d.v[1], g.v[1], w.v[0], w.v[1], Body::TURN, 0.99], |u, v| b.front(u, v));
        p.holes.push(g);
        p.holes.extend(both(d));
        p
    }
    pub fn rear(&self) -> Patch<'_> {
        let b = &self.0;
        let h = TUNNEL;
        Patch::new(&[-0.998, h.u[0], 0.0, h.u[1], 0.998], &[h.v[0], h.v[1], 0.985], |u, v| b.tail(-u, 0.25 + 0.39 * v)).open(h.u, [-1.0, h.v[1]])
    }
    pub fn skirt(&self) -> Patch<'_> {
        let b = &self.0;
        Patch::new(&[0.400 - AXLE, 0.0, AXLE - 0.400], &[0.0, 0.62, 0.70, 1.0], |u, v| {
            let out = 0.018 * (1.0 - v) * (1.0 - (u / 0.9).powi(6));
            b.on_side(0.175 + 0.188 * v, -u) + DVec3::X * out
        })
    }
    pub fn tail_lamp(&self) -> Patch<'_> {
        let b = &self.0;
        Patch::new(&[-0.915, -0.605], &[0.0, 0.80, 1.0], |u, v| b.tail(-u, 0.652 + 0.300 * v))
    }
    pub fn headlamp(&self) -> Patch<'_> {
        let b = &self.0;
        Patch::new(&[0.55, 0.925], &[VISOR.v[0], VISOR.v[1]], |u, v| {
            let p = b.front(u, v);
            p - DVec3::new(0.35, 0.0, 1.0).normalize() * 0.055
        })
    }
}

/// Coarse for the solvers, fine and with its edges turned in to draw.
fn piece(name: &str, role: Role, of: Material, gauge: f64, p: &Patch) -> Piece {
    let mut s = Piece::sheet(name, role, of, gauge, p.cut(COARSE));
    s.drawn = Some(hem(&p.cut(FINE), 0.009));
    s
}

/// A pressing behind another: as far in as `deep`, and back out to it along its edges.
fn liner(p: &Patch, deep: f64) -> Tri {
    let m = p.cut(COARSE);
    let ends = |m: &[f64]| (m[0], m[m.len() - 1]);
    let (u, v) = (ends(&p.u), ends(&p.v));
    // Its edges are those of the panel's outline, where it is hemmed.
    let rim: Vec<DVec3> = (0..=80)
        .flat_map(|k| {
            let t = f64::from(k) / 80.0;
            let (a, b) = (u.0 + (u.1 - u.0) * t, v.0 + (v.1 - v.0) * t);
            [(a, v.0), (a, v.1), (u.0, b), (u.1, b)]
        })
        .map(|(a, b)| (p.at)(a, b))
        .collect();
    let n = super::patch::normals(&m);
    let x = m.0.iter().zip(n).map(|(p, n)| {
        let far = rim.iter().map(|r| r.distance(*p)).fold(f64::MAX, f64::min);
        *p - n * (0.004 + (deep - 0.004) * (far / 0.05).min(1.0))
    });
    (x.collect(), m.1.clone())
}

/// The outer panels, what is pressed behind them, and the glass, all but the right side's.
pub fn add(a: &mut Assembly, s: &Skin) {
    use Role::{Body as Welded, Bolted, Closure};
    let (glass, plastic) = (Material::Glass, Material::Plastic);
    let mut put = |p: Piece, rides: f64, painted: bool| {
        a.add(Piece { mass: rides, outer: painted, ..p });
    };
    put(piece("body_side_outer_l", Welded, PANEL, 0.8e-3, &s.quarter()), 1.5, true);
    put(piece("roof_panel_c", Welded, PANEL, 0.7e-3, &s.roof()), 0.8, true);
    put(piece("fender_l", Bolted, PANEL, 0.7e-3, &s.fender()), 0.6, true);
    put(piece("door_front_outer_l", Closure, PANEL, 0.7e-3, &s.door()), 1.0, true);
    put(Piece::sheet("door_front_inner_l", Closure, PANEL, 0.8e-3, liner(&s.door(), 0.048)), 3.0, false);
    put(piece("hood_outer_c", Closure, ALU, 1.0e-3, &s.hood()), 0.5, true);
    put(Piece::sheet("hood_inner_c", Closure, ALU, 0.8e-3, liner(&s.hood(), 0.022)), 0.6, false);
    put(piece("trunk_outer_c", Closure, PANEL, 0.7e-3, &s.hatch()), 0.8, true);
    put(Piece::sheet("trunk_inner_c", Closure, PANEL, 0.7e-3, liner(&s.hatch(), 0.022)), 2.0, false);
    // (the solvers have the lamps' cover as part of the bumper's: drawn, it is a band set in)
    let mut open = s.front();
    open.holes.push(VISOR);
    let cover = piece("bumper_cover_front_c", Bolted, plastic, 2.6e-3, &s.front());
    put(Piece { drawn: Some(hem(&open.cut(FINE), 0.009)), ..cover }, 1.2, true);
    put(piece("bumper_cover_rear_c", Bolted, plastic, 2.6e-3, &s.rear()), 1.0, true);
    put(piece("skirt_l", Bolted, plastic, 3.0e-3, &s.skirt()), 0.3, true);
    put(piece("headlamp_l", Bolted, plastic, 3.0e-3, &s.headlamp()), 2.0, false);
    put(piece("tail_lamp_l", Bolted, plastic, 3.0e-3, &s.tail_lamp()), 0.8, false);
    put(piece("glass_windshield_c", Welded, glass, 5.0e-3, &s.screen()), 0.6, false);
    put(piece("glass_rear_c", Closure, glass, 3.2e-3, &s.back_glass()), 0.3, false);
    put(piece("glass_door_front_l", Closure, glass, 3.2e-3, &s.door_glass()), 0.2, false);
    put(piece("glass_quarter_l", Welded, glass, 3.2e-3, &s.quarter_glass()), 0.2, false);
}

/// A mesh and the same on the other side.
pub fn pair(m: &Tri) -> [Tri; 2] {
    [m.clone(), flip(m)]
}

/// The mesh a little under the surface it lies on.
pub fn under(m: &Tri, by: f64) -> Tri {
    off(m, -by)
}
