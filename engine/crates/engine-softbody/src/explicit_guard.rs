//! A node against the static boxes and shapes in the node pass: the contact of a node
//! that is inside one (moved here from the node pass, unchanged), and the guard that
//! keeps a node from getting inside one ([`ExplicitBeams::static_guard`], off by default;
//! `RUBBLE_STATIC_GUARD=1` for the CPU tools). The guard acts only with surface contact
//! ([`ExplicitBeams::surface_contact`]), where a node is held in the band outside a shape:
//! without it a node's contact with a shape begins once it is inside (node contact, and a
//! thin box's entry depth), by design.
//!
//! **Why the guard** (docs/fe-import-rules.md 12.ap; AGENTS.md: contact prevents crossing,
//! it never repairs one). With surface contact a node in the band outside a wall is held by
//! the surface pass, which answers each hit on a share of the node (mass splitting, one
//! pass): what the shares leave over moves the node on, a little each step under a
//! sustained load, and nothing stopped it at the wall's face. In four 56 km/h wall crashes
//! of one car 225 to 302 node-steps were over 0.5 mm inside the wall, the deepest 12 mm.
//! Once inside, a node is the node pass's (below) and in a hit of every beam that ends at
//! it: the state the position step's fault needs ([`crate::explicit_shift`]).
//!
//! The guard is continuous detection for the one pair that needs no search: a node that
//! is outside every box and shape at a step's start and would be inside one at its end
//! (x + h·v′ + its position step) has the part of that motion that closes on the face
//! taken out, of the velocity and of the position step. It removes only closing speed
//! (never more kinetic energy than the closing's own), makes none, and a node already
//! inside is left to the contact that was there before.

use crate::explicit_beams::{
    box_face, contact_force, shape_face, ContactSurface, ExplicitBeams, Node, StaticBox, StaticShape,
};
use crate::explicit_rigid::{ProxySet, WorldGeom};
use crate::explicit_surface::SurfaceShape;
use glam::Vec3;

/// [`ExplicitBeams::static_guard`]'s value for a new vehicle: off, on with
/// `RUBBLE_STATIC_GUARD=1`.
pub fn guard_default() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("RUBBLE_STATIC_GUARD").is_ok_and(|v| v == "1"))
}

/// The node pass's contact of node `n` at `x` with every static box and shape it is
/// inside: each one's force from the node's force so far (the boxes in order, then the
/// shapes), added to the node's force and passed to `log`.
#[allow(clippy::too_many_arguments)]
pub fn inside_contacts(
    boxes: &[StaticBox],
    shapes: &[StaticShape],
    bounds: &[StaticBox],
    x: Vec3,
    n: &mut Node,
    h: f32,
    surface: &ContactSurface,
    mut log: impl FnMut(Vec3),
) {
    let faces = boxes.iter().map(|b| box_face(b, x)).chain(shapes.iter().zip(bounds).map(|(s, b)| shape_face(s, b, x)));
    for normal in faces.flatten() {
        let c = contact_force(n.force, n.vel, n.mass, normal, h, surface, 0.0, n.friction);
        log(c);
        n.force += c;
    }
}

/// The face normal of the first static box or shape `x` is inside (the boxes, then the
/// shapes), if any.
pub fn inside(boxes: &[StaticBox], shapes: &[StaticShape], bounds: &[StaticBox], x: Vec3) -> Option<Vec3> {
    boxes.iter().find_map(|b| box_face(b, x)).or_else(|| shapes.iter().zip(bounds).find_map(|(s, b)| shape_face(s, b, x)))
}

/// Of outward planes (the start's and the end's signed distances, the normal), the one a
/// straight path crosses last: where it gets into the convex solid they bound. None when
/// the start is behind them all (inside). Beside an edge this is not the end's nearest
/// face: 13 m/s into a wall 2 mm from its side ends 5 mm deep and 2 mm from that side,
/// and taking the sideways motion out let the node through the front (`Dat` pressed it).
fn entered(planes: impl IntoIterator<Item = (f32, f32, Vec3)>) -> Option<Vec3> {
    let mut best: Option<(f32, Vec3)> = None;
    for (s0, s1, n) in planes {
        // (The end is inside: s1 < 0.)
        if !(s0 >= 0.0) {
            continue;
        }
        let t = s0 / (s0 - s1);
        if best.is_none_or(|(b, _)| t > b) {
            best = Some((t, n));
        }
    }
    best.map(|(_, n)| n)
}

/// The six planes of a box, in [`box_face`]'s order, from its frame's coordinates
/// (`back`: the axes' opposites).
fn box_planes(a: Vec3, b: Vec3, lo: Vec3, hi: Vec3, axes: [Vec3; 3], back: [Vec3; 3]) -> [(f32, f32, Vec3); 6] {
    let low = |k: usize| (lo[k] - a[k], lo[k] - b[k], back[k]);
    let high = |k: usize| (a[k] - hi[k], b[k] - hi[k], axes[k]);
    [low(2), high(2), low(0), high(0), low(1), high(1)]
}

const WORLD: [[Vec3; 3]; 2] = [[Vec3::X, Vec3::Y, Vec3::Z], [Vec3::NEG_X, Vec3::NEG_Y, Vec3::NEG_Z]];

/// The face by which the straight move `a` → `b` got into a box (`b` inside it).
pub fn box_entry(s: &StaticBox, a: Vec3, b: Vec3) -> Option<Vec3> {
    let near = box_face(s, b)?;
    entered(box_planes(a, b, s.lo, s.hi, WORLD[0], WORLD[1])).or(Some(near))
}

/// [`box_entry`] for a shape. A round surface has one normal at a point, the end's.
pub fn shape_entry(s: &StaticShape, bounds: &StaticBox, a: Vec3, b: Vec3) -> Option<Vec3> {
    let near = shape_face(s, bounds, b)?;
    let dot = |a: Vec3, b: Vec3| a.x * b.x + a.y * b.y + a.z * b.z;
    let face = match *s {
        StaticShape::OrientedBox { centre, half, axes, .. } => {
            let local = |x: Vec3| Vec3::from(axes.map(|k| dot(k, x - centre)));
            entered(box_planes(local(a), local(b), -half, half, axes, axes.map(|k| -k)))
        }
        // Over (or under) the cylinder at the start: by its cap. Beside it: by its side.
        StaticShape::Cylinder { centre, radius, half_height } => {
            let (p, q) = (a - centre, b - centre);
            let r = (q.x * q.x + q.z * q.z).sqrt();
            let over = (p.x * p.x + p.z * p.z).sqrt() < radius;
            if over && p.y.abs() >= half_height {
                Some(if p.y > 0.0 { Vec3::Y } else { Vec3::NEG_Y })
            } else if p.y.abs() < half_height && r > 0.0 {
                Some(Vec3::new(q.x / r, 0.0, q.z / r))
            } else {
                None
            }
        }
        StaticShape::Capsule { .. } | StaticShape::Sphere { .. } => None,
    };
    face.or(Some(near))
}

/// What no node may enter: a vehicle's own boxes and shapes, and the World's bodies that
/// do not move (its walls and grounds reach a vehicle as rigid proxies: a lab wall is one).
#[derive(Clone, Copy)]
pub struct Solids<'a> {
    pub boxes: &'a [StaticBox],
    pub shapes: &'a [StaticShape],
    /// The shapes' bounds.
    pub bounds: &'a [StaticBox],
    pub rigid: Option<&'a ProxySet>,
}

impl Solids<'_> {
    pub fn is_empty(&self) -> bool {
        self.boxes.is_empty() && self.shapes.is_empty() && self.rigid.is_none_or(|r| r.still().next().is_none())
    }

    fn inside(&self, x: Vec3) -> bool {
        inside(self.boxes, self.shapes, self.bounds, x).is_some()
            || self.rigid.is_some_and(|r| r.still().any(|(_, g, b)| match g {
                WorldGeom::Static(s) => shape_face(s, &b, x).is_some(),
                WorldGeom::Hull(p) => hull_face_in(p, &b, x).is_some(),
            }))
    }

    /// The first solid the move `a` → `b` ends inside: its entry face, and its proxy shape.
    fn entry(&self, a: Vec3, b: Vec3) -> Option<(Vec3, Option<usize>)> {
        let own = self.boxes.iter().find_map(|s| box_entry(s, a, b));
        let own = own.or_else(|| self.shapes.iter().zip(self.bounds).find_map(|(s, d)| shape_entry(s, d, a, b)));
        own.map(|n| (n, None)).or_else(|| {
            self.rigid?.still().find_map(|(k, g, d)| {
                let n = match g {
                    WorldGeom::Static(s) => shape_entry(s, &d, a, b)?,
                    WorldGeom::Hull(p) => {
                        let near = hull_face_in(p, &d, b)?;
                        let at = |x: Vec3, n: Vec3, d: f32| n.x * x.x + n.y * x.y + n.z * x.z - d;
                        entered(p.iter().map(|&(n, d)| (at(a, n, d), at(b, n, d), n))).unwrap_or(near)
                    }
                };
                Some((n, Some(k)))
            })
        })
    }
}

/// The node pass's proxy test of a hull (its bounds, then its planes).
fn hull_face_in(planes: &[(Vec3, f32)], b: &StaticBox, x: Vec3) -> Option<Vec3> {
    if x.cmple(b.lo).any() || x.cmpge(b.hi).any() {
        return None;
    }
    crate::explicit_rigid::hull_face(planes, x)
}

/// The guard: a node at `x`, outside every solid, about to move by `h`·`vel` and
/// its position step `shift`. While the end point is inside one (n the normal of the face
/// the move enters by), the parts of the velocity and of the position step that close on that face
/// are taken out (v − n·min(v·n, 0)); at most three faces (a corner). Returns the velocity
/// and the position step to apply. A node that is inside at the start, or whose end point
/// stays inside with nothing left closing on that face, is returned as it is.
pub fn guard(
    boxes: &[StaticBox],
    shapes: &[StaticShape],
    bounds: &[StaticBox],
    x: Vec3,
    vel: Vec3,
    shift: Vec3,
    h: f32,
) -> (Vec3, Vec3) {
    guard_with(&Solids { boxes, shapes, bounds, rigid: None }, x, vel, shift, h, |_, _| {})
}

/// [`guard`] against `solids`; `took(shape, dv)`: the velocity change a proxy shape gave.
pub fn guard_with(
    solids: &Solids,
    x: Vec3,
    vel: Vec3,
    shift: Vec3,
    h: f32,
    mut took: impl FnMut(usize, Vec3),
) -> (Vec3, Vec3) {
    if solids.inside(x) {
        return (vel, shift);
    }
    let (mut v, mut d) = (vel, shift);
    for _ in 0..3 {
        let Some((n, proxy)) = solids.entry(x, (x + v * h) + d) else {
            return (v, d);
        };
        // (The kernel's sdot: (x + y) + z, no fusing.)
        let dot = |a: Vec3, b: Vec3| a.x * b.x + a.y * b.y + a.z * b.z;
        let (vn, dn) = (dot(v, n), dot(d, n));
        if !(vn < 0.0 || dn < 0.0) {
            break;
        }
        if vn < 0.0 {
            v -= n * vn;
            if let Some(k) = proxy {
                took(k, n * -vn);
            }
        }
        if dn < 0.0 {
            d -= n * dn;
        }
    }
    (v, d)
}

/// Whether keeping each of `points` out of the box `s` is enough to keep the whole
/// element (their convex hull) out: every point lies in front of the same box face and
/// over it. The hull then stays in the half-space in front of that face. Past the face's
/// rim a point can go behind its plane without entering the box, so the box's edge could
/// cut the hull: false there. A hit's normal is not asked. Close to the face it is a
/// difference of nearly equal positions and can tilt by a few milliradians.
pub fn holds_face(s: &SurfaceShape, points: &[Vec3]) -> bool {
    let SurfaceShape::Box { c, axes, half } = *s else {
        return false;
    };
    (0..3).any(|f| {
        [-1.0, 1.0].into_iter().any(|out: f32| {
            points.iter().all(|&p| {
                (0..3).all(|k| {
                    let d = axes[k].dot(p - c);
                    if k == f { out * d >= half[k] } else { d.abs() <= half[k] }
                })
            })
        })
    })
}

impl ExplicitBeams {
    /// [`guard`] for a move of node `i` after the node pass: the centred damping's
    /// correction, v += `dv` and x += `h`·`dv` (measured: it carried a guarded bumper node
    /// 4.5 mm into the wall, the damper reading the speed the guard had just taken out).
    /// Returns the `dv` to apply.
    pub fn guard_step(&mut self, i: usize, dv: Vec3, h: f32) -> Vec3 {
        let n = &self.nodes[i];
        if !(self.static_guard && self.surface_contact) || n.has(crate::explicit_beams::NODE_NO_GROUND) {
            return dv;
        }
        let bounds: Vec<StaticBox> = self.shapes.iter().map(|s| s.bounds()).collect();
        let solids = Solids { boxes: &self.boxes, shapes: &self.shapes, bounds: &bounds, rigid: self.rigid.as_deref() };
        let (x, m, mut taken) = (self.origin + n.pos, n.mass, Vec::new());
        let dv = guard_with(&solids, x, dv, Vec3::ZERO, h, |k, dv| taken.push((k, dv))).0;
        if let Some(r) = self.rigid.as_mut() {
            for (k, dv) in taken {
                r.add_surface_reaction(k, -dv * (m / h), x);
            }
        }
        dv
    }

    /// [`guard`] for node `i` at world point `x` with its velocity after the step's forces
    /// (`vel`): the velocity to integrate; the node's applied position step
    /// ([`Self::shift_applied`]) is replaced by the guarded one. `rigid`: the vehicle's
    /// proxies (the node pass holds them), whose shapes are given the reaction.
    pub fn guard_node(&mut self, i: usize, bounds: &[StaticBox], rigid: Option<&mut ProxySet>, x: Vec3, vel: Vec3, h: f32) -> Vec3 {
        let shift = self.shift_applied.get(i).copied().unwrap_or(Vec3::ZERO);
        let mut taken = Vec::new();
        let solids = Solids { boxes: &self.boxes, shapes: &self.shapes, bounds, rigid: rigid.as_deref() };
        let (v, d) = guard_with(&solids, x, vel, shift, h, |k, dv| taken.push((k, dv)));
        if let Some(r) = rigid {
            for (k, dv) in taken {
                r.add_surface_reaction(k, -dv * (self.nodes[i].mass / h), x);
            }
        }
        if let Some(s) = self.shift_applied.get_mut(i) {
            *s = d;
        }
        v
    }
}
