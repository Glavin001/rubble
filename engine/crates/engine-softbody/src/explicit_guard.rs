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

/// The guard: a node at `x`, outside every box and shape, about to move by `h`·`vel` and
/// its position step `shift`. While the end point is inside one (its nearest face's
/// normal n), the parts of the velocity and of the position step that close on that face
/// are taken out (v − n·min(v·n, 0)); at most three faces (a corner). Returns the velocity
/// and the position step to apply. A node that is inside at the start, or whose end point
/// stays inside with nothing left closing on its nearest face, is returned as it is.
pub fn guard(
    boxes: &[StaticBox],
    shapes: &[StaticShape],
    bounds: &[StaticBox],
    x: Vec3,
    vel: Vec3,
    shift: Vec3,
    h: f32,
) -> (Vec3, Vec3) {
    if inside(boxes, shapes, bounds, x).is_some() {
        return (vel, shift);
    }
    let (mut v, mut d) = (vel, shift);
    for _ in 0..3 {
        let Some(n) = inside(boxes, shapes, bounds, (x + v * h) + d) else {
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
    pub fn guard_step(&self, i: usize, dv: Vec3, h: f32) -> Vec3 {
        let n = &self.nodes[i];
        if !(self.static_guard && self.surface_contact) || n.has(crate::explicit_beams::NODE_NO_GROUND) {
            return dv;
        }
        let bounds: Vec<StaticBox> = self.shapes.iter().map(|s| s.bounds()).collect();
        guard(&self.boxes, &self.shapes, &bounds, self.origin + n.pos, dv, Vec3::ZERO, h).0
    }

    /// [`guard`] for node `i` at world point `x` with its velocity after the step's forces
    /// (`vel`): the velocity to integrate; the node's applied position step
    /// ([`Self::shift_applied`]) is replaced by the guarded one.
    pub fn guard_node(&mut self, i: usize, bounds: &[StaticBox], x: Vec3, vel: Vec3, h: f32) -> Vec3 {
        let shift = self.shift_applied.get(i).copied().unwrap_or(Vec3::ZERO);
        let (v, d) = guard(&self.boxes, &self.shapes, bounds, x, vel, shift, h);
        if let Some(s) = self.shift_applied.get_mut(i) {
            *s = d;
        }
        v
    }
}
