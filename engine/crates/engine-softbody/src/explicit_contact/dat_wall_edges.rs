//! A fixed box's edges and corners in strict contact (`Dat::require_deformable`). The node guard
//! ([`crate::explicit_guard`]) keeps nodes out of a box's faces. That alone lets the box's
//! edge cut a panel whose nodes all stay outside (the stock Kit into half a wall at
//! 108 km/h: up to 93 mm). So each box near a vehicle is a body of the solve, eight
//! corners too heavy to move, and the vehicle's edges are swept against the box's edges
//! and its triangles against the corners. What the corners took is the wall's reaction.

use super::super::super::{ccd::CcdPair, closest_on_triangle};
use super::super::{bounds, closest_segments, seg_crosses, Surface, STEP};
use crate::explicit_beams::{ExplicitBeams, NODE_IMMOVABLE, NODE_NO_GROUND};
use crate::explicit_rigid::WorldGeom;
use crate::explicit_surface::{shape_from_static, SurfaceShape};
use glam::Vec3;

/// A corner's mass (kg): a car's whole momentum moves it by under 1 µm/s.
pub(in super::super) const CORNER_MASS: f32 = 1e11;

/// Nearer than this (m) at the step's start, an element's side of an edge or corner is not
/// certain. Contact keeps every element its gap away, so it is one that is coming out.
const TOUCHING: f32 = 1e-5;

/// The corners joined by an edge: `i` and `i` with one more bit set.
const EDGES: [[usize; 2]; 12] = [[0, 1], [2, 3], [4, 5], [6, 7], [0, 2], [1, 3], [4, 6], [5, 7], [0, 4], [1, 5], [2, 6], [3, 7]];

/// A fixed box near a vehicle, and the vehicle's proxy shape it is, if one.
pub(in super::super) struct Wall {
    pub car: usize,
    pub shape: Option<usize>,
    pub corners: [Vec3; 8],
    centre: Vec3,
    axes: [Vec3; 3],
    half: Vec3,
}

impl Wall {
    fn new(car: usize, shape: Option<usize>, s: SurfaceShape) -> Option<Self> {
        let SurfaceShape::Box { c, axes, half } = s else { return None };
        let corners = std::array::from_fn(|i| {
            (0..3).fold(c, |p, k| p + axes[k] * if i >> k & 1 == 1 { half[k] } else { -half[k] })
        });
        Some(Self { car, shape, corners, centre: c, axes, half })
    }

    /// Whether the segment passes through the box's inside (more than a rounding deep).
    fn cuts(&self, p: Vec3, q: Vec3) -> bool {
        let (mut t0, mut t1) = (0f32, 1f32);
        for k in 0..3 {
            let (a, b) = (self.axes[k].dot(p - self.centre), self.axes[k].dot(q - self.centre));
            let h = self.half[k] - 1e-6;
            for (a, b) in [(a, b), (-a, -b)] {
                // Keep a + t (b − a) < h.
                if a >= h && b >= h {
                    return false;
                }
                if a < h && b > h {
                    t1 = t1.min((h - a) / (b - a));
                } else if a > h && b < h {
                    t0 = t0.max((a - h) / (a - b));
                }
            }
        }
        t0 < t1
    }
}

/// The boxes each guarded vehicle could reach: its own, and the World's fixed bodies.
pub(in super::super) fn walls(vehicles: &[ExplicitBeams], x0: &[Vec<Vec3>], x1: &[Vec<Vec3>]) -> Vec<Wall> {
    let mut out = Vec::new();
    for (v, car) in vehicles.iter().enumerate().filter(|(_, c)| c.static_guard && c.surface_contact) {
        let (lo, hi) = bounds(x0[v].iter().chain(&x1[v]).copied());
        let axes = [Vec3::X, Vec3::Y, Vec3::Z];
        let own = car.boxes.iter().map(|b| (None, SurfaceShape::Box { c: 0.5 * (b.lo + b.hi), axes, half: 0.5 * (b.hi - b.lo) }));
        let shapes = car.shapes.iter().map(|s| (None, shape_from_static(s)));
        let world = car.rigid.iter().flat_map(|r| r.still()).filter_map(|(k, g, _)| match g {
            WorldGeom::Static(s) => Some((Some(k), shape_from_static(s))),
            WorldGeom::Hull(_) => None,
        });
        for w in own.chain(shapes).chain(world).filter_map(|(k, s)| Wall::new(v, k, s)) {
            let (a, b) = bounds(w.corners);
            let r = Vec3::splat(0.1);
            if !((a - r).cmpgt(hi).any() || (lo - r).cmpgt(b).any()) {
                out.push(w);
            }
        }
    }
    out
}

/// The pairs of the walls' edges and corners (wall `i`'s corners are the nodes of body
/// `first + i`) that the vehicles' edges and triangles could meet this step. An element
/// the box already cuts is left out: contact prevents a crossing and never repairs one.
pub(in super::super) fn pairs(walls: &[Wall], vehicles: &[ExplicitBeams], surf: &[Surface], x0: &[Vec<Vec3>], x1: &[Vec<Vec3>], first: usize, gap: f32) -> Vec<CcdPair> {
    let mut out = Vec::new();
    for (i, w) in walls.iter().enumerate() {
        let (v, b) = (w.car, first + i);
        let nodes = &vehicles[v].nodes;
        // (A node that meets nothing may stand in the wall: its elements meet none of it.)
        let meets = |k: &[u32]| {
            !k.iter().any(|&k| nodes[k as usize].has(NODE_NO_GROUND)) && !k.iter().all(|&k| nodes[k as usize].has(NODE_IMMOVABLE))
        };
        // Twice each way it could go, as for the rigid spheres: an impulse may lengthen it.
        let reach = |k: &[u32]| {
            let far = |&k: &u32| (x1[v][k as usize] - x0[v][k as usize]).length().max(nodes[k as usize].vel.length() * STEP);
            2.0 * k.iter().map(far).fold(0f32, f32::max) + gap + 0.02
        };
        for &e in surf[v].contact_edges(false) {
            let ([p, q], r) = (e.map(|k| x0[v][k as usize]), reach(&e));
            if !meets(&e) || w.cuts(p, q) {
                continue;
            }
            for f in EDGES {
                let (c, d) = closest_segments(p, q, w.corners[f[0]], w.corners[f[1]]);
                if (TOUCHING..r).contains(&c.distance(d)) {
                    out.push(CcdPair { covered: 0, k: [(v, e[0]), (v, e[1]), (b, f[0] as u32), (b, f[1] as u32)], nn: 2, xi: gap });
                }
            }
        }
        for &t in &surf[v].tris {
            let ([p, q, s], r) = (t.map(|k| x0[v][k as usize]), reach(&t));
            if !meets(&t) {
                continue;
            }
            for (c, &at) in w.corners.iter().enumerate() {
                let through = || (0..3).any(|k| seg_crosses(at, w.corners[c ^ 1 << k], p, q, s));
                if (TOUCHING..r).contains(&closest_on_triangle(at, p, q, s).distance(at)) && !through() {
                    out.push(CcdPair { covered: 0, k: [(v, t[0]), (v, t[1]), (v, t[2]), (b, c as u32)], nn: 3, xi: gap });
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::desc::{SoftNode, SoftTriangle, SoftVehicleDesc};
    use crate::explicit_beams::StaticBox;
    use crate::explicit_contact::{Dat, ExplicitBeamsWorld};
    use crate::explicit_rigid::{ProxyGeom, ProxySet, ProxyShape, RigidProxy};
    use glam::{DVec3, Quat};

    /// How a run ended: the deepest point of the panel in the box (m), the panel's momentum
    /// lost and the wall's gained (N s), and the largest rise of its energy in a step (J).
    struct End {
        deep: f32,
        lost: DVec3,
        wall: DVec3,
        proxy: Vec3,
        gain: f64,
        at: Vec<Vec3>,
    }

    /// A loose 3 kg panel of nodes `at` flying at `vel` into the box x, y, z in [0, 1] (as a
    /// World body when `world`), 60 steps, with the surface pass and the guard or without.
    /// The panel has no beams: contact alone holds it.
    fn fly(at: [[f32; 3]; 3], vel: Vec3, (surface, guard): (bool, bool), world: bool) -> End {
        let d = SoftVehicleDesc {
            nodes: at.map(|position| SoftNode { position, mass: 1.0, collision: true, contacter: true, ..Default::default() }).to_vec(),
            triangles: vec![SoftTriangle { nodes: [0, 1, 2], ..Default::default() }],
            ..Default::default()
        };
        // (High over the ground, which is not part of this.)
        let up = 50.0 * Vec3::Y;
        let mut v = ExplicitBeams::new(&d, up, vel, Default::default());
        let half = Vec3::splat(0.5);
        if world {
            let body = RigidProxy { body: 0, pos: up + half, rot: Quat::IDENTITY, vel: Vec3::ZERO, ang_vel: Vec3::ZERO, inv_mass: 0.0, inv_inertia: Vec3::ZERO, share: 1.0, count: 0 };
            let mut set = ProxySet { bodies: vec![body], shapes: vec![ProxyShape::new(0, Vec3::ZERO, Quat::IDENTITY, ProxyGeom::Box { half }, 0, None)], frozen: false };
            set.begin_window();
            v.rigid = Some(Box::new(set));
        } else {
            v.boxes.push(StaticBox::centered(up + half, half));
        }
        (v.static_guard, v.surface_contact, v.weighted_split, v.budgeted_shift) = (guard, surface, true, true);
        v.settings.drag = false;
        // The band's own force stops a slow panel first: leave the sweep to do it.
        v.collision_range = 0.0;
        let mut w = ExplicitBeamsWorld::new(vec![v]);
        let mut dat = Dat::new(0.08, 0.85);
        (dat.velocity, dat.require_deformable, dat.velocity_restitution) = (true, true, 0.0);
        w.continuous = Some(dat);
        let sum = |w: &ExplicitBeamsWorld| -> (DVec3, f64) {
            w.vehicles[0].nodes.iter().fold((DVec3::ZERO, 0.0), |(p, e), n| {
                let height = f64::from((n.pos + w.vehicles[0].origin).y);
                (p + f64::from(n.mass) * n.vel.as_dvec3(), e + f64::from(n.mass) * (0.5 * n.vel.as_dvec3().length_squared() - f64::from(crate::explicit_beams::GRAVITY) * height))
            })
        };
        let start = sum(&w).0;
        let (mut deep, mut gain) = (0f32, 0f64);
        for step in 0..60 {
            let before = sum(&w).1;
            w.step();
            if step > 0 {
                gain = gain.max(sum(&w).1 - before);
            }
            let [a, b, c]: [Vec3; 3] = std::array::from_fn(|i| w.vehicles[0].nodes[i].pos + w.vehicles[0].origin - up);
            for i in 0..=60 {
                for j in 0..=60 - i {
                    let p = a + (b - a) * (i as f32 / 60.0) + (c - a) * (j as f32 / 60.0);
                    deep = deep.max(p.min(Vec3::ONE - p).min_element());
                }
            }
        }
        // (Gravity's part on 3 kg: none in the first step, which has no forces yet. Nor does
        // its rise in height count as a gain above.)
        let fall = 3.0 * 59.0 * f64::from(STEP) * f64::from(crate::explicit_beams::GRAVITY) * DVec3::Y;
        let proxy = w.vehicles[0].rigid.as_ref().map_or(Vec3::ZERO, |r| r.shapes[0].impulse);
        let at = w.vehicles[0].nodes.iter().map(|n| n.pos + w.vehicles[0].origin - up).collect();
        End { deep, lost: start + fall - sum(&w).0, wall: w.continuous.unwrap().total.wall_impulse, proxy, gain, at }
    }

    /// 7 cm off the box's edge x = z = 0 and square to it, a node far out on each side.
    const EDGE_ON: [[f32; 3]; 3] = [[0.3, 0.3, -0.4], [-0.4, 0.4, 0.3], [-0.35, 0.7, 0.25]];
    /// 6 cm off the box's corner at the origin, facing it.
    const CORNER_ON: [[f32; 3]; 3] = [[0.4, -0.25, -0.25], [-0.25, 0.4, -0.25], [-0.25, -0.25, 0.4]];

    #[test]
    fn a_walls_edge_and_corner_cannot_cut_a_panel() {
        for (name, at, vel) in [("edge", EDGE_ON, Vec3::new(15.0, 0.0, 15.0)), ("corner", CORNER_ON, Vec3::splat(15.0))] {
            let free = fly(at, vel, (false, false), false);
            assert!(free.deep > 0.02, "{name}: the control is cut, {}", free.deep);
            for world in [false, true] {
                let r = fly(at, vel, (true, true), world);
                assert!(r.deep < 1e-6, "{name}: {} m inside", r.deep);
                assert!(r.gain < 1e-3, "{name}: gained {} J", r.gain);
                assert!(r.wall.length() > 1.0 && (r.lost - r.wall).length() < 2e-3, "{name}: lost {}, wall {}", r.lost, r.wall);
                if world {
                    assert!((r.proxy.as_dvec3() - r.wall).length() < 2e-2, "{name}: the World's body {}, wall {}", r.proxy, r.wall);
                }
            }
        }
    }

    #[test]
    fn a_panel_beside_the_wall_or_already_cut_is_left_alone() {
        // Past the edge without touching it.
        let beside = EDGE_ON.map(|[x, y, z]| [x - 0.5, y, z]);
        // The edge stands in the panel already: it must come out freely.
        let cut = EDGE_ON.map(|[x, y, z]| [x + 0.1, y, z + 0.1]);
        for (at, vel) in [(beside, Vec3::new(0.0, 0.0, 20.0)), (cut, Vec3::new(-20.0, 0.0, -20.0))] {
            let (on, off) = (fly(at, vel, (true, true), false), fly(at, vel, (true, false), false));
            assert_eq!(on.wall, DVec3::ZERO);
            assert_eq!(on.at, off.at);
        }
        assert!(fly(cut, Vec3::ZERO, (false, false), false).deep > 0.02);
    }
}
