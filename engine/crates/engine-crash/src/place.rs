//! Putting models together: turned, moved and set going.

use crate::model::{Anchor, Body, Model, Spot, SKIN};
use glam::{DMat3, DVec3};

impl Model {
    /// The same, turned by `yaw` about the vertical through the origin and then moved by `by`.
    pub fn placed(&self, yaw: f64, by: [f64; 3]) -> Model {
        let r = DMat3::from_rotation_y(yaw);
        let by = DVec3::from(by);
        let turn = |v: &mut [f64; 3]| *v = (r * DVec3::from(*v)).to_array();
        let shift = |p: &mut [f64; 3]| *p = (r * DVec3::from(*p) + by).to_array();
        let spot = |s: &mut Spot| {
            shift(&mut s.at);
            turn(&mut s.normal);
        };
        let mut m = self.clone();
        m.points.iter_mut().for_each(shift);
        m.velocity.iter_mut().for_each(turn);
        for b in &mut m.bodies {
            shift(&mut b.at);
            turn(&mut b.velocity);
            turn(&mut b.spin);
            b.inertia = turned(r, b);
        }
        m.ties.iter_mut().flat_map(|t| &mut t.hold).for_each(spot);
        m.welds.iter_mut().flat_map(|w| &mut w.spots).for_each(spot);
        for k in &mut m.mounts {
            shift(&mut k.at);
            k.axes.iter_mut().for_each(turn);
        }
        for l in &mut m.members {
            l.at.iter_mut().for_each(shift);
            turn(&mut l.side);
        }
        for w in &mut m.webs {
            w.at.iter_mut().for_each(shift);
            turn(&mut w.along);
        }
        m
    }

    /// Put another model in with this one, touching nothing of it.
    pub fn join(&mut self, m: &Model) {
        assert!(
            self.tris.is_empty() || self.resolved == m.resolved,
            "one of them hides folds in its cells and the other does not"
        );
        self.resolved = m.resolved;
        let points = self.points.len() as u32;
        let bodies = self.bodies.len() as u32;
        let (materials, sections, parts) = (
            self.materials.len() as u16,
            self.sections.len() as u16,
            self.parts.len() as u16,
        );
        self.materials.extend(m.materials.iter().cloned());
        self.points.extend(&m.points);
        self.velocity.extend(&m.velocity);
        self.parts.extend(m.parts.iter().cloned());
        let rough = m.rough.iter().map(|&(part, much)| (part + parts, much));
        self.rough.extend(rough);
        self.stand_ins.extend(m.stand_ins.iter().map(|p| p + parts));
        self.sections.extend(m.sections.iter().cloned());
        self.lumps
            .extend(m.lumps.iter().map(|&(i, kg)| (i + points, kg)));
        self.fixed.extend(m.fixed.iter().map(|i| i + points));
        self.bodies.extend(m.bodies.iter().cloned());
        self.tris.extend(m.tris.iter().map(|&(mut t)| {
            t.v = t.v.map(|i| i + points);
            if t.material != SKIN {
                t.material += materials;
            }
            t.part += parts;
            t
        }));
        self.ties.extend(m.ties.iter().map(|&(mut t)| {
            (t.point, t.body) = (t.point + points, t.body + bodies);
            t
        }));
        self.welds.extend(m.welds.iter().cloned().map(|mut w| {
            w.bodies = w.bodies.map(|b| b + bodies);
            w
        }));
        self.mounts.extend(m.mounts.iter().map(|&(mut k)| {
            k.ends = k.ends.map(|e| match e {
                Anchor::Body(b) => Anchor::Body(b + bodies),
                Anchor::Point(i) => Anchor::Point(i + points),
            });
            k
        }));
        self.members.extend(m.members.iter().map(|&(mut l)| {
            l.ends = l.ends.map(|b| b + bodies);
            l.material += materials;
            l.section += sections;
            l.part += parts;
            l
        }));
        self.webs.extend(m.webs.iter().map(|&(mut w)| {
            w.bodies = w.bodies.map(|b| b + bodies);
            w.material += materials;
            w
        }));
    }

    /// Add to the motion of all of it.
    pub fn drive(&mut self, v: [f64; 3]) {
        let all = self.bodies.iter_mut().map(|b| &mut b.velocity);
        for u in self.velocity.iter_mut().chain(all) {
            *u = std::array::from_fn(|c| u[c] + v[c]);
        }
    }
}

/// A body's inertia once turned.
fn turned(r: DMat3, b: &Body) -> [f64; 6] {
    let [xx, yy, zz, xy, yz, zx] = b.inertia;
    let i = DMat3::from_cols_array_2d(&[[xx, xy, zx], [xy, yy, yz], [zx, yz, zz]]);
    let i = r * i * r.transpose();
    [
        i.x_axis.x, i.y_axis.y, i.z_axis.z, i.x_axis.y, i.y_axis.z, i.z_axis.x,
    ]
}
