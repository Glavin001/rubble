//! A sheet vertex cannot move instantaneously when a neighbouring face
//! retires. Bind its current offset to a surviving material frame at the
//! break. The new face carries the offset and its reaction thereafter.
use super::{edge, ExplicitBeams};
use glam::{DVec3, Vec3};

#[derive(Clone, Debug)]
pub(crate) struct Binding {
    pub nodes: [u32; 3],
    local: DVec3,
}

fn axes([a, b, c]: [DVec3; 3]) -> Option<[DVec3; 3]> {
    let x = (b - a).try_normalize()?;
    let z = (b - a).cross(c - a).try_normalize()?;
    Some([x, z.cross(x), z])
}

impl Binding {
    pub fn offset(&self, pos: impl Fn(u32) -> DVec3) -> Option<DVec3> {
        let [x, y, z] = axes(self.nodes.map(pos))?;
        Some(self.local.x * x + self.local.y * y + self.local.z * z)
    }

    // Transpose Jacobian of x=unit(u), z=unit(u×v), y=z×x.
    pub fn reaction(&self, pos: impl Fn(u32) -> DVec3, g: DVec3) -> Option<[DVec3; 3]> {
        let p = self.nodes.map(pos);
        let [x, _, z] = axes(p)?;
        let u = p[1] - p[0];
        let v = p[2] - p[0];
        let gx = self.local.x * g + self.local.y * g.cross(z);
        let gz = self.local.z * g + self.local.y * x.cross(g);
        let area = (gz - z * z.dot(gz)) / u.cross(v).length();
        let b = (gx - x * x.dot(gx)) / u.length() + v.cross(area);
        let c = area.cross(u);
        Some([-b - c, b, c])
    }
}

impl ExplicitBeams {
    /// Experimental CPU contact. Preserve offsets as the surface tears.
    pub fn follow_torn_skin(&mut self) {
        self.torn_skin.get_or_insert_with(Default::default);
    }

    pub(crate) fn skin_binding(&self, node: u32) -> Option<&Binding> {
        self.torn_skin.as_ref()?.get(&node)
    }

    pub(crate) fn before_tear(&self) -> (Vec<bool>, Vec<Vec3>) {
        (self.tri_dead.clone(), edge::contact_offset_vectors(self))
    }

    pub(crate) fn after_tear(&mut self, (old, offsets): (Vec<bool>, Vec<Vec3>)) {
        if offsets.is_empty() {
            return;
        }
        let outer = |t| !self.tri_anti_only(t) && self.tri_outer.get(t).copied().unwrap_or(true);
        let pos = |k: u32| self.nodes[k as usize].pos.as_dvec3();
        let mut affected = std::collections::BTreeSet::new();
        for (t, &dead) in old.iter().enumerate() {
            if !dead && self.tri_dead[t] && outer(t) {
                affected.extend(self.triangles[t].nodes);
            }
        }
        let mut next = std::collections::BTreeMap::new();
        for (t, tri) in self.triangles.iter().enumerate() {
            if self.tri_dead.get(t).copied().unwrap_or(false) || !outer(t) {
                continue;
            }
            for k in tri.nodes {
                if !affected.contains(&k)
                    || self
                        .contact_offset
                        .get(k as usize)
                        .copied()
                        .unwrap_or_default()
                        == 0.
                {
                    continue;
                }
                let p = tri.nodes.map(pos);
                let area = (p[1] - p[0]).cross(p[2] - p[0]).length_squared();
                if next.get(&k).is_some_and(|&(best, _)| best >= area) {
                    continue;
                }
                if let Some([x, y, z]) = axes(p) {
                    let d = offsets[k as usize].as_dvec3();
                    let local = DVec3::new(x.dot(d), y.dot(d), z.dot(d));
                    next.insert(
                        k,
                        (
                            area,
                            Binding {
                                nodes: tri.nodes,
                                local,
                            },
                        ),
                    );
                }
            }
        }
        let map = self.torn_skin.as_mut().unwrap();
        for k in affected {
            map.remove(&k);
            if let Some((_, b)) = next.remove(&k) {
                map.insert(k, b);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::explicit_beams::{ExplicitBeamsSettings, Node, Triangle};

    fn corner() -> ExplicitBeams {
        let mut car = ExplicitBeams::empty(ExplicitBeamsSettings::default());
        for pos in [Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::Z] {
            car.nodes.push(Node {
                pos,
                vel: Vec3::ZERO,
                mass: 1.,
                force: Vec3::ZERO,
                flags: 0,
                friction: 0.,
            });
        }
        for nodes in [[0, 1, 2], [1, 0, 3]] {
            car.triangles.push(Triangle {
                nodes,
                wait: 0,
                idle: 0,
            });
        }
        car.contact_offset = vec![0.02; 4];
        car.tri_dead = vec![false; 2];
        car.follow_torn_skin();
        car
    }

    #[test]
    fn torn_corner_moves_with_surviving_sheet() {
        let mut car = corner();
        let expected = 0.02 * (Vec3::Y + Vec3::Z).normalize();
        let original = car.before_tear();
        assert!(original.1[0].distance(expected) < 1e-8);
        car.tri_dead[1] = true;
        assert!(edge::contact_offset_vectors(&car)[0].distance(0.02 * Vec3::Z) < 1e-8);
        car.after_tear(original);
        assert!(edge::contact_offset_vectors(&car)[0].distance(expected) < 1e-8);
        car.nodes[2].pos = Vec3::Z;
        car.nodes[3].pos = Vec3::splat(200.);
        let turned = 0.02 * (Vec3::Z - Vec3::Y).normalize();
        assert!(edge::contact_offset_vectors(&car)[0].distance(turned) < 1e-8);
        let original = car.before_tear();
        car.tri_dead[0] = true;
        car.after_tear(original);
        assert!(car.skin_binding(0).is_none());
        assert_eq!(edge::contact_offset_vectors(&car), vec![Vec3::ZERO; 4]);
    }

    #[test]
    fn folded_faces_cancel_before_and_at_release() {
        let mut car = corner();
        car.nodes[3].pos = Vec3::Y;
        let original = car.before_tear();
        assert_eq!(original.1[0], Vec3::ZERO);
        car.tri_dead[1] = true;
        car.after_tear(original);
        assert_eq!(edge::contact_offset_vectors(&car)[0], Vec3::ZERO);
    }

    #[test]
    fn material_reaction_preserves_virtual_work_and_moment() {
        let frame = Binding {
            nodes: [0, 1, 2],
            local: DVec3::new(0.02, -0.01, 0.015),
        };
        let x = [DVec3::Y, DVec3::X * 0.2, DVec3::Z * 0.7];
        let g = DVec3::new(3., -1., 5.);
        let d = frame.offset(|k| x[k as usize]).unwrap();
        let f = frame.reaction(|k| x[k as usize], g).unwrap();
        assert!(f.iter().copied().sum::<DVec3>().length() < 1e-14);
        let torque = x.into_iter().zip(f).map(|(p, r)| p.cross(r)).sum::<DVec3>();
        assert!(torque.distance(d.cross(g)) < 1e-14);
        for i in 0..3 {
            for dir in [DVec3::X, DVec3::Y, DVec3::Z] {
                let work = |h: f64| {
                    let mut p = x;
                    p[i] += h * dir;
                    g.dot(frame.offset(|k| p[k as usize]).unwrap())
                };
                let slope = (work(1e-6) - work(-1e-6)) / 2e-6;
                assert!((slope - f[i].dot(dir)).abs() < 1e-9);
            }
        }
        assert!(frame.reaction(|k| k as f64 * DVec3::X, g).is_none());
    }
}
