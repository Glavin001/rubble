//! Compression history of a joint whose bearing patch moves.
use super::*;

#[path = "world_crush_spatial.rs"]
mod spatial;

/// A broken joint has one finite volume of compressible material. Track
/// the amount already closed at handover so activating this model never
/// injects a force at the split.
#[derive(Clone, Debug)]
pub(super) struct Budget {
    area: f64,
    initial_volume: f64,
    footprint: Option<spatial::Footprint>,
    pub(super) spent: bool,
}

/// Permanent state of one released box joint. Bounded by the original
/// joint count. Elastic shear, torque, contact forces and stored energy
/// belong only to touching pairs and must never survive an opening.
#[derive(Clone)]
pub(super) struct Scar {
    budget: Budget,
    indent: f64,
    crushed: f64,
}
impl Scar {
    pub(super) fn remember(s: &Stick) -> Option<Self> {
        let budget = s.budget.as_ref()?;
        budget.footprint.as_ref()?;
        Some(Self {
            budget: budget.clone(),
            indent: s.indent,
            crushed: s.crushed,
        })
    }
    pub(super) fn reseat(&self, a: &OBox, b: &OBox) -> Option<Stick> {
        self.budget
            .footprint
            .as_ref()?
            .same_faces(a, b)
            .then(|| Stick {
                budget: Some(self.budget.clone()),
                indent: self.indent,
                crushed: self.crushed,
                ..Default::default()
            })
    }
}

impl World {
    /// Normal strain energy in one broken joint at the last force evaluation
    /// (joules). Excludes friction, other contacts and all intact bonds.
    /// Missing when the blocks no longer share a crush history.
    pub fn bearing_energy(&self, body: usize, a: usize, b: usize) -> Option<f64> {
        let key = ContactKey::Pair(body, a.min(b), body, a.max(b));
        self.sticks
            .get(&key)
            .filter(|x| x.budget.is_some())
            .map(|x| x.normal_energy)
    }

    /// Normal potential at the last pair evaluation, in joules. Includes
    /// renewed contact after a broken joint has separated and lost its
    /// handover state. This excludes friction, spin and all other contacts.
    pub fn pair_normal_energy(&self, body: usize, a: usize, b: usize) -> Option<f64> {
        let key = ContactKey::Pair(body, a.min(b), body, a.max(b));
        self.sticks.get(&key).map(|x| x.normal_energy)
    }
}

impl Budget {
    pub(super) fn new(area: f64, initial_volume: f64) -> Self {
        Self {
            area,
            initial_volume,
            footprint: None,
            spent: false,
        }
    }

    pub(super) fn limit(&self, stroke: f64) -> f64 {
        (self.area * stroke).max(self.initial_volume)
    }

    /// A receded layer can reach bulk compression partway through
    /// the substep. Integrate resistance for only the loaded fraction,
    /// starting with zero spring preload. Vdot is the volume swept
    /// per second by the moving boundary of B in A's frame.
    pub(super) fn onset(
        &self,
        boxes: [&OBox; 2],
        overlap: &Polytope,
        stroke: f64,
        dt: f64,
        relative: impl FnOnce(Vec3) -> (Vec3, Vec3),
    ) -> Option<(LayerContact, f64)> {
        let props = overlap.mass_properties()?;
        let gap = self.limit(stroke) - props.volume;
        if gap < 0. || self.area <= 0. {
            return None;
        }
        let (v, spin) = relative(props.centroid);
        let mut normal = Vec3::ZERO;
        let mut rate = 0.;
        for face in overlap.faces().filter(|f| f.owner == OWNER_B) {
            let (area, center) = crate::polytope::polygon_area_centroid(face.vertices);
            let face_vector = face.normal * area;
            normal += face_vector;
            rate += face_vector.dot(v + spin.cross(center - props.centroid));
        }
        if normal.norm2() == 0. {
            return None;
        }
        let mut fraction = if rate * dt > gap {
            (rate * dt - gap) / (rate * dt)
        } else {
            0.
        };
        // Elastic bearing starts at the first seated region or the
        // global volume floor. Use exactly that same union for the
        // duration of the contact layer, without adding a second damper.
        if let Some(patch) = &self.footprint {
            let advance = patch.onset(
                boxes,
                overlap,
                &props,
                self.limit(stroke),
                v * dt,
                spin * dt,
            );
            fraction = fraction.max(advance);
        }
        if fraction <= 0. {
            return None;
        }
        let contact = LayerContact::with_normal(overlap, normal / normal.norm())?;
        Some((contact, fraction))
    }

    /// A corner can recede farther than one stroke. When the bodies roll
    /// back together, the deepest point can become shallower even while
    /// the volume under compression increases. The corner's recession
    /// cannot apply uniformly to the newly loaded part of the joint.
    ///
    /// For displaced volume q beyond the crush limit, the least elastic
    /// work over the original joint area A is 1/2 k_min q²/A (uniform
    /// strain, with the series layer thicknesses bounded by the two
    /// circumradii). Use the greater of this and the resolved field energy,
    /// never their sum. Both potentials have a zero-force onset.
    pub(super) fn bear(
        &mut self,
        pe: &mut PairElastic,
        overlap: &Polytope,
        stroke: f64,
        (a, ma): (&OBox, &Material),
        (b, mb): (&OBox, &Material),
        scale: f64,
    ) -> Option<f64> {
        let Some(props) = overlap.mass_properties() else {
            return None;
        };
        let q = props.volume - self.limit(stroke);
        if let Some(patch) = self.footprint.as_ref() {
            let (kn, kt) = layer_moduli(ma, a.half.norm(), mb, b.half.norm(), scale);
            // The two energies bound the same material. Use only the larger.
            if let Some(result) =
                patch.pressure(a, b, overlap, &props, kn / self.area, self.limit(stroke), q)
            {
                self.spent |= q >= 0.;
                let (energy, force, moment) = result;
                if energy <= pe.elastic.stored {
                    return None;
                }
                let magnitude = force.norm();
                let contact = LayerContact::with_normal(overlap, force / magnitude)?;
                pe.elastic = Elastic {
                    force: magnitude,
                    moment,
                    stored: energy,
                };
                pe.k_n = kn;
                pe.k_t = kt;
                pe.contact = Some(contact);
                // Directional secant for the scalar pressure diagnostic.
                return Some(magnitude * magnitude / (2. * energy));
            }
        }
        if q <= 0. || self.area <= 0. {
            return None;
        }
        self.spent = true;
        let (kn, kt) = layer_moduli(ma, a.half.norm(), mb, b.half.norm(), scale);
        let pressure = kn * q / self.area;
        let stored = 0.5 * pressure * q;
        if stored <= pe.elastic.stored {
            return None;
        }

        // Differentiate V, the volume of intersection. Each moving
        // boundary contributes its swept volume. Integrating uniform
        // pressure on B's faces gives the force on A and its couple about
        // the overlap centroid. B receives their exact opposites.
        let mut force = Vec3::ZERO;
        let mut moment = Vec3::ZERO;
        for face in overlap.faces().filter(|f| f.owner == OWNER_B) {
            let (area, centroid) = crate::polytope::polygon_area_centroid(face.vertices);
            let f = face.normal * (pressure * area);
            force += f;
            moment += (centroid - props.centroid).cross(f);
        }
        let f = force.norm();
        if f == 0. {
            return None;
        }
        let Some(contact) = LayerContact::with_normal(overlap, force / f) else {
            return None;
        };
        pe.elastic = Elastic {
            force: f,
            moment,
            stored,
        };
        pe.contact = Some(contact);
        pe.k_n = kn;
        pe.k_t = kt;
        // Normal stiffness from varying the volume only, at this
        // footprint. K = (dV / dx)² k_n / A_original.
        Some(kn * (f / pressure).powi(2) / self.area)
    }
}

/// Fresh faces share one recession across all field cells. At spring
/// compression x, removing d releases k*d*(x-d/2) per unit area until
/// d reaches x. Bound that work by Gc on every spring using each cell's
/// peak. The smaller quadratic root uses a cancellation-free expression.
/// Cells storing less than Gc cannot constrain d. This is a bound for
/// nonuniform loading, exact on a uniform patch. No stored energy is
/// added or reclassified. The new overlap is integrated in the usual way.
pub(super) fn brittle_recession(peaks: &[(f64, f64)], indent: f64, gc: f64, stroke: f64) -> f64 {
    let mut d = stroke;
    for &(depth, k) in peaks {
        let pressure = k * (depth - indent);
        let disc = pressure * pressure - 2. * k * gc;
        if pressure > 0. && disc >= 0. {
            d = d.min(2. * gc / (pressure + disc.sqrt()));
        }
    }
    d
}

#[cfg(test)]
#[path = "world_crush_rebound.rs"]
mod rebound;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builders::*;

    #[test]
    fn crush_work_is_bounded_on_every_field_cell() {
        // The deepest point need not carry the largest pressure.
        let mut peaks = [(0.040, 2e9), (0.025, 5e9), (0.005, 1e8)];
        for _ in 0..peaks.len() {
            let d = brittle_recession(&peaks, 0., 5000., 1e-4);
            let mut peak = 0_f64;
            for (x, k) in peaks {
                let after = (x - d).max(0.);
                let work = k * (x * x - after * after) / 2.;
                peak = peak.max(work);
            }
            assert!((peak - 5000.).abs() < 1e-8);
            peaks.rotate_left(1);
        }
    }

    #[test]
    fn rocked_faces_rebound_on_the_bulk_period() {
        super::rebound::verify();
    }

    /// A tipped face has spent less than its fracture volume but its tip
    /// has moved three strokes. Rotate back to parallel without exceeding
    /// that tip depth. A single scalar recession of three strokes would
    /// leave the whole face unsupported after consuming twice its budget.
    #[test]
    fn rocking_back_to_parallel_cannot_hide_full_face_compression() {
        let mut scene = new_scene("rock back", "A corner loading the rest of the face");
        scene.gravity = [0.; 3];
        scene.sim.methods = crate::scene::Methods::proven();
        scene.sim.methods.set("finite_volume_crush", true).unwrap();
        let m = oracle_concrete(None);
        let du = 2. * m.fracture_energy.compression / m.compressive_strength;
        let side = 0.2;
        let area = side * side;
        // Upper bound on layer thickness from a corner to the centre,
        // independent of the direction of loading.
        let half = Vec3::splat(side / 2.);
        let modulus = m.youngs_modulus / (1. - m.poisson_ratio.powi(2));
        let k_min = modulus / (2. * half.norm());
        scene.materials.insert("wall".into(), m);
        for (label, sign) in [("bottom", -1.), ("top", 1.)] {
            let c = chunk(Vec3::Z * (sign * half.z), half, "wall");
            scene.bodies.push(body(label, vec![c], vec![]));
        }
        let w = World::new(&scene);
        let base = OBox {
            center: -Vec3::Z * half.z,
            rotation: Mat3::IDENTITY,
            half,
            hull: None,
            parts: None,
        };
        let pa = polytope_of(&base, OWNER_A);
        let step = |depth: f64, tilt: f64, tip| {
            let rotation = Quat::from_axis_angle(Vec3::Y, -tilt.atan()).to_mat3();
            let edge = Vec3::new(-half.x, 0., -depth);
            let center = edge + rotation * Vec3::new(half.x, 0., half.z);
            let top = OBox {
                center,
                rotation,
                ..base.clone()
            };
            let pb = polytope_of(&top, OWNER_B);
            let key = ContactKey::Pair(0, 0, 1, 0);
            pair_layer_contact(
                &w.solver,
                &scene,
                key,
                tip,
                (&base, Some(&pa)),
                (&top, Some(&pb)),
                w.substep_dt(),
            )
            .unwrap()
            .2
        };
        let split = Stick {
            budget: Some(Budget::new(area, 0.)),
            crushed: du,
            ..Default::default()
        };
        // V = side * h² / (2 slope) = 9/16 of the total crush volume.
        let wedge = step(3. * du, 8. * du / side, split);
        assert!(wedge.stick.indent > 2. * du);
        assert!(wedge.stored < 1e-12);
        let pressed = step(2. * du, 0., wedge.stick);
        let f_min = area * k_min * du;
        assert!(
            -pressed.force.z >= f_min * 0.999,
            "force {}, minimum {f_min}",
            -pressed.force.z
        );
        assert!(pressed.stored >= 0.499 * f_min * du);
        let returned = step(du, 0., pressed.stick);
        assert!(returned.stored < 1e-12);
        let reloaded = step(2. * du, 0., returned.stick);
        assert_eq!(reloaded.stored, pressed.stored);
        assert_eq!(reloaded.force, pressed.force);
    }

    /// Apply small rigid displacements to B only. The elastic wrench
    /// on A must equal the derivatives of stored energy with respect to
    /// translation of B and rotation of B about its own centre.
    #[test]
    fn bearing_pressure_is_the_gradient_of_stored_energy() {
        gradient(false)
    }

    #[test]
    fn spatial_gradient_and_handover() {
        gradient(true)
    }

    fn gradient(spatial: bool) {
        let mut scene = new_scene("bearing", "oblique pressure against a rocking ledge");
        scene.gravity = [0.; 3];
        scene.sim.methods = crate::scene::Methods::proven();
        scene.sim.methods.set("finite_volume_crush", true).unwrap();
        let m = oracle_concrete(None);
        let du = 2. * m.fracture_energy.compression / m.compressive_strength;
        scene.materials.insert("wall".into(), m);
        let half = Vec3::splat(0.1);
        let area = 4. * half.x * half.y;
        for (label, sign) in [("bottom", -1.), ("top", 1.)] {
            let c = chunk(Vec3::Z * (sign * half.z), half, "wall");
            scene.bodies.push(body(label, vec![c], vec![]));
        }
        let w = World::new(&scene);
        let a = OBox {
            center: -Vec3::Z * half.z,
            rotation: Mat3::IDENTITY,
            half,
            hull: None,
            parts: None,
        };
        let b = OBox {
            center: Vec3::new(0.007, -0.017, half.z - 2. * du),
            rotation: Quat::from_axis_angle(Vec3::Y, 0.005).to_mat3(),
            ..a.clone()
        };
        let evaluate = |a: &OBox, b: &OBox, inherited: f64| {
            let mut budget = Budget::new(area, inherited);
            let pa = polytope_of(a, OWNER_A);
            if spatial {
                // Rotate the joint normal with the material. For the
                // unloaded handover use a shallow, centred patch.
                let n = a.rotation.col(2);
                let flat = OBox {
                    center: a.center + n * (2. * half.z - du / 2.),
                    rotation: a.rotation,
                    ..b.clone()
                };
                let start = if inherited > 0. { b } else { &flat };
                budget.capture(a, start, &pa.intersect(&polytope_of(start, OWNER_B)), n);
                assert!(budget.footprint.is_some());
            }
            let stick = Stick {
                budget: Some(budget),
                crushed: du,
                indent: 3. * du,
                ..Default::default()
            };
            let key = ContactKey::Pair(0, 0, 1, 0);
            let (_, point, out, _) = pair_layer_contact(
                &w.solver,
                &scene,
                key,
                stick,
                (a, Some(&pa)),
                (b, Some(&polytope_of(b, OWNER_B))),
                w.substep_dt(),
            )
            .unwrap();
            (
                out.stored,
                out.force,
                out.moment + (point - b.center).cross(out.force),
            )
        };
        let p = |b: &OBox, inherited| evaluate(&a, b, inherited);
        let (e, f, m) = p(&b, 0.);
        assert!(e > 0. && f.norm() > 0. && m.norm() > 0.);
        if spatial {
            // Swapping owners must reverse both wrenches at a common
            // origin. A rigid change of frame must rotate them together.
            let (energy, force, moment) = evaluate(&b, &a, 0.);
            assert!((energy - e).abs() < 1e-9 * e);
            assert!((force + f).norm() < 1e-9 * f.norm());
            assert!((moment + (a.center - b.center).cross(force) + m).norm() < 1e-9 * m.norm());
            let r = Quat::from_rotation_vector(Vec3::new(0.35, -1.7, 0.4)).to_mat3();
            let transform = |x: &OBox| OBox {
                center: r * x.center + Vec3::new(1., -2., 3.),
                rotation: r * x.rotation,
                ..x.clone()
            };
            let (energy, force, moment) = evaluate(&transform(&a), &transform(&b), 0.);
            assert!((energy - e).abs() < 1e-9 * e);
            assert!((force - r * f).norm() < 1e-9 * f.norm());
            assert!((moment - r * m).norm() < 1e-9 * m.norm());
        }
        // A split already at this closure must not acquire stored energy
        // as the bearing law takes over. The bulk only sees further travel.
        let closed = polytope_of(&a, OWNER_A)
            .intersect(&polytope_of(&b, OWNER_B))
            .mass_properties()
            .unwrap()
            .volume;
        let (e0, f0, m0) = p(&b, closed);
        assert_eq!((e0, f0, m0), (0., Vec3::ZERO, Vec3::ZERO));
        let step = 1e-7;
        for axis in [Vec3::X, Vec3::Y, Vec3::Z] {
            let shifted = |d| {
                p(
                    &OBox {
                        center: b.center + axis * d,
                        ..b.clone()
                    },
                    0.,
                )
                .0
            };
            let turned = |d| {
                p(
                    &OBox {
                        rotation: Quat::from_axis_angle(axis, d).to_mat3() * b.rotation,
                        ..b.clone()
                    },
                    0.,
                )
                .0
            };
            let force = (shifted(step) - shifted(-step)) / (2. * step);
            let torque = (turned(step) - turned(-step)) / (2. * step);
            assert!((force - f.dot(axis)).abs() < 1e-6 * f.norm());
            assert!((torque - m.dot(axis)).abs() < 1e-6 * m.norm());
        }
    }
}

#[cfg(test)]
#[path = "world_crush_settlement.rs"]
mod settlement;

#[cfg(test)]
#[path = "world_crush_wedge.rs"]
mod wedge;
