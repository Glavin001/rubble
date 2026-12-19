//! A brittle fresh contact. Only springs reaching the material limit
//! can spend crush work. Keep a scalar equivalent recession for the
//! layer, but scale the available fracture work by its advancing area.
use super::*;

/// Measurements through one continuous fresh brittle contact. A new
/// episode begins after separation even if the same two chunks return.
#[derive(Default, Clone, Debug, serde::Serialize)]
pub struct CrushFront {
    /// Number of completed substeps before the first failure.
    pub first: u64,
    /// Peak pressure section (m²) averaged over the two bodies.
    pub peak_area: f64,
    /// Energy actually spent by surface recession in this episode (J).
    pub work: f64,
    /// Lower and upper corners in each chunk’s own shape coordinates
    /// (m). Covers every observed section, including during migration.
    /// None means no part of that body's field reached strength.
    pub bounds: [Option<[[f64; 3]; 2]>; 2],
}

impl World {
    /// Live contact histories keyed by [body,chunk] on both sides.
    /// Read after each substep to retain the episodes that have ended.
    pub fn crush_fronts(&self) -> impl Iterator<Item = ([[usize; 2]; 2], &CrushFront)> {
        self.sticks.iter().filter_map(|(key, stick)| {
            let ContactKey::Pair(a, i, b, j) = *key else {
                return None;
            };
            Some(([[a, i], [b, j]], stick.front.as_deref()?))
        })
    }
}

/// For each field face f its spring coordinate is the inward depth s.
/// The springs that reach pressure fc have an intersection at s = fc/k.
/// Restrict that section to the part nearest f by clipping to the same
/// depth below each other face. This works in the material's local frame
/// without assuming that either body lands face first.
fn area(
    field: &Polytope,
    overlap: &Polytope,
    critical_depth: impl Fn(Vec3) -> f64,
    mut observe: impl FnMut(Vec3),
) -> f64 {
    let mut sum = 0.;
    for (i, face) in field.faces().enumerate() {
        let depth = critical_depth(face.normal);
        let offset = face.normal.dot(face.vertices[0]) - depth;
        if !overlap
            .all_vertices()
            .iter()
            .any(|p| face.normal.dot(*p) < offset)
        {
            continue;
        }
        // The new face of this cut is the threshold contour. If the
        // opposing face does not reach this depth the section is empty.
        let mut patch = overlap.clip(face.normal, offset, 2);
        for (j, g) in field.faces().enumerate() {
            if patch.is_empty() {
                break;
            }
            if i != j {
                patch = patch.clip(g.normal, g.normal.dot(g.vertices[0]) - depth, 0);
            }
        }
        for f in patch.faces().filter(|f| f.owner == 2) {
            // Project the pressure section back onto the original face
            // along the same material springs used to measure its depth.
            for &point in f.vertices {
                observe(point + face.normal * depth);
            }
            sum += crate::polytope::polygon_area_centroid(f.vertices).0;
        }
    }
    sum
}

/// A single advancing front per pair. This is a bound for nested growing
/// footprints. A migrating footprint of the same area cannot be resolved
/// by the scalar history and is not charged a second time.
pub(super) fn advance(
    front: &mut CrushFront,
    pe: &PairElastic,
    overlap: &Polytope,
    (a, pa, ma): (&OBox, &Polytope, &Material),
    (b, pb, mb): (&OBox, &Polytope, &Material),
    scale: f64,
    (fc, gc): (f64, f64),
) -> f64 {
    if pe.recession_gradient <= 0. {
        return 0.;
    }
    let critical = |n| {
        fc / layer_moduli(
            ma,
            layer_thickness(a, n).0,
            mb,
            layer_thickness(b, n).0,
            scale,
        )
        .0
    };
    // As in pair_elastic_with, both fields represent the same material
    // layer and each contributes half its potential.
    let mut section = |i: usize, body: &OBox, field: &Polytope| {
        area(field, overlap, critical, |point| {
            let local = (body.rotation.transpose() * (point - body.center)).to_array();
            let [lo, hi] = front.bounds[i].get_or_insert([local, local]);
            for j in 0..3 {
                lo[j] = lo[j].min(local[j]);
                hi[j] = hi[j].max(local[j]);
            }
        })
    };
    let reached = 0.5 * (section(0, a, pa) + section(1, b, pb));
    let fresh = (reached - front.peak_area).max(0.);
    front.peak_area = front.peak_area.max(reached);
    // For scalar recession d, -dU/dd = sum k V/2 (the pressure
    // integrand vanishes on the receding boundary). V only shrinks
    // with d. The tangent therefore bounds the actual work from above.
    fresh * gc / pe.recession_gradient
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn threshold_section_tracks_only_the_overloaded_part_of_a_wedge() {
        // Top of a wide block at z=0. The intruder reaches a depth
        // h(x)=0.03+0.02x over x=-1..1, y=-0.5..0.5. The footprint
        // at a critical depth s has width clamp(1+(0.03-s)/0.02,0,2).
        let face = Polytope::cuboid(
            Vec3::new(0., 0., -1.),
            Mat3::IDENTITY,
            Vec3::new(3., 2., 1.),
            OWNER_A,
        );
        let overlap = Polytope::cuboid(
            Vec3::new(0., 0., -0.05),
            Mat3::IDENTITY,
            Vec3::new(1., 0.5, 0.05),
            OWNER_B,
        );
        for slope in [-0.02f64, 0., 0.02] {
            let n = Vec3::new(-slope, 0., -1.);
            let wedge = overlap.clip(n.normalized(), 0.03 / n.norm(), OWNER_B);
            for s in [0.005, 0.02, 0.04, 0.06] {
                let exact = if slope == 0. {
                    if s < 0.03 {
                        2.
                    } else {
                        0.
                    }
                } else {
                    (1. + (0.03 - s) / slope.abs()).clamp(0., 2.)
                };
                let measured = area(&face, &wedge, |_| s, |_| {});
                assert!(
                    (measured - exact).abs() < 1e-12,
                    "{slope} {s} {measured} {exact}"
                );
            }
        }
    }
}
