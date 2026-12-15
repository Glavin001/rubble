//! The front cover folds back under the car, well below its lowest support.
//! An unconstrained 3D affine fit there subtracts large amounts of motion from
//! the upper nodes. Use regularised moving least squares, carrying the residual
//! in a common frame across the section. The return, paint, grille and louvres
//! must agree at coincident points even where their rest normals disagree.

use super::{pack, AMP_MAX};
use crate::flexskin::{amplification, Vert};
use glam::{DMat2, DMat3, DVec2, DVec3, Vec3};

#[derive(Debug, Clone, Copy)]
pub(super) enum Section {
    Cover,
    Radiator,
    Hood,
}

pub(super) fn section(enabled: bool, name: &str, part: &str) -> Option<Section> {
    if !enabled {
        return None;
    }
    let carrier = super::super::bind_draw::grille_carrier(name).unwrap_or(name);
    match part {
        "hood"
            if matches!(name, "hood_inner_c" | "hood_outer_c")
                && std::env::var("KIT_HOOD_FIELD").as_deref() != Ok("0") =>
        {
            Some(Section::Hood)
        }
        "bumper_F" if carrier == "bumper_cover_front_c" => Some(Section::Cover),
        // The kit welds the upright and lower cross member to the rails
        // (front/cross.rs). Never transfer a piece to a detachable bumper
        // just because the beam's frame helpers happen to be nearer.
        "body" if name.starts_with("radiator_support_") => Some(Section::Radiator),
        _ => None,
    }
}

impl Section {
    // JBeam axes: across, aft, up. The cover wraps across the horizontal
    // plane. The support is a vertical hoop at the front of the rails.
    fn plane(self, q: DVec3) -> DVec2 {
        match self {
            Self::Cover | Self::Hood => q.truncate(),
            Self::Radiator => DVec2::new(q.x, q.z),
        }
    }
}

pub(super) fn bind(
    section: Section,
    ids: &[u32],
    on_skin: &[bool],
    rest: &[Vec3],
    points: &[Vec3],
    normals: &[Vec3],
) -> Result<(Vec<Vert>, usize), String> {
    // Gaussian widths in metres, about one support spacing. The hoop's
    // uprights span both rail heights. Fit their fore-aft crush closely
    // but limit extrapolation across the gap between the two rails.
    let (width, spread) = match section {
        Section::Hood => (DVec3::splat(0.22), DVec3::new(0.015, 0.015, 0.10)),
        Section::Cover => (DVec3::splat(0.25), DVec3::new(0.05, 0.08, 0.11)),
        Section::Radiator => (DVec3::new(0.2, 0.2, 0.4), DVec3::new(0.25, 0.04, 0.4)),
    };
    let front = ids
        .iter()
        .map(|&id| rest[id as usize].y)
        .fold(f32::INFINITY, f32::min);
    // Keep one common set of front body nodes across all welded pieces,
    // excluding cabin and tail motion from the orientation of the hoop.
    let ids: Vec<u32> = ids
        .iter()
        .copied()
        .filter(|&id| match section {
            Section::Cover => true,
            Section::Hood => on_skin[id as usize],
            Section::Radiator => rest[id as usize].y <= front + 1.0,
        })
        .collect();
    if points.len() != normals.len() {
        return Err("front section needs one normal per vertex".into());
    }
    if ids.len() < 3 {
        return Err("front section needs at least three non-collinear supports".into());
    }
    // Both hood pressings use the same footprint, including at their folded
    // returns. Leave internal depth braces out of the surface fit. A single
    // narrow kernel near a free edge extrapolates across a missing neighbour.
    // Widen it smoothly from the middle of the sheet to its perimeter.
    let footprint = if matches!(section, Section::Hood) {
        let mut lo = DVec2::splat(f64::INFINITY);
        let mut hi = -lo;
        for &id in &ids {
            let p = section.plane(rest[id as usize].as_dvec3());
            lo = lo.min(p);
            hi = hi.max(p);
        }
        if (hi - lo).min_element() < 1e-6 {
            return Err("degenerate hood footprint".into());
        }
        Some(((hi + lo) * 0.5, (hi - lo) * 0.5))
    } else {
        None
    };
    let mut support = Vec::with_capacity(ids.len());
    let mut entries = Vec::with_capacity(ids.len());
    let mut out = Vec::with_capacity(points.len());
    for (i, (&point, &normal)) in points.iter().zip(normals).enumerate() {
        let x = point.as_dvec3();
        let width = if let Some((centre, radius)) = footprint {
            let t = ((section.plane(x) - centre) / radius).length().min(1.);
            // 80 mm at the centre resolves a fold between adjacent rows
            // (~280 mm apart). The 220 mm rim spans a second row of nodes.
            DVec3::splat(0.08).lerp(width, t * t * (3. - 2. * t))
        } else {
            width
        };
        support.clear();
        let (mut centre, mut sum) = (DVec3::ZERO, 0.);
        let (mut origin, mut total) = (DVec2::ZERO, 0.);
        for &id in &ids {
            let q = rest[id as usize].as_dvec3();
            let d = q - x;
            let a = (-0.5 * (d / width).length_squared()).exp();
            // Derive the rotation over a wider strip to keep a single
            // node's kink from swinging the whole unsupported return.
            let (strip, frame_width) = match section {
                Section::Cover => (d.x * d.x, 0.65_f64),
                Section::Hood => (d.length_squared(), 0.20),
                Section::Radiator => (d.truncate().length_squared(), 0.65),
            };
            let b = (-0.5 * strip / frame_width.powi(2)).exp();
            support.push((id, q, a, b));
            centre += a * q;
            sum += a;
            origin += b * section.plane(q);
            total += b;
        }
        if !sum.is_finite() || sum <= 0. || !total.is_finite() || total <= 0. {
            return Err(format!("vertex {i}: no usable front supports"));
        }
        centre /= sum;
        origin /= total;
        // Tikhonov regularisation limits extrapolation on each axis.
        // Translation is unpenalised.
        let mut cov = DMat3::from_diagonal(sum * spread * spread);
        let mut plane = DMat2::ZERO;
        for &(_, q, a, b) in &support {
            let d = q - centre;
            let r = section.plane(q) - origin;
            cov += DMat3::from_cols(d * d.x, d * d.y, d * d.z) * a;
            plane += DMat2::from_cols(r * r.x, r * r.y) * b;
        }
        if plane.determinant() <= 1e-12 {
            return Err(format!("vertex {i}: degenerate front section"));
        }
        let slope = cov.inverse() * (x - centre);
        let rotation = plane.inverse();
        entries.clear();
        for &(id, q, a, b) in &support {
            let position = a * (sum.recip() + slope.dot(q - centre));
            let gradient = rotation * (b * (section.plane(q) - origin));
            entries.push((id, position, gradient.x, gradient.y));
        }
        let v = pack(&entries, rest, point, normal)
            .ok_or_else(|| format!("vertex {i}: cannot encode front section"))?;
        let amp = amplification(&v);
        if amp > AMP_MAX {
            return Err(format!("vertex {i}: {section:?} amplification {amp:.3} exceeds {AMP_MAX}, check the supports"));
        }
        out.push(v);
    }
    Ok((out, ids.len()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flexskin::eval;
    use glam::Quat;

    #[test]
    fn coincident_edges_stay_together_and_preserve_distinct_normals() {
        let rest = [
            Vec3::new(-0.3, 0.0, 0.4),
            Vec3::new(0.3, 0.0, 0.4),
            Vec3::new(0.0, -0.1, 0.6),
            Vec3::new(0.0, 0.15, 0.5),
        ];
        let x = Vec3::new(0.1, 0.2, 0.2);
        let normals = [Vec3::NEG_Y, Vec3::NEG_Z];
        let rotation = Quat::from_rotation_x(0.7) * Quat::from_rotation_z(-1.1);
        let transform = |q: Vec3| rotation * q + Vec3::new(2., 0.5, -1.);
        let deformed = rest.map(transform);
        for section in [Section::Cover, Section::Radiator, Section::Hood] {
            let (verts, _) =
                bind(section, &[0, 1, 2, 3], &[true; 4], &rest, &[x, x], &normals).unwrap();
            for (v, n) in verts.iter().zip(normals) {
                let (p, dir) = eval(&v.w, v.off, v.nrm, &deformed);
                assert!(p.distance(transform(x)) < 1e-5);
                assert!(dir.distance(rotation * n) < 1e-5);
            }
            let mut folded = deformed;
            folded[1] += Vec3::new(-0.2, 0.4, 0.1);
            let position = |v: &Vert| eval(&v.w, v.off, v.nrm, &folded).0;
            assert_eq!(position(&verts[0]), position(&verts[1]));
        }
    }

    #[test]
    fn hood_fold_tracks_the_outer_grid_and_ignores_depth_braces() {
        let mut nodes = Vec::new();
        for y in -2..=2 {
            for x in -2..=2 {
                nodes.push(Vec3::new(x as f32 * 0.28, y as f32 * 0.28, 0.));
            }
        }
        nodes.push(Vec3::new(0., 0., -0.25));
        let mut surface = [true; 26];
        surface[25] = false;
        let ids: Vec<_> = (0..26).collect();
        let (verts, count) = bind(
            Section::Hood,
            &ids,
            &surface,
            &nodes,
            &[Vec3::ZERO, Vec3::NEG_Z * 0.004],
            &[Vec3::Z, Vec3::NEG_Z],
        )
        .unwrap();
        assert_eq!(count, 25);
        nodes[12].z += 0.16;
        for (v, height) in verts.iter().zip([0.16, 0.156]) {
            let pos = |grid: &[Vec3]| eval(&v.w, v.off, v.nrm, grid).0;
            let folded = pos(&nodes);
            assert!((folded.z - height).abs() < 0.005, "{folded:?}");
            nodes[25] += Vec3::ONE;
            assert_eq!(pos(&nodes), folded);
        }
    }

    #[test]
    fn rejects_collapsed_supports_instead_of_exporting_a_singular_frame() {
        let line = [Vec3::NEG_X, Vec3::ZERO, Vec3::X];
        for section in [Section::Cover, Section::Radiator, Section::Hood] {
            let result = bind(
                section,
                &[0, 1, 2],
                &[true; 3],
                &line,
                &[Vec3::ZERO],
                &[Vec3::Y],
            );
            assert!(matches!(result, Err(e) if e.contains("degenerate")));
        }
    }
}
