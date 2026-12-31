//! The front cover folds back under the car, well below its lowest support.
//! An unconstrained 3D affine fit there subtracts large amounts of motion from
//! the upper nodes. Use regularised moving least squares, carrying the residual
//! in a common frame across the section. The return, paint, grille and louvres
//! must agree at coincident points even where their rest normals disagree.

pub(super) mod front;
use super::{pack, AMP_MAX};
use crate::flexskin::{amplification, Vert};
use glam::{DMat2, DMat3, DVec2, DVec3, Vec3};

#[derive(Debug, Clone, Copy)]
pub(super) enum Section {
    Cover,
    TearCover,
    Reinforcement,
    Radiator,
    Hood,
    LayeredHood { lip_fit: bool, pitch_fit: bool },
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
            let layered = std::env::var("FE_HOOD_TRIBUTARY").as_deref() == Ok("layers")
                && std::env::var("FE_HOOD_FRACTURE").as_deref() == Ok("1");
            Some(if layered {
                Section::LayeredHood {
                    pitch_fit: std::env::var("FE_HOOD_PITCH_FIT").as_deref() == Ok("1"),
                    lip_fit: std::env::var("FE_HOOD_LIP_FIT").as_deref() == Ok("1"),
                }
            } else {
                Section::Hood
            })
        }
        "bumper_F" if carrier == "bumper_cover_front_c" => {
            let tear = std::env::var("FE_COVER_TEAR").as_deref() == Ok("1")
                && std::env::var("FE_COVER_FIT").as_deref() == Ok("1");
            Some(if tear {
                Section::TearCover
            } else {
                Section::Cover
            })
        }
        "bumper_beam_F" if name == "bumper_beam_front_c" => Some(Section::Reinforcement),
        // The kit welds the upright and lower cross member to the rails
        // (front/cross.rs). Never transfer a piece to a detachable bumper
        // just because the beam's frame helpers happen to be nearer.
        "body" if name.starts_with("radiator_support_") => Some(Section::Radiator),
        _ => None,
    }
}

pub(super) fn part_nodes(cc: &super::CoarseCar, part: &str, section: Option<Section>) -> Vec<u32> {
    // The reinforcement is hidden under the cover, so its *inner* contact
    // web drives the surface. Its virtual braces transmit force but can
    // rotate differently and stretch the short edges of the drawn box.
    let web = matches!(section, Some(Section::Reinforcement));
    cc.nodes
        .iter()
        .enumerate()
        .filter(|(_, n)| {
            n.part == part
                && (!web
                    || (n.contact
                        && cc
                            .triangles
                            .iter()
                            .any(|t| t.part == part && t.nodes.contains(&n.name))))
        })
        .map(|(i, _)| i as u32)
        .collect()
}

impl Section {
    // JBeam axes: across, aft, up. The cover wraps across the horizontal
    // plane. The support is a vertical hoop at the front of the rails.
    fn plane(self, q: DVec3) -> DVec2 {
        match self {
            Self::Cover | Self::Hood | Self::LayeredHood { .. } => q.truncate(),
            // The grille rises while wrapping back from the front lip.
            // Carry the return around that diagonal instead of deriving
            // a rotation from the narrow fore-aft span alone.
            Self::TearCover => DVec2::new(q.x, q.y + q.z),
            Self::Reinforcement | Self::Radiator => DVec2::new(q.x, q.z),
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
    let local_fit = match section {
        Section::Hood | Section::LayeredHood { .. } => {
            std::env::var("FE_HOOD_FIT").as_deref() == Ok("1")
        }
        // The stock fascia wraps below and behind its contact row. Use
        // the same local fit on the cover, grille and louvres. Preserve
        // the original uniform field for explicit comparison exports.
        Section::Cover => std::env::var("FE_COVER_FIT").as_deref() != Ok("0"),
        _ => false,
    };
    bind_section(section, ids, on_skin, rest, points, normals, local_fit)
}

// Generated midsize footprint in JBeam coordinates (across, aft, up).
// The central grille sits on the foremost row. Widen towards the return
// while keeping a single field across the seams and both painted faces.
fn cover_fit(x: DVec3, width: DVec3, spread: DVec3) -> (DVec3, DVec3) {
    let smooth = |u: f64| {
        let a = u.clamp(0., 1.);
        a * a * (3. - 2. * a)
    };
    let side = smooth((x.x.abs() - 0.4) / 0.4);
    let top = smooth((x.z - 0.3) / 0.4);
    // The wrap and tray reach behind and below the front row. Taper
    // smoothly into stronger regularization there to limit extrapolation,
    // preserving the central grille fit where supports are present.
    let aft = smooth((x.y + 0.96) / 0.48);
    let edge = smooth((x.x.abs() - 0.2) / 0.6);
    let tray = spread.lerp(DVec3::splat(0.15), 1. - (1. - edge) * (1. - aft));
    // A narrow fit at the front follows the fold instead of blending
    // into the tray. Across the curved upper corner include both rows
    // and temper height extrapolation to keep short thickness edges intact.
    let grille = (1. - smooth((x.x.abs() - 0.12) / 0.44)) * smooth((-x.y - 0.68) / 0.20);
    let wrap = width.lerp(DVec3::splat(0.27), side * top);
    let upper = DVec3::new(spread.x, spread.y, 0.07);
    (
        wrap.lerp(DVec3::splat(0.175), grille),
        tray.lerp(upper, top),
    )
}

// Across the first two centre-line samples the sheet can span over
// 400 mm without another support. A kernel designed for the denser
// crease rows switches abruptly between the two, leaving neighbouring
// vertices with very different offsets in the rotating frame.
fn centre_pitch(ids: &[u32], rest: &[Vec3]) -> Option<(DVec2, f64)> {
    let mut centre: Vec<_> = ids
        .iter()
        .map(|&i| rest[i as usize].as_dvec3())
        .filter(|q| q.x.abs() < 1e-5)
        .collect();
    centre.sort_by(|p, q| p.y.total_cmp(&q.y));
    let a = centre.first()?;
    let b = centre.iter().find(|b| b.y - a.y > 1e-5)?;
    Some(((*a + *b).truncate() * 0.5, b.y - a.y))
}

// Span the unsupported pitch within two standard deviations on each side. Fade
// the floor to zero over one pitch. Preserve lateral crease
// resolution, the rotation basis and the original fit elsewhere.
fn support_width(width: f64, offset: DVec2, gap: f64) -> f64 {
    let u = (1. - offset.length_squared() / (gap * gap)).max(0.);
    let floor = gap / 4. * u * u * (3. - 2. * u);
    if floor == 0. {
        return width;
    }
    // A sixth-power smooth maximum has no slope jump at the crossover
    // and widens an equal pair by less than 13%.
    (width.powi(6) + floor.powi(6)).powf(1. / 6.)
}

fn bind_section(
    section: Section,
    ids: &[u32],
    on_skin: &[bool],
    rest: &[Vec3],
    points: &[Vec3],
    normals: &[Vec3],
    local_fit: bool,
) -> Result<(Vec<Vert>, usize), String> {
    // Gaussian widths in metres, about one support spacing. The hoop's
    // uprights span both rail heights. Fit their fore-aft crush closely
    // but limit extrapolation across the gap between the two rails.
    let (width, spread) = match section {
        // A layered pressing can form folds in either in-plane direction.
        // A 15 mm regularizer extrapolated the centre strip across the
        // gap between the 160 mm and 280 mm transverse support rows.
        // Use the same regularizer as through thickness. The local kernel
        // still resolves individual crests and the denser leading lip.
        Section::LayeredHood { .. } => (DVec3::splat(0.22), DVec3::splat(0.10)),
        Section::Hood => (DVec3::splat(0.22), DVec3::new(0.015, 0.015, 0.10)),
        // Span two minimum members at the lamp end. The packed weights
        // of the 0.12 mm lip edges are sensitive to the fit width here.
        // Check both the original lamp and the fitted lens on S11.
        Section::TearCover => (DVec3::splat(0.24), DVec3::splat(0.22)),
        Section::Cover => (DVec3::splat(0.25), DVec3::new(0.05, 0.08, 0.11)),
        // Across the reinforcement the web has staggered rows about
        // 100 mm apart. The fit spans adjacent supports and carries the
        // residual box depth in a shared rotating frame.
        Section::Reinforcement => (DVec3::splat(0.14), DVec3::splat(0.021)),
        // One support spacing (0.2 m) and half of it, as the layered pressing. Fitted over its
        // whole height (0.4 m) the hoop hung 23 cm from the point its nodes carry, and that arm
        // swung 97 mm into a half wall when the corner turned round it; so, 11 cm and 34 mm.
        Section::Radiator => (DVec3::splat(0.2), DVec3::new(0.1, 0.04, 0.1)),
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
            Section::Cover | Section::TearCover | Section::Reinforcement => true,
            Section::Hood | Section::LayeredHood { .. } => on_skin[id as usize],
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
    let footprint = if matches!(section, Section::Hood | Section::LayeredHood { .. }) {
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
    let pitch = if matches!(
        section,
        Section::LayeredHood {
            pitch_fit: true,
            ..
        }
    ) {
        centre_pitch(&ids, rest)
    } else {
        None
    };
    let mut support = Vec::with_capacity(ids.len());
    let mut entries = Vec::with_capacity(ids.len());
    let mut out = Vec::with_capacity(points.len());
    for (i, (&point, &normal)) in points.iter().zip(normals).enumerate() {
        let x = point.as_dvec3();
        let width = if let Some((centre, radius)) = footprint {
            let mut uv = (section.plane(x) - centre) / radius;
            // The leading edge has a closer row of supports around the
            // striker. Widen half as quickly towards that edge (150 mm at
            // its midpoint). A full rim width blends the lip into the next
            // fold. A centre width all the way out overstretches the return.
            // Keep the broad frame for the offset and the full taper at
            // the sides and unsupported rear corners of both pressings.
            if local_fit && uv.y < 0. {
                // Span one 160 mm support pitch at the layered centre lip,
                // limiting extrapolation over its short folded returns.
                uv.y *= match section {
                    Section::LayeredHood { lip_fit: true, .. } => 0.55,
                    _ => 0.5,
                };
            }
            let t = uv.length().min(1.);
            // 80 mm at the centre resolves a fold between adjacent rows
            // (~280 mm apart). The 220 mm rim spans a second row of nodes.
            let mut fit = DVec3::splat(0.08).lerp(width, t * t * (3. - 2. * t));
            if let Some((centre, gap)) = pitch {
                fit.y = support_width(fit.y, x.truncate() - centre, gap);
            }
            fit
        } else {
            width
        };
        let (width, spread) = if local_fit && matches!(section, Section::Cover) {
            cover_fit(x, width, spread)
        } else if matches!(section, Section::TearCover) {
            // The grille, ribs and return can sit 100–240 mm beyond
            // their supports. A tight affine fit extrapolates opposing
            // sides of an open crack. Regularize over one attachment
            // spacing with a smooth transition to the denser centre row.
            let grille = (1. - (x.x / 0.30).powi(2)).max(0.).powi(2);
            (
                width.lerp(DVec3::splat(0.17), grille),
                spread.lerp(DVec3::splat(0.16), grille),
            )
        } else {
            (width, spread)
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
                // Use the full half-width for orientation on the wrap.
                // A local frame there can twist the unsupported tray as
                // the hit side folds, stretching even its thickness edges.
                Section::Cover if local_fit => (d.x * d.x, 0.95_f64),
                // One rotating basis for all residual offsets, centred
                // on the grille. Independent quantised axes can shear
                // adjacent 2 mm returns even under a common motion of
                // the wrap. Position weights still vary at every point.
                Section::TearCover => (q.x * q.x, 0.65_f64),
                Section::Cover => (d.x * d.x, 0.65_f64),
                Section::Hood | Section::LayeredHood { .. } => (d.length_squared(), 0.20),
                Section::Reinforcement => (d.x * d.x, 0.18),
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
mod hood_fit;
#[cfg(test)]
pub(super) mod rebind;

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
        for section in [
            Section::Cover,
            Section::TearCover,
            Section::Reinforcement,
            Section::Radiator,
            Section::Hood,
            Section::LayeredHood {
                lip_fit: false,
                pitch_fit: false,
            },
            Section::LayeredHood {
                lip_fit: true,
                pitch_fit: false,
            },
            Section::LayeredHood {
                lip_fit: true,
                pitch_fit: true,
            },
        ] {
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
    fn cover_fit_reduces_return_extrapolation_without_splitting_edges() {
        let mut rest = vec![];
        for z in [0.32, 0.52, 0.72] {
            for x in [-0.8_f32, -0.65, -0.5, -0.25, 0., 0.25, 0.5, 0.65, 0.8] {
                rest.push(Vec3::new(x, -1.00 + 0.5 * x * x, z));
            }
        }
        let ids: Vec<_> = (0..rest.len() as u32).collect();
        let mut folded = rest.clone();
        for i in [18, 26] {
            folded[i].y += 0.12;
        }
        let pose = |v: &Vert, nodes: &[Vec3]| eval(&v.w, v.off, v.nrm, nodes);
        for i in [18, 26] {
            let tray = Vec3::new(rest[i].x, -0.45, 0.2);
            let points = [rest[i], rest[i], Vec3::new(0., -1., 0.25), tray];
            let normals = [Vec3::NEG_Y, Vec3::Y, Vec3::NEG_Y, Vec3::NEG_Z];
            let bind = |local| {
                bind_section(Section::Cover, &ids, &[], &rest, &points, &normals, local)
                    .unwrap()
                    .0
            };
            let old = bind(false);
            let new = bind(true);
            assert!(amplification(&new[3]) < amplification(&old[3]));
            assert!(pose(&new[0], &folded).0.y > points[0].y);
            // At the grille the front row must follow a local crush
            // more closely without pulling in the folded outer corners.
            let mut dent = rest.clone();
            dent[4].y += 0.10;
            assert!(pose(&new[2], &dent).0.y > pose(&old[2], &dent).0.y);
            assert!(pose(&new[2], &folded).0.distance(points[2]) < 0.001);
            assert_eq!(pose(&new[0], &folded).0, pose(&new[1], &folded).0);
            for ((v, p), n) in new.iter().zip(points).zip(normals) {
                let (x, dir) = pose(v, &rest);
                assert!(x.distance(p) < 1e-5);
                assert!(dir.distance(n) < 1e-5);
            }
        }
        let width = DVec3::splat(0.25);
        let spread = DVec3::new(0.05, 0.08, 0.11);
        let (w, s) = cover_fit(DVec3::new(0.8, -0.45, 0.2), width, spread);
        assert_eq!(w, width);
        assert!(s.cmpgt(spread).all());
    }

    #[test]
    fn torn_cover_shares_rotation_across_the_lip_without_rigidifying_the_wrap() {
        let mut rest = vec![];
        for z in [0.43, 0.72] {
            for x in [-0.9_f32, -0.6, -0.3, 0., 0.3, 0.6, 0.9] {
                rest.push(Vec3::new(x, -0.95 + 0.4 * x * x + 0.15 * (z - 0.43), z));
            }
        }
        let ids: Vec<_> = (0..rest.len() as u32).collect();
        let lip = rest[0] - Vec3::Z * 0.24;
        let points = [lip, lip + Vec3::X * 0.002, rest[6], rest[0]];
        let (v, _) = bind_section(
            Section::TearCover,
            &ids,
            &[],
            &rest,
            &points,
            &[Vec3::NEG_Y; 4],
            false,
        )
        .unwrap();
        // The frame is independent of the query position, even after
        // gradient quantisation. Only position weights follow the fold.
        let gradients = |x: &Vert| {
            x.w.iter()
                .filter(|e| e.2 != 0. || e.3 != 0.)
                .map(|e| (e.0, e.2, e.3))
                .collect::<Vec<_>>()
        };
        assert!(v.iter().all(|x| gradients(x) == gradients(&v[0])));
        let mut folded = rest.clone();
        for p in &mut folded {
            if p.x < -0.4 {
                p.y += 0.4;
                p.x += 0.2;
            }
        }
        let paint: Vec<_> = v
            .iter()
            .map(|x| eval(&x.w, x.off, x.nrm, &folded).0)
            .collect();
        assert!(paint[0].distance(paint[1]) <= 1.6 * points[0].distance(points[1]));
        assert!(paint[3].y - points[3].y > 0.3);
        assert!(paint[2].distance(points[2]) < 0.05);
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
        for section in [
            Section::Cover,
            Section::TearCover,
            Section::Reinforcement,
            Section::Radiator,
            Section::Hood,
            Section::LayeredHood {
                lip_fit: false,
                pitch_fit: false,
            },
            Section::LayeredHood {
                lip_fit: true,
                pitch_fit: false,
            },
            Section::LayeredHood {
                lip_fit: true,
                pitch_fit: true,
            },
        ] {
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
