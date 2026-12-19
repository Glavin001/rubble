//! The drawing's options a car's hints set for [`super::bind`], and the bumper rebinding they
//! choose (split from `bind.rs`, which is at its size limit).

use glam::Vec3;

use super::coarse::{CoarseCar, PartClass};
use super::bind::MeshInfo;

/// The drawing's options a car's hints may set (`classify::Hints`): off by default.
#[derive(Clone, Copy, Debug, Default)]
pub struct DrawOpts {
    /// `Hints::bind_nearest`.
    pub bind_nearest: Option<f64>,
    /// `Hints::screen_sheet`.
    pub screen_sheet: bool,
    /// Bind the stock front cover and the radiator support on their own sections.
    pub front_fascia: bool,
    /// Draw the projecting tips of a kit bumper beam with convex position weights.
    pub convex_reinforcement: bool,
    /// `Hints::reach_surface` (or `FE_BIND_REACH_SURFACE=1`).
    pub reach_surface: bool,
}

impl DrawOpts {
    pub fn of(h: &super::classify::Hints) -> DrawOpts {
        DrawOpts {
            bind_nearest: h.bind_nearest,
            screen_sheet: h.screen_sheet,
            convex_reinforcement: false,
            front_fascia: false,
            reach_surface: h.reach_surface || std::env::var("FE_BIND_REACH_SURFACE").as_deref() == Ok("1"),
        }
    }
}

/// Least-squares change of position across the housing and up it. The
/// short depth direction can invert when an impact buckles the rear of
/// the housing. Fit only the two broad axes. Every layer then turns its
/// small rest offsets together, while each vertex retains its own convex
/// position weights (and so still bends and compresses with the housing).
fn housing_gradients(pos: &[glam::DVec3], outward: Vec3) -> Result<Vec<glam::DVec2>, String> {
    use glam::{DMat2, DVec2, DVec3};
    let centre = pos.iter().sum::<DVec3>() / pos.len() as f64;
    let across = DVec3::Z.cross(outward.as_dvec3()).normalize();
    let uv: Vec<_> = pos.iter().map(|p| {
        let d = *p - centre;
        DVec2::new(across.dot(d), d.z)
    }).collect();
    let mut covariance = DMat2::ZERO;
    for &d in &uv {
        covariance += DMat2::from_cols(d * d.x, d * d.y);
    }
    if !covariance.is_finite() || covariance.determinant() <= 0.0 {
        return Err("lamp housing needs two independent in-plane directions".into());
    }
    let inv = covariance.inverse();
    Ok(uv.iter().map(|&d| inv * d).collect())
}

/// The kit's wraparound light faces diagonally out and forward. Use that
/// direction for the *frame* everywhere, preserving each actual shading
/// normal in the frame. Choosing the nearest collision triangle's tangent
/// can send two sides of a 6 mm strip in different directions in a fold.
/// Position weights remain local and convex over the complete housing.
pub(super) fn housing_field(
    ids: &[u32],
    rest: &[Vec3],
    vp: &[Vec3],
    vn: &[Vec3],
    surface_only: bool,
) -> Result<(Vec<crate::flexskin::Vert>, f64), String> {
    let shared = std::env::var("FE_LAMP_FRAME").as_deref() == Ok("1");
    housing_field_with(ids, rest, vp, vn, surface_only, shared)
}

fn housing_field_with(
    ids: &[u32],
    rest: &[Vec3],
    vp: &[Vec3],
    vn: &[Vec3],
    surface_only: bool,
    shared: bool,
) -> Result<(Vec<crate::flexskin::Vert>, f64), String> {
    use crate::flexskin;
    let pts: Vec<_> = ids.iter().map(|&i| rest[i as usize]).collect();
    let pos: Vec<_> = pts.iter().map(|p| p.as_dvec3()).collect();
    let side = pts.iter().map(|p| p.x).sum::<f32>().signum();
    let outward = Vec3::new(side, -1., 0.); // JBeam coordinates
    // The slim bezel crosses a ridge of the nodes' hull. Blend the two
    // supports over a wider region there. The packed local offset still
    // reproduces the exact rest shape. See kit_bumper's stretch guard.
    // With the rear constraints on the housing surface, the same change
    // in position can switch support across the thin section. Double the
    // regularisation length (epsilon scales as its square) to smooth the
    // transition across the two walls without rigidifying the lens.
    let eps = if surface_only { 0.04 } else { 0.01 };
    if shared {
        let gradients = housing_gradients(&pos, outward)?;
        let mut verts = Vec::with_capacity(vp.len());
        for (k, &x) in vp.iter().enumerate() {
            let (a, _) = super::bind::regularized_lme(ids, &pos, x.as_dvec3(), eps);
            let acc: Vec<_> = ids.iter().zip(&gradients).map(|(&id, g)| {
                let w = a.iter().find(|e| e.0 == id).map_or(0., |e| e.1);
                (id, w, g.x, g.y)
            }).collect();
            let v = super::bind::pack(&acc, rest, x, vn[k])
                .ok_or_else(|| format!("lamp vertex {k}: degenerate shared housing frame"))?;
            verts.push(v);
        }
        return Ok((verts, 1.));
    }
    let (frames, scale) = flexskin::bind(ids, &pts, vp, &vec![outward; vp.len()])?;
    let mut verts = Vec::with_capacity(vp.len());
    for (k, frame) in frames.iter().enumerate() {
        let (a, _) = super::bind::regularized_lme(ids, &pos, vp[k].as_dvec3(), eps);
        let v = super::bind::mix(&a, &[(frame, 1.)], rest, vp[k], vn[k])
            .ok_or_else(|| format!("lamp vertex {k}: degenerate housing frame"))?;
        verts.push(v);
    }
    Ok((verts, scale))
}

/// The median over a mesh's vertices of its third-nearest node among `ids` (m).
fn near3_median(ids: &[u32], rest: &[Vec3], vp: &[Vec3]) -> f64 {
    if ids.len() < 3 || vp.is_empty() {
        return f64::MAX;
    }
    let mut m: Vec<f64> = vp
        .iter()
        .step_by((vp.len() / 400).max(1))
        .map(|x| {
            let mut d: Vec<f32> = ids.iter().map(|&i| rest[i as usize].distance(*x)).collect();
            d.select_nth_unstable_by(2, f32::total_cmp);
            d[2] as f64
        })
        .collect();
    m.sort_by(f64::total_cmp);
    m[m.len() / 2]
}

/// FE_BIND_NEAREST=share, or a car's `Hints::bind_nearest` (off by default; a kit car's hints set it): a body piece drawn bending with its nodes
/// (not paint, glass or one frame) whose nodes are far from it (a radiator support's lower cross
/// member 0.36 to 0.52 m from the body's nearest three) is drawn on a bumper group's nodes
/// instead when those are nearer than `share` of the body's (median third-nearest node): an
/// affine field fitted over far nodes extrapolates a crushed front past the wall.
pub(super) fn nearest_bumper<'a>(cc: &'a CoarseCar, part: &'a str, mi: &MeshInfo, rest: &[Vec3], vp: &[Vec3], hinted: Option<f64>) -> &'a str {
    let Some(share) = std::env::var("FE_BIND_NEAREST").ok().and_then(|v| v.parse::<f64>().ok()).or(hinted) else {
        return part;
    };
    let class_of = |p: &str| cc.parts.iter().find(|x| x.name == p).map(|x| x.class);
    // The reinforcement's steel mounting brackets share the rail ends'
    // deformation field. A nearer plastic cover can release independently.
    if mi.rigid || mi.is_glass() || mi.look == "paint" || mi.name.starts_with("bumper_beam_") || class_of(part) != Some(PartClass::Body) {
        return part;
    }
    let ids = |p: &str| (0..cc.nodes.len() as u32).filter(|&i| cc.nodes[i as usize].part == p).collect::<Vec<u32>>();
    let own = near3_median(&ids(part), rest, vp);
    let best = cc
        .parts
        .iter()
        .filter(|p| p.class == PartClass::Bumper)
        .map(|p| (near3_median(&ids(&p.name), rest, vp), p.name.as_str()))
        .min_by(|a, b| a.0.total_cmp(&b.0));
    match best {
        Some((d, p)) if d < share * own => {
            eprintln!("bind: {} drawn on {p} (near3 {d:.2} m against the body's {own:.2})", mi.name);
            p
        }
        _ => part,
    }
}

/// The distance (m) from `x` to the nearest of a part's outer skin triangles (`f64::MAX` with
/// none): how far a painted vertex is from the collision surface its sheet is fitted over.
pub(super) fn skin_distance(tris: &[[usize; 3]], rest: &[Vec3], x: Vec3) -> f64 {
    tris.iter()
        .map(|t| {
            let (q, _, _) = engine_softbody::explicit_skin::closest_on_triangle(x, rest[t[0]], rest[t[1]], rest[t[2]]);
            q.distance(x) as f64
        })
        .fold(f64::MAX, f64::min)
}

/// Where the surface reach starts beyond the part's nodes and the band it blends over (m). A
/// panel's own bulge off its skin is a few centimetres (a door's, within its skin triangles), so
/// the start sits above it. Measured on the mid-size twin (drawing only, physics files byte for
/// byte): the fender's front tip, 13 cm ahead of the body's last node and drawn from one skin
/// triangle over the wheel arch, went 102 mm into the barrier at 60 ms in the 80 km/h offset with
/// no surface reach, 94 at the sheet's own reach (10 cm, full at 25), 69 at this one; the 80 km/h
/// wall 108, 103, 82. `FE_BIND_REACH_SURFACE_M=start,band` overrides (measuring).
pub const SURFACE_REACH_M: f64 = 0.05;
pub const SURFACE_REACH_BAND: f64 = 0.10;

pub(super) fn surface_reach() -> (f64, f64) {
    std::env::var("FE_BIND_REACH_SURFACE_M")
        .ok()
        .and_then(|v| v.split_once(',').and_then(|(a, b)| Some((a.parse().ok()?, b.parse().ok()?))))
        .unwrap_or((SURFACE_REACH_M, SURFACE_REACH_BAND))
}

/// The grille and its louvres are trim carried by the bumper cover. Their
/// visual-only meshes have no group of their own in the structural summary.
pub(super) fn grille_carrier(name: &str) -> Option<&str> {
    let cover = name.strip_suffix("_grille").or_else(|| name.strip_suffix("_grille_louvres"))?;
    cover.starts_with("bumper_cover_").then_some(cover)
}

/// A cover bound by a volume fit and its insert must use the same field. The
/// regular sheet fit may succeed on the smaller insert and fail on the cover,
/// opening a seam between meshes on the same part. Reuse the cover's radii
/// only if the insert has a well-posed fit within the cover's amplification.
pub(super) fn insert_field(
    name: &str,
    part: &str,
    reports: &[super::bind::MeshReport],
    ids: &[u32],
    rest: &[Vec3],
    vp: &[Vec3],
    vn: &[Vec3],
) -> Option<(Vec<crate::flexskin::Vert>, f64)> {
    use crate::flexskin::{self, Pool};
    let cover = grille_carrier(name)?;
    let fit = reports.iter().find(|m| m.mesh == cover && m.part == part && m.method == super::bind::Method::Volume)?;
    let pos: Vec<_> = ids.iter().map(|&i| rest[i as usize].as_dvec3()).collect();
    let field = Pool::new(ids.to_vec(), pos.clone(), fit.scale);
    let frame = Pool::new(ids.to_vec(), pos, fit.scale * flexskin::FRAME_SCALE);
    let mut verts = Vec::with_capacity(vp.len());
    for (p, n) in vp.iter().zip(vn) {
        let v = flexskin::bind_vertex(&field, &frame, p.as_dvec3(), n.as_dvec3())?;
        if flexskin::amplification(&v) > fit.amp_max {
            return None;
        }
        verts.push(v);
    }
    Some((verts, fit.scale))
}

#[test]
fn housing_offsets_and_normals_follow_a_detached_light_on_either_side() {
    use glam::Quat;
    let turn = Quat::from_rotation_x(0.4) * Quat::from_rotation_y(1.3);
    let moved = |p: Vec3| turn * p + Vec3::new(2., -4., 1.);
    for side in [-1., 1.] {
        let point = |x: f32, y, z| Vec3::new(side * x, y, z);
        let rest = [
            point(0.45, -0.8, 0.6), point(0.75, -0.6, 0.6),
            point(0.45, -0.8, 0.8), point(0.75, -0.6, 0.8),
            point(0.40, -0.5, 0.7), point(0.70, -0.3, 0.7),
        ];
        let tip = point(0.33, -0.79, 0.77);
        let normal = Vec3::Z;
        for surface_only in [false, true] {
            let (v, _) = housing_field(&[0, 1, 2, 3, 4, 5], &rest, &[tip], &[normal], surface_only).unwrap();
            let t = &v[0];
            assert_eq!(crate::flexskin::amplification(t), 1.);
            let (p, n) = crate::flexskin::eval(&t.w, t.off, t.nrm, &rest.map(moved));
            assert!(p.distance(moved(tip)) < 1e-5);
            assert!(n.distance(turn * normal) < 1e-5);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flexskin::{amplification, eval};

    #[test]
    fn lamp_offsets_turn_together_when_the_back_wall_buckles() {
        for side in [-1., 1.] {
            let origin = Vec3::new(side * 0.6, -1., 0.8);
            let n = Vec3::new(side, -1., 0.).normalize();
            let t = Vec3::Z.cross(n);
            let point = |u: f32, v: f32, w: f32| origin + t * u + Vec3::Z * v + n * w;
            let mut nodes = vec![];
            for u in [-0.25, 0., 0.25] {
                for v in [-0.07, 0.07] {
                    nodes.extend([point(u, v, 0.), point(u, v, -0.04)]);
                }
            }
            let ids: Vec<_> = (0..nodes.len() as u32).collect();
            let pos = [point(-0.003, 0., 0.05), point(0.003, 0., 0.05)];
            let (verts, _) = housing_field_with(&ids, &nodes, &pos, &[n, n], true, true).unwrap();
            let at = |i: usize, p: &[Vec3]| {
                let v = &verts[i];
                eval(&v.w, v.off, v.nrm, p).0
            };
            for i in 0..2 {
                assert_eq!(amplification(&verts[i]), 1.);
                assert!(at(i, &nodes).distance(pos[i]) < 1e-6);
            }
            let turn = glam::Quat::from_rotation_y(1.1);
            let moved: Vec<_> = nodes.iter().map(|p| turn * *p + Vec3::X).collect();
            assert!(at(0, &moved).distance(turn * pos[0] + Vec3::X) < 1e-6);
            nodes[5] += n * 0.07;
            nodes[7] += n * 0.07;
            // The middle of the housing moves with the buckled nodes. A
            // shared basis prevents a frame flip through the narrow strip.
            assert!(at(0, &nodes).distance(pos[0]) > 1e-4);
            assert!(at(0, &nodes).distance(at(1, &nodes)) < 0.0061);
        }
    }
}
