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
    /// Extrapolating the last support in a fold amplifies its motion. Carry
    /// a projecting lamp tip on the whole housing (including its back), not
    /// just the outer sheet. Give its bezel, projector and lens the same
    /// convex field. A light still sharing a bumper has no such housing.
    pub(super) fn bounded_tip(&self, mesh: &str, part: &str, method: super::bind::Method) -> Option<&'static str> {
        use super::bind::Method;
        if self.convex_reinforcement && mesh.starts_with("bumper_beam_") && part.starts_with("bumper_beam_") && method == Method::Volume {
            return Some("reinforcement");
        }
        if self.front_fascia && part.starts_with("headlamp_") && mesh.starts_with(part) && matches!(method, Method::Sheet | Method::Volume) {
            return Some("lamp housing");
        }
        None
    }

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
