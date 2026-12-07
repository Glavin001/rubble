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
    /// `Hints::reach_surface` (or `FE_BIND_REACH_SURFACE=1`).
    pub reach_surface: bool,
}

impl DrawOpts {
    pub fn of(h: &super::classify::Hints) -> DrawOpts {
        DrawOpts {
            bind_nearest: h.bind_nearest,
            screen_sheet: h.screen_sheet,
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
    if mi.rigid || mi.is_glass() || mi.look == "paint" || class_of(part) != Some(PartClass::Body) {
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
