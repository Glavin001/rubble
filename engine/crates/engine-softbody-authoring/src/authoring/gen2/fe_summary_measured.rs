//! Rules on the back-end route that are measured and not adopted (off unless their switch
//! is set): the floor members carried on, the tunnel's saddles, the roof's cross members as
//! closed cells (`docs/generated-vehicles-lessons.md` §30.11).

use super::{area, box_tube, Part, RHO_STEEL};
use glam::DVec3;

/// The floor members run on to the heel kick (§30.11). A design's floor longitudinal ends
/// under the front seat; behind it the floor between a sill and the tunnel is one span with
/// no node, and the reduced car's floor at the rear footwell was a sill node, the tunnel's
/// foot and the other sill: three hinges in a shallow V, which the side pole's push snapped
/// 0.2 m downward (the converted cars' floors, with a member's nodes between sill and
/// tunnel the cabin's whole length, rose 0.08 to 0.13 m). Each member is carried on at its
/// own section, gauge and grade to the heel kick's front wall, as part of its own sheet.
/// `GEN_FE_FLOOR=1` turns it on (measured first).
pub(super) fn floor_members_on(parts: &mut [Part]) {
    if !std::env::var("GEN_FE_FLOOR").is_ok_and(|v| v == "1" || v == "2" || v == "4") {
        return;
    }
    let ext = |p: &Part| p.v.iter().fold((DVec3::splat(f64::MAX), DVec3::splat(f64::MIN)), |(lo, hi), x| (lo.min(*x), hi.max(*x)));
    let Some(end) = parts.iter().find(|p| p.name == "heel_kick").map(|p| ext(p).1.z) else { return };
    for p in parts.iter_mut().filter(|p| p.name.starts_with("floor_longitudinal")) {
        let ((lo, hi), Some(gauge)) = (ext(p), p.thickness) else { continue };
        if lo.z <= end + 0.05 {
            continue;
        }
        let (x, y) = (0.5 * (lo.x + hi.x), 0.5 * (lo.y + hi.y));
        let (v, t) = box_tube(DVec3::new(x, y, lo.z + 0.02), DVec3::new(x, y, end), DVec3::X, hi.x - lo.x, hi.y - lo.y);
        let o = p.v.len() as u32;
        p.mass += area(&v, &t) * gauge * RHO_STEEL;
        p.v.extend(v);
        p.t.extend(t.into_iter().map(|t| t.map(|i| i + o)));
    }
}

/// A seat cross member's saddle over the tunnel (§30.11, `GEN_FE_FLOOR=2`, measured): at each
/// cross member's row a member of its section, gauge and grade from one floor member up the
/// tunnel's wall, over its top and down to the other, so the push of one side's cross member
/// enters the tunnel at its top and not at its foot.
pub(super) fn tunnel_saddles(parts: &[Part]) -> Vec<Part> {
    if !std::env::var("GEN_FE_FLOOR").is_ok_and(|v| v == "2" || v == "3" || v == "4") {
        return Vec::new();
    }
    let ext = |p: &Part| p.v.iter().fold((DVec3::splat(f64::MAX), DVec3::splat(f64::MIN)), |(lo, hi), x| (lo.min(*x), hi.max(*x)));
    let Some((tlo, thi)) = parts.iter().find(|p| p.name == "tunnel").map(ext) else { return Vec::new() };
    let Some(reach) = parts.iter().filter(|p| p.name.starts_with("floor_longitudinal")).map(|p| { let (lo, hi) = ext(p); (0.5 * (lo.x + hi.x)).abs() }).reduce(f64::max) else { return Vec::new() };
    let mut rows: Vec<(f64, &Part)> = Vec::new();
    for p in parts.iter().filter(|p| p.name.starts_with("seat_crossmember")) {
        let (lo, hi) = ext(p);
        let z = 0.5 * (lo.z + hi.z);
        if z > tlo.z && z < thi.z && !rows.iter().any(|r| (r.0 - z).abs() < 0.05) {
            rows.push((z, p));
        }
    }
    let mut out = Vec::new();
    for (k, (z, cm)) in rows.into_iter().enumerate() {
        let ((lo, hi), Some(gauge)) = (ext(cm), cm.thickness) else { continue };
        let (wide, deep) = (hi.z - lo.z, hi.y - lo.y);
        let (foot, top, half) = (0.5 * (lo.y + hi.y), thi.y - 0.5 * deep, 0.5 * (thi.x - tlo.x));
        let mut pts = vec![DVec3::new(-reach, foot, z), DVec3::new(-half, top, z), DVec3::new(half, top, z), DVec3::new(reach, foot, z)];
        // (`4`: its outer ends rise to the sills' tops as well: a cross member's end is as tall
        // as the wall it meets)
        if std::env::var("GEN_FE_FLOOR").is_ok_and(|v| v == "4") {
            let sill = |n: &str| parts.iter().find(|p| p.name == n).map(ext);
            if let (Some((rlo, rhi)), Some((llo, lhi))) = (sill("sill_r"), sill("sill_l")) {
                pts.insert(0, DVec3::new(rhi.x, rhi.y - 0.5 * deep, z));
                pts.push(DVec3::new(llo.x, lhi.y - 0.5 * deep, z));
                let _ = rlo;
            }
        }
        let (mut v, mut t) = (Vec::new(), Vec::new());
        for w in pts.windows(2) {
            let (sv, st) = box_tube(w[0], w[1], DVec3::Z, wide, deep);
            let o = v.len() as u32;
            v.extend(sv);
            t.extend(st.into_iter().map(|t| t.map(|i| i + o)));
        }
        out.push(Part { name: format!("tunnel_saddle_{k}"), kind: "shell", material: cm.material.clone(), thickness: Some(gauge), mass: area(&v, &t) * gauge * RHO_STEEL, added: 0.0, v, t });
    }
    out
}

/// A roof cross member's section (along the car, deep; m): a header or a bow as a closed cell.
const ROOF_CROSS: (f64, f64) = (0.08, 0.04);

/// The roof's cross members as closed cells from rail to rail (§30.11, `GEN_FE_ROOF=1`,
/// measured). A design's headers and bow are patches of the roof's own sheet, 0.67 to 0.86 m
/// wide where the roof is 1.3: the reduced roof carried 32 to 42 kN across the car where the
/// converted cars' carry 49 to 137, and the roof's rise in the side pole follows that
/// strength car by car (the weakest reference roof rises most). At each such part's own
/// station a box under the roof's skin from one side's rail to the other's, following the
/// roof's crown, at the part's gauge and grade.
pub(super) fn roof_cross_members(parts: &[Part]) -> Vec<Part> {
    if !std::env::var("GEN_FE_ROOF").is_ok_and(|v| v == "1") {
        return Vec::new();
    }
    let ext = |p: &Part| p.v.iter().fold((DVec3::splat(f64::MAX), DVec3::splat(f64::MIN)), |(lo, hi), x| (lo.min(*x), hi.max(*x)));
    let Some(roof) = parts.iter().find(|p| p.name == "roof_panel") else { return Vec::new() };
    let (wide, deep) = ROOF_CROSS;
    let mut out = Vec::new();
    for name in ["windscreen_header", "roof_bow", "rear_header"] {
        let Some(m) = parts.iter().find(|p| p.name == name) else { continue };
        let ((lo, hi), Some(gauge)) = (ext(m), m.thickness) else { continue };
        let z = 0.5 * (lo.z + hi.z);
        // the roof's skin at this station: its highest point in each of nine strips across
        let near: Vec<DVec3> = roof.v.iter().filter(|v| (v.z - z).abs() < 0.5 * wide).copied().collect();
        let Some(half) = near.iter().map(|v| v.x.abs()).reduce(f64::max) else { continue };
        let pts: Vec<DVec3> = (0..9)
            .filter_map(|k| {
                let x = half * (k as f64 / 4.0 - 1.0);
                let y = near.iter().filter(|v| (v.x - x).abs() < half / 8.0 + 0.02).map(|v| v.y).reduce(f64::max)?;
                Some(DVec3::new(x, y - 0.5 * deep - 0.004, z))
            })
            .collect();
        let (mut v, mut t) = (Vec::new(), Vec::new());
        for w in pts.windows(2) {
            let (sv, st) = box_tube(w[0], w[1], DVec3::Z, wide, deep);
            let o = v.len() as u32;
            v.extend(sv);
            t.extend(st.into_iter().map(|t| t.map(|i| i + o)));
        }
        out.push(Part { name: format!("{name}_cell"), kind: "shell", material: m.material.clone(), thickness: Some(gauge), mass: area(&v, &t) * gauge * RHO_STEEL, added: 0.0, v, t });
    }
    out
}

