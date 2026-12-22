//! The back-end route's cabin rules (`docs/generated-vehicles-lessons.md` §30.11, §30.12).
//! Adopted, each with a switch that takes it out to measure it (`=0`): the floor members
//! carried on to the heel kick (`GEN_FE_FLOOR`), the rocker's outer (`GEN_FE_ROCKER`), the
//! pillars' feet (`GEN_FE_FEET`), the A-pillar's reinforcement (`GEN_FE_APILLAR`); with the
//! B-pillar's (`GEN_FE_PILLARS`, in the parent) they scored 95 of 95 on the realism card.
//! The hood's corner hold with its hinge reinforcement and ribs (§30.13: `GEN_FE_HOOD_ARM=1`,
//! `GEN_FE_COWL=2`, `GEN_FE_HOOD_RIBS=4,0`; 94 of 95) was the default for a day and is a
//! switch again: the owner judged its hood's rear edge flicking up worse than the previous
//! fold, and the previous car is 95 of 95.
//! Measured and not adopted (off unless set): the tunnel's saddles (`GEN_FE_FLOOR=2..4`), the
//! roof's cross members as closed cells (`GEN_FE_ROOF=1`), the cowl side as a post from the
//! sill (`GEN_FE_COWL=1`, its foot's length `GEN_FE_COWL_FOOT`, standing on the sill `=3`),
//! the lock pillar (`GEN_FE_LOCK=1`).

use super::{area, box_tube, Part, RHO_STEEL};
use glam::DVec3;

/// The floor members run on to the heel kick (§30.11). A design's floor longitudinal ends
/// under the front seat; behind it the floor between a sill and the tunnel is one span with
/// no node, and the reduced car's floor at the rear footwell was a sill node, the tunnel's
/// foot and the other sill: three hinges in a shallow V, which the side pole's push snapped
/// 0.2 m downward (the converted cars' floors, with a member's nodes between sill and
/// tunnel the cabin's whole length, rose 0.08 to 0.13 m). Each member is carried on at its
/// own section, gauge and grade to the heel kick's front wall, as part of its own sheet.
/// `GEN_FE_FLOOR=0` leaves it out.
pub(super) fn floor_members_on(parts: &mut [Part]) {
    if !std::env::var("GEN_FE_FLOOR").map_or(true, |v| v == "1" || v == "2" || v == "4") {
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


/// A pillar's foot runs down over the sill to its bottom (§30.12; `GEN_FE_FEET=0` leaves it out).
/// A design's hinge pillar and B-pillar stand on the sill's top face; the cut between a
/// pillar's lowest node and the sill's node met no steel, and the reduced car's hinge pillar
/// hung on its sill by a beam of 0.1 kN (its B-pillar's lower node by 3 kN): under the door's
/// pull in the side pole both pillars leaned toward each other above the sill.
pub(super) fn feet() -> bool {
    !std::env::var("GEN_FE_FEET").is_ok_and(|v| v == "0")
}

/// The hinge pillars' feet ([`feet`]): each pillar's own box carried down to its sill's bottom.
pub(super) fn hinge_pillar_feet(parts: &mut [Part]) {
    if !feet() {
        return;
    }
    let ext = |p: &Part| p.v.iter().fold((DVec3::splat(f64::MAX), DVec3::splat(f64::MIN)), |(lo, hi), x| (lo.min(*x), hi.max(*x)));
    for s in ["l", "r"] {
        let Some(bottom) = parts.iter().find(|p| p.name == format!("sill_{s}")).map(|p| ext(p).0.y) else { continue };
        let Some(hp) = parts.iter_mut().find(|p| p.name == format!("hinge_pillar_{s}")) else { continue };
        let ((lo, hi), Some(gauge)) = (ext(hp), hp.thickness) else { continue };
        if lo.y <= bottom + 0.01 {
            continue;
        }
        let (x, z) = (0.5 * (lo.x + hi.x), 0.5 * (lo.z + hi.z));
        let (v, t) = box_tube(DVec3::new(x, lo.y + 0.03, z), DVec3::new(x, bottom, z), DVec3::X, hi.x - lo.x, hi.z - lo.z);
        let o = hp.v.len() as u32;
        hp.mass += area(&v, &t) * gauge * RHO_STEEL;
        hp.v.extend(v);
        hp.t.extend(t.into_iter().map(|t| t.map(|i| i + o)));
    }
}

/// An A-pillar reinforcement's section (across the car, along it; m).
const A_PILLAR: (f64, f64) = (0.05, 0.08);

/// The A-pillar's reinforcement (§30.12; `GEN_FE_APILLAR=0` leaves it out). A real door ring is
/// one closed section round the opening: the hinge pillar runs on as the A-pillar into the
/// roof rail, with a reinforcement inside it. A design's A-pillar is the strip of the body's
/// shell beside the windscreen, 5 cm above the hinge pillar and 0.1 to 0.2 m inboard of the
/// door's upper hinge: the reduced car's upper hinge node was held along the car by 16 to
/// 41 kN (the converted cars': 51 to 234, by members up the A-pillar and forward along the
/// upper rail), and in the side pole it went 0.07 to 0.08 m rearward on its sill. A box at the
/// A-pillar's gauge and grade from inside the hinge pillar's top, onto the strip's own line
/// and up it to the roof rail.
pub(super) fn a_pillar_reinforcement(parts: &[Part]) -> Vec<Part> {
    if std::env::var("GEN_FE_APILLAR").is_ok_and(|v| v == "0") {
        return Vec::new();
    }
    let ext = |p: &Part| p.v.iter().fold((DVec3::splat(f64::MAX), DVec3::splat(f64::MIN)), |(lo, hi), x| (lo.min(*x), hi.max(*x)));
    let mut out = Vec::new();
    for s in ["l", "r"] {
        let Some(ap) = parts.iter().find(|p| p.name == format!("a_pillar_{s}")) else { continue };
        let Some(hp) = parts.iter().find(|p| p.name == format!("hinge_pillar_{s}")) else { continue };
        let ((alo, ahi), (hlo, hhi)) = (ext(ap), ext(hp));
        // the strip's own line: the middle of its steel near its foot and near its top
        let slab = |lo: f64, hi: f64| {
            let e: Vec<DVec3> = ap.v.iter().filter(|v| v.y >= lo && v.y <= hi && v.x.abs() > 0.45).copied().collect();
            (!e.is_empty()).then(|| e.iter().sum::<DVec3>() / e.len() as f64)
        };
        let (Some(low), Some(high)) = (slab(alo.y + 0.04, alo.y + 0.12), slab(ahi.y - 0.14, ahi.y - 0.06)) else { continue };
        let root = DVec3::new(0.5 * (hlo.x + hhi.x), hhi.y - 0.10, 0.5 * (hlo.z + hhi.z));
        let gauge = ap.thickness.unwrap_or(1.6e-3);
        for (k, (p, q)) in [(root, low), (low, high)].into_iter().enumerate() {
            let (v, t) = box_tube(p, q, DVec3::X, A_PILLAR.0, A_PILLAR.1);
            out.push(Part { name: format!("a_pillar_reinforcement_{k}_{s}"), kind: "shell", material: ap.material.clone(), thickness: Some(gauge), mass: area(&v, &t) * gauge * RHO_STEEL, added: 0.0, v, t });
        }
    }
    out
}

/// The cowl side's length along the car in front of its hinge pillar (m): the room to the
/// wheel house.
const COWL_SIDE: f64 = 0.08;

/// The cowl side (§30.12, `GEN_FE_COWL=1`, measured). A real hinge pillar is 0.2 to 0.3 m
/// along the car at its foot: it runs forward as the cowl's side to the wheel house, and the
/// upper rail and the sill's front end land on it. A design's is a box 9 cm along the car
/// standing at the sill's end, and in the side pole it sheared 0.06 to 0.07 m rearward over
/// the sill under the door's pull (its nodes held along the car by 15 to 48 kN; the converted
/// cars' by 32 to 233). A second cell of the pillar's own width, gauge and grade [`COWL_SIDE`] forward
/// of its front wall, from the sill's bottom to the pillar's top.
pub(super) fn cowl_sides(parts: &[Part]) -> Vec<Part> {
    // `GEN_FE_COWL=2` (with the hood's corner hold, §30.13): its top 0.20 m alone, the hood
    // hinge's reinforcement, which gives the hinge a body node at the hood's own height. `GEN_FE_COWL=1` writes the whole post (it
    // takes the sill's node under the front door in the reduction: two side pole rows out),
    // unset or `=0` none.
    let mode = std::env::var("GEN_FE_COWL").unwrap_or("0".into());
    if mode != "1" && mode != "2" && mode != "3" {
        return Vec::new();
    }
    let ext = |p: &Part| p.v.iter().fold((DVec3::splat(f64::MAX), DVec3::splat(f64::MIN)), |(lo, hi), x| (lo.min(*x), hi.max(*x)));
    let mut out = Vec::new();
    for s in ["l", "r"] {
        // (`=3`, measured: the post standing on the sill's top face, not carried to its bottom)
        let Some(bottom) = parts.iter().find(|p| p.name == format!("sill_{s}")).map(|p| if mode == "3" { ext(p).1.y } else { ext(p).0.y }) else { continue };
        let Some(hp) = parts.iter().find(|p| p.name == format!("hinge_pillar_{s}")) else { continue };
        let ((lo, hi), Some(gauge)) = (ext(hp), hp.thickness) else { continue };
        // (`GEN_FE_COWL_FOOT=m`, measured: the pillar and its cowl side that long along the car together)
        let side = std::env::var("GEN_FE_COWL_FOOT").ok().and_then(|v| v.parse::<f64>().ok()).map_or(COWL_SIDE, |f| (f - (hi.z - lo.z)).max(0.02));
        let (x, z) = (0.5 * (lo.x + hi.x), hi.z + 0.5 * side);
        let (v, t) = box_tube(DVec3::new(x, hi.y, z), DVec3::new(x, if mode == "2" { hi.y - 0.20 } else if mode == "3" { bottom } else { bottom.min(lo.y) }, z), DVec3::X, hi.x - lo.x, side);
        out.push(Part { name: format!("cowl_side_{s}"), kind: "shell", material: hp.material.clone(), thickness: Some(gauge), mass: area(&v, &t) * gauge * RHO_STEEL, added: 0.0, v, t });
    }
    out
}

/// A lock pillar's section (along the car, across it; m): the B-pillar's reinforcement's
/// across the car, 10 cm along it (the room between the door's rear edge and the wheel arch).
const LOCK_PILLAR: (f64, f64) = (0.10, 0.06);

/// The lock pillar (§30.13, `GEN_FE_LOCK=1`, measured). A real C-pillar runs on below the
/// belt as the rear door's lock pillar, down the door's rear edge and forward over the wheel
/// arch to the sill's rear end. A design's C-pillar ends at the belt: below it the body's
/// side behind the rear door is its skin alone, and the reduced car carries 3 kN along the
/// car there at 0.4 of its height where the converted cars carry 82 to 233. A box at the
/// C-pillar's gauge and grade from the front of the C-pillar's lower edge to the sill's rear
/// end.
pub(super) fn lock_pillars(parts: &[Part]) -> Vec<Part> {
    if !std::env::var("GEN_FE_LOCK").is_ok_and(|v| v == "1") {
        return Vec::new();
    }
    let ext = |p: &Part| p.v.iter().fold((DVec3::splat(f64::MAX), DVec3::splat(f64::MIN)), |(lo, hi), x| (lo.min(*x), hi.max(*x)));
    let (along, across) = LOCK_PILLAR;
    let mut out = Vec::new();
    for s in ["l", "r"] {
        let Some((slo, shi)) = parts.iter().find(|p| p.name == format!("sill_{s}")).map(ext) else { continue };
        let Some(cp) = parts.iter().find(|p| p.name == format!("c_pillar_{s}")) else { continue };
        let ((lo, _), Some(gauge)) = (ext(cp), cp.thickness) else { continue };
        // the C-pillar's lower edge: its front end (the rear door's rear edge at the belt)
        let low: Vec<DVec3> = cp.v.iter().filter(|v| v.y < lo.y + 0.06).copied().collect();
        let Some(front) = low.iter().map(|v| v.z).reduce(f64::max) else { continue };
        let x_top = low.iter().filter(|v| v.z > front - 0.10).map(|v| v.x).sum::<f64>() / low.iter().filter(|v| v.z > front - 0.10).count() as f64;
        let top = DVec3::new(x_top, lo.y + 0.03, front + 0.5 * along);
        let foot = DVec3::new(0.5 * (slo.x + shi.x), slo.y, slo.z + 0.5 * along);
        let (v, t) = box_tube(top, foot, DVec3::X, across, along);
        out.push(Part { name: format!("lock_pillar_{s}"), kind: "shell", material: cp.material.clone(), thickness: Some(gauge), mass: area(&v, &t) * gauge * RHO_STEEL, added: 0.0, v, t });
    }
    out
}

/// The rocker's lower cell: how far it hangs under the sill's box and how far it laps up it (m).
const ROCKER: (f64, f64) = (0.04, 0.02);

/// The rocker's outer (§30.12; `GEN_FE_ROCKER=0` leaves it out). A real rocker is one closed
/// section from the floor's edge out to the body's side skin, and the pillars stand on it. A
/// design's sill is its inner box alone, 7 cm wide and 0.14 m inboard of the side skin (the
/// doors shut outside it), so the doors' hinge and latch nodes on the pillars' outer faces
/// had no member under them: the converted cars' sill nodes lie within 0.05 m across the car
/// of those nodes, the sedan's 0.13 m inboard, and in the side pole both pillars' outer faces
/// turned toward the door between them (0.06 to 0.07 m along the car over 0.1 m of height)
/// while their inner faces and the sill stayed. A cell under the doors from the box's inner
/// wall out to the hinge pillar's outer face, at the sill's gauge and grade and part of its
/// sheet, the length of the sill.
pub(super) fn rocker_outer(parts: &mut [Part]) {
    if std::env::var("GEN_FE_ROCKER").is_ok_and(|v| v == "0") {
        return;
    }
    let ext = |p: &Part| p.v.iter().fold((DVec3::splat(f64::MAX), DVec3::splat(f64::MIN)), |(lo, hi), x| (lo.min(*x), hi.max(*x)));
    for s in ["l", "r"] {
        let Some((hlo, hhi)) = parts.iter().find(|p| p.name == format!("hinge_pillar_{s}")).map(ext) else { continue };
        let Some(sill) = parts.iter_mut().find(|p| p.name == format!("sill_{s}")) else { continue };
        let ((lo, hi), Some(gauge)) = (ext(sill), sill.thickness) else { continue };
        // across the car: from the box's wall nearest the centre to the pillar's wall farthest
        let (near, far) = if lo.x >= 0.0 { (lo.x, hhi.x) } else { (hi.x, hlo.x) };
        let (x, y) = (0.5 * (near + far), lo.y + 0.5 * (ROCKER.1 - ROCKER.0));
        let (v, t) = box_tube(DVec3::new(x, y, lo.z), DVec3::new(x, y, hi.z), DVec3::X, (far - near).abs(), ROCKER.0 + ROCKER.1);
        let o = sill.v.len() as u32;
        sill.mass += area(&v, &t) * gauge * RHO_STEEL;
        sill.v.extend(v);
        sill.t.extend(t.into_iter().map(|t| t.map(|i| i + o)));
    }
}

/// What the rules of this file and the pillars' reinforcements add is steel a design's kerb
/// mass already counts: it comes out of what rides on the car (every part's share alike), so
/// a car with them weighs what it did. `extra`: the steel added (kg).
pub(super) fn keep_kerb_mass(parts: &mut [Part], extra: f64) {
    let rides: f64 = parts.iter().map(|p| p.added).sum();
    if extra > 0.0 && rides > extra {
        let f = 1.0 - extra / rides;
        parts.iter_mut().for_each(|p| p.added *= f);
    }
}

/// A hood rib's section (across the car, deep; m).
const HOOD_RIB: (f64, f64) = (0.06, 0.03);

/// The hood's inner ribs (§30.13; off unless set: `GEN_FE_HOOD_RIBS=N,S`, `4,0` with the
/// corner hold). A production hood's inner
/// panel is a frame of hat sections under the skin, interrupted along a line across the hood
/// where it is made to fold. A design's hood is its two faces alone: the reduced hood's beams
/// along the car yield at 0.3 kN (the converted cars' 0.6 to 1.9) and in the 56 km/h wall it
/// loses 16 % of its surface in its own plane with no fold (theirs: 9 to 15 %, 1 to 10
/// folds). `N` ribs along the car under the skin, evenly across 0.8 of its width, at the
/// hood's gauge and grade and part of its sheet, each left out for an eighth of the hood's
/// length about `S` of it from the nose (0: no soft line). Returns the steel added (kg).
pub(super) fn hood_ribs(hood: &mut Part) -> f64 {
    let Some((n, soft)) = std::env::var("GEN_FE_HOOD_RIBS").ok().and_then(|v| v.split_once(',').and_then(|(a, b)| Some((a.parse::<usize>().ok()?, b.parse::<f64>().ok()?)))) else { return 0.0 };
    let Some(gauge) = hood.thickness else { return 0.0 };
    let (lo, hi) = hood.v.iter().fold((DVec3::splat(f64::MAX), DVec3::splat(f64::MIN)), |(lo, hi), x| (lo.min(*x), hi.max(*x)));
    let (half, len, (wide, deep)) = (hi.x.max(-lo.x), hi.z - lo.z, HOOD_RIB);
    let skin = hood.v.clone();
    let mut added = 0.0;
    for k in 0..n {
        let x = if n == 1 { 0.0 } else { 0.8 * half * (2.0 * k as f64 / (n - 1) as f64 - 1.0) };
        // the skin over this rib: its highest point at nine stations nose to tail
        let pts: Vec<Option<DVec3>> = (0..9)
            .map(|i| {
                let z = lo.z + len * (0.04 + 0.92 * i as f64 / 8.0);
                let y = skin.iter().filter(|v| (v.x - x).abs() < 0.06 && (v.z - z).abs() < 0.06).map(|v| v.y).reduce(f64::max)?;
                Some(DVec3::new(x, y - 0.5 * deep - 0.004, z))
            })
            .collect();
        for w in pts.windows(2) {
            let (Some(a), Some(b)) = (w[0], w[1]) else { continue };
            // (nose at the hood's high z: the soft line `soft` of the length behind it)
            let mid = (hi.z - 0.5 * (a.z + b.z)) / len;
            if soft > 0.0 && (mid - soft).abs() < 0.0625 {
                continue;
            }
            let (v, t) = box_tube(a, b, DVec3::X, wide, deep);
            let o = hood.v.len() as u32;
            added += area(&v, &t) * gauge * RHO_STEEL;
            hood.v.extend(v);
            hood.t.extend(t.into_iter().map(|t| t.map(|i| i + o)));
        }
    }
    hood.mass += added;
    added
}
