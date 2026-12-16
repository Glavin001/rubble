//! A measured object's lumps on an assembly (`tools/vehicle-kit/fit_lumps.py`): each rigid
//! group as a block bolted at its mounts, the mass that rides, each axle's wheel and hub mass.

mod lamp_seats;
use super::asm::{Assembly, Fasten, Piece, Place, Role};
use super::{prim, JoinKind, Material};
use glam::DVec3;
use serde_json::Value;

fn v3(v: &Value) -> Option<DVec3> {
    Some(DVec3::new(v.get(0)?.as_f64()?, v.get(1)?.as_f64()?, v.get(2)?.as_f64()?))
}

/// Half the side of a riding mass's box (m).
const RIDE_HALF: f64 = 0.05;
/// Half the side of a block's mount bracket on another block (m), and its gauge (m): a
/// pressed engine-mount bracket.
const MOUNT_HALF: f64 = 0.03;
const MOUNT_GAUGE: f64 = 3.0e-3;


/// The lumps a lumps file states (`tools/vehicle-kit/fit_lumps.py`): each block bolted at its
/// mounts to the metal piece (body or bolted frame) nearest each (an error when none is within `reach`), each riding
/// mass on the body piece nearest its mass centre, and each axle's wheel and hub mass. With
/// `covers` (fit parameter `cover_places`, off; `cover_reach`, 0.2 m: the reduction's bumper
/// cluster radius, spanning the lamps the measured car holds there), each bumper cover is
/// also bolted where the measured car's is ([`bolt_covers`]).
pub fn add_lumps(a: &mut Assembly, lumps: &Value, reach: f64, covers: Option<f64>, cover_lamps: bool) -> Result<(), String> {
    cover_parts(a, lumps)?;
    if let Some(r) = covers {
        bolt_covers(a, lumps, r, cover_lamps)?;
    }
    // (a lump is mounted on metal: the body or a bolted frame, at the mounts nearest them.
    // Not on another block: the reduction makes blocks fastened together one rigid group)
    let body: Vec<usize> = (0..a.pieces.len()).filter(|i| matches!(a.pieces[*i].role, Role::Body | Role::Bolted) && matches!(a.pieces[*i].material, Material::Steel(_) | Material::Metal { .. })).collect();
    let nearest = |a: &Assembly, p: DVec3| body.iter().map(|i| (prim::nearest(p, &a.pieces[*i].mesh).0, *i)).min_by(|x, y| x.0.total_cmp(&y.0));
    for b in lumps["blocks"].as_array().map_or(&[][..], Vec::as_slice) {
        let name = format!("lump_{}", b["name"].as_str().unwrap_or("block"));
        let (lo, hi) = (v3(&b["lo"]).ok_or(format!("{name}: no box"))?, v3(&b["hi"]).ok_or(format!("{name}: no box"))?);
        // the block about its measured mass centre, inside its extent: a block's mass is
        // spread over its faces, so its box's middle is where its mass is
        let cg = v3(&b["cg"]).map_or(0.5 * (lo + hi), |c| c.clamp(lo, hi));
        // the uniform box with the group's own mass spread (`half`), kept inside its extent;
        // without it, the largest box about the mass centre inside the extent
        let room = (cg - lo).min(hi - cg);
        let half = v3(&b["half"]).map_or(room, |h| h.min(room)).max(DVec3::splat(0.02));
        a.add(Piece::block(&name, b["mass_kg"].as_f64().unwrap_or(0.0), prim::cuboid(cg - half, cg + half)));
        let pts = |v: &Value| -> Vec<DVec3> { v.as_array().map_or_else(Vec::new, |m| m.iter().filter_map(v3).collect()) };
        let mut by: std::collections::BTreeMap<usize, Vec<DVec3>> = std::collections::BTreeMap::new();
        // (`snap`: mounts the measured car makes on steel this body does not build, a bracket
        // or a lump's box corner where it has no join to the body: each is joined at this
        // body's point nearest it, as the reduction joins a mount, and noted with its distance)
        let snap: Vec<usize> = b["snap"].as_array().map_or_else(Vec::new, |v| v.iter().filter_map(|x| x.as_u64().map(|x| x as usize)).collect());
        for (k, m) in pts(&b["mounts"]).into_iter().enumerate() {
            // (`via`, `fit_lumps.py` LUMP_VIA: the measured bracket holding a snapped mount, where
            // it is fastened to the structure and its own steel: built as that bracket, the mount's
            // node stays where the measured car's is)
            if let (true, Some(v)) = (snap.contains(&k), b["via"].get(k.to_string())) {
                bracket(a, &name, k, m, v, &nearest)?;
                continue;
            }
            if let (true, Some((d, i))) = (snap.contains(&k), nearest(a, m)) {
                if d > reach {
                    a.notes.push(format!("{name}: mount {k} on steel this body does not build, joined {:.0} mm away on {}", d * 1e3, a.pieces[i].name));
                }
                by.entry(i).or_default().push(prim::nearest(m, &a.pieces[i].mesh).1);
                continue;
            }
            match nearest(a, m) {
                Some((d, i)) if d <= reach => by.entry(i).or_default().push(m),
                Some((d, i)) => return Err(format!("{name}: its mount at {m:.2?} is {:.0} mm from the nearest body piece ({}); the body is not where the mount is", d * 1e3, a.pieces[i].name)),
                None => return Err(format!("{name}: no body to mount on")),
            }
        }
        for (i, pts) in by {
            a.fastens.push(Fasten { a: name.clone(), b: a.pieces[i].name.clone(), kind: JoinKind::Bolt, place: Place::Points(pts) });
        }
    }
    // a block on another block (`on`, `fit_lumps.py` LUMP_ON_LUMP: the engine on the front
    // subframe): a small steel bracket at each place, welded to the block it stands on and bolted
    // to the one it carries, its mass taken from that block's. (Bolted straight together the
    // two blocks were one rigid group; the measured car's engine mounts are its own parts
    // welded to the subframe, and the reduction joins the two by mount beams there)
    for b in lumps["blocks"].as_array().map_or(&[][..], Vec::as_slice) {
        let name = format!("lump_{}", b["name"].as_str().unwrap_or("block"));
        // brackets are numbered across all the blocks it stands on (a powertrain on its
        // subframe and its battery: numbered per block, the two sets shared their names)
        let mut n = 0usize;
        for on in b["on"].as_array().map_or(&[][..], Vec::as_slice) {
            let base = format!("lump_{}", on["block"].as_str().unwrap_or(""));
            let (Some(ci), Some(bi)) = (a.pieces.iter().position(|p| p.name == name), a.pieces.iter().position(|p| p.name == base)) else {
                return Err(format!("{name}: mounted on {base}, which is not built"));
            };
            for m in on["points"].as_array().map_or(&[][..], Vec::as_slice).iter().filter_map(v3) {
                let k = n;
                n += 1;
                let piece = Piece::sheet(format!("{name}_mount{k}"), Role::Bolted, Material::Steel(crate::structure::Grade::Hsla), MOUNT_GAUGE, prim::cuboid(m - DVec3::splat(MOUNT_HALF), m + DVec3::splat(MOUNT_HALF)));
                a.pieces[ci].mass = (a.pieces[ci].mass - piece.own_mass()).max(0.0);
                let (on_base, on_carried) = (prim::nearest(m, &a.pieces[bi].mesh).1, prim::nearest(m, &a.pieces[ci].mesh).1);
                a.fastens.push(Fasten { a: piece.name.clone(), b: base.clone(), kind: JoinKind::Weld, place: Place::Points(vec![0.5 * (m + on_base)]) });
                a.fastens.push(Fasten { a: piece.name.clone(), b: name.clone(), kind: JoinKind::Bolt, place: Place::Points(vec![0.5 * (m + on_carried)]) });
                a.add(piece);
            }
        }
    }
    // every block is held by the body
    for p in a.pieces.iter().filter(|p| p.role == Role::Block) {
        if !a.fastens.iter().any(|f| f.a == p.name || f.b == p.name) {
            return Err(format!("{}: no mounts", p.name));
        }
    }
    // what rides (seats, interior, trim; per cell of the measured car, `fit_lumps.py`) is a
    // small light plastic box at its mass centre, bonded at its lower corners to the one metal
    // piece nearest that centre, a closure's included: the reduction carries plastic as mass on
    // the nodes round it, so the mass stays where it is. (Body only put a door's trim on the
    // pillars and sill round it, 45 kg on the door ring that the measured car carries in its
    // doors; a corner each to its own nearest piece strapped a box across a shut line)
    let carriers: Vec<usize> = (0..a.pieces.len()).filter(|i| a.pieces[*i].role != Role::Block && matches!(a.pieces[*i].material, Material::Steel(_) | Material::Metal { .. })).collect();
    for (k, r) in lumps["rides"].as_array().map_or(&[][..], Vec::as_slice).iter().enumerate() {
        let name = format!("rides_{}", r["group"].as_str().unwrap_or("mass").trim_start_matches("other_"));
        let cg = v3(&r["cg"]).ok_or("a riding mass with no mass centre")?;
        let (lo, hi) = (v3(&r["lo"]).unwrap_or(cg), v3(&r["hi"]).unwrap_or(cg));
        // a small box: it only carries its mass at its place (a larger one's own plastic
        // outweighed a light cell's mass, and at the car's edge it read as outer surface)
        let half = (cg - lo).min(hi - cg).clamp(DVec3::splat(0.01), DVec3::splat(RIDE_HALF));
        let mut piece = Piece::sheet(if a.piece(&name).is_some() { format!("{name}_{k}") } else { name }, Role::Bolted, Material::Plastic, 0.5e-3, prim::cuboid(cg - half, cg + half));
        piece.mass = (r["mass_kg"].as_f64().unwrap_or(0.0) - piece.own_mass()).max(0.0);
        let i = carriers.iter().map(|i| (prim::nearest(cg, &a.pieces[*i].mesh).0, *i)).min_by(|x, y| x.0.total_cmp(&y.0)).ok_or("riding mass: no metal")?.1;
        // fastened at its four lower corners (a seat bolted to the floor at its feet): one
        // fastening put the whole mass on one node
        for (sx, sz) in [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
            let corner = cg + DVec3::new(sx * half.x, -half.y, sz * half.z);
            let at = prim::nearest(corner, &a.pieces[i].mesh).1;
            a.fastens.push(Fasten { a: piece.name.clone(), b: a.pieces[i].name.clone(), kind: JoinKind::Bond, place: Place::Points(vec![0.5 * (at + corner)]) });
        }
        a.add(piece);
    }
    // what rides on a plastic skin part in the measured object (`carried`, `fit_lumps.py`
    // CARRIED: a front cover's foam and lamps) rides on its pieces, by their own mass
    for (name, kg) in lumps["carried"].as_object().into_iter().flatten() {
        let ids: Vec<usize> = (0..a.pieces.len()).filter(|i| a.pieces[*i].name == *name || a.pieces[*i].name.starts_with(&format!("{name}_s"))).collect();
        let own: f64 = ids.iter().map(|i| a.pieces[*i].own_mass()).sum();
        if ids.is_empty() || own <= 0.0 {
            return Err(format!("carried mass on {name}: no such piece"));
        }
        for i in ids {
            let share = a.pieces[i].own_mass() / own;
            a.pieces[i].mass += kg.as_f64().unwrap_or(0.0) * share;
        }
    }
    let mut axles = a.axles.clone();
    axles.sort_by(|p, q| q.z.total_cmp(&p.z));
    for (ax, l) in axles.iter_mut().zip(lumps["axles"].as_array().map_or(&[][..], Vec::as_slice)) {
        ax.wheel_kg = l["wheel_kg"].as_f64().filter(|m| *m > 0.0).unwrap_or(ax.wheel_kg);
        ax.hub_kg = l["hub_kg"].as_f64().filter(|m| *m > 0.0).unwrap_or(ax.hub_kg);
    }
    a.axles = axles;
    Ok(())
}

/// A block's bracket from its mount `m` to where the measured bracket is fastened (`via["at"]`):
/// a strap of the bracket's own gauge whose area is the bracket's (its width the area over its
/// length), body steel welded to the structure piece nearest that place, the block bolted to it
/// at the mount; its steel's mass comes off the block's, so the car's mass is unchanged.
fn bracket(a: &mut Assembly, block: &str, k: usize, m: DVec3, via: &Value, nearest: &dyn Fn(&Assembly, DVec3) -> Option<(f64, usize)>) -> Result<(), String> {
    let at = v3(&via["at"]).ok_or(format!("{block}: mount {k}'s bracket has no place"))?;
    let (gauge, area) = (via["gauge_m"].as_f64().unwrap_or(MOUNT_GAUGE), via["area_m2"].as_f64().unwrap_or(0.0));
    let d = at - m;
    let len = d.length().max(0.02);
    let side = d.cross(DVec3::Y).try_normalize().unwrap_or(DVec3::X) * (0.5 * (area / len).max(0.01));
    let mesh = prim::grid(&[vec![Some(m - side), Some(m + side)], vec![Some(at - side), Some(at + side)]])?;
    let mut piece = Piece::sheet(format!("{block}_bracket{k}"), Role::Body, Material::Steel(crate::structure::Grade::Mild), gauge, mesh);
    piece.outer = false;
    let (_, i) = nearest(a, at).ok_or(format!("{block}: no structure for mount {k}'s bracket"))?;
    let bi = a.pieces.iter().position(|p| p.name == block).ok_or(format!("{block}: not built"))?;
    a.pieces[bi].mass = (a.pieces[bi].mass - piece.own_mass()).max(0.0);
    let on = prim::nearest(at, &a.pieces[i].mesh).1;
    a.fastens.push(Fasten { a: piece.name.clone(), b: a.pieces[i].name.clone(), kind: JoinKind::Weld, place: Place::Points(vec![0.5 * (at + on)]) });
    a.fastens.push(Fasten { a: block.to_string(), b: piece.name.clone(), kind: JoinKind::Bolt, place: Place::Points(vec![m]) });
    a.add(piece);
    Ok(())
}

/// Each bumper cover bolted at the measured car's bolt and clip places (the lumps file's
/// `covers`: per cover piece, its group's join points to the body clustered as the reduction
/// clusters a bumper's): at each, the cover's point nearest it, to the nearest body piece (an
/// error when none is within `reach`, a bracket's length). The covers' own touching bolts stay.
pub fn bolt_covers(a: &mut Assembly, lumps: &Value, reach: f64, lamps: bool) -> Result<(), String> {
    let body: Vec<usize> = (0..a.pieces.len()).filter(|i| a.pieces[*i].role == Role::Body).collect();
    for (name, places) in lumps["covers"].as_object().into_iter().flatten() {
        // the cover and the parts it holds ([`cover_parts`]: a lamp is bolted where it is);
        // with `lamps` (fit parameter `cover_lamp_places`, off) also a fitted lamp bonded to the
        // cover, which the measured car's cover group holds: a place on the lamp is taken there,
        // not on the cover 15 cm off (the mid-size twin's headlamp bolt fell onto the cover beside
        // the fender's and the reduction counted the two as one)
        let bonded = |n: &str| lamps && n.contains("lamp") && a.fastens.iter().any(|f| (f.a == n && f.b == *name) || (f.b == n && f.a == *name));
        let mine: Vec<usize> = (0..a.pieces.len()).filter(|i| a.pieces[*i].name == *name || a.pieces[*i].name.starts_with(&format!("{name}_part_")) || bonded(&a.pieces[*i].name)).collect();
        if mine.is_empty() {
            return Err(format!("cover places for {name}: no such piece"));
        }
        // (the lumps file's `covers_partners`, written by the fit parameter
        // `cover_places_partners`, off: the catalog parts the measured car fastens this cover to.
        // A place is bolted to the nearest body piece or piece of those: the mid-size twin's
        // front cover is welded to the fenders at its upper corners, and bolted to the body
        // only, its corner places went to the upper rails 5-15 cm inward and its ends hung free)
        let partners: Vec<String> = lumps["covers_partners"][name.as_str()].as_array().map_or_else(Vec::new, |v| v.iter().filter_map(|c| c.as_str().map(|c| format!("{c}_"))).collect());
        let body: Vec<usize> = (0..a.pieces.len()).filter(|i| body.contains(i) || partners.iter().any(|c| a.pieces[*i].name.starts_with(c.as_str()))).collect();
        for q in places.as_array().map_or(&[][..], Vec::as_slice).iter().filter_map(v3) {
            let (_, v, c) = mine.iter().map(|i| {
                let (d, v) = prim::nearest(q, &a.pieces[*i].mesh);
                (d, v, *i)
            }).min_by(|x, y| x.0.total_cmp(&y.0)).ok_or("no cover")?;
            let (d, b) = body.iter().map(|i| (prim::nearest(v, &a.pieces[*i].mesh).0, *i)).min_by(|x, y| x.0.total_cmp(&y.0)).ok_or("no body")?;
            // (the lumps file's `covers_skip_far`, off: a place the twin's body does not reach
            // is left out and said, not bridged: a measured car's body that stands where the
            // twin's has none)
            if d > reach && lumps["covers_skip_far"] == true {
                a.notes.push(format!("{name}: bolt place {q:.3?} left out, {:.0} mm from the body", d * 1e3));
                continue;
            }
            if d > reach {
                return Err(format!("{name}: its bolt place {q:.3?} is {:.0} mm from the body (a bracket reaches {:.0} mm)", d * 1e3, reach * 1e3));
            }
            let f = Fasten { a: a.pieces[c].name.clone(), b: a.pieces[b].name.clone(), kind: JoinKind::Bolt, place: Place::Points(vec![v]) };
            a.fastens.push(f);
        }
    }
    Ok(())
}

/// Slab width across the car (m) of a cover part that follows its cover.
const FOLLOW_SLAB: f64 = 0.04;

/// A cover part's box as slabs across the car (x), each slab's face toward the cover stopped
/// at the cover's outermost point over the slab (lumps key `cover_parts_follow`, off). A box
/// is the bounds of a curved part (a foam absorber along a front cover's curve), and its
/// corners stood up to 85 mm ahead of the cover's surface: the reduction put the cover's
/// nodes and skin there, ahead of the paint, and the squared corner swung forward when the car
/// bent round a side pole (the car's length grew where its reference's shrank).
/// With `whole_side` (lumps key `cover_parts_follow_side`, off) which face meets the cover is
/// decided once over the whole part: decided per slab, a slab at the part's outer end, where
/// the cover curves back through the box, took the cover to be behind it, trimmed its back face
/// and left its front corner standing 30-65 mm ahead of the cover (a front absorber's ends).
fn follow_cover(lo: DVec3, hi: DVec3, cover: &super::shape::Tri, whole_side: bool) -> super::shape::Tri {
    let n = ((hi.x - lo.x) / FOLLOW_SLAB).ceil().max(1.0) as usize;
    let (mut v, mut t): super::shape::Tri = (Vec::new(), Vec::new());
    let inside: Vec<f64> = cover.0.iter().filter(|p| p.x >= lo.x && p.x <= hi.x && p.y >= lo.y && p.y <= hi.y).map(|p| p.z).collect();
    let part_ahead = !inside.is_empty() && inside.iter().sum::<f64>() / inside.len() as f64 > 0.5 * (lo.z + hi.z);
    for s in 0..n {
        let (x0, x1) = (lo.x + (hi.x - lo.x) * s as f64 / n as f64, lo.x + (hi.x - lo.x) * (s + 1) as f64 / n as f64);
        let zs: Vec<f64> = cover.0.iter().filter(|p| p.x >= x0 - 0.01 && p.x <= x1 + 0.01 && p.y >= lo.y && p.y <= hi.y).map(|p| p.z).collect();
        let (mut zlo, mut zhi) = (lo.z, hi.z);
        if !zs.is_empty() {
            let mean = zs.iter().sum::<f64>() / zs.len() as f64;
            if if whole_side { part_ahead } else { mean > 0.5 * (lo.z + hi.z) } {
                zhi = zhi.min(zs.iter().cloned().fold(f64::MIN, f64::max)).max(zlo + 0.01);
            } else {
                zlo = zlo.max(zs.iter().cloned().fold(f64::MAX, f64::min)).min(zhi - 0.01);
            }
        }
        let (bv, bt) = prim::cuboid(DVec3::new(x0, lo.y, zlo), DVec3::new(x1, hi.y, zhi));
        let o = v.len() as u32;
        v.extend(bv);
        t.extend(bt.iter().map(|f| [f[0] + o, f[1] + o, f[2] + o]));
    }
    (v, t)
}

/// What a plastic skin part holds in the measured object (the lumps file's `cover_parts`,
/// `fit_lumps.py` CARRIED=parts: a front cover's foam absorber, lamps and corner brackets),
/// each a light plastic box over its measured extent with its mass, bonded to the cover at
/// the box's four corners nearest it: one group with the cover, as the measured car's is, so
/// the reduction places the cover's nodes with them where they are. A box that holds a fitted
/// lamp's centre is left out: the lamp is a part of its own, with its own shape, and takes the
/// box's bond to the cover (the measured car joins its lamps to the cover; bolted only where
/// they touch the body, a lamp rode on body nodes far from it and left the skin a gap there).
fn cover_parts(a: &mut Assembly, lumps: &Value) -> Result<(), String> {
    let lamps: Vec<(String, DVec3)> = a.pieces.iter().filter(|q| q.name.contains("lamp") && !q.mesh.0.is_empty()).map(|q| (q.name.clone(), q.mesh.0.iter().fold(DVec3::ZERO, |s, v| s + *v) / q.mesh.0.len() as f64)).collect();
    for (name, parts) in lumps["cover_parts"].as_object().into_iter().flatten() {
        let c = a.pieces.iter().position(|p| p.name == *name).ok_or_else(|| format!("cover parts for {name}: no such piece"))?;
        for (k, p) in parts.as_array().map_or(&[][..], Vec::as_slice).iter().enumerate() {
            let (lo, hi) = (v3(&p["lo"]).ok_or("a cover part with no box")?, v3(&p["hi"]).ok_or("a cover part with no box")?);
            let lamp = lamps.iter().find(|(_, c)| c.cmpge(lo).all() && c.cmple(hi).all()).map(|(n, _)| n.clone());
            // (a flat part's box keeps a 1 cm depth: a box needs three sides)
            let mid = 0.5 * (lo + hi);
            let half = (0.5 * (hi - lo)).max(DVec3::splat(0.005));
            let mut corners: Vec<(f64, DVec3, DVec3)> = (0..8)
                .map(|b| {
                    let q = mid + DVec3::new(if b & 1 == 0 { -half.x } else { half.x }, if b & 2 == 0 { -half.y } else { half.y }, if b & 4 == 0 { -half.z } else { half.z });
                    let (d, v) = prim::nearest(q, &a.pieces[c].mesh);
                    (d, q, v)
                })
                .collect();
            corners.sort_by(|x, y| x.0.total_cmp(&y.0));
            let at: Vec<DVec3> = corners.iter().take(4).map(|(_, q, v)| 0.5 * (*q + *v)).collect();
            if let Some(lamp) = lamp {
                let mode = std::env::var("FE_LAMP_SEATS").unwrap_or_else(|_| "box".into());
                let at = if lamp.starts_with("headlamp_") && matches!(mode.as_str(), "seam" | "paired") {
                    let source = a.pieces.iter().find(|p| p.name == lamp).ok_or("missing fitted lamp")?;
                    let fit = if mode == "paired" {
                        lamp_seats::paired::seats
                    } else {
                        lamp_seats::seats
                    };
                    let points = fit(&source.mesh, &a.pieces[c].mesh, &at)?;
                    a.notes.push(format!("{lamp}: fitted {} bonds on the cover interface", points.len()));
                    points
                } else { at };
                a.fastens.push(Fasten { a: lamp, b: name.clone(), kind: JoinKind::Bond, place: Place::Points(at) });
                continue;
            }
            let solid = if lumps["cover_parts_follow"] == true { follow_cover(mid - half, mid + half, &a.pieces[c].mesh, lumps["cover_parts_follow_side"] == true) } else { prim::cuboid(mid - half, mid + half) };
            let mut piece = Piece::sheet(format!("{name}_part_{k}"), Role::Bolted, Material::Plastic, 0.5e-3, solid);
            piece.mass = (p["mass_kg"].as_f64().unwrap_or(0.0) - piece.own_mass()).max(0.0);
            a.fastens.push(Fasten { a: piece.name.clone(), b: name.clone(), kind: JoinKind::Bond, place: Place::Points(at) });
            a.add(piece);
        }
    }
    Ok(())
}
