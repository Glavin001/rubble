//! A fitted part's riding mass where its sheets carry it (the fit's `added_at`, `fit.py`
//! `FIT_ADDED_AT=1`). A piece carries what rides on it evenly over its shape; one fitted part
//! standing for several sheets (three rear floor pans fitted as one floor) then puts their
//! sealer, carpet and well mass at the floor's centre, not where the measured car has it. Such a
//! part keeps its riding mass on its own steel, each sheet's share on the piece nearest that
//! sheet's centre and recorded there (`Assembly::riding_at`), and the summary writer weights it
//! toward that place over the piece's nodes. (Small plastic boxes at the places, as the lumps'
//! rides, were tried first: the reduction put each box's corners on one coarse node, and the
//! reduced car's centre of mass went 10.7 mm from its summary's, against 4.9.)

use super::asm::Assembly;
use glam::DVec3;
use serde_json::Value;

/// A part whose riding mass centre lies this far (m) from where its pieces carry it evenly is
/// placed; nearer, the even spread is kept (and the part builds as before).
pub const OFF_M: f64 = 0.05;

/// `added_at` entries `[x, y, z, kg]` whose kg sum to the part's `added_kg` (within 1 %): a part
/// edited after the fit (an inner split off its outer) no longer matches and keeps the even spread.
pub fn entries(part: &Value) -> Option<Vec<(DVec3, f64)>> {
    let total = part["added_kg"].as_f64().unwrap_or(0.0);
    let e: Vec<(DVec3, f64)> = part["added_at"]
        .as_array()?
        .iter()
        .filter_map(|r| {
            let r = r.as_array()?;
            Some((DVec3::new(r.first()?.as_f64()?, r.get(1)?.as_f64()?, r.get(2)?.as_f64()?), r.get(3)?.as_f64()?))
        })
        .collect();
    let sum: f64 = e.iter().map(|x| x.1).sum();
    (total > 0.0 && !e.is_empty() && (sum - total).abs() <= 0.01 * total).then_some(e)
}

fn area_centre(m: &super::shape::Tri) -> DVec3 {
    let (mut c, mut a) = (DVec3::ZERO, 0.0);
    for t in &m.1 {
        let (p, q, r) = (m.0[t[0] as usize], m.0[t[1] as usize], m.0[t[2] as usize]);
        let w = 0.5 * (q - p).cross(r - p).length();
        c += w * (p + q + r) / 3.0;
        a += w;
    }
    if a > 0.0 {
        c / a
    } else {
        DVec3::ZERO
    }
}

/// Places the named part's riding mass at `e` when its centre is more than [`OFF_M`] from where
/// the pieces carry it evenly: each place's kg goes to the part's piece nearest it, recorded in
/// `riding_at`. Returns the places recorded.
pub fn place(a: &mut Assembly, part: &str, e: &[(DVec3, f64)]) -> usize {
    let own: Vec<usize> = (0..a.pieces.len()).filter(|&i| a.pieces[i].name == part || a.pieces[i].name.starts_with(&format!("{part}_s"))).collect();
    let riding: f64 = own.iter().map(|&i| a.pieces[i].mass).sum();
    let total: f64 = e.iter().map(|x| x.1).sum();
    if own.is_empty() || riding < total * 0.99 {
        return 0;
    }
    let at: DVec3 = own.iter().map(|&i| area_centre(&a.pieces[i].mesh) * a.pieces[i].mass).sum::<DVec3>() / riding.max(1e-9);
    let want: DVec3 = e.iter().map(|x| x.0 * x.1).sum::<DVec3>() / total;
    if at.distance(want) <= OFF_M {
        return 0;
    }
    // what a piece carries beyond the sheets' riding mass (a kept gauge's shortfall) stays even
    let keep = (riding - total) / own.len() as f64;
    let mut per: Vec<Vec<(DVec3, f64)>> = vec![Vec::new(); own.len()];
    for &(p, kg) in e {
        let k = (0..own.len()).min_by(|&x, &y| super::prim::nearest(p, &a.pieces[own[x]].mesh).0.total_cmp(&super::prim::nearest(p, &a.pieces[own[y]].mesh).0)).unwrap_or(0);
        per[k].push((p, kg));
    }
    for (k, &i) in own.iter().enumerate() {
        a.pieces[i].mass = keep + per[k].iter().map(|x| x.1).sum::<f64>();
        if !per[k].is_empty() {
            a.riding_at.push((a.pieces[i].name.clone(), std::mem::take(&mut per[k])));
        }
    }
    e.len()
}

#[cfg(test)]
mod tests {
    use super::super::asm::{Piece, Role};
    use super::super::{prim, Material};
    use super::*;

    #[test]
    fn entries_must_sum_to_the_parts_riding_mass() {
        let ok: Value = serde_json::json!({"added_kg": 47.0, "added_at": [[0, 0.3, -3.28, 15.0], [0, 0.4, -2.47, 16.0], [0, 0.27, -2.0, 16.0]]});
        assert_eq!(entries(&ok).map(|e| e.len()), Some(3));
        let edited: Value = serde_json::json!({"added_kg": 30.0, "added_at": [[0, 0.3, -3.28, 15.0], [0, 0.4, -2.47, 16.0], [0, 0.27, -2.0, 16.0]]});
        assert!(entries(&edited).is_none(), "a part edited after its fit keeps the even spread");
        assert!(entries(&serde_json::json!({"added_kg": 47.0})).is_none());
    }

    fn floor(mass: f64) -> Assembly {
        let mut a = Assembly::default();
        let mut f = Piece::sheet("rear_floor_c", Role::Body, Material::Steel(crate::structure::Grade::Mild), 0.8e-3, prim::cuboid(DVec3::new(-0.6, 0.3, -3.4), DVec3::new(0.6, 0.31, -2.0)));
        f.mass = mass;
        a.add(f);
        a
    }

    #[test]
    fn a_part_carrying_its_mass_off_centre_records_where() {
        let mut a = floor(47.0);
        let e = vec![(DVec3::new(0.0, 0.3, -3.28), 15.0), (DVec3::new(0.0, 0.3, -2.47), 16.0), (DVec3::new(0.0, 0.3, -2.0), 16.0)];
        assert_eq!(place(&mut a, "rear_floor_c", &e), 3);
        assert_eq!(a.pieces.len(), 1, "no new pieces: the mass stays on the part's steel");
        assert!((a.pieces[0].mass - 47.0).abs() < 1e-9);
        assert_eq!(a.riding_at.len(), 1);
        assert_eq!(a.riding_at[0].1.len(), 3);
        // centred already: left as is
        let mut b = floor(47.0);
        assert_eq!(place(&mut b, "rear_floor_c", &[(DVec3::new(0.0, 0.3, -2.7), 47.0)]), 0);
        assert!(b.riding_at.is_empty());
    }
}
