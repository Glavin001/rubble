//! Every sheet, pillar and moulding tears once it is drawn out past what it is made of can stretch.
//! The converter leaves a link that yields and then stretches for ever, so a roof, a door skin or a
//! bumper's cover could be drawn to twice its length and still hold: under a low bar no car lost its
//! roof at any speed.
//!
//! **The stretch.** A coupon's elongation at fracture is given over 80 mm (A80). Of it the even part
//! is spread over the whole length and the neck is not (Barba), so a link of length L tears at
//! A80·(e + (1 − e)·80 mm / L) with e = [`EVEN`]. A steel's A80 comes from its tensile strength, between
//! the standards' minima of the grades the generator is built from ([`Grades`]); a plastic's strain at
//! break has no neck in it. A link takes the material of the sheets beside it.
//!
//! **What does not.** Castings and solids (engine, gearbox, tank) crack by another law than sheet, and
//! a wheel's and a tyre's own links are not metal in tension. Fastenings let go by their own.
use super::super::super::material::Grades;
use super::super::coarse::*;
use super::super::report::{Report, Rule};
use super::super::summary::{Material, Summary};
use glam::DVec3;
use std::collections::HashMap;

/// The share of A80 that is spread evenly before the neck forms: HC220B's minima give 0.58 (n 0.16, A80 30 %).
const EVEN: f64 = 0.6;
/// The gauge A80 is measured over (m).
const GAUGE: f64 = 0.08;

/// The stretch at fracture over [`GAUGE`] of a summary's material, and the share of it that is even.
fn stretch(m: &Material) -> Option<(f64, f64)> {
    let (e, y) = (m.e_pa?, m.yield_pa?);
    let g = Grades::default();
    if e < 1.0e10 {
        return Some((super::super::bumper::clips::plastic_strain(), 1.0));
    }
    if e < 1.5e11 {
        return Some((f64::from(g.alu.elong), EVEN));
    }
    // the flow stress is half way from yield to tensile strength
    let uts = 2.0 * m.flow_pa.unwrap_or(1.25 * y) - y;
    let steels = [(320.0e6, g.panel), (410.0e6, g.hsla), (600.0e6, g.crush), (780.0e6, g.uhss), (1300.0e6, g.boron)].map(|(s, x)| (s, f64::from(x.elong)));
    let a = match steels.iter().position(|s| s.0 >= uts) {
        Some(0) => steels[0].1,
        None => steels[4].1,
        Some(i) => {
            let ((s0, a0), (s1, a1)) = (steels[i - 1], steels[i]);
            a0 + (a1 - a0) * (uts - s0) / (s1 - s0)
        }
    };
    Some((a, EVEN))
}

/// The share of its own length by which a link `len` long is drawn out when it tears.
fn limit((a80, even): (f64, f64), len: f64) -> f64 {
    a80 * (even + (1.0 - even) * GAUGE / len.max(GAUGE))
}

/// The sheets, each with its corners, its box and its stretch at fracture.
struct Sheets(Vec<(DVec3, DVec3, (f64, f64), Vec<DVec3>)>);

impl Sheets {
    fn of(s: &Summary) -> Self {
        let mut all = Vec::new();
        for p in s.model.parts.iter().filter(|p| p.kind == "shell" && p.excluded.is_none() && p.tri_count > 0) {
            let Some(m) = p.material.as_ref().and_then(stretch) else { continue };
            let mut at = Vec::with_capacity(4 * p.tri_count);
            for t in &s.tris[p.tri_start..p.tri_start + p.tri_count] {
                let q = t.map(|i| s.nodes[i as usize]).map(|n| DVec3::new(n[0].into(), n[1].into(), n[2].into()));
                at.extend(q);
                at.push((q[0] + q[1] + q[2]) / 3.0);
            }
            let (lo, hi) = at.iter().fold((DVec3::MAX, DVec3::MIN), |(l, h), &x| (l.min(x), h.max(x)));
            all.push((lo, hi, m, at));
        }
        Self(all)
    }

    /// What the sheet nearest to `x` is made of.
    fn at(&self, x: DVec3) -> Option<(f64, f64)> {
        let mut best = (f64::MAX, None);
        for (lo, hi, m, at) in &self.0 {
            if x.distance_squared(x.clamp(*lo, *hi)) < best.0 {
                let d = at.iter().map(|p| p.distance_squared(x)).fold(f64::MAX, f64::min);
                if d < best.0 {
                    best = (d, Some(*m));
                }
            }
        }
        best.1
    }
}

/// Whether a part is sheet, bar or moulding, and not a casting, a solid or a wheel.
fn sheet(c: PartClass) -> bool {
    !matches!(c, PartClass::Lump | PartClass::Wheel | PartClass::Tyre)
}

/// The links that yield and then hold however far they are drawn out: those in sheet, and the rest.
fn endless(car: &CoarseCar) -> [Vec<usize>; 2] {
    let class: HashMap<&str, PartClass> = car.parts.iter().map(|p| (p.name.as_str(), p.class)).collect();
    let part: HashMap<&str, PartClass> = car.nodes.iter().map(|n| (n.name.as_str(), class[n.part.as_str()])).collect();
    let mut out = [Vec::new(), Vec::new()];
    for (i, b) in car.beams.iter().enumerate() {
        if b.kind == BeamKind::Normal && b.yield_n.is_some() && b.break_n.is_none() && b.break_group.is_none() && b.sheet_sites.is_none() && !b.break_at_expansion {
            out[usize::from(!(sheet(part[b.a.as_str()]) && sheet(part[b.b.as_str()])))].push(i);
        }
    }
    out
}

/// Bodywork's friction coefficient. The solver multiplies it by its concrete curve (1.2 at rest, 0.75
/// sliding, 1.03 at 100 km/h): 0.42, 0.26 and 0.36 for painted steel on steel. Crash models checked
/// against full-scale tests use 0.2 to 0.25 there. The generator's 0.7 dragged at 0.72.
const PAINT_FRICTION: f64 = 0.35;

/// Every design's sheet tears at its own stretch, and what it is painted with slides as paint does.
pub(super) fn of_design(name: &str, car: &mut CoarseCar, s: &Summary, rep: &mut Report) -> Result<(), String> {
    apply(car, s)?;
    rep.rules.extend(rules(car, engine_vehiclegen::kit::wholes::judged(name)));
    car.friction = Some(PAINT_FRICTION);
    car.validate()
}

fn apply(car: &mut CoarseCar, s: &Summary) -> Result<(), String> {
    let pos: HashMap<String, DVec3> = car.nodes.iter().map(|n| (n.name.clone(), DVec3::from_array(n.pos))).collect();
    let sheets = Sheets::of(s);
    for i in endless(car)[0].clone() {
        let b = &mut car.beams[i];
        let (a, c) = (pos[&b.a], pos[&b.b]);
        let over: Vec<f64> = [0.25, 0.5, 0.75].iter().filter_map(|&t| sheets.at(a.lerp(c, t))).map(|m| limit(m, a.distance(c))).collect();
        if over.is_empty() {
            return Err(format!("{}–{}: no sheet to take its stretch at fracture from", b.a, b.b));
        }
        b.deform_limit_expansion = Some(over.iter().sum::<f64>() / over.len() as f64);
        b.break_at_expansion = true;
    }
    Ok(())
}

/// Rule B17: links in sheet that no pull tears, and faces that would bridge a tear.
fn rules(car: &CoarseCar, judged: bool) -> [Rule; 3] {
    let [never, solid] = endless(car);
    let links: std::collections::HashSet<[&str; 2]> = car.beams.iter().map(|b| pair(&b.a, &b.b)).collect();
    let class: HashMap<&str, PartClass> = car.parts.iter().map(|p| (p.name.as_str(), p.class)).collect();
    // two linked sides reach all three corners: a face with fewer stays when what it spans is torn
    let bridging = car.triangles.iter().filter(|t| sheet(class[t.part.as_str()])).filter(|t| (0..3).filter(|&k| links.contains(&pair(&t.nodes[k], &t.nodes[(k + 1) % 3]))).count() < 2).count();
    let row = |quantity: &str, value: String, pass: Option<bool>| Rule { id: "B17".into(), quantity: quantity.into(), value, band: if pass.is_some() { "0" } else { "reported" }.into(), pass };
    let named: Vec<String> = never.iter().take(6).map(|&i| format!("{}-{}", car.beams[i].a, car.beams[i].b)).collect();
    [
        row("links in sheet that stretch for ever", if never.is_empty() { "0".into() } else { format!("{} ({} ...)", never.len(), named.join(", ")) }, judged.then_some(never.is_empty())),
        row("faces of sheet that would bridge a tear", bridging.to_string(), None),
        row("links in castings, solids and wheels that stretch for ever", solid.len().to_string(), None),
    ]
}

fn pair<'a>(a: &'a str, b: &'a str) -> [&'a str; 2] {
    if a < b { [a, b] } else { [b, a] }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn steel(yield_mpa: f64, flow_mpa: f64) -> Material {
        Material { e_pa: Some(210e9), yield_pa: Some(yield_mpa * 1e6), flow_pa: Some(flow_mpa * 1e6), ..Default::default() }
    }

    #[test]
    fn a_link_tears_at_what_its_steel_can_stretch() {
        // DP600 and DP780 at their coupons' own length: the standards' 20 % and 14 %
        let dp600 = stretch(&steel(330.0, 465.0)).unwrap();
        assert!((limit(dp600, 0.08) - 0.20).abs() < 1e-3);
        let dp780 = stretch(&steel(440.0, 610.0)).unwrap();
        assert!((limit(dp780, 0.08) - 0.14).abs() < 1e-3);
        // a long link stretches less, never less than the even part, and stronger steel less again
        assert!(limit(dp600, 0.5) < limit(dp600, 0.2) && limit(dp600, 5.0) > 0.12);
        assert!(stretch(&steel(1000.0, 1200.0)).unwrap().0 < 0.06 && stretch(&steel(180.0, 240.0)).unwrap().0 > 0.31);
        // glass has no yield: it breaks as a pane
        assert!(stretch(&Material { e_pa: Some(70e9), ..Default::default() }).is_none());
    }
}
