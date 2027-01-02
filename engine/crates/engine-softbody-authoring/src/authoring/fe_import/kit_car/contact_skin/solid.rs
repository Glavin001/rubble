//! A solid of the car is solid from every side (rulebook C11). [`super::generate`] leaves out a side of a
//! block that lies on another panel at rest, since two surfaces that start through each other can never
//! be kept apart. A block with a side missing lets another car's metal in, and then holds it behind the
//! sides that are there: two rally cars that met at 100 km/h each hung together by one car's front
//! frame inside the other's engine. So the block is fitted instead: [`room`] gives the longest frame
//! that stands clear of the rest, `mass::lump_frame` keeps the same mass, centre and moments in it, and
//! [`rule`] fails a design whose block still has a side open.
use super::super::super::coarse::{CoarseCar, CoarseTri, PartClass};
use super::super::super::reduce::{reduce, Options, Reduced};
use super::super::super::report::Rule;
use super::super::super::summary::Summary;
use super::super::loose::{is_depth, APART};
use super::{apart, Face};
use glam::{DVec3, Vec3};
use std::collections::{BTreeMap, HashMap};

/// The solids a design names, less those that stand for a frame of tubes (`generate` faces its cross members only).
fn blocks<'a>(car: &'a CoarseCar, solids: &'a [(&str, &str, f64)]) -> impl Iterator<Item = &'a str> {
    let block = |p: &str| car.parts.iter().any(|x| x.name == p && x.class == PartClass::Lump);
    solids.iter().map(|s| s.0).filter(move |p| !p.starts_with("lump_subframe") && block(p))
}

/// How many edges of the part's skin have a face on one side only.
fn open(car: &CoarseCar, part: &str) -> usize {
    let mut edges: BTreeMap<[&str; 2], u32> = BTreeMap::new();
    for t in car.triangles.iter().filter(|t| t.part == part) {
        for k in 0..3 {
            let (a, b) = (t.nodes[k].as_str(), t.nodes[(k + 1) % 3].as_str());
            *edges.entry([a.min(b), a.max(b)]).or_default() += 1;
        }
    }
    edges.values().filter(|&&n| n == 1).count()
}

/// The half extents (m) along the car's axes at which the block's frame, about its own centre, stands
/// [`APART`] from every other part's faces: shorter along the one axis that costs it least, and only
/// where it reaches past the solid it stands for (`solid`, that one's own half extents). None when no
/// axis alone does it.
fn room(car: &CoarseCar, part: &str, solid: DVec3) -> Option<[f64; 3]> {
    let own: Vec<DVec3> = car.nodes.iter().filter(|n| n.part == part && n.contact).map(|n| DVec3::from_array(n.pos)).collect();
    let corners = own.get(..8)?;
    let c = corners.iter().sum::<DVec3>() / 8.0;
    let half = (corners[0] - c).abs();
    let pos: HashMap<&str, Vec3> = car.nodes.iter().map(|n| (n.name.as_str(), DVec3::from_array(n.pos).as_vec3())).collect();
    let others: Vec<Face> = car.triangles.iter().filter(|t| t.part != part).map(|t| t.nodes.each_ref().map(|n| pos[n.as_str()])).collect();
    let clear = |a: DVec3| {
        let at: Vec<DVec3> = corners.iter().map(|p| c + (*p - c).signum() * a).collect();
        let Ok(sides) = super::panels(&at) else { return false };
        let faces = sides.into_iter().flatten().map(|f| f.map(|i| at[i].as_vec3()));
        faces.into_iter().all(|f| others.iter().all(|&o| apart(f, o, APART)))
    };
    let mut best: Option<(f64, [f64; 3])> = None;
    for k in 0..3 {
        let mut fits = (1..).map(|mm| half[k] - 1e-3 * f64::from(mm)).take_while(|&x| x >= solid[k]);
        let Some(x) = fits.find(|&x| {
            let mut a = half;
            a[k] = x;
            clear(a)
        }) else {
            continue;
        };
        if best.is_none_or(|b| x / half[k] > b.0) {
            let mut a = [f64::INFINITY; 3];
            a[k] = x;
            best = Some((x / half[k], a));
        }
    }
    best.map(|b| b.1)
}

/// How often a car is made again to fit its solids' frames and what stands beside them.
const FITS: usize = 4;

/// The car reduced. One of its solids with a side open is made again with the frame it has room for, and a
/// panel whose depth points stand inside a solid with those beside it (rule C7). A design that waives
/// C11 is reduced once.
pub(in super::super) fn reduced(s: &Summary, o: &mut Options, name: &str, stock: bool) -> Result<Reduced, String> {
    let solids = engine_vehiclegen::kit::wholes::whole(name).and_then(|w| w.breakaway).map_or(&[][..], |b| b.solids);
    let mut r = reduce(s, o)?;
    if o.hints.waive.iter().any(|w| w.rule == "C11") {
        return Ok(r);
    }
    for _ in 0..FITS {
        if let Some((part, half)) = refit(&r.car, stock, solids, s)? {
            o.hints.lump_half.insert(part, half);
        } else if let Some((part, shift)) = beside(&r.car, solids)? {
            o.hints.depth_shift.insert(part, shift);
        } else {
            break;
        }
        r = reduce(s, o)?;
    }
    Ok(r)
}

/// The first block that comes out with a side open and has room for a shorter frame, and that frame.
/// `car` is the reduction's, before its hidden surfaces.
fn refit(car: &CoarseCar, stock: bool, solids: &[(&str, &str, f64)], s: &Summary) -> Result<Option<(String, [f64; 3])>, String> {
    let core = |name: &str| s.model.parts.iter().find(|p| p.name == name).map(|p| 0.5 * (p.hi() - p.lo()));
    fit(car, stock, solids, &core)
}

fn fit(car: &CoarseCar, stock: bool, solids: &[(&str, &str, f64)], core: &dyn Fn(&str) -> Option<DVec3>) -> Result<Option<(String, [f64; 3])>, String> {
    let mut faced = car.clone();
    super::generate(&mut faced, stock)?;
    let found = blocks(&faced, solids).filter(|p| open(&faced, p) > 0).find_map(|p| {
        let solid = core(solids.iter().find(|x| x.0 == p)?.1)?;
        Some((p.to_string(), room(&faced, p, solid)?))
    });
    Ok(found)
}

/// The first panel with a depth point (`reduce`'s rigidifiers) inside a block, and how far along the
/// panel its points stand clear of every block by [`APART`], +x outward on both sides. A point there can
/// collide, as its panel's must, and gives the panel the same depth.
fn beside(car: &CoarseCar, solids: &[(&str, &str, f64)]) -> Result<Option<(String, [f64; 3])>, String> {
    let own = |part: &str| car.nodes.iter().filter(|n| n.part == part).map(|n| DVec3::from_array(n.pos)).collect::<Vec<_>>();
    let boxes: Vec<(DVec3, DVec3)> = blocks(car, solids)
        .map(|p| own(p).into_iter().take(8).fold((DVec3::MAX, DVec3::MIN), |(lo, hi), q| (lo.min(q), hi.max(q))))
        .collect();
    let inside = |p: DVec3, by: f64| boxes.iter().any(|(lo, hi)| (p - *lo).min(*hi - p).min_element() > -by);
    let Some(part) = car.nodes.iter().find(|n| is_depth(&n.name) && inside(DVec3::from_array(n.pos), 0.0)).map(|n| n.part.clone()) else {
        return Ok(None);
    };
    let points: Vec<DVec3> = car.nodes.iter().filter(|n| n.part == part && is_depth(&n.name)).map(|n| DVec3::from_array(n.pos)).collect();
    let (lo, hi) = own(&part).into_iter().fold((DVec3::MAX, DVec3::MIN), |(lo, hi), q| (lo.min(q), hi.max(q)));
    // along the panel, the nearest place first (in millimetres)
    let size = hi - lo;
    let thin = (0..3).min_by(|&a, &b| size[a].total_cmp(&size[b])).unwrap_or(1);
    let ways: Vec<DVec3> = (0..3).filter(|&k| k != thin).flat_map(|k| [DVec3::AXES[k], -DVec3::AXES[k]]).collect();
    for mm in 1..=(1e3 * 0.5 * size.max_element()) as u32 {
        for w in &ways {
            let s = *w * 1e-3 * f64::from(mm);
            let at = |p: DVec3| p + DVec3::new(s.x * p.x.signum(), s.y, s.z);
            let on = |p: DVec3| (0..3).all(|k| k == thin || (lo[k]..=hi[k]).contains(&p[k])) && at(p).x * p.x >= 0.0;
            if points.iter().all(|&p| on(at(p)) && !inside(at(p), f64::from(APART))) {
                return Ok(Some((part, s.to_array())));
            }
        }
    }
    Err(format!("{part}: no place along the panel for its depth points clear of the car's solids"))
}

/// The parts whose skin lies on a side of the block that was left out for it.
fn against<'a>(car: &'a CoarseCar, part: &str) -> Vec<&'a str> {
    let pos: HashMap<&str, Vec3> = car.nodes.iter().map(|n| (n.name.as_str(), DVec3::from_array(n.pos).as_vec3())).collect();
    let own: Vec<DVec3> = car.nodes.iter().filter(|n| n.part == part && n.contact).map(|n| DVec3::from_array(n.pos)).collect();
    let sides: Vec<Face> = super::panels(&own).unwrap_or_default().into_iter().flatten().map(|f| f.map(|i| own[i].as_vec3())).collect();
    let on = |t: &&CoarseTri| t.part != part && sides.iter().any(|&f| !super::clears(f, t.nodes.each_ref().map(|n| pos[n.as_str()])));
    let found: std::collections::BTreeSet<&str> = car.triangles.iter().filter(on).map(|t| t.part.as_str()).collect();
    found.into_iter().collect()
}

/// Rule C11's row for the solids: how many have an open side, by name with their open edges and what is there.
pub(in super::super) fn rule(car: &CoarseCar, solids: &[(&str, &str, f64)]) -> Rule {
    let all: Vec<(&str, usize)> = blocks(car, solids).map(|p| (p, open(car, p))).collect();
    let bad: Vec<String> = all.iter().filter(|x| x.1 > 0).map(|x| format!("{} {}, on {}", x.0, x.1, against(car, x.0).join(" and "))).collect();
    let list = if bad.is_empty() { String::new() } else { format!(" ({})", bad.join(", ")) };
    Rule {
        id: "C11".into(),
        quantity: format!("solids another car's metal can get inside, of {} (open edges of each one's skin)", all.len()),
        value: format!("{}{list}", bad.len()),
        band: "0".into(),
        pass: Some(bad.is_empty()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::authoring::fe_import::coarse::{CoarseNode, CoarsePart, Expect, Refs};
    use engine_vehiclegen::crash::Zone;

    const SOLIDS: &[(&str, &str, f64)] = &[("engine", "lump_powertrain", 1.0)];

    /// A block of 0.6 x 0.6 x 0.8 m and a floor that ends `into` metres inside its back.
    fn bay(into: f64) -> CoarseCar {
        let part = |name: &str, class| CoarsePart { name: name.into(), class, zone: Zone::FrontLower, self_group: None };
        let node = |name: String, part: &str, pos: [f64; 3]| CoarseNode { name, part: part.into(), pos, mass: 1.0, contact: true, zone: None };
        let mut nodes: Vec<CoarseNode> = (0..8)
            .map(|i| {
                let s = |bit: usize, half: f64| if i & bit == 0 { half } else { -half };
                node(format!("eng{}", i + 1), "engine", [s(4, 0.3), s(2, 0.3), s(1, 0.4)])
            })
            .collect();
        for (k, (x, z)) in [(-0.2, into - 0.4), (0.2, into - 0.4), (0.0, -1.0)].into_iter().enumerate() {
            nodes.push(node(format!("f{k}"), "body", [x, 0.0, z]));
        }
        let floor = CoarseTri { nodes: ["f0", "f1", "f2"].map(String::from), part: "body".into(), inner: false, break_group: None };
        CoarseCar {
            format: 1,
            name: "bay".into(),
            source: String::new(),
            parts: vec![part("engine", PartClass::Lump), part("body", PartClass::Body)],
            nodes,
            beams: vec![],
            triangles: vec![floor],
            wheels: vec![],
            refs: Refs { origin: "f0".into(), back: "f2".into(), left: "f1".into(), up: "eng1".into() },
            gauges: vec![],
            expect: Expect { total_mass: 11.0 },
            tri_aero: None,
            friction: None,
            visual: None,
        }
    }

    #[test]
    fn a_block_clear_of_the_rest_closes_and_keeps_its_size() {
        let mut car = bay(-0.05);
        assert_eq!(fit(&car, false, SOLIDS, &|_| Some(DVec3::splat(0.2))).unwrap(), None);
        super::super::generate(&mut car, false).unwrap();
        assert_eq!(rule(&car, SOLIDS).pass, Some(true));
    }

    #[test]
    fn a_block_a_panel_cuts_into_is_open_and_shorter_by_what_it_takes() {
        let mut car = bay(0.05);
        let (part, half) = fit(&car, false, SOLIDS, &|_| Some(DVec3::splat(0.2))).unwrap().expect("a shorter frame");
        assert_eq!(part, "engine");
        assert!(half[0].is_infinite() && half[1].is_infinite());
        // 0.4 less the panel's 0.05 and the contact range, to the millimetre
        let want = 0.4 - 0.05 - f64::from(APART);
        assert!((want - 0.0011..=want).contains(&half[2]), "{half:?}");
        // never less than the solid itself: a panel that cuts into that is the design's to move
        assert_eq!(fit(&car, false, SOLIDS, &|_| Some(DVec3::new(0.3, 0.3, 0.35))).unwrap(), None);
        super::super::generate(&mut car, false).unwrap();
        let open = rule(&car, SOLIDS);
        assert_eq!(open.pass, Some(false), "{}", open.value);
        assert!(open.value.starts_with("1 (engine "), "{}", open.value);
    }

    #[test]
    fn a_mass_point_half_a_grid_step_off_its_face_is_still_on_it() {
        let mut car = bay(-0.05);
        let mut axis = car.nodes[0].clone();
        (axis.name, axis.pos) = ("eng9".into(), [0.00005, 0.0, 0.4]);
        car.nodes.insert(8, axis);
        super::super::generate(&mut car, false).unwrap();
        assert_eq!(car.triangles.iter().filter(|t| t.nodes.contains(&"eng9".into())).count(), 4);
        assert_eq!(rule(&car, SOLIDS).pass, Some(true));
    }

    #[test]
    fn a_depth_point_inside_a_block_moves_beside_it_along_its_panel() {
        let mut car = bay(-0.05);
        assert_eq!(beside(&car, SOLIDS).unwrap(), None);
        // a bonnet 0.1 m above the block (its top at 0.3), its depth points 0.1 m inside each side of it
        for (name, pos) in [
            ("hd0", [0.6, 0.4, 0.5]),
            ("hd1", [-0.6, 0.4, 0.5]),
            ("hd2", [0.6, 0.41, -0.5]),
            ("hd3", [-0.6, 0.41, -0.5]),
            ("hdrg1l", [0.2, 0.05, 0.0]),
            ("hdrg1r", [-0.2, 0.05, 0.0]),
        ] {
            let mut n = car.nodes[0].clone();
            (n.name, n.part, n.pos) = (name.into(), "hood".into(), pos);
            car.nodes.push(n);
        }
        let (part, s) = beside(&car, SOLIDS).unwrap().expect("a place beside the block");
        assert_eq!((part.as_str(), s[1], s[2]), ("hood", 0.0, 0.0));
        let want = 0.1 + f64::from(APART);
        assert!((want..want + 0.0011).contains(&s[0]), "{s:?}");
        // a panel no wider than the block leaves no place
        for n in car.nodes.iter_mut().filter(|n| n.part == "hood") {
            n.pos[0] *= 0.5;
            n.pos[2] *= 0.6;
        }
        assert!(beside(&car, SOLIDS).unwrap_err().contains("hood"));
    }
}
