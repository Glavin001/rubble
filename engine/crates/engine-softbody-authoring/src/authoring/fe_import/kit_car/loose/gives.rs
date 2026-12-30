//! Nothing on the car is a block that cannot give. The converter leaves an engine, a tank, a wheel
//! and every part that comes off as a frame of links that never yield. Here each such frame gives at
//! what its own section holds: the weakest cut across its length holds the force the design states
//! ([`engine_vehiclegen::kit::loose::Breakaway::solids`]) or its sheets have, and no more.
use super::super::super::coarse::*;
use super::super::super::report::Rule;
use super::super::super::summary::Summary;
use super::at;
use glam::DVec3;
use std::collections::HashMap;

/// A link that can neither yield nor break.
fn never(b: &CoarseBeam) -> bool {
    b.kind == BeamKind::Normal && b.yield_n.is_none() && b.break_n.is_none()
}

/// Every one of the links `on` that never gives now gives at the same force: that at which all those
/// through the weakest cut across the length of `nodes` hold `whole` (N) together. Returns that force.
pub(super) fn give(car: &mut CoarseCar, nodes: &[usize], on: &[usize], whole: f64) -> f64 {
    let pos: HashMap<&str, DVec3> = car.nodes.iter().map(|n| (n.name.as_str(), DVec3::from_array(n.pos))).collect();
    let (lo, hi) = nodes.iter().fold((DVec3::MAX, DVec3::MIN), |(l, h), &i| (l.min(at(car, i)), h.max(at(car, i))));
    let size = hi - lo;
    let long = (0..3).max_by(|&a, &b| size[a].total_cmp(&size[b])).unwrap();
    let ends: Vec<(DVec3, DVec3)> = on.iter().map(|&i| (pos[car.beams[i].a.as_str()], pos[car.beams[i].b.as_str()])).collect();
    let mut stations: Vec<f64> = nodes.iter().map(|&i| at(car, i)[long]).collect();
    stations.sort_by(f64::total_cmp);
    stations.dedup_by(|a, b| *a - *b < 0.02);
    let holds = |s: f64| -> f64 {
        let across = ends.iter().filter(|(a, b)| (a[long] - s) * (b[long] - s) < 0.0);
        across.map(|(a, b)| (*b - *a).normalize()[long].abs()).sum()
    };
    let least = stations.windows(2).map(|w| holds(0.5 * (w[0] + w[1]))).filter(|&x| x > 0.0).fold(f64::MAX, f64::min);
    let each = if least < f64::MAX { whole / least } else { whole };
    for &i in on {
        car.beams[i].yield_n = Some(each);
    }
    each
}

/// The nodes of a part and the links between them that never give.
pub(super) fn frame_of(car: &CoarseCar, part: &str) -> (Vec<usize>, Vec<usize>) {
    let own = |n: &str| car.nodes.iter().any(|x| x.name == n && x.part == part);
    let nodes = (0..car.nodes.len()).filter(|&i| car.nodes[i].part == part).collect();
    let links = (0..car.beams.len()).filter(|&i| never(&car.beams[i]) && own(&car.beams[i].a) && own(&car.beams[i].b)).collect();
    (nodes, links)
}

/// How far (m) past a solid's own drawing a point of the block that stands for it may be.
const OUT: f64 = 0.06;

/// The converter makes one block of a solid and the thin steel frame it sits in. The links between two
/// points of the solid `core` itself hold what it does (`whole`, N); every link to a point outside it is
/// the frame's, and holds what the frame's own sheets do. Returns what a link of each holds.
pub(super) fn solid(car: &mut CoarseCar, s: &Summary, host: &HashMap<String, String>, part: &str, core: &str, whole: f64) -> Result<(f64, Option<f64>), String> {
    let (nodes, links) = frame_of(car, part);
    let c = s.model.parts.iter().find(|p| p.name == core).ok_or_else(|| format!("{core}: no such part"))?;
    let (lo, hi) = (c.box_lo_m, c.box_hi_m);
    let (lo, hi) = lo.zip(hi).map(|(l, h)| (DVec3::from_array(l) - OUT, DVec3::from_array(h) + OUT)).ok_or_else(|| format!("{core}: no box"))?;
    let within = |car: &CoarseCar, i: usize| at(car, i).cmpge(lo).all() && at(car, i).cmple(hi).all();
    let out: Vec<&str> = nodes.iter().filter(|&&i| !within(car, i)).map(|&i| car.nodes[i].name.as_str()).collect();
    let (frame, own): (Vec<usize>, Vec<usize>) = links.iter().partition(|&&i| out.contains(&car.beams[i].a.as_str()) || out.contains(&car.beams[i].b.as_str()));
    if links.is_empty() {
        return Err(format!("{part}: no frame to give"));
    }
    let sheets: Vec<_> = s.model.parts.iter().filter(|p| p.name != core && host.get(&p.name).is_some_and(|h| h == part)).collect();
    let steel = if frame.is_empty() {
        None
    } else {
        // Of the frame's tubes the heaviest says at what section it gives.
        let holds = |p: &&super::super::super::summary::FePart| {
            let size = p.box_hi_m.zip(p.box_lo_m).map(|(h, l)| (DVec3::from_array(h) - DVec3::from_array(l)).max_element())?;
            super::hull::strength(&[*p], size)
        };
        let steel = sheets.iter().filter_map(|p| holds(p)).max_by(f64::total_cmp).ok_or_else(|| format!("{part}: nothing says what its frame holds"))?;
        Some(give(car, &nodes, &frame, steel))
    };
    let each = if own.is_empty() { 0.0 } else { give(car, &nodes, &own, whole) };
    Ok((each, steel))
}

/// Rule B16: the parts that hold together by links that never give, with the largest first. Judged on
/// a design that says how it comes apart; the stock sedan's are reported.
pub(super) fn rule(car: &CoarseCar, judged: bool) -> Rule {
    let index: HashMap<&str, usize> = car.nodes.iter().enumerate().map(|(i, n)| (n.name.as_str(), i)).collect();
    let mut root: Vec<usize> = (0..car.nodes.len()).collect();
    fn top(root: &mut [usize], mut i: usize) -> usize {
        while root[i] != i {
            root[i] = root[root[i]];
            i = root[i];
        }
        i
    }
    for b in car.beams.iter().filter(|b| never(b)) {
        let (a, c) = (top(&mut root, index[b.a.as_str()]), top(&mut root, index[b.b.as_str()]));
        root[a] = c;
    }
    let mut lumps: HashMap<usize, Vec<usize>> = HashMap::new();
    for i in 0..car.nodes.len() {
        lumps.entry(top(&mut root, i)).or_default().push(i);
    }
    let mut stiff: Vec<(f64, String)> = lumps
        .values()
        .filter(|v| v.len() > 1)
        .map(|v| {
            let (lo, hi) = v.iter().fold((DVec3::MAX, DVec3::MIN), |(l, h), &i| (l.min(at(car, i)), h.max(at(car, i))));
            ((hi - lo).max_element(), car.nodes[v[0]].part.clone())
        })
        .collect();
    stiff.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    let list: Vec<String> = stiff.iter().map(|(m, n)| format!("{n} {m:.2} m")).collect();
    Rule {
        id: "B16".into(),
        quantity: "bodies held together by links that never give".into(),
        value: if list.is_empty() { "0".into() } else { format!("{} ({})", list.len(), list.join(", ")) },
        band: if judged { "0" } else { "reported" }.into(),
        pass: judged.then_some(list.is_empty()),
    }
}
