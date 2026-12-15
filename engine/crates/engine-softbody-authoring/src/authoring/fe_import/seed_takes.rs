//! Which seeds a placement takes, and a ladder frame's count from them (rulebook 12.ao).

use super::classify::{self, Classification, Kind};
use super::summary::Summary;
use super::nodes::{Cands, GROUND_CLEAR, MIN_SEP, SNAP};
use glam::DVec3;

mod longitudinal;
mod transverse;

/// Which of `seeds` [`fps_in`] takes for a structure of `budget` units (`mirror` as there):
/// per seed the units it took (0: skipped, within [`MIN_SEP`] of a node taken or past the
/// budget). The same loop as [`fps_in`]'s seeds (the node-use table, `reduce::node_use`).
pub fn seed_takes(c: &Cands, seeds: &[DVec3], budget: usize, mirror: bool) -> Vec<usize> {
    let pts = &c.grid.pts;
    let mut dist: Vec<f64> = vec![f64::MAX; pts.len()];
    let mut count = 0usize;
    let mut out = vec![0usize; seeds.len()];
    for (k, &sd) in seeds.iter().enumerate() {
        let sd = if mirror { DVec3::new(sd.x.abs(), sd.y, sd.z) } else { sd };
        let Some((i, _)) = c.grid.nearest(sd, 0.5) else { continue };
        let i = i as usize;
        if (mirror && pts[i].x <= -SNAP) || pts[i].y < GROUND_CLEAR || dist[i] < MIN_SEP || count + 1 > budget {
            continue;
        }
        let q = if mirror && pts[i].x.abs() < SNAP { DVec3::new(0.0, pts[i].y, pts[i].z) } else { pts[i] };
        let u = if mirror && q.x != 0.0 { 2 } else { 1 };
        count += u;
        out[k] = u;
        let m = DVec3::new(-q.x, q.y, q.z);
        for (j, p) in pts.iter().enumerate() {
            let d = p.distance(q).min(if mirror { p.distance(m) } else { f64::MAX });
            if d < dist[j] {
                dist[j] = d;
            }
        }
    }
    out
}

/// A ladder frame's count holds every seed (rulebook 12.ao). Its mounts, bolts and hub links
/// come first; on the Silverado they spent the count, so its rails kept 12 of their 36
/// station nodes and had no chord under the cab (Y1 0.39, Y5 0.83). A frame has no count
/// band (N2, N3 are the unibody's), so its count grows by the units of the seeds a
/// structure of `st` units leaves out. `FE_FRAME_SEEDS=0` turns it off (a measurement).
pub fn frame_short(kind: Kind, c: &Cands, seeds: &[DVec3], st: usize, mirror: bool) -> Option<usize> {
    if kind != Kind::Frame || std::env::var("FE_FRAME_SEEDS").is_ok_and(|v| v == "0") {
        return None;
    }
    let want: usize = seed_takes(c, seeds, usize::MAX / 2, mirror).iter().sum();
    let got: usize = seed_takes(c, seeds, st, mirror).iter().sum();
    (want > got).then(|| want - got)
}

/// A kit vehicle's hard points (`Model::hard_points`): seeds of the group that hosts the part each
/// is on; `after` says whether this call comes after the members' and the side frame's seeds.
/// They are placed before them by default; with `FE_HARD_AFTER=1` (off by default) after, so a
/// kit's joints take what the members leave of the count (before: 61 of the mid-size twin's 133
/// structure nodes were joints and 14 members; the measured car's 75 members).
pub fn hard_point_seeds(s: &Summary, cls: &Classification, seeds: &mut [Vec<DVec3>], tags: &mut [Vec<String>], after: bool) {
    if after != std::env::var("FE_HARD_AFTER").is_ok_and(|v| v == "1") {
        return;
    }
    let first = std::env::var("FE_DECLARED_FIRST").is_ok_and(|v| v == "1");
    let mut points: Vec<_> = s.model.hard_points.iter().collect();
    if !first && !after && super::kit_car::contact_skin::fit::enabled(s) {
        longitudinal::prioritize(&mut points);
    }
    for h in points.into_iter().filter(|h| !super::local_points::is_local(&h.name) && !(first && h.name.starts_with("declared_"))) {
        if let Some(classify::Host::Group(g)) = s.part_index.get(&h.part).map(|&i| cls.host[i]) {
            seeds[g].push(DVec3::from_array(h.pos_m));
            tags[g].push(format!("hard point {}", h.name));
        }
    }
    if std::env::var("FE_FLOOR_WELDS").is_ok_and(|v| v == "1") {
        transverse::seed(s, cls, seeds, tags);
    }
}

/// The nodes group `g`'s count lacks for its seeds to stand, and why: a frame's every seed
/// ([`frame_short`]), else a body's declared reference nodes ([`declared_short`]).
pub fn count_short(s: &Summary, cls: &Classification, g: usize, c: &Cands, seeds: &[DVec3], st: usize, mirror: bool) -> Option<(usize, String)> {
    let kind = cls.groups[g].kind;
    if let Some(k) = frame_short(kind, c, seeds, st, mirror) {
        return Some((k, format!("Y1: {k} nodes added to the frame's count so every seed stands (its members' stations after its mounts, rulebook 12.ao)")));
    }
    declared_short(s, cls, g, c, seeds, st, mirror).map(|k| (k, format!("{k} nodes added to the count so every declared reference node stands (FE_DECLARED_HOLD)")))
}

/// With `FE_DECLARED_FIRST=1` and `FE_DECLARED_HOLD=1` (off by default): the count of group `g`
/// holds every declared hard point it hosts (they lead its seeds), as a frame's holds every seed
/// (rulebook 12.ao). The units the declared points lack at `st`, or None. A twin's declared
/// reference nodes past the count were dropped in the order of their parts' names: with its
/// reference's skin nodes declared too, the mid-size twin's roof rails, strut tower top and
/// tunnel had no node.
pub fn declared_short(s: &Summary, cls: &Classification, g: usize, c: &Cands, seeds: &[DVec3], st: usize, mirror: bool) -> Option<usize> {
    let on = |k: &str| std::env::var(k).is_ok_and(|v| v == "1");
    if !on("FE_DECLARED_FIRST") || !on("FE_DECLARED_HOLD") {
        return None;
    }
    let nd = s.model.hard_points.iter().filter(|h| h.name.starts_with("declared_") && matches!(s.part_index.get(&h.part).map(|&i| cls.host[i]), Some(classify::Host::Group(q)) if q == g)).count();
    let head = &seeds[..nd.min(seeds.len())];
    let want: usize = seed_takes(c, head, usize::MAX / 2, mirror).iter().sum();
    let got: usize = seed_takes(c, head, st, mirror).iter().sum();
    (want > got).then(|| want - got)
}

/// With `FE_DECLARED_FIRST=1` and `FE_DECLARED_ONLY=1` (off by default; a measurement): the
/// body's count is exactly the units its declared reference nodes take, so a twin's body stands
/// on its reference's nodes and no others (no sites, members or skin of its own past them) and its
/// chords are its own steel on the reference's layout. With every reference node declared
/// (`fit_points.py --skin-nodes`) the twin's layout is its reference's; the rail's chords on two
/// nodes 2 to 5 cm from the reference's took 130 kN from the strut tower's diagonal.
pub fn declared_only(s: &Summary, cls: &Classification, g: usize, c: &Cands, seeds: &[DVec3], mirror: bool, budget: &mut super::budget::Budget) -> Option<usize> {
    let on = |k: &str| std::env::var(k).is_ok_and(|v| v == "1");
    if !on("FE_DECLARED_FIRST") || !on("FE_DECLARED_ONLY") || cls.groups[g].kind != Kind::Body {
        return None;
    }
    let nd = s.model.hard_points.iter().filter(|h| h.name.starts_with("declared_") && matches!(s.part_index.get(&h.part).map(|&i| cls.host[i]), Some(classify::Host::Group(q)) if q == g)).count();
    let want: usize = seed_takes(c, &seeds[..nd.min(seeds.len())], usize::MAX / 2, mirror).iter().sum();
    budget.only(g, want, format!("{want} nodes: the declared reference nodes alone, no skin of its own (FE_DECLARED_ONLY)"));
    Some(want)
}

/// With `FE_DECLARED_FIRST=1` (off by default) the declared hard points alone (`declared_*`, a
/// twin's reference node sites), seeded before every hardware site, which then share them: the
/// sites first left 24 of the mid-size twin's 63 declared nodes to a hinge or mount at the
/// kit's own place (reference nodes a median 13 mm from the twin's; first, 8 mm).
pub fn declared_seeds(s: &Summary, cls: &Classification, seeds: &mut [Vec<DVec3>], tags: &mut [Vec<String>]) {
    // (and the snap's held places, `FE_DECLARED_STAY=1`)
    super::skin_snap::set_held(s);
    if !std::env::var("FE_DECLARED_FIRST").is_ok_and(|v| v == "1") {
        return;
    }
    for h in s.model.hard_points.iter().filter(|h| h.name.starts_with("declared_")) {
        if let Some(classify::Host::Group(g)) = s.part_index.get(&h.part).map(|&i| cls.host[i]) {
            seeds[g].push(DVec3::from_array(h.pos_m));
            tags[g].push(format!("hard point {}", h.name));
        }
    }
}
