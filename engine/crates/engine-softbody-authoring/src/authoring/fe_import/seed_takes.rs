//! Which seeds a placement takes, and a ladder frame's count from them (rulebook 12.ao).

use super::classify::{self, Classification, Kind};
use super::summary::Summary;
use super::nodes::{Cands, GROUND_CLEAR, MIN_SEP, SNAP};
use glam::DVec3;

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
    for h in s.model.hard_points.iter().filter(|h| !super::local_points::is_local(&h.name) && !(first && h.name.starts_with("declared_"))) {
        if let Some(classify::Host::Group(g)) = s.part_index.get(&h.part).map(|&i| cls.host[i]) {
            seeds[g].push(DVec3::from_array(h.pos_m));
            tags[g].push(format!("hard point {}", h.name));
        }
    }
}

/// With `FE_DECLARED_FIRST=1` (off by default) the declared hard points alone (`declared_*`, a
/// twin's reference node sites), seeded before every hardware site, which then share them: the
/// sites first left 24 of the mid-size twin's 63 declared nodes to a hinge or mount at the
/// kit's own place (reference nodes a median 13 mm from the twin's; first, 8 mm).
pub fn declared_seeds(s: &Summary, cls: &Classification, seeds: &mut [Vec<DVec3>], tags: &mut [Vec<String>]) {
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
