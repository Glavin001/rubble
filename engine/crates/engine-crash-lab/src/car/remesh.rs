//! Cuts a sheet into triangles of about one size, with a corner wherever something is joined to
//! it. Its shape decides where the others go: nothing of the true surface or outline is left
//! further than a set share of a cell from the triangles, so folds larger than that stay.

use super::net::{key, on_line, Mesh, Net, Seek};
use glam::DVec3;

/// How far off the true surface triangles may be, as a share of their size.
const OFF: f64 = 0.12;
/// A bend sharper than this has its points moved only along it (its cosine).
const BEND: f64 = 0.82;

/// The mesh, and where each of `held` ended up in it.
pub fn remesh(from: &Mesh, held: &[DVec3], size: f64) -> (Mesh, Vec<u32>) {
    let mut net = Net::new(from, 0.25 * size);
    let held: Vec<u32> = held.iter().map(|&p| hold(&mut net, p)).collect();
    let seek = Seek::new(from);
    let rim = Rim::new(&net);
    for round in 0..8 {
        // Coarse by degrees, so that no step is a leap.
        let want = size * [0.5, 0.7, 0.85, 1.0, 1.0, 1.0, 1.0, 1.0][round];
        // First what costs next to nothing, so that bends keep their place where they can.
        for share in [0.2, 1.0] {
            join_short(&mut net, 0.75 * want, size, share * OFF * size, &seek, &rim);
        }
        if round > 2 {
            cut_long(&mut net, 1.42 * size, &seek, &rim);
        }
        lay(&mut net, size);
        smooth(&mut net, &seek, &rim, size);
        lay(&mut net, size);
    }
    let (mesh, to) = net.done();
    let held = held
        .iter()
        .map(|&i| {
            to[i as usize].unwrap_or_else(|| panic!("held at {}, which is gone", net.x[i as usize]))
        })
        .collect();
    (mesh, held)
}

/// A mesh with every side halved that is longer than `size`, the longest first, and laid evenly. Its
/// surface and outline stay what they are.
pub fn finer(from: &Mesh, size: f64) -> Mesh {
    let mut net = Net::new(from, size);
    loop {
        let mut long: Vec<_> = net
            .edges()
            .into_iter()
            .map(|e| (net.length(e), e))
            .collect();
        long.retain(|l| l.0 > size);
        if long.is_empty() {
            return net.done().0;
        }
        long.sort_by(|a, b| b.0.total_cmp(&a.0));
        // Those much shorter than the longest are halves of what is still to come.
        let least = 0.7 * long[0].0;
        for (_, e) in long.into_iter().take_while(|l| l.0 > least) {
            let mid = (net.x[e[0] as usize] + net.x[e[1] as usize]) / 2.0;
            net.cut(e, mid);
        }
        lay(&mut net, size);
    }
}

/// Puts a point that will stay where it is on the mesh at the place nearest `p`.
fn hold(net: &mut Net, p: DVec3) -> u32 {
    let (q, k) = {
        let mesh = Mesh {
            x: net.x.clone(),
            t: net.t.iter().map(|t| t.expect("nothing gone yet")).collect(),
        };
        let (q, _, k) = Seek::new(&mesh).near(p);
        (q, k as u32)
    };
    let t = net.tri(k);
    let far = |i: &u32| net.x[*i as usize].distance(q);
    let near = t.into_iter().min_by(|a, b| far(a).total_cmp(&far(b)));
    let near = near.unwrap();
    let side = (0..3).map(|c| net.length([t[c], t[(c + 1) % 3]]));
    let side = side.fold(f64::MAX, f64::min);
    let i = if net.held[near as usize] {
        near
    } else if far(&near) < 0.4 * side && net.moved(near, q).is_some() {
        net.go(near, q);
        near
    } else {
        // On a side or next to one, it cuts it.
        let off = |c: &usize| {
            let [a, b] = [t[*c], t[(c + 1) % 3]].map(|i| net.x[i as usize]);
            on_line(q, a, b).distance(q)
        };
        let c = (0..3).min_by(|a, b| off(a).total_cmp(&off(b))).unwrap();
        if off(&c) < 0.2 * side {
            net.cut(key(t[c], t[(c + 1) % 3]), q)
        } else {
            net.poke(k, q)
        }
    };
    net.held[i as usize] = true;
    i
}

/// Draws short sides together, the shortest first.
fn join_short(net: &mut Net, short: f64, size: f64, most: f64, seek: &Seek, rim: &Rim) {
    loop {
        let all = net.edges().into_iter().map(|e| (net.length(e), e));
        let mut all: Vec<(f64, [u32; 2])> = all.filter(|e| e.0 < short).collect();
        all.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut busy = vec![false; net.x.len()];
        let mut done = 0;
        for (_, e) in all {
            if e.iter().any(|&i| busy[i as usize]) {
                continue;
            }
            let Some((e, p)) = best_join(net, e, 1.5 * size, most, seek, rim) else {
                continue;
            };
            for i in net.around(e[0]).into_iter().chain(e) {
                busy[i as usize] = true;
            }
            net.join(e, p);
            done += 1;
        }
        if done == 0 {
            break;
        }
    }
}

/// Which end goes into which, and where to, so as to stay nearest the true surface.
fn best_join(
    net: &Net,
    e: [u32; 2],
    long: f64,
    most: f64,
    seek: &Seek,
    rim: &Rim,
) -> Option<([u32; 2], DVec3)> {
    let held = e.map(|i| net.held[i as usize]);
    let edge = e.map(|i| !net.rim_at(i).is_empty());
    if held[0] && held[1] {
        return None;
    }
    let along = net.rim.contains_key(&e);
    // The one that may move less stays.
    let swap = held[0] || (edge[0] && !edge[1] && !held[1]);
    let (e, held, edge) = if swap {
        ([e[1], e[0]], [held[1], held[0]], [edge[1], edge[0]])
    } else {
        (e, held, edge)
    };
    if edge[0] && !along {
        return None;
    }
    let [a, b] = e.map(|i| net.x[i as usize]);
    let mid = 0.5 * (a + b);
    let to = if held[1] || (edge[1] && !edge[0]) {
        vec![b]
    } else if along {
        vec![rim.near(mid), a, b]
    } else {
        vec![seek.near(mid).0, a, b]
    };
    let tries = to.into_iter().filter_map(|p| {
        let d = net.joined(e, p, long, most)?;
        Some((d, p))
    });
    let best = tries.min_by(|a, b| a.0.total_cmp(&b.0));
    best.map(|(_, p)| (e, p))
}

fn cut_long(net: &mut Net, long: f64, seek: &Seek, rim: &Rim) {
    loop {
        let all = net.edges().into_iter().map(|e| (net.length(e), e));
        let mut all: Vec<(f64, [u32; 2])> = all.filter(|e| e.0 > long).collect();
        if all.is_empty() {
            break;
        }
        all.sort_by(|a, b| b.0.total_cmp(&a.0));
        for (_, e) in all {
            if net.both(e).is_empty() {
                continue;
            }
            let mid = 0.5 * (net.x[e[0] as usize] + net.x[e[1] as usize]);
            let p = if net.rim.contains_key(&e) {
                rim.near(mid)
            } else {
                seek.near(mid).0
            };
            // Where the way round is long, cut the straight side instead.
            let p = if p.distance(mid) < 0.25 * long {
                p
            } else {
                mid
            };
            net.cut(e, p);
        }
    }
}

/// 1 for an equal-sided triangle, 0 for a needle.
pub fn shape([a, b, c]: [DVec3; 3]) -> f64 {
    let sum = a.distance_squared(b) + b.distance_squared(c) + c.distance_squared(a);
    2.0 * 3f64.sqrt() * (b - a).cross(c - a).length() / sum.max(1e-18)
}

/// Lays each side between two triangles the better of its two ways: even triangles, close to the
/// true surface.
fn lay(net: &mut Net, size: f64) {
    for _ in 0..4 {
        let mut done = 0;
        for e in net.edges() {
            if net.at[e[0] as usize].is_empty() || net.both(e).len() != 2 {
                continue;
            }
            let Some((far, who)) = net.other_way(e) else {
                continue;
            };
            let old = who.map(|k| net.tri(k));
            let new = net.turned(far, who);
            let mean = net.normal(old[0]) + net.normal(old[1]);
            let flat = |t: [u32; 3]| {
                let n = net.normal(t);
                n.dot(mean) > 0.3 * n.length() * mean.length()
            };
            if !new.iter().all(|&t| flat(t)) || net.length(far) > 1.5 * size {
                continue;
            }
            let worth = |t: [[u32; 3]; 2]| {
                let [a, b] = t.map(|t| shape(net.corners(t)));
                a.min(b) - 4.0 * net.off(who, t) / size
            };
            if worth(new) > worth(old) + 0.03 {
                net.turn(who, new);
                done += 1;
            }
        }
        if done == 0 {
            break;
        }
    }
}

/// Evens the points out over the surface, and along its outline and bends.
fn smooth(net: &mut Net, seek: &Seek, rim: &Rim, size: f64) {
    for _ in 0..3 {
        for i in 0..net.x.len() as u32 {
            if net.at[i as usize].is_empty() || net.held[i as usize] {
                continue;
            }
            let edge = net.rim_at(i);
            let bend = net.bends_at(i, BEND);
            let along = if !edge.is_empty() { &edge } else { &bend };
            if !matches!(along.len(), 0 | 2) {
                continue;
            }
            let near: Vec<u32> = if along.is_empty() {
                net.around(i).into_iter().collect()
            } else {
                let other = |e: &[u32; 2]| e[(e[0] == i) as usize];
                along.iter().map(other).collect()
            };
            let mean = near.iter().map(|&j| net.x[j as usize]).sum::<DVec3>() / near.len() as f64;
            let at = net.x[i as usize];
            let to = if !edge.is_empty() {
                rim.near(0.5 * (at + mean))
            } else if along.is_empty() {
                seek.near(0.5 * (at + mean)).0
            } else {
                let [a, b] = [near[0], near[1]].map(|j| net.x[j as usize]);
                let on = [on_line(mean, at, a), on_line(mean, at, b)];
                on[(on[1].distance(mean) < on[0].distance(mean)) as usize]
            };
            let was = net.moved(i, at).unwrap_or(0.0);
            if net
                .moved(i, to)
                .is_some_and(|d| d < was.max(0.5 * OFF * size))
            {
                net.go(i, to);
            }
        }
    }
}

/// The true outline, to keep points on.
struct Rim(Vec<[DVec3; 2]>);

impl Rim {
    fn new(net: &Net) -> Self {
        let ends = |e: &[u32; 2]| e.map(|i| net.x[i as usize]);
        Rim(net.rim.keys().map(ends).collect())
    }
    fn near(&self, p: DVec3) -> DVec3 {
        let all = self.0.iter().map(|&[a, b]| on_line(p, a, b));
        all.min_by(|a, b| a.distance(p).total_cmp(&b.distance(p)))
            .unwrap_or(p)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two triangles that lie on each other go with the side that they share. A held corner that is in
    /// no other would be left with none.
    #[test]
    fn a_corner_keeps_a_triangle() {
        let x = [
            [0.0, 0.0],
            [0.01, 0.0],
            [0.0, 0.01],
            [-0.01, 0.0],
            [0.0, -0.01],
        ];
        let m = Mesh {
            x: x.map(|[x, y]| DVec3::new(x, y, 0.0)).to_vec(),
            t: vec![[0, 1, 2], [1, 0, 2], [0, 3, 4]],
        };
        let mut net = Net::new(&m, 0.01);
        assert!(net.joined([1, 0], m.x[0], 1.0, 1.0).is_some());
        net.held[2] = true;
        assert_eq!(net.joined([1, 0], m.x[0], 1.0, 1.0), None);
    }

    /// A sheet bent square, with a hole and held points, cut coarser.
    #[test]
    fn a_bent_sheet_with_a_hole() {
        let (n, d) = (40, 0.025);
        let mut m = Mesh::default();
        for j in 0..=n {
            for i in 0..=n {
                let (u, v) = (i as f64 * d, j as f64 * d);
                let q = (v - 0.5).max(0.0);
                m.x.push(DVec3::new(u, v.min(0.5), q));
            }
        }
        for j in 0..n {
            for i in 0..n {
                if (12..20).contains(&i) && (4..12).contains(&j) {
                    continue;
                }
                let a = j * (n + 1) + i;
                let [a, b, c, e] = [a, a + 1, a + n + 2, a + n + 1].map(|i| i as u32);
                m.t.extend([[a, b, c], [a, c, e]]);
            }
        }
        m.pack();
        let held = [
            DVec3::new(0.61, 0.33, 0.0),
            DVec3::new(0.2, 0.5, 0.21),
            DVec3::new(1.0, 0.31, 0.0),
        ];
        let (out, ids) = remesh(&m, &held, 0.15);
        for (&i, p) in ids.iter().zip(held) {
            assert!(out.x[i as usize].distance(p) < 1e-9);
        }
        let area = out.area() / m.area();
        let on = out.on();
        let long: Vec<f64> = on
            .keys()
            .map(|e| out.x[e[0] as usize].distance(out.x[e[1] as usize]))
            .collect();
        let worst = out.t.iter().map(|&t| shape(out.corners(t)));
        let worst = worst.fold(1.0, f64::min);
        let (lo, hi) = long
            .iter()
            .fold((9.0f64, 0.0f64), |a, &l| (a.0.min(l), a.1.max(l)));
        println!(
            "{} triangles, area {area:.4}, sides {lo:.3} to {hi:.3}, worst {worst:.2}",
            out.t.len()
        );
        assert!((area - 1.0).abs() < 0.01);
        assert!(lo > 0.04 && hi < 0.25 && worst > 0.4);
        assert!(on.values().all(|w| w.len() <= 2));
        // Each is close to the other, all over.
        for (a, b) in [(&m, &out), (&out, &m)] {
            let seek = Seek::new(b);
            let off = a.x.iter().map(|&p| seek.near(p).1).fold(0.0, f64::max);
            println!("off {:.1} mm", off * 1e3);
            assert!(off < OFF * 0.15);
        }
    }
}
