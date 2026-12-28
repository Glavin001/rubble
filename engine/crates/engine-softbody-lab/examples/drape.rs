//! Hangs a Kit car's outer panels, as sheets of their own metal (`engine-drape`), on a crash of the
//! node-beam solver, and records it for the replay page:
//!
//!     drape MOMENTS.json CAR.rskin CAR.panels.json OUT.json rest=NODES.json [smooth=1] [rounds=24]
//!
//! `MOMENTS.json` is what `crash_outlines ... --positions --moments` writes, `CAR.rskin` how the live
//! page hangs its drawing on the nodes, and `CAR.panels.json` the same car as the crash lab's `panels`
//! example cuts it. With `smooth` the panels go as they do on the live page today, which is what to hold
//! it against; `rounds` is how much work goes into each step. `NODES.json` is
//! what `jbeam_dump` writes.
use engine_crash::{model::Tri, Model};
use engine_crash_lab::{
    car::panels::Cut,
    record::{Recording, GROUND},
    shapes::slab,
};
use engine_drape::{Guard, Sheet};
use engine_softbody_authoring::flexskin::{eval, Skin, Vert};
use glam::{DVec3, Vec3};
use serde_json::Value;
use std::collections::HashMap;
use std::time::Instant;

/// In the place of a sheet's number, for the points of the triangles that have snapped.
const SNAPPED: usize = usize::MAX;

/// Which of the triangles of a recording have snapped. Some hang on two parts that come away from each other, as the
/// edge of a wing's drawing that is next to the wheel's: no metal reaches from the one to the other.
struct Snapped {
    /// Each with its number and the points that its corners were when it did.
    all: Vec<(usize, [u32; 3])>,
    yet: Vec<bool>,
}
impl Snapped {
    /// No metal or plastic of a car is drawn to twice its length; the least (m) is for triangles as small as a dent.
    const FAR: f32 = 2.0;
    const LEAST: f32 = 0.05;

    /// Whether a triangle that was built as `was` has snapped at `now`.
    fn has(was: [Vec3; 3], now: [Vec3; 3]) -> bool {
        (0..3).any(|k| {
            let [a, b] = [was, now].map(|x| x[k].distance(x[(k + 1) % 3]));
            b > Self::FAR * a && b > a + Self::LEAST
        })
    }

    /// Where its corners are then: as it was built, on the side that is drawn the least.
    fn at(was: [Vec3; 3], now: [Vec3; 3]) -> [Vec3; 3] {
        let long = |k: usize| now[k].distance(now[(k + 1) % 3]) - was[k].distance(was[(k + 1) % 3]);
        let k = (0..3).min_by(|&a, &b| long(a).total_cmp(&long(b))).unwrap();
        let frame = |x: [Vec3; 3]| {
            let [a, b, c] = [0, 1, 2].map(|j| x[(k + j) % 3]);
            let u = (b - a).normalize_or(Vec3::X);
            let up = u.cross(c - a).normalize_or(u.any_orthonormal_vector());
            [u, up.cross(u), up]
        };
        let (from, to) = (frame(was), frame(now));
        was.map(|x| {
            let off = x - was[k];
            now[k] + (0..3).map(|j| to[j] * from[j].dot(off)).sum::<Vec3>()
        })
    }
}

/// Points by the place that they are at.
struct Near {
    at: HashMap<[i32; 3], Vec<u32>>,
    x: Vec<Vec3>,
}
impl Near {
    const CELL: f32 = 0.03;
    fn key(p: Vec3) -> [i32; 3] {
        (p / Self::CELL).floor().as_ivec3().to_array()
    }
    fn new(x: Vec<Vec3>) -> Self {
        let mut at = HashMap::<_, Vec<u32>>::new();
        for (i, &p) in x.iter().enumerate() {
            at.entry(Self::key(p)).or_default().push(i as u32);
        }
        Near { at, x }
    }
    fn find(&self, p: Vec3) -> usize {
        let [a, b, c] = Self::key(p);
        let far = |i: &u32| self.x[*i as usize].distance_squared(p);
        for r in 1..4 {
            let mut best = None;
            for (i, j, k) in
                (-r..=r).flat_map(|i| (-r..=r).flat_map(move |j| (-r..=r).map(move |k| (i, j, k))))
            {
                let own = self.at.get(&[a + i, b + j, c + k]).into_iter().flatten();
                best = own
                    .copied()
                    .chain(best)
                    .min_by(|a, b| far(a).total_cmp(&far(b)));
            }
            if let Some(i) = best.filter(|i| far(i).sqrt() <= r as f32 * Self::CELL) {
                return i as usize;
            }
        }
        (0..self.x.len())
            .min_by(|&a, &b| far(&(a as u32)).total_cmp(&far(&(b as u32))))
            .unwrap()
    }
}

/// How a point hangs on the nodes: as the corner of the live drawing next to it does, so far off that.
struct Hung<'a> {
    on: &'a Vert,
    off: Vec3,
}
impl Hung<'_> {
    /// Where the corner is, and the frame it turns with.
    fn frame(v: &Vert, q: &[Vec3]) -> (Vec3, [Vec3; 3]) {
        let (x, _) = eval(&v.w, v.off, v.nrm, q);
        let (mut a, mut b) = (Vec3::ZERO, Vec3::ZERO);
        for &(n, _, da, db) in &v.w {
            a += q[n as usize] * da;
            b += q[n as usize] * db;
        }
        let up = a.cross(b).normalize_or_zero();
        let a = a.normalize_or_zero();
        (x, [a, up.cross(a), up])
    }
    fn new<'a>(on: &'a Vert, x: Vec3, rest: &[Vec3]) -> Hung<'a> {
        let (at, f) = Self::frame(on, rest);
        let off = x - at;
        Hung {
            on,
            off: Vec3::from(f.map(|a| a.dot(off))),
        }
    }
    fn at(&self, q: &[Vec3]) -> Vec3 {
        let (x, f) = Self::frame(self.on, q);
        x + f[0] * self.off.x + f[1] * self.off.y + f[2] * self.off.z
    }
}

fn points(v: &Value) -> Vec<Vec3> {
    let one = |p: &Value| Vec3::from([0, 1, 2].map(|k| p[k].as_f64().unwrap() as f32));
    v.as_array().unwrap().iter().map(one).collect()
}

/// Where the skin's nodes are as built, by what `jbeam_dump` wrote.
fn built(file: &str, skin: &Skin) -> Vec<Vec3> {
    let rest: Value = serde_json::from_slice(&std::fs::read(file).unwrap()).unwrap();
    let rest: HashMap<&str, Vec3> = rest["nodes"]
        .as_array()
        .unwrap()
        .iter()
        .map(|n| {
            (
                n["name"].as_str().unwrap(),
                Vec3::from([0, 1, 2].map(|k| n["position"][k].as_f64().unwrap() as f32)),
            )
        })
        .collect();
    skin.nodes.iter().map(|n| rest[n.as_str()]).collect()
}

/// Each point goes with the corner of its own part's drawing that is next to it, or else of any.
fn hang<'a>(m: &Model, cuts: &[Cut], skin: &'a Skin, rest: &[Vec3]) -> Vec<Option<Hung<'a>>> {
    let drawn = |v: &Vert| eval(&v.w, v.off, v.nrm, rest).0;
    let all: Vec<&Vert> = skin.meshes.iter().flat_map(|m| &m.verts).collect();
    let any = Near::new(all.iter().map(|v| drawn(v)).collect());
    let mut hung: Vec<Option<Hung>> = (0..m.points.len()).map(|_| None).collect();
    let mut far = 0.0f32;
    let outer: Vec<&str> = cuts.iter().map(|c| c.part.as_str()).collect();
    for (p, name) in m.parts.iter().enumerate() {
        let own = skin
            .mesh(name)
            .map(|m| (&m.verts, Near::new(m.verts.iter().map(drawn).collect())));
        let cage = cuts
            .iter()
            .filter(|c| c.part == *name)
            .flat_map(|c| &c.corners);
        for &i in m
            .tris
            .iter()
            .filter(|t| t.part as usize == p)
            .flat_map(|t| &t.v)
            .chain(cage)
        {
            if hung[i as usize].is_none() {
                let x = DVec3::from(m.points[i as usize]).as_vec3();
                let on = own.as_ref().map(|(v, near)| &v[near.find(x)]);
                // What the drawing leaves out goes with what is next to it.
                let on = on
                    .filter(|v| drawn(v).distance(x) < 0.05)
                    .unwrap_or_else(|| all[any.find(x)]);
                if outer.contains(&name.as_str()) {
                    far = far.max(drawn(on).distance(x));
                }
                hung[i as usize] = Some(Hung::new(on, x, rest));
            }
        }
    }
    println!(
        "hung on the nodes, {:.0} mm off the live drawing at most",
        1e3 * far
    );
    hung
}

/// What has become of each panel.
fn tell(sheets: &[(usize, &[u32], Sheet)], cuts: &[Cut]) {
    for (_, points, s) in sheets {
        let part = &cuts.iter().find(|c| c.points[..] == **points).unwrap().part;
        let [whole, cage] = s.whole();
        println!("  {part:22} {:5.1}% of its surface, {:5.1}% on its cage, creased {:4.1} rad/m, torn at {} points", 1e2 * whole, 1e2 * cage, s.creased(), s.torn.len());
    }
    let area: f32 = sheets.iter().map(|s| s.2.surface()).sum();
    let creased: f32 = sheets.iter().map(|s| s.2.creased() * s.2.surface()).sum();
    println!(
        "creased {:.2} rad/m, torn at {} points",
        creased / area,
        sheets.iter().map(|s| s.2.torn.len()).sum::<usize>()
    );
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let set = |k: &str| {
        args.iter()
            .find_map(|a| a.strip_prefix(k)?.strip_prefix('='))
    };
    let read = |k: usize| std::fs::read(&args[k]).unwrap_or_else(|e| panic!("{}: {e}", args[k]));
    let run: Value = serde_json::from_slice(&read(0)).unwrap();
    let skin = Skin::decode(&read(1)).unwrap();
    let (m, cuts): (Model, Vec<Cut>) = serde_json::from_slice(&read(2)).unwrap();
    let smooth = set("smooth").is_some();
    let rounds = set("rounds").map_or(24, |s| s.parse().unwrap());
    let moments = run["moments"].as_array().unwrap();
    let cars = run["node_names"].as_array().unwrap().len();
    // The skin's nodes among the solver's, for each car, and those as they were built.
    let order: Vec<Vec<usize>> = (0..cars)
        .map(|c| {
            let names: Vec<&str> = run["node_names"][c]
                .as_array()
                .unwrap()
                .iter()
                .map(|n| n.as_str().unwrap())
                .collect();
            let find = |n: &String| {
                names
                    .iter()
                    .position(|m| m == n)
                    .unwrap_or_else(|| panic!("no node {n}"))
            };
            skin.nodes.iter().map(find).collect()
        })
        .collect();
    let nodes = |moment: &Value, c: usize| -> Vec<Vec3> {
        let x = points(&moment["positions"][c]);
        order[c].iter().map(|&i| x[i]).collect()
    };
    let rest = built(set("rest").expect("rest=NODES.json"), &skin);
    let hung = hang(&m, &cuts, &skin, &rest);
    let mut both = Model {
        materials: m.materials.clone(),
        ..Default::default()
    };
    for c in 0..cars {
        both.points.extend(&m.points);
        both.parts.extend(m.parts.iter().cloned());
        both.tris.extend(m.tris.iter().map(|t| Tri {
            v: t.v.map(|i| i + (c * m.points.len()) as u32),
            part: t.part + (c * m.parts.len()) as u16,
            ..*t
        }));
    }
    slab(&mut both, GROUND, [0.0, -0.05, 0.0], [40.0, 0.1, 40.0]);
    let blocks = run["boxes"].as_array().unwrap().iter().map(points);
    let blocks: Vec<Vec<Vec3>> = blocks.collect();
    for b in &blocks {
        let [at, size] = [b[0], 2.0 * b[1]].map(|v| v.as_dvec3().to_array());
        slab(&mut both, "wall_block", at, size);
    }
    let title = if smooth {
        "Node-beam, today's skin"
    } else {
        "Node-beam, sheet-metal skin"
    };
    let mut rec = Recording::new(title, "", &both);
    let n = m.points.len();
    (0..cars).for_each(|c| rec.car(&(c * n..(c + 1) * n)));
    rec.paint_cars();
    let mut guards = vec![Guard::Ground {
        up: Vec3::Y,
        at: 0.0,
    }];
    for b in &blocks {
        guards.push(Guard::Block {
            middle: b[0],
            half: b[1],
        });
    }
    let mut sheets: Vec<(usize, &[u32], Sheet)> = (0..cars)
        .flat_map(|c| {
            cuts.iter()
                .map(move |p| (c, &p.points[..], Sheet::new(&p.panel)))
        })
        .collect();
    let corners: Vec<&[u32]> = (0..cars)
        .flat_map(|_| cuts.iter().map(|p| &p.corners[..]))
        .collect();
    let (mut worst, mut spent) = (0.0f64, 0.0);
    // The recording's points after the model's: the sheet that each was torn in, and its point there.
    let mut torn: Vec<(usize, usize)> = Vec::new();
    let as_built: Vec<Vec3> = (both.points.iter())
        .map(|&x| DVec3::from(x).as_vec3())
        .collect();
    let mut snapped = Snapped {
        all: Vec::new(),
        yet: vec![false; both.tris.len()],
    };
    let still: Vec<Vec3> = both.points[cars * n..]
        .iter()
        .map(|&x| DVec3::from(x).as_vec3())
        .collect();
    for moment in moments {
        let at = moment["after_impact_ms"].as_f64().unwrap() / 1e3;
        let mut x: Vec<Vec3> = Vec::new();
        for c in 0..cars {
            let q = nodes(moment, c);
            x.extend(
                hung.iter()
                    .map(|h| h.as_ref().map_or(Vec3::ZERO, |h| h.at(&q))),
            );
        }
        if !smooth {
            let began = Instant::now();
            for ((c, _, s), corners) in sheets.iter_mut().zip(&corners) {
                let to: Vec<Vec3> = corners.iter().map(|&i| x[*c * n + i as usize]).collect();
                s.step(&to, &guards, rounds);
            }
            let took = 1e3 * began.elapsed().as_secs_f64();
            (worst, spent) = (worst.max(took), spent + took);
        }
        x.extend(&still);
        let mut tris: Vec<[u32; 3]> = both.tris.iter().map(|t| t.v).collect();
        let mut from = Vec::new();
        if !smooth {
            for (k, (_, points, s)) in sheets.iter().enumerate() {
                let known = torn.iter().filter(|t| t.0 == k).count();
                torn.extend((known..s.torn.len()).map(|i| (k, points.len() + i)));
            }
            let extra = x.len() as u32;
            let place: HashMap<(usize, usize), u32> =
                torn.iter().zip(extra..).map(|(&t, i)| (t, i)).collect();
            let to = |k: usize, i: u32| {
                let (c, points, _) = &sheets[k];
                let built = points.get(i as usize);
                built.map_or_else(|| place[&(k, i as usize)], |p| (*c * n) as u32 + p)
            };
            for &(k, i) in &torn {
                if k == SNAPPED {
                    from.push(snapped.all[i / 3].1[i % 3]);
                    x.push(Vec3::ZERO);
                    continue;
                }
                let s = &sheets[k].2;
                x.push(s.x[i]);
                from.push(to(k, s.torn[i - sheets[k].1.len()]));
            }
            for (k, (c, points, s)) in sheets.iter().enumerate() {
                let base = (*c * n) as u32;
                points
                    .iter()
                    .zip(&s.x)
                    .for_each(|(&i, &at)| x[(base + i) as usize] = at);
                // Its triangles are in a row in the model, in the order of the sheet's.
                let own = base + points[0]..=base + points[points.len() - 1];
                let at = both
                    .tris
                    .iter()
                    .position(|t| own.contains(&t.v[0]))
                    .unwrap();
                let now = s.t.iter().map(|t| t.map(|i| to(k, i)));
                now.zip(&mut tris[at..]).for_each(|(t, old)| *old = t);
            }
            for (k, t) in tris.iter().enumerate() {
                let was = both.tris[k].v.map(|i| as_built[i as usize]);
                if !snapped.yet[k] && Snapped::has(was, t.map(|i| x[i as usize])) {
                    snapped.yet[k] = true;
                    torn.extend((0..3).map(|c| (SNAPPED, 3 * snapped.all.len() + c)));
                    snapped.all.push((k, *t));
                    from.extend(t);
                    x.extend([Vec3::ZERO; 3]);
                }
            }
            for (i, _) in (torn.iter().enumerate()).filter(|(_, t)| t.0 == SNAPPED && t.1 % 3 == 0)
            {
                let k = snapped.all[torn[i].1 / 3].0;
                let was = both.tris[k].v.map(|i| as_built[i as usize]);
                let now = Snapped::at(was, tris[k].map(|i| x[i as usize]));
                for (c, at) in now.into_iter().enumerate() {
                    let point = extra as usize + i + c;
                    x[point] = at;
                    tris[k][c] = point as u32;
                }
            }
        }
        let shown = tris
            .iter()
            .zip(&both.tris)
            .filter(|(_, t)| both.parts[t.part as usize] != GROUND);
        let shown = shown.map(|(t, _)| *t).collect();
        rec.moment(at, x.iter().map(|x| x.as_dvec3()).collect(), &from, shown);
    }
    println!(
        "the panels took {:.1} ms a frame, {worst:.1} at most, on one core",
        spent / moments.len() as f64
    );
    if !smooth {
        println!("{} triangles snapped", snapped.all.len());
        tell(&sheets, &cuts);
    }
    rec.save(std::path::Path::new(&args[3])).unwrap();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_snapped_triangle_keeps_its_shape_on_one_side() {
        let was = [Vec3::ZERO, 0.1 * Vec3::X, 0.08 * Vec3::Z];
        let pressed = [Vec3::ZERO, 0.11 * Vec3::X, 0.05 * Vec3::Z];
        assert!(!Snapped::has(was, pressed));
        // Its last corner went off with another part.
        let now = [Vec3::Y, Vec3::Y + 0.1 * Vec3::X, Vec3::new(3.0, 1.0, 9.0)];
        assert!(Snapped::has(was, now));
        let at = Snapped::at(was, now);
        assert!(at[0].distance(now[0]) < 1e-6 && at[1].distance(now[1]) < 1e-6);
        assert!((at[2].distance(at[0]) - 0.08).abs() < 1e-6);
        assert!((at[2].distance(at[1]) - was[2].distance(was[1])).abs() < 1e-6);
    }
}
