//! Measurement only (docs/hoisted-detection.md §2): how long a contact candidate list
//! built once stays valid, from a node dump (vehicle_lab HOIST_DUMP: states one substep
//! apart). std only:
//!   rustc -O -o out/hoist-validity tools/hoisted-detection/validity.rs
//!   out/hoist-validity DUMP [MARGINS_CM]
//! A list "set(t0, m)" holds every (point, triangle) pair whose point is within the
//! triangle's box padded by base + m (L-infinity), base = the band + CLIP_DEPTH (the walk's
//! pad without travel). Today's tests at step t need set(t, 0). A list built at t0 is
//! valid at t while set(t, 0) is inside set(t0, m) (exact), and each criterion below
//! says when it would rebuild:
//!   global   max point displacement + max triangle-vertex displacement > m (Verlet)
//!   carpair  per ordered pair of cars: the partner's points' and the owner's triangles' motion
//!            relative to their own car's mean translation, plus the cars' relative translation
//!   pair     some pair outside the list could have closed: D(t0) - base <= rel
//!            (the point's largest displacement relative to a vertex of its triangle since t0)
//! Car against car: every car's contact points against every other car's triangles.
//! Self: every car's self contacters against its own triangles, the triangle's nodes left out.
use std::collections::{HashMap, HashSet};

const CLIP_DEPTH: f32 = 0.1;

struct Dump {
    counts: Vec<usize>,
    offs: Vec<usize>,
    tris: Vec<[u32; 3]>,
    cands: Vec<u32>,
    cps: Vec<u32>,
    range: f32,
    band: f32,
    states: Vec<Vec<[f32; 3]>>,
}

fn load(path: &str) -> Dump {
    let b = std::fs::read(path).unwrap();
    let w: Vec<u32> = b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    let mut i = 0;
    let mut next = || {
        i += 1;
        w[i - 1]
    };
    let nv = next() as usize;
    let counts: Vec<usize> = (0..nv).map(|_| next() as usize).collect();
    let nt = next() as usize;
    let tris: Vec<[u32; 3]> = (0..nt).map(|_| [next(), next(), next()]).collect();
    let nc = next() as usize;
    let cands: Vec<u32> = (0..nc).map(|_| next()).collect();
    let np = next() as usize;
    let mut cps: Vec<u32> = (0..np).map(|_| next()).collect();
    let range = f32::from_bits(next());
    let band = f32::from_bits(next());
    let total: usize = counts.iter().sum();
    let body = &w[i..];
    let n = body.len() / (3 * total);
    let states = (0..n)
        .map(|s| {
            (0..total)
                .map(|k| {
                    let a = (s * total + k) * 3;
                    [
                        f32::from_bits(body[a]),
                        f32::from_bits(body[a + 1]),
                        f32::from_bits(body[a + 2]),
                    ]
                })
                .collect()
        })
        .collect();
    let mut offs = vec![0];
    for c in &counts {
        offs.push(offs.last().unwrap() + c);
    }
    if cps.is_empty() {
        // (Every triangle node and contacter.)
        let mut s: HashSet<u32> = cands.iter().copied().collect();
        for t in &tris {
            s.extend(t);
        }
        cps = s.into_iter().collect();
        cps.sort();
    }
    Dump {
        counts,
        offs,
        tris,
        cands,
        cps,
        range,
        band,
        states,
    }
}

fn dist(a: [f32; 3], b: [f32; 3]) -> f32 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Car,
    SelfC,
}

impl Dump {
    fn cars(&self) -> usize {
        self.counts.len()
    }
    fn base(&self, k: Kind) -> f32 {
        (if k == Kind::Car { self.band } else { self.range }) + CLIP_DEPTH
    }
    fn points(&self, k: Kind) -> &[u32] {
        if k == Kind::Car {
            &self.cps
        } else {
            &self.cands
        }
    }
    fn tri_box(&self, s: usize, car: usize, t: usize) -> ([f32; 3], [f32; 3]) {
        let p = &self.states[s];
        let o = self.offs[car];
        let n = self.tris[t];
        let mut lo = [f32::MAX; 3];
        let mut hi = [f32::MIN; 3];
        for &v in &n {
            let q = p[o + v as usize];
            for a in 0..3 {
                lo[a] = lo[a].min(q[a]);
                hi[a] = hi[a].max(q[a]);
            }
        }
        (lo, hi)
    }
    /// Every pair (point global, triangle global = car * T + t) within base + m at state s,
    /// with its L-infinity distance to the triangle's box.
    fn pairs(&self, s: usize, k: Kind, m: f32) -> HashMap<u64, f32> {
        let pad = self.base(k) + m;
        let cell = 0.5f32.max(pad);
        let key = |q: [f32; 3]| -> (i32, i32, i32) {
            (
                (q[0] / cell).floor() as i32,
                (q[1] / cell).floor() as i32,
                (q[2] / cell).floor() as i32,
            )
        };
        let pos = &self.states[s];
        let mut grid: HashMap<(i32, i32, i32), Vec<(u32, u32)>> = HashMap::new();
        for c in 0..self.cars() {
            for &p in self.points(k) {
                let g = (self.offs[c] + p as usize) as u32;
                grid.entry(key(pos[g as usize])).or_default().push((g, c as u32));
            }
        }
        let nt = self.tris.len();
        let mut out = HashMap::new();
        for c in 0..self.cars() {
            for t in 0..nt {
                let (lo, hi) = self.tri_box(s, c, t);
                let l = [lo[0] - pad, lo[1] - pad, lo[2] - pad];
                let h = [hi[0] + pad, hi[1] + pad, hi[2] + pad];
                let (a, b) = (key(l), key(h));
                let tn = self.tris[t];
                for x in a.0..=b.0 {
                    for y in a.1..=b.1 {
                        for z in a.2..=b.2 {
                            let Some(v) = grid.get(&(x, y, z)) else { continue };
                            for &(g, pc) in v {
                                let same = pc as usize == c;
                                if (k == Kind::Car) == same {
                                    continue;
                                }
                                if same && tn.iter().any(|&n| self.offs[c] + n as usize == g as usize) {
                                    continue;
                                }
                                let q = pos[g as usize];
                                let mut d = 0f32;
                                for ax in 0..3 {
                                    d = d.max(lo[ax] - q[ax]).max(q[ax] - hi[ax]);
                                }
                                if d <= pad {
                                    out.insert(((g as u64) << 32) | (c * nt + t) as u64, d);
                                }
                            }
                        }
                    }
                }
            }
        }
        out
    }
    fn disp(&self, a: usize, b: usize, g: usize) -> f32 {
        dist(self.states[a][g], self.states[b][g])
    }
    /// The largest displacement of point g relative to a vertex of triangle tg since a.
    fn rel_disp(&self, a: usize, b: usize, g: usize, tg: usize) -> f32 {
        let nt = self.tris.len();
        let (c, t) = (tg / nt, tg % nt);
        let (p0, p1) = (self.states[a][g], self.states[b][g]);
        self.tris[t]
            .iter()
            .map(|&n| {
                let v = self.offs[c] + n as usize;
                let (v0, v1) = (self.states[a][v], self.states[b][v]);
                dist(
                    [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]],
                    [v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]],
                )
            })
            .fold(0.0, f32::max)
    }
    /// A car's mean translation since a.
    fn car_shift(&self, a: usize, b: usize, c: usize) -> [f32; 3] {
        let mut s = [0f32; 3];
        for g in self.offs[c]..self.offs[c + 1] {
            for k in 0..3 {
                s[k] += self.states[b][g][k] - self.states[a][g][k];
            }
        }
        let n = (self.offs[c + 1] - self.offs[c]) as f32;
        [s[0] / n, s[1] / n, s[2] / n]
    }
    fn tri_disp(&self, a: usize, b: usize, tg: usize) -> f32 {
        let nt = self.tris.len();
        let (c, t) = (tg / nt, tg % nt);
        self.tris[t]
            .iter()
            .map(|&n| self.disp(a, b, self.offs[c] + n as usize))
            .fold(0.0, f32::max)
    }
}

fn pct(v: &mut Vec<f32>, q: &[f64]) -> String {
    if v.is_empty() {
        return "-".into();
    }
    v.sort_by(f32::total_cmp);
    q.iter()
        .map(|&p| format!("{:.2}", 100.0 * v[((v.len() - 1) as f64 * p) as usize]))
        .collect::<Vec<_>>()
        .join(" / ")
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dd = load(&args[1]);
    let d = &dd;
    let margins: Vec<f32> = args
        .get(2)
        .map(|s| s.split(',').map(|x| x.parse::<f32>().unwrap() / 100.0).collect())
        .unwrap_or(vec![0.025, 0.05, 0.10, 0.25]);
    let ns = d.states.len();
    let total = *d.offs.last().unwrap();
    println!("dump {}: {} cars, {} nodes, {} states; {} triangles, {} contacters, {} contact points a car; band {:.3} m, range {:.3} m, base pad = band + CLIP_DEPTH",
        args[1], d.cars(), total, ns, d.tris.len(), d.cands.len(), d.cps.len(), d.band, d.range);
    let q = [0.5, 0.9, 0.99, 0.999, 1.0];
    // A. Every node's displacement over k substeps (cm: p50 / p90 / p99 / p99.9 / max).
    for k in [1usize, 4, 8, 16, 34] {
        if k >= ns {
            continue;
        }
        let mut v = Vec::new();
        for t in (0..ns - k).step_by(k.max(1)) {
            for g in 0..total {
                v.push(d.disp(t, t + k, g));
            }
        }
        let n25 = v.iter().filter(|&&x| x > 0.025).count() as f64 / v.len() as f64;
        println!("A disp k={k:>2}: cm {}  (past 2.5 cm: {:.1} %)", pct(&mut v, &q), 100.0 * n25);
    }
    for kind in [Kind::Car, Kind::SelfC] {
        let kn = if kind == Kind::Car { "car-car" } else { "self" };
        // B. Candidate counts by margin, and today's (margin 0) per substep.
        let mut today = Vec::new();
        for t in 0..ns {
            today.push(d.pairs(t, kind, 0.0).len() as f32);
        }
        let mean0 = today.iter().sum::<f32>() / ns as f32;
        let counts: Vec<String> = margins
            .iter()
            .map(|&m| format!("{:.0}cm {}", m * 100.0, d.pairs(0, kind, m).len()))
            .collect();
        println!(
            "B {kn}: pairs today a substep (margin 0) mean {mean0:.0} (min {:.0} max {:.0}); built with margin at t0=0: {}",
            today.iter().cloned().fold(f32::MAX, f32::min),
            today.iter().cloned().fold(0.0, f32::max),
            counts.join(", ")
        );
        // A2. The hit-range pairs' relative displacement (point against its triangle's vertices).
        for k in [1usize, 4, 8, 16, 34] {
            if k >= ns {
                continue;
            }
            let mut v = Vec::new();
            for t in (0..ns - k).step_by(k) {
                let nt = d.tris.len();
                for (&key, _) in d.pairs(t, kind, 0.0).iter() {
                    let g = (key >> 32) as usize;
                    let tg = (key & 0xFFFF_FFFF) as usize;
                    let (c, tt) = (tg / nt, tg % nt);
                    let dp = |s: usize, n: usize| -> [f32; 3] {
                        let a = d.states[s][n];
                        a
                    };
                    let mut r = 0f32;
                    for &n in &d.tris[tt] {
                        let vg = d.offs[c] + n as usize;
                        let a0 = dp(t, g);
                        let a1 = dp(t + k, g);
                        let b0 = dp(t, vg);
                        let b1 = dp(t + k, vg);
                        r = r.max(dist(
                            [a1[0] - a0[0], a1[1] - a0[1], a1[2] - a0[2]],
                            [b1[0] - b0[0], b1[1] - b0[1], b1[2] - b0[2]],
                        ));
                    }
                    v.push(r);
                }
            }
            println!("A2 {kn} relative to the partner triangle, k={k:>2}: cm {}", pct(&mut v, &q));
        }
        // C. Validity and rebuilds a frame, greedy from t0 = 0 over the dump.
        for &m in &margins {
            let mut line = format!("C {kn} m={:>4.1}cm:", m * 100.0);
            for crit in ["exact", "pair", "carpair", "global"] {
                let mut t0 = 0;
                let mut builds = 0;
                let mut lives = Vec::new();
                let mut listed = 0usize;
                let mut partial = 0f64;
                while t0 < ns - 1 {
                    builds += 1;
                    let set = d.pairs(t0, kind, m);
                    listed += set.len();
                    // (Pairs the local criterion must watch: within the box grown by the
                    // largest possible closing over the dump's rest.)
                    let mut life = ns - t0;
                    for t in t0 + 1..ns {
                        let ok = match crit {
                            "exact" => d.pairs(t, kind, 0.0).keys().all(|k| set.contains_key(k)),
                            "global" => {
                                let mp = d
                                    .points(kind)
                                    .iter()
                                    .flat_map(|&p| (0..d.cars()).map(move |c| d.offs[c] + p as usize))
                                    .map(|g| d.disp(t0, t, g))
                                    .fold(0.0, f32::max);
                                let mut mt = 0f32;
                                for c in 0..d.cars() {
                                    for tri in &d.tris {
                                        for &n in tri {
                                            mt = mt.max(d.disp(t0, t, d.offs[c] + n as usize));
                                        }
                                    }
                                }
                                mp + mt <= m
                            }
                            "carpair" => {
                                // Per car: its points' and its triangles' largest displacement;
                                // a car pair whose boxes (padded by base + m) overlap rebuilds
                                // when the partner's points' plus the owner's triangles' > m.
                                let mut ok = true;
                                let mut cnt = 0;
                                let nc = d.cars();
                                // (Translation reference: each node against its car's mean
                                // translation, plus the two cars' translations' difference.)
                                let sh: Vec<[f32; 3]> = (0..nc).map(|c| d.car_shift(t0, t, c)).collect();
                                let rd = |c: usize, g: usize| -> f32 {
                                    let (a, b) = (d.states[t0][g], d.states[t][g]);
                                    dist([b[0] - a[0], b[1] - a[1], b[2] - a[2]], sh[c])
                                };
                                let mx: Vec<(f32, f32)> = (0..nc)
                                    .map(|c| {
                                        let p = d
                                            .points(kind)
                                            .iter()
                                            .map(|&p| rd(c, d.offs[c] + p as usize))
                                            .fold(0.0, f32::max);
                                        let tt = d
                                            .tris
                                            .iter()
                                            .flat_map(|tr| tr.iter())
                                            .map(|&n| rd(c, d.offs[c] + n as usize))
                                            .fold(0.0, f32::max);
                                        (p, tt)
                                    })
                                    .collect();
                                let near: HashSet<(usize, usize)> = set
                                    .keys()
                                    .map(|k| (((k >> 32) as usize), ((k & 0xFFFF_FFFF) as usize) / d.tris.len()))
                                    .map(|(g, c)| (d.offs.partition_point(|&o| o <= g) - 1, c))
                                    .collect();
                                // (Car pairs with no listed pair: their partners' closing must
                                // stay under the gap; counted as rebuilding when either car
                                // moved more than m, conservatively.)
                                for b in 0..nc {
                                    for a in 0..nc {
                                        if (kind == Kind::Car) == (a == b) {
                                            continue;
                                        }
                                        if near.contains(&(b, a)) || kind == Kind::SelfC {
                                            if mx[b].0 + mx[a].1 + dist(sh[a], sh[b]) > m {
                                                ok = false;
                                                cnt += 1;
                                            }
                                        }
                                    }
                                }
                                let _ = cnt;
                                ok
                            }
                            _ => {
                                // pair: some pair outside the list whose build distance the
                                // two sides' motion could have closed.
                                let reach = m + 0.3;
                                let wide = d.pairs(t0, kind, reach);
                                let base = d.base(kind);
                                let mut bad = 0usize;
                                let nodes: HashSet<usize> = wide
                                    .iter()
                                    .filter(|(_, &dd)| dd > base + m)
                                    .filter(|(k, &dd)| {
                                        let g = (*k >> 32) as usize;
                                        let tg = (*k & 0xFFFF_FFFF) as usize;
                                        dd - base <= d.rel_disp(t0, t, g, tg)
                                    })
                                    .map(|(k, _)| (k >> 32) as usize)
                                    .collect();
                                bad += nodes.len();
                                if bad > 0 {
                                    partial += bad as f64 / total as f64;
                                }
                                bad == 0
                            }
                        };
                        if !ok {
                            life = t - t0;
                            break;
                        }
                    }
                    lives.push(life);
                    t0 += life;
                }
                let span = (ns - 1) as f64;
                line += &format!(
                    "  {crit}: {:.2} builds/frame (lives {:?}), listed {:.0}",
                    builds as f64 * 34.0 / span,
                    lives,
                    listed as f64 / builds as f64
                );
                let _ = partial;
            }
            println!("{line}");
        }
    }
}
