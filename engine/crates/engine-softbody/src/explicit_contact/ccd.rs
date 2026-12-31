//! Continuous collision response (Bridson, Fedkiw and Anderson 2002; Harmon et al. 2008), the
//! physical half of continuous contact: every listed pair's straight paths over the step are
//! tested with additive CCD (Li, Kaufman and Jiang 2021: conservative, it may report an impact
//! early, never late) for the first time its gap closes to its thickness; a pair that does
//! gets an inelastic impulse along its normal at that time, equal and opposite on its two
//! sides by their nodes' weights and inverse masses (momentum kept, approach removed, no
//! energy added), Jacobi with mass splitting, and the paths are tested again. Pairs still
//! colliding after `rounds` form impact zones (union of their nodes), each moved as one rigid
//! body over the step with its linear and angular momentum (Bridson 2002 §7.4): inelastic
//! within the zone, kinetic energy never rises. Nothing is scaled or truncated.

#[path = "ccd_road.rs"]
pub(super) mod road;
#[path = "ccd_slide.rs"]
pub(super) mod slide;
#[path = "ccd_strut.rs"]
pub(super) mod strut;
use glam::{DVec3, Vec3};

use crate::explicit_beams::{to_fixed_shift, SHIFT_FIXED};

/// Velocity changes summed per node in fixed point: units per m/s, 2²² (±476 m/s in an i32),
/// so the GPU's atomic integer sums give the same bits in any order.
pub const VEL_FIXED: f32 = 4_194_304.0;

/// A velocity-change component in [`VEL_FIXED`] units, rounded to nearest with ties to even
/// (as [`to_fixed_shift`]; the kernels' twin spells it out).
pub fn to_fixed_vel(x: f32) -> i32 {
    if !(x * VEL_FIXED).abs().le(&2.0e9) {
        FIXED_OVERFLOWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    (x * VEL_FIXED).clamp(-2.0e9, 2.0e9).round_ties_even() as i32
}

/// Fixed-point sums past their range (a velocity change past ±476 m/s in one term or one node's
/// sum, a position step past the shift's): an error, counted here rather than wrapped silently
/// (the result is then wrong, and momentum is not kept). Tests assert it stays 0.
pub static FIXED_OVERFLOWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// [`FIXED_OVERFLOWS`] so far.
pub fn fixed_overflows() -> u64 {
    FIXED_OVERFLOWS.load(std::sync::atomic::Ordering::Relaxed)
}

/// `DAT_ZONE_WHY=1`, a measurement: the first round's zones classified ([`zone_why`]):
/// zones, those of one pair, with a node pushed from opposite sides (normals' dot < −0.5),
/// with a car's own pair, with a node zoned in the solve before, and their pairs.
static ZONE_WHY: [std::sync::atomic::AtomicU64; 16] = [const { std::sync::atomic::AtomicU64::new(0) }; 16];
static ZONED_BEFORE: std::sync::Mutex<Option<std::collections::HashSet<(usize, u32)>>> = std::sync::Mutex::new(None);

/// `DAT_ZONE_WHY`: each vehicle's node pairs one beam apart and two beams apart (set once by
/// [`set_beam_hops`]), and the first-round zones' pairs counted by how far apart their two sides
/// are along the beams: [one beam, two beams, farther, across bodies].
static HOPS: std::sync::OnceLock<Vec<(std::collections::HashSet<(u32, u32)>, std::collections::HashSet<(u32, u32)>)>> = std::sync::OnceLock::new();
static HOP_COUNT: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Sets [`HOPS`] from each vehicle's beams (a measurement; once a process).
pub(super) fn set_beam_hops(beams: Vec<Vec<(u32, u32)>>) {
    HOPS.get_or_init(|| {
        beams.into_iter().map(|bs| {
            let mut nb: std::collections::HashMap<u32, Vec<u32>> = Default::default();
            for &(a, b) in &bs {
                nb.entry(a).or_default().push(b);
                nb.entry(b).or_default().push(a);
            }
            let one: std::collections::HashSet<(u32, u32)> = bs.iter().map(|&(a, b)| (a.min(b), a.max(b))).collect();
            let mut two = std::collections::HashSet::new();
            for (&a, l) in &nb {
                for &b in l {
                    for &c in &nb[&b] {
                        if c != a {
                            two.insert((a.min(c), a.max(c)));
                        }
                    }
                }
            }
            (one, two)
        }).collect()
    });
}

/// [`HOP_COUNT`] so far: [one beam, two beams, farther, across bodies].
pub fn zone_hops() -> [u64; 4] {
    std::array::from_fn(|i| HOP_COUNT[i].load(std::sync::atomic::Ordering::Relaxed))
}

fn count_hops(pr: &CcdPair) {
    let v = pr.k[0].0;
    let slot = if !pr.k.iter().all(|k| k.0 == v) {
        3
    } else if let Some((one, two)) = HOPS.get().and_then(|h| h.get(v)) {
        let side = |r: std::ops::Range<usize>| r.map(|j| pr.k[j].1).collect::<Vec<u32>>();
        let (a, b) = (side(0..pr.nn), side(pr.nn..4));
        let has = |s: &std::collections::HashSet<(u32, u32)>| a.iter().any(|&x| b.iter().any(|&y| x == y || s.contains(&(x.min(y), x.max(y)))));
        if has(one) { 0 } else if has(two) { 1 } else { 2 }
    } else {
        return;
    };
    HOP_COUNT[slot].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// [`ZONE_WHY`] so far: [zones, one pair, opposite, own, repeated, pairs, and of the one-pair
/// zones: inside their gap at the start, sharing a node, edge-edge; their end gap over the gap
/// kept, signed along the start's normal: < 0 (crossed), < 0.5, < 0.9, < 1, ≥ 1 (dips mid-path);
/// every round: kinetic energy (mJ) the rigid zones of at most 4 nodes removed, and the larger ones'].
pub fn zone_why() -> [u64; 16] {
    std::array::from_fn(|i| ZONE_WHY[i].load(std::sync::atomic::Ordering::Relaxed))
}

fn classify_zones(pairs: &[CcdPair], x0: &[Vec<Vec3>], x1: &[Vec<Vec3>], hit: &[(usize, f32)], zone_of: &std::collections::HashMap<(usize, u32), usize>, parent: &mut [usize], find: fn(&mut [usize], usize) -> usize) {
    use std::collections::{HashMap, HashSet};
    let mut push: HashMap<(usize, u32), Vec<Vec3>> = HashMap::new();
    let mut per: HashMap<usize, (u64, bool, bool, bool, bool, f32)> = HashMap::new();
    for &(q, _) in hit {
        let pr = &pairs[q];
        count_hops(pr);
        let (w, gv) = closest(pr.nn, pr.k.map(|(v, i)| x0[v][i as usize]));
        let n = gv.normalize_or_zero();
        for j in 0..4 {
            if w[j] != 0.0 {
                push.entry(pr.k[j]).or_default().push(n * w[j].signum());
            }
        }
        let z = find(parent, zone_of[&pr.k[0]]);
        let e = per.entry(z).or_default();
        e.0 += 1;
        e.1 |= pr.k.iter().all(|k| k.0 == pr.k[0].0);
        e.5 = closest(pr.nn, pr.k.map(|(v, i)| x1[v][i as usize])).1.dot(n) / pr.xi.max(1e-9);
        (e.2, e.3, e.4) = (gv.length() < pr.xi, (0..4).any(|a| (a + 1..4).any(|b| pr.k[a] == pr.k[b])), pr.nn == 2);
    }
    let mut opp: HashSet<usize> = HashSet::new();
    for (key, l) in &push {
        if l.iter().enumerate().any(|(a, na)| l[a + 1..].iter().any(|nb| na.dot(*nb) < -0.5)) {
            opp.insert(find(parent, zone_of[key]));
        }
    }
    let mut before = ZONED_BEFORE.lock().unwrap();
    let prev = before.take().unwrap_or_default();
    let mut rep: HashSet<usize> = HashSet::new();
    for key in zone_of.keys() {
        if prev.contains(key) {
            rep.insert(find(parent, zone_of[key]));
        }
    }
    *before = Some(zone_of.keys().copied().collect());
    let one = |f: &dyn Fn(&(u64, bool, bool, bool, bool, f32)) -> bool| per.values().filter(|p| p.0 == 1 && f(p)).count() as u64;
    let c = [per.len() as u64, per.values().filter(|p| p.0 == 1).count() as u64, opp.len() as u64, per.values().filter(|p| p.1).count() as u64, rep.len() as u64, per.values().map(|p| p.0).sum(), one(&|p| p.2), one(&|p| p.3), one(&|p| p.4), one(&|p| p.5 < 0.0), one(&|p| (0.0..0.5).contains(&p.5)), one(&|p| (0.5..0.9).contains(&p.5)), one(&|p| (0.9..1.0).contains(&p.5)), one(&|p| p.5 >= 1.0)];
    for (i, v) in c.iter().enumerate() {
        ZONE_WHY[i].fetch_add(*v, std::sync::atomic::Ordering::Relaxed);
    }
}

/// `DAT_ROW_SPLIT=1`, a measurement: the velocity rows' work (mJ, [`super::ccd_vel::shadow`]'s
/// per-node terms) on nodes in a car's own candidate pairs only, in pairs across bodies only, and
/// in both.
static ROW_SPLIT: [std::sync::atomic::AtomicI64; 3] = [const { std::sync::atomic::AtomicI64::new(0) }; 3];

/// [`ROW_SPLIT`] so far: [own only, across only, both] (mJ).
pub fn row_split() -> [i64; 3] {
    std::array::from_fn(|i| ROW_SPLIT[i].load(std::sync::atomic::Ordering::Relaxed))
}

fn split_rows(pairs: &[CcdPair], before: &[Vec<Vec3>], after: &[Vec<Vec3>], vpre: &[Vec<Vec3>], m: &[Vec<f32>], vf: &[Vec<Vec3>]) {
    if vpre.is_empty() || vf.len() != after.len() {
        return;
    }
    let mut class: std::collections::HashMap<(usize, u32), u8> = Default::default();
    for pr in pairs {
        let own = pr.k.iter().all(|k| k.0 == pr.k[0].0);
        for k in pr.k {
            *class.entry(k).or_default() |= if own { 1 } else { 2 };
        }
    }
    let g = |v: Vec3, p: Vec3, f: Vec3, m: f32| 0.5 * m as f64 * (v.dot(p - f) as f64 + v.length_squared() as f64);
    let mut sum = [0.0f64; 3];
    for (&(b, i), &c) in &class {
        let i = i as usize;
        sum[c as usize - 1] += g(after[b][i], vpre[b][i], vf[b][i], m[b][i]) - g(before[b][i], vpre[b][i], vf[b][i], m[b][i]);
    }
    for (a, s) in ROW_SPLIT.iter().zip(sum) {
        a.fetch_add((s * 1e3) as i64, std::sync::atomic::Ordering::Relaxed);
    }
}

fn add_counted(a: i32, b: i32) -> i32 {
    let (r, o) = a.overflowing_add(b);
    if o {
        FIXED_OVERFLOWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    r
}

/// Per-node fixed-point sums of a round's velocity changes and position steps.
pub(super) struct FixedSums {
    pub dv: Vec<Vec<[i32; 3]>>,
    pub dx: Vec<Vec<[i32; 3]>>,
}

impl FixedSums {
    pub fn new(shape: &[Vec<Vec3>]) -> Self {
        Self { dv: shape.iter().map(|x| vec![[0; 3]; x.len()]).collect(), dx: shape.iter().map(|x| vec![[0; 3]; x.len()]).collect() }
    }
    pub fn add_v(&mut self, v: usize, i: u32, d: Vec3) {
        let e = &mut self.dv[v][i as usize];
        for (k, c) in d.to_array().into_iter().enumerate() {
            e[k] = add_counted(e[k], to_fixed_vel(c));
        }
    }
    pub fn add_x(&mut self, v: usize, i: u32, d: Vec3) {
        let e = &mut self.dx[v][i as usize];
        for (k, c) in d.to_array().into_iter().enumerate() {
            e[k] = add_counted(e[k], to_fixed_shift(c));
        }
    }
    /// Applies the sums (velocities and, if given, positions) and clears them.
    pub fn apply(&mut self, vel: &mut [Vec<Vec3>], mut x: Option<&mut [Vec<Vec3>]>) {
        for v in 0..vel.len() {
            for i in 0..vel[v].len() {
                let a = std::mem::take(&mut self.dv[v][i]);
                if a != [0; 3] {
                    vel[v][i] += Vec3::new(a[0] as f32, a[1] as f32, a[2] as f32) * (1.0 / VEL_FIXED);
                }
                let b = std::mem::take(&mut self.dx[v][i]);
                if let (Some(x), true) = (x.as_deref_mut(), b != [0; 3]) {
                    x[v][i] += Vec3::new(b[0] as f32, b[1] as f32, b[2] as f32) * (1.0 / SHIFT_FIXED);
                }
            }
        }
    }
}

/// A pair for the response: its four nodes (vehicle, node), the first `nn` one side.
#[derive(Clone)]
pub(super) struct CcdPair {
    /// Wire endpoints with matching point-face sweeps (bit per node).
    pub covered: u8,
    pub k: [(usize, u32); 4],
    pub nn: usize,
    /// The gap the response keeps (m).
    pub xi: f32,
}

impl CcdPair {
    /// Sweep only up to the proposed material hit, along the current drift.
    pub(super) fn blocks_tap(
        &self,
        start: &[Vec<Vec3>],
        end: &[Vec<Vec3>],
        speed: &[Vec<Vec3>],
        remaining: f32,
    ) -> bool {
        let a = self.k.map(|(b, i)| start[b][i as usize]);
        let b = self.k.map(|(b, i)| end[b][i as usize] - remaining * speed[b][i as usize]);
        slide::detect(self, a, b, true, true).is_some()
    }

    // Parallel edges have an interval of closest points. Normal speed
    // is affine along it, so both endpoints bound the entire interval.
    pub(super) fn parallel_load(&self, a: [Vec3; 4], b: [Vec3; 4]) -> Option<([[f32; 4]; 2], Vec3)> {
        if self.nn != 2 { return None; }
        let [p, q, r, s] = a.map(|v| v.as_dvec3());
        let (u, v) = (q - p, s - r);
        if u.cross(v).length_squared() != 0. || u.length_squared() == 0. || v.length_squared() == 0. {
            return None;
        }
        let (l, t, d) = (u.length_squared(), u.dot(r - p), u.dot(v));
        let (lo, hi) = (0f64.max(t.min(t + d)), l.min(t.max(t + d)));
        if lo >= hi { return None; }
        let gap = r - p - u * (t / l);
        if gap.length_squared() == 0. || gap.length() > f64::from(self.xi) { return None; }
        let weights = [lo, hi].map(|x| {
            let (i, j) = ((x / l) as f32, ((x - t) / d) as f32);
            [i - 1., -i, 1. - j, j]
        });
        let n = gap.normalize().as_vec3();
        let closing = weights.iter().any(|w|
            (0..4).map(|j| w[j] * (b[j] - a[j]).dot(n)).sum::<f32>() < 0.);
        closing.then_some((weights, n))
    }

    pub(super) fn crossing(&self, a: [Vec3; 4], b: [Vec3; 4]) -> Option<f32> {
        if self.nn == 3 { face_sweep::crossing(a, b) } else { face_sweep::edges(a, b) }
    }

    fn extra_hit(&self, a: [Vec3; 4], b: [Vec3; 4]) -> Option<f32> {
        self.crossing(a, b).or_else(|| self.parallel_load(a, b).map(|_| 0.))
    }

    // Conservative gate for newly listed pairs. The full response also
    // checks optional clearance and redundant endpoint certificates.
    fn closes(&self, start: &[Vec<Vec3>], end: &[Vec<Vec3>], strict: bool) -> bool {
        let points = |x: &[Vec<Vec3>]| self.k.map(|(b, i)| x[b][i as usize]);
        let turn = std::env::var("DAT_TURN").as_deref() == Ok("1");
        let (a, b) = (points(start), points(end));
        slide::detect(self, a, b, true, turn).is_some() || if strict { self.extra_hit(a, b) } else { self.crossing(a, b) }.is_some()
    }
}

#[path = "ccd_face_sweep.rs"]
mod face_sweep;

impl CcdPair {
    // A wider broad phase alone does not justify applying the same
    // contact impulses twice. Changed bounds or coverage are new rows.
    pub(super) fn new_closing(retained: &[Self], more: &[Self], start: &[Vec<Vec3>], end: &[Vec<Vec3>], strict: bool) -> bool {
        let key = |p: &Self| (p.nn, p.k, if strict { (p.covered, p.xi.to_bits()) } else { (0, 0) });
        let seen: std::collections::HashSet<_> = retained.iter().map(key).collect();
        more.iter().any(|p| !seen.contains(&key(p)) && p.closes(start, end, strict))
    }
}

/// Signed work witness for one velocity compression row.
/// Other rows, expansion and rigid fallback can also contribute to step work.
#[derive(Clone, Copy, Debug)]
pub struct ContactLoss {
    /// Geometric witness. With a turning offset, the impulse also acts
    /// on the live face fan and pre/post include its angular velocity.
    pub nodes: [(usize, u32); 4],
    pub weights: [f32; 4],
    pub split: usize,
    /// Unit normal from the first group towards the second.
    pub normal: [f32; 3],
    /// Relative normal speed change from earlier passes this step.
    pub prior: f64,
    /// Preserve the working precision of rotating contact for ledger replay.
    pub pre: f64,
    pub post: f64,
    pub impulse: f64,
    pub work: f64,
}

/// A positive row contribution may be offset by other rows in the
/// same coupled solve. Only the independent meter grades step work.
#[derive(Clone, Copy, Debug)]
pub struct RowGain {
    pub row: ContactLoss,
    pub free_speed: f32,
    pub start_gap: f32,
    pub clearance: f32,
}

impl CcdStats {
    pub(super) fn include_extremes(&mut self, other: &Self) {
        if let Some(loss) = other.largest_loss.filter(|loss| loss.work < self.largest_loss.map_or(0., |l| l.work)) {
            self.largest_loss = Some(loss);
        }
        if let Some(gain) = other.largest_row_gain.filter(|g| g.row.work > self.largest_row_gain.map_or(0., |g| g.row.work)) {
            self.largest_row_gain = Some(gain);
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct CcdStats {
    pub largest_loss: Option<ContactLoss>,
    /// Largest positive contribution measured in velocity row passes.
    pub largest_row_gain: Option<RowGain>,
    /// Pair impacts found (summed over rounds), rounds run, impact zones formed and their
    /// nodes, and pairs still colliding when the zones' cap was reached (an error: counted).
    pub hits: u64,
    pub rounds: u64,
    pub zones: u64,
    /// Rigid projection attempts, including repeats and rejected spins.
    /// A certified normal projection counts in zones but never here.
    pub rigid_projections: u64,
    pub zone_nodes: u64,
    pub unresolved: u64,
    /// Kinetic energy change of the response (J; ≤ 0), and the largest change in a step of
    /// the vehicles' total linear (N·s) and angular (N·m·s) momentum (0 but rounding).
    pub ke: f64,
    /// Zones that would turn more than 1 rad in a step (an error: not moved).
    pub zone_spin: u64,
    pub dp: f64,
    pub dl: f64,
    /// Non-rigid zones (`soft` rounds): rounds run, the constraint rows they held (summed over
    /// rounds), and the pairs left to the rigid zones after them.
    pub soft_rounds: u64,
    pub soft_rows: u64,
    pub soft_left: u64,
    /// Velocity rows (`DAT_RESPONSE=vel`): Jacobi iterations run, summed over rounds.
    pub row_iters: u64,
    /// Grouped rows (`DAT_GROUP`, `ccd_active`): times an off row joined a solve.
    pub group_joined: u64,
    /// Rows made torque-free by their weights (`DAT_LEVER=2`).
    pub lever_shifted: u64,
    /// Exact cluster solves (`ccd_exact`): clusters solved, their rows and pivots, clusters too
    /// big to solve, and solves still unsettled after them.
    pub exact: u64,
    pub exact_rows: u64,
    pub exact_pivots: u64,
    pub exact_big: u64,
    pub exact_left: u64,
    /// Velocity contact's work on the integrator's conserved energy (J): by its rows' solve and
    /// by the impact zones after it (`f(v) = m(v·v⁻ + ½|v|²)/2` summed, its change).
    pub work_rows: f64,
    pub work_zones: f64,
    /// Signed N s into zero inverse-mass vertices, from accepted measured
    /// velocity rows and certified normal fallback rows. Excludes Poisson expansion, rigid projections
    /// and supplemental contact paths. See ZoneWork for a pinned zone.
    pub fixed_row_impulse: DVec3,
    /// Fixed-point velocity rounding alone in measured ordinary rows.
    /// Signed momentum error and triangle-inequality upper bound in N s,
    /// using each solver inverse mass. Diagnostics only, never reactions.
    pub row_rounding: DVec3,
    pub row_rounding_bound: f64,
    /// Velocity contact's passes solved again with a smaller e by the impact law's guard.
    pub e_scaled: u64,
    /// Rows given Poisson's restitution impulse (velocity contact).
    pub restituted: u64,
    /// Solves taken as resolved with an over-push (`DAT_OVERPUSH=1`).
    pub overpush: u64,
    /// Speculative rows added at the rounds' start (`DAT_SPEC=1`).
    pub spec_rows: u64,
    /// Impact zones formed in the response's re-listed solves (velocity contact).
    pub zones_relist: u64,
    /// Barrier contact (`DAT_BARRIER=1`): gradient steps, and steps that reached the cap.
    pub barrier_iters: u64,
    pub barrier_unconverged: u64,
}

/// The impact law's guard's tolerance (J a pass): the rows' work on the conserved energy above
/// this solves the pass again with a smaller e.
pub(super) const E_GUARD_TOL: f64 = 1e-3;

/// The closest points of a pair at positions `p` (four points): their weights (signed by
/// side: + on the second side) and the gap vector from the first side to the second.
pub(super) fn closest(nn: usize, p: [Vec3; 4]) -> ([f32; 4], Vec3) {
    use engine_schema::feature_query as fq;
    if nn == 3 {
        let (c, w) = fq::closest_on_triangle(p[3], p[0], p[1], p[2]);
        ([-w[0], -w[1], -w[2], 1.0], p[3] - c)
    } else {
        let (s, t) = fq::closest_seg_seg(p[0], p[1], p[2], p[3]);
        let (c1, c2) = (p[0] + (p[1] - p[0]) * s, p[2] + (p[3] - p[2]) * t);
        ([-(1.0 - s), -s, 1.0 - t, t], c2 - c1)
    }
}

/// Additive CCD: the first time in [0, 1] the gap closes to `xi` along the straight paths
/// `p + τ·dp`, conservatively (None: it stays above). Its iteration count is capped
/// (`MAX_ITERS`, 32): at the cap the time reached is returned (an impact, conservative).
pub(super) fn accd(nn: usize, p: [Vec3; 4], dp: [Vec3; 4], xi: f32) -> Option<f32> {
    const S: f32 = 0.1;
    const MAX_ITERS: u32 = 32;
    let mean = (dp[0] + dp[1] + dp[2] + dp[3]) * 0.25;
    let d: [Vec3; 4] = dp.map(|v| v - mean);
    let mx = |r: std::ops::Range<usize>| r.map(|j| d[j].length()).fold(0.0f32, f32::max);
    let lp = mx(0..nn) + mx(nn..4);
    if lp <= 0.0 {
        return None;
    }
    let gap = |q: [Vec3; 4]| closest(nn, q).1.length();
    let mut x = p;
    let dist = gap(x);
    if dist <= xi {
        return Some(0.0);
    }
    let g = S * (dist * dist - xi * xi) / (dist + xi);
    let mut t = 0.0f32;
    let mut tl = (1.0 - S) * (dist * dist - xi * xi) / ((dist + xi) * lp);
    for it in 0..MAX_ITERS {
        for j in 0..4 {
            x[j] += d[j] * tl;
        }
        let dd = gap(x);
        if it > 0 && (dd * dd - xi * xi) / (dd + xi) < g {
            return Some(t);
        }
        t += tl;
        if t > 1.0 {
            return None;
        }
        tl = 0.9 * (dd * dd - xi * xi) / ((dd + xi) * lp);
    }
    Some(t)
}

// Linear and angular momentum (about the origin, at the step's end positions).
fn momentum(x: &[Vec<Vec3>], vel: &[Vec<Vec3>], m: &[Vec<f32>]) -> (DVec3, DVec3) {
    let (mut p, mut l) = (DVec3::ZERO, DVec3::ZERO);
    for v in 0..vel.len() {
        for i in 0..vel[v].len() {
            let q = vel[v][i].as_dvec3() * m[v][i] as f64;
            p += q;
            l += x[v][i].as_dvec3().cross(q);
        }
    }
    (p, l)
}

/// Which geometry is sufficient to rule out a conservative near hit.
#[derive(Clone, Copy)]
pub(super) enum Clearance<'a> {
    Position(&'a [super::dat::Surface]),
    Offset(&'a [Vec<Vec3>], f32),
}

/// The response over the step: `x0` the start, `x1` the end (moved by the impulses), `vel`
/// the velocities (changed with them: a position change h·Δv), `im` inverse masses.
#[allow(clippy::too_many_arguments)]
pub(super) fn resolve(
    pairs: &[CcdPair],
    x0: &[Vec<Vec3>],
    x1: &mut [Vec<Vec3>],
    vel: &mut [Vec<Vec3>],
    m: &[Vec<f32>],
    im: &[Vec<f32>],
    h: f32,
    rounds: u32,
    soft: u32,
    rigid_rounds: Option<u32>,
    st: &mut CcdStats,
    vpre: &[Vec<Vec3>],
    e: f32,
    warm: Option<&mut super::ccd_vel::Warm>,
    road: Option<&mut road::Road>,
    clearance: Option<Clearance<'_>>,
    support: Option<super::ccd_vel::support::Geometry<'_>>,
) {
    let (vel_only, exact) = (warm.is_some(), warm.as_ref().is_some_and(|w| rigid_rounds.is_none() || w.laws()));
    let precise = warm.as_ref().is_some_and(|w| w.precise);
    let ke = |vel: &[Vec<Vec3>]| -> f64 {
        vel.iter().zip(m).map(|(v, m)| v.iter().zip(m).map(|(v, &m)| 0.5 * m as f64 * v.length_squared() as f64).sum::<f64>()).sum()
    };
    let ke0 = ke(vel);
    let (p0, l0) = momentum(x1, vel, m);
    let pos = |x: &[Vec<Vec3>], k: &[(usize, u32); 4]| k.map(|(v, i)| x[v][i as usize]);
    // The pairs that collide over the current paths, with their time of impact.
    let turn = std::env::var("DAT_TURN").as_deref() == Ok("1");
    let surface = warm.as_ref().and_then(|w| w.surface_gap);
    let particles = warm.as_ref().map(|w| w.point_particles.clone()).unwrap_or_default();
    let impact = |x1: &[Vec<Vec3>], pr: &CcdPair| -> Option<f32> {
        let (a, b) = (pos(x0, &pr.k), pos(x1, &pr.k));
        let projected = |v: usize| matches!(clearance, Some(Clearance::Position(s)) if s.get(v).is_some_and(|body| body.projected_shell));
        let shell = projected(pr.k[0].0) || projected(pr.k[pr.nn].0);
        slide::detect_surface(pr, a, b, vel_only, turn, shell)
            .or_else(|| if exact { pr.extra_hit(a, b) } else { pr.crossing(a, b).filter(|_| vel_only) })
            .filter(|_| !(surface == Some(pr.xi) && pr.nn == 3
                && pr.k[..3].iter().all(|k| k.0 != pr.k[3].0)
                && particles.get(pr.k[3].0) == Some(&true)
                && slide::clear_face_flight(a, b)))
            .filter(|_| !matches!(clearance, Some(Clearance::Offset(offsets, gap)) if slide::clear_offset_pair(pr, a, b, offsets, gap)))
            .filter(|_| pr.covered == 0 || !strut::redundant(pr.covered, a, b))
    };
    let collide = |x1: &[Vec<Vec3>]| -> Vec<(usize, f32)> {
        pairs.iter().enumerate().filter_map(|(q, pr)| impact(x1, pr).map(|t| (q, t))).collect()
    };
    let finish = |st: &mut CcdStats, x1: &[Vec<Vec3>], vel: &[Vec<Vec3>]| {
        st.ke += ke(vel) - ke0;
        let (p, l) = momentum(x1, vel, m);
        st.dp = st.dp.max((p - p0).length());
        st.dl = st.dl.max((l - l0).length());
    };
    // Mass splitting (Tonge et al. 2012): each node's share of a round's impulses is its
    // inverse mass over its count of active pairs, in every pair's effective mass; each pair's
    // impulse is then applied in full on both sides, equal and opposite (its signed weights
    // sum to zero), so momentum is exact.
    let mut count: Vec<Vec<u32>> = x1.iter().map(|x| vec![0; x.len()]).collect();
    // (DAT_RESPONSE=vel: velocity-only impulse contact, `ccd_vel::velocity_rounds`, in place of
    // these rounds and with no non-rigid zones (they move positions alone).)
    let vf: Vec<Vec<Vec3>> = warm.as_ref().map_or(Vec::new(), |w| w.vf.clone());
    let shadow = |vel: &[Vec<Vec3>]| super::ccd_vel::shadow(vel, vpre, m, &vf);
    let f_in = if vel_only { shadow(vel) } else { 0.0 };
    let mut f_rows = f_in;
    let mut trace = None;
    let mut failed_pass = None;
    let mut certified = normal_zone::independent::Certified::default();
    if let Some(warm) = warm {
        warm.require_deformable = rigid_rounds.is_none();
        warm.failed_pass = None;
        warm.separated.clear();
        let split = std::env::var("DAT_ROW_SPLIT").is_ok().then(|| vel.to_vec());
        let projected = e == 0. && rounds > 0 && support.is_some_and(|geometry|
            super::ccd_vel::support::project(pairs, x0, x1, vel, im, h, st, &collide, vpre, warm, geometry));
        let loaded = !projected && e == 0. && rounds > 0 && road.is_none()
            && !warm.pressure && !warm.surface_impacts && warm.first_sphere.is_none()
            && pairs.len() > 1 && normal_zone::solve(pairs, x0, x1, vel, m, im, h, st, &collide, vpre, warm, true);
        let done = projected || loaded || super::ccd_vel::guarded_rounds(pairs, x0, x1, vel, im, h, rounds, st, &collide, vpre, e, warm, &|v| shadow(v), f_in);
        failed_pass = warm.failed_pass.take();
        f_rows = shadow(vel);
        st.work_rows += f_rows - f_in;
        if let Some(before) = split {
            split_rows(pairs, &before, vel, vpre, m, &vf);
        }
        if done {
            finish(st, x1, vel);
            return;
        }
        if e == 0. && rigid_rounds != Some(0) && road.is_none() && !warm.pressure {
            if normal_zone::project(pairs, x0, x1, vel, m, im, h, st, &collide, vpre, warm) {
                st.work_zones += shadow(vel) - f_rows;
                finish(st, x1, vel);
                return;
            }
            // A stalled remote group cannot constrain an independent
            // normal solve. Recheck the combined drift for new collisions.
            certified = normal_zone::independent::project(pairs, x0, x1, vel, m, im, h, st, &collide, vpre, warm);
            for (q, end) in warm.separated.drain(..) {
                certified.entry(q).or_insert(end);
            }
        }
        if vf.len() == vel.len() && vpre.len() == vel.len() {
            trace = warm.zone_trace.as_mut().map(|output| zone_work::Trace { pre: vpre, free: &vf, output });
        }
    } else
    // (DAT_RESPONSE=rows: the rows' response, `ccd_rows`, in place of these rounds.)
    if std::env::var("DAT_RESPONSE").is_ok_and(|v| v == "rows") {
        if super::ccd_rows::rows_rounds(pairs, x0, x1, vel, im, rounds, st, &collide) {
            finish(st, x1, vel);
            return;
        }
    } else {
    for _ in 0..rounds {
        let hit = collide(x1);
        st.rounds += 1;
        if hit.is_empty() {
            finish(st, x1, vel);
            return;
        }
        st.hits += hit.len() as u64;
        let act: Vec<(usize, Vec3, [f32; 4], f32, f32)> = hit
            .iter()
            .filter_map(|&(q, t)| {
                let pr = &pairs[q];
                let (a, b) = (pos(x0, &pr.k), pos(x1, &pr.k));
                // Position response. An interior recrossing can be much
                // closer than the precision of the world-space endpoints.
                let (w, n) = slide::frame(pr, a, b, t, true);
                // Relative normal closing over the path (Δx / h) and of the velocities: the
                // velocities' closing is cancelled by an impulse; the rest (the contact's
                // position shifts) by a position change alone: no speed added.
                let vr: f32 = (0..4).map(|j| w[j] * (b[j] - a[j]).dot(n)).sum::<f32>() / h;
                let vv: f32 = (0..4).map(|j| w[j] * vel[pr.k[j].0][pr.k[j].1 as usize].dot(n)).sum();
                (n != Vec3::ZERO && vr < 0.0).then_some((q, n, w, vr, vv))
            })
            .collect();
        for &(q, _, w, _, _) in &act {
            for j in 0..4 {
                let (v, i) = pairs[q].k[j];
                if w[j] != 0.0 && im[v][i as usize] > 0.0 {
                    count[v][i as usize] += 1;
                }
            }
        }
        let mut sums = FixedSums::new(x1);
        for &(q, n, w, vr, vv) in &act {
            let k = pairs[q].k;
            let wsum: f32 = (0..4).map(|j| w[j] * w[j] * im[k[j].0][k[j].1 as usize] * count[k[j].0][k[j].1 as usize] as f32).sum();
            if wsum <= 0.0 {
                continue;
            }
            let (l, lv) = (-vr / wsum, (-vv / wsum).clamp(0.0, -vr / wsum));
            for j in 0..4 {
                let mi = im[k[j].0][k[j].1 as usize];
                if mi > 0.0 && w[j] != 0.0 {
                    sums.add_x(k[j].0, k[j].1, n * (w[j] * mi * l * h));
                    sums.add_v(k[j].0, k[j].1, n * (w[j] * mi * lv));
                }
            }
        }
        sums.apply(vel, Some(x1));
        for c in count.iter_mut() {
            c.iter_mut().for_each(|c| *c = 0);
        }
    }
    }
    if !vel_only {
        if let Ok(raw) = std::env::var("DAT_SLIDE") {
            slide::refine(pairs, x0, x1, vel, im, h, raw.parse().expect("integer DAT_SLIDE sweeps"), turn, impact);
        }
    }
    // Non-rigid impact zones first (`soft` rounds, [`soft_rounds`]), then the rigid ones.
    if soft > 0 && !vel_only && soft_rounds(pairs, x0, x1, vel, im, soft, st, &collide) {
        finish(st, x1, vel);
        return;
    }
    let mut road = road;
    let before = road.as_ref().map(|r| (*r.reaction, r.torque));
    let residual = |end: &[Vec<Vec3>]| {
        let mut hits = collide(end);
        if !certified.is_empty() {
            hits.retain(|&(q, _)| certified.get(&q) != Some(&pos(end, &pairs[q].k)));
        }
        hits
    };
    impact_zones(pairs, x0, x1, vel, m, im, h, rigid_rounds, st, &residual, road.as_deref_mut(), trace, [precise, vel_only], failed_pass);
    if vel_only {
        st.work_zones += shadow(vel) - f_rows;
    }
    if let (Some(r), Some((p, l))) = (road, before) {
        st.ke += ke(vel) - ke0;
        let (p1, l1) = momentum(x1, vel, m);
        st.dp = st.dp.max((p1 - p0 + (*r.reaction - p)).length());
        st.dl = st.dl.max((l1 - l0 + (r.torque - l)).length());
    } else {
        finish(st, x1, vel);
    }
}

/// Impact zones (Bridson 2002 §7.4) after the response's rounds: the nodes of still-colliding
/// pairs, merged, each moved rigidly over the step, `zone_rounds` times or until nothing collides
/// across zones; pairs still colliding then are counted (`unresolved`, an error).
#[allow(clippy::too_many_arguments)]
fn impact_zones(pairs: &[CcdPair], x0: &[Vec<Vec3>], x1: &mut [Vec<Vec3>], vel: &mut [Vec<Vec3>], m: &[Vec<f32>], im: &[Vec<f32>], h: f32, rigid_rounds: Option<u32>, st: &mut CcdStats, collide: &dyn Fn(&[Vec<Vec3>]) -> Vec<(usize, f32)>, mut road: Option<&mut road::Road>, mut trace: Option<zone_work::Trace<'_>>, [precise, turns]: [bool; 2], failed_pass: Option<String>) {
    // None requires deformable contact. Some(0) preserves the historical
    // no-zone diagnostic which counts unresolved pairs and continues.
    let Some(zone_rounds) = rigid_rounds else {
        let hits = collide(x1);
        if let Some(&(q, t)) = hits.first() {
            panic!("deformable contact unresolved before rigid projection: pair count {}, first candidate {:?}, split {}, sweep fraction {t}. Last velocity pass: {}", hits.len(), pairs[q].k, pairs[q].nn, failed_pass.as_deref().unwrap_or("unavailable"));
        }
        return;
    };
    // Impact zones: the nodes of still-colliding pairs, merged; each moves rigidly. A pair
    // whose nodes are all in one zone moves rigidly and cannot collide: it is not re-tested.
    let mut zone_of: std::collections::HashMap<(usize, u32), usize> = Default::default();
    let mut parent: Vec<usize> = Vec::new();
    fn find(p: &mut [usize], mut a: usize) -> usize {
        while p[a] != a {
            p[a] = p[p[a]];
            a = p[a];
        }
        a
    }
    let across = |q: usize, zone_of: &std::collections::HashMap<(usize, u32), usize>, parent: &mut Vec<usize>| {
        let ids: Vec<Option<usize>> = pairs[q].k.iter().map(|key| zone_of.get(key).map(|&z| find(parent, z))).collect();
        !(ids[0].is_some() && ids.iter().all(|z| *z == ids[0]))
    };
    let why = std::env::var("DAT_ZONE_WHY").is_ok();
    let mut left: Vec<(usize, u32)> = Vec::new();
    for round in 0..zone_rounds {
        let hit: Vec<_> = collide(x1).into_iter().filter(|&(q, _)| across(q, &zone_of, &mut parent)).collect();
        if hit.is_empty() && left.is_empty() { return; }
        if hit.is_empty() { break; }
        left.clear();
        for &(q, _) in &hit {
            let ids: Vec<usize> = pairs[q]
                .k
                .iter()
                .map(|key| {
                    *zone_of.entry(*key).or_insert_with(|| {
                        parent.push(parent.len());
                        parent.len() - 1
                    })
                })
                .collect();
            for &id in &ids[1..] {
                let (ra, rb) = (find(&mut parent, ids[0]), find(&mut parent, id));
                if ra != rb {
                    parent[rb] = ra;
                }
            }
        }
        if why && round == 0 {
            classify_zones(pairs, x0, x1, &hit, &zone_of, &mut parent, find);
        }
        let mut zones: std::collections::BTreeMap<usize, Vec<(usize, u32)>> = Default::default();
        let keys: Vec<(usize, u32)> = zone_of.keys().copied().collect();
        for key in keys {
            let z = find(&mut parent, zone_of[&key]);
            zones.entry(z).or_default().push(key);
        }
        st.zones += zones.len() as u64;
        st.rigid_projections += zones.len() as u64;
        for nodes in zones.values_mut() {
            nodes.sort_unstable();
            st.zone_nodes += nodes.len() as u64;
            let ke = |vel: &[Vec<Vec3>]| nodes.iter().map(|&(v, i)| 0.5 * m[v][i as usize] as f64 * vel[v][i as usize].length_squared() as f64).sum::<f64>();
            let k0 = if why { ke(vel) } else { 0.0 };
            let entry = trace.as_ref().map(|_| nodes.iter().map(|&(b,i)| vel[b][i as usize]).collect::<Vec<_>>());
            let exact = precise && nodes.iter().all(|&(b,i)| im[b][i as usize] > 0.);
            let small = if exact { rotation::precise_zone(nodes, x0, x1, vel, m, h) } else { rigid_zone(nodes, x0, x1, vel, m, im, h) };
            let spun = !small && !(turns && rotation::turning_zone(nodes, x0, x1, vel, m, h));
            if let (Some(log), Some(before)) = (&mut trace, entry) {
                log.record(round, nodes, m, im, &before, vel);
            }
            if let Some(r) = road.as_deref_mut() {
                if !spun { r.apply(nodes, x0, x1, vel, m, h); }
            }
            if why {
                ZONE_WHY[if nodes.len() <= 4 { 14 } else { 15 }].fetch_add(((k0 - ke(vel)).max(0.0) * 1e3) as u64, std::sync::atomic::Ordering::Relaxed);
            }
            if spun { // (velocity contact, `turns`: what is left where it was can still collide)
                st.zone_spin += 1;
                left.extend(nodes.iter().filter(|_| turns));
            }
        }
    }
    st.unresolved += collide(x1).into_iter().filter(|&(q, _)| across(q, &zone_of, &mut parent) || left.contains(&pairs[q].k[0])).count() as u64;
}

/// Non-rigid impact zones (Harmon et al. 2008, inelastic projection), `soft` rounds: every
/// pair still colliding becomes a constraint row, kept for the rounds after (so a pair
/// resolved stays resolved), and each round projects the step's end positions and the
/// velocities onto them, the smallest change by mass ([`soft_project`]). The zones are the
/// rows' connected nodes; they deform, they are not frozen. What is left after these rounds
/// goes to the rigid zones ([`resolve`]). Returns true when nothing collides any more.
#[allow(clippy::too_many_arguments)]
fn soft_rounds(pairs: &[CcdPair], x0: &[Vec<Vec3>], x1: &mut [Vec<Vec3>], vel: &mut [Vec<Vec3>], im: &[Vec<f32>], soft: u32, st: &mut CcdStats, collide: &dyn Fn(&[Vec<Vec3>]) -> Vec<(usize, f32)>) -> bool {
    let pos = |x: &[Vec<Vec3>], k: &[(usize, u32); 4]| k.map(|(v, i)| x[v][i as usize]);
    let mut rows: Vec<Row> = Vec::new();
    let mut held: std::collections::HashMap<usize, usize> = Default::default();
    for _ in 0..soft {
        let hit = collide(x1);
        if hit.is_empty() {
            return true;
        }
        st.soft_rounds += 1;
        for &(q, t) in &hit {
            let pr = &pairs[q];
            let (a, b) = (pos(x0, &pr.k), pos(x1, &pr.k));
            let at = [0, 1, 2, 3].map(|j| a[j] + (b[j] - a[j]) * t);
            let (w, gv) = closest(pr.nn, at);
            let n = gv.normalize_or_zero();
            if n == Vec3::ZERO {
                continue;
            }
            // (A pair hit again: its row re-linearised at the new impact.)
            if let Some(&r) = held.get(&q) {
                (rows[r].w, rows[r].n, rows[r].at) = (w, n, at);
            } else {
                held.insert(q, rows.len());
                rows.push(Row { k: pr.k, w, n, at });
            }
        }
        st.soft_rows += rows.len() as u64;
        soft_project(&rows, x1, vel, im);
    }
    st.soft_left += collide(x1).len() as u64;
    false
}

/// A non-rigid zone's constraint: a pair's nodes, its closest points' signed weights and
/// normal at its impact, and its nodes' positions there.
struct Row {
    k: [(usize, u32); 4],
    w: [f32; 4],
    n: Vec3,
    at: [Vec3; 4],
}

/// The inelastic projection of the rows (Harmon et al. 2008): the step's end positions moved
/// the least by mass so that no row's pair is closer along its normal than at its impact
/// (Σⱼ wⱼ n·(x1ⱼ − atⱼ) ≥ 0), and the velocities so that none closes (Σⱼ wⱼ n·vⱼ ≥ 0). Each
/// row's push is equal and opposite (its weights sum to zero) along the gap's direction, so
/// momentum and angular momentum are kept; the velocities' set is a cone through zero, so
/// kinetic energy never rises (every projected Gauss-Seidel step lowers it). Rows in their
/// order, [`SOFT_SWEEPS`] sweeps, fewer once none moves; a row not met then is caught by the
/// next round's detection.
fn soft_project(rows: &[Row], x1: &mut [Vec<Vec3>], vel: &mut [Vec<Vec3>], im: &[Vec<f32>]) {
    let mi = |k: (usize, u32)| im[k.0][k.1 as usize];
    let s: Vec<f32> = rows.iter().map(|r| (0..4).map(|j| r.w[j] * r.w[j] * mi(r.k[j])).sum()).collect();
    for part in [true, false] {
        let mut lam = vec![0.0f32; rows.len()];
        for _ in 0..std::env::var("DAT_SOFT_SWEEPS").ok().and_then(|v| v.parse().ok()).unwrap_or(SOFT_SWEEPS) {
            let mut moved = false;
            for (q, r) in rows.iter().enumerate() {
                if s[q] <= 0.0 {
                    continue;
                }
                let c: f32 = (0..4)
                    .map(|j| {
                        let (v, i) = (r.k[j].0, r.k[j].1 as usize);
                        r.w[j] * r.n.dot(if part { x1[v][i] - r.at[j] } else { vel[v][i] })
                    })
                    .sum();
                let d = (-c / s[q]).max(-lam[q]);
                if d == 0.0 {
                    continue;
                }
                lam[q] += d;
                moved = true;
                for j in 0..4 {
                    let (v, i) = (r.k[j].0, r.k[j].1 as usize);
                    let push = r.n * (r.w[j] * mi(r.k[j]) * d);
                    if part {
                        x1[v][i] += push;
                    } else {
                        vel[v][i] += push;
                    }
                }
            }
            if !moved {
                break;
            }
        }
    }
}

/// Projected Gauss-Seidel sweeps of a non-rigid zone's projection.
const SOFT_SWEEPS: u32 = 32;

/// sin and cos of `t` (|t| ≤ 1) by their Taylor series to the t¹¹ and t¹⁰ terms, Horner in a
/// fixed order: below 2⁻²³ relative error there, and the same bits on the CPU and the kernels
/// (the hardware's sin and cos differ between GPUs).
pub(super) fn sin_cos(t: f32) -> (f32, f32) {
    let t2 = t * t;
    let s = t * (1.0 + t2 * (-1.0 / 6.0 + t2 * (1.0 / 120.0 + t2 * (-1.0 / 5040.0 + t2 * (1.0 / 362_880.0 + t2 * (-1.0 / 39_916_800.0))))));
    let c = 1.0 + t2 * (-0.5 + t2 * (1.0 / 24.0 + t2 * (-1.0 / 720.0 + t2 * (1.0 / 40_320.0 + t2 * (-1.0 / 3_628_800.0)))));
    (s, c)
}

/// Fast inverse of an inertia tensor by its adjugate. Switch to the
/// higher-precision solve near cancellation, including large rods where
/// the determinant can look nonzero just from rounding the cofactors.
pub(super) fn inverse3(m: [[f32; 3]; 3]) -> Option<[[f32; 3]; 3]> {
    let c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    let c01 = m[1][2] * m[2][0] - m[1][0] * m[2][2];
    let c02 = m[1][0] * m[2][1] - m[1][1] * m[2][0];
    let det = m[0][0] * c00 + m[0][1] * c01 + m[0][2] * c02;
    // S = trace(I)/2 bounds every entry. The determinant scales as S³.
    let s = 0.5 * (m[0][0] + m[1][1] + m[2][2]);
    if !det.is_finite() || det <= (32. * f32::EPSILON * s * s * s).max(1e-12) {
        return None;
    }
    let r = 1.0 / det;
    let c10 = m[0][2] * m[2][1] - m[0][1] * m[2][2];
    let c11 = m[0][0] * m[2][2] - m[0][2] * m[2][0];
    let c12 = m[0][1] * m[2][0] - m[0][0] * m[2][1];
    let c20 = m[0][1] * m[1][2] - m[0][2] * m[1][1];
    let c21 = m[0][2] * m[1][0] - m[0][0] * m[1][2];
    let c22 = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    Some([[c00 * r, c10 * r, c20 * r], [c01 * r, c11 * r, c21 * r], [c02 * r, c12 * r, c22 * r]])
}

/// One impact zone moved as a rigid body over the step (Bridson 2002 §7.4): its centre of mass
/// at the start, its momentum and angular momentum from the nodes' velocities (a projection
/// onto rigid motion: kinetic energy cannot rise), each node's end the exact rotation
/// (Rodrigues) and translation of its start. f32 sums over the nodes in ascending order, as
/// the kernel's. An immovable node pins the zone where it started. Returns false when the zone
/// would turn more than 1 rad in the step (an error, counted; the zone is not moved).
fn rigid_zone(nodes: &[(usize, u32)], x0: &[Vec<Vec3>], x1: &mut [Vec<Vec3>], vel: &mut [Vec<Vec3>], m: &[Vec<f32>], im: &[Vec<f32>], h: f32) -> bool {
    use engine_schema::feature_query::{cross3, dot3};
    let at = |k: &(usize, u32)| x0[k.0][k.1 as usize];
    let ms = |k: &(usize, u32)| m[k.0][k.1 as usize];
    let vs = |vel: &[Vec<Vec3>], k: &(usize, u32)| vel[k.0][k.1 as usize];
    if nodes.iter().any(|k| im[k.0][k.1 as usize] == 0.0) {
        for k in nodes {
            vel[k.0][k.1 as usize] = Vec3::ZERO;
            x1[k.0][k.1 as usize] = at(k);
        }
        return true;
    }
    let (mut mass, mut cm, mut p) = (0.0f32, Vec3::ZERO, Vec3::ZERO);
    for k in nodes {
        mass += ms(k);
        cm += at(k) * ms(k);
        p += vs(vel, k) * ms(k);
    }
    let (c, vc) = (cm / mass, p / mass);
    let (mut l, mut i) = (Vec3::ZERO, [[0.0f32; 3]; 3]);
    for k in nodes {
        let (r, mm) = (at(k) - c, ms(k));
        l += cross3(r, vs(vel, k) - vc) * mm;
        let rr = dot3(r, r);
        let ra = r.to_array();
        for a in 0..3 {
            for b in 0..3 {
                i[a][b] += mm * (if a == b { rr } else { 0.0 } - ra[a] * ra[b]);
            }
        }
    }
    // A small determinant can mean either a small part or a line of
    // nodes. Neither implies zero spin. Recompute the mass moments
    // before rounding on that branch only.
    let w = inverse3(i).map_or_else(|| {
        rotation::small_zone_spin(nodes, x0, vel, m)
    }, |n| {
        let row = |a: usize| n[a][0] * l.x + n[a][1] * l.y + n[a][2] * l.z;
        Vec3::new(row(0), row(1), row(2))
    });
    let wl = dot3(w, w).sqrt();
    let ang = wl * h;
    if ang > 1.0 {
        return false;
    }
    let (sn, cs) = sin_cos(ang);
    let axis = if wl > 0.0 { w / wl } else { Vec3::ZERO };
    for k in nodes {
        let r = at(k) - c;
        let rot = r * cs + cross3(axis, r) * sn + axis * (dot3(axis, r) * (1.0 - cs));
        x1[k.0][k.1 as usize] = c + vc * h + rot;
        vel[k.0][k.1 as usize] = vc + cross3(w, r);
    }
    true
}

#[path = "ccd_zone_work.rs"]
mod zone_work;
pub use zone_work::{ZoneMember, ZoneWork};

#[path = "ccd_rotation.rs"]
mod rotation;

#[cfg(test)]
#[path = "ccd_rotation_tests.rs"]
mod rotation_tests;

#[path = "ccd_normal_zone.rs"]
mod normal_zone;
