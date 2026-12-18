//! Velocity-only impulse contact (`DAT_RESPONSE=vel`; the owner, 2026-11-26: created energy is a
//! bug; Fable's recommendation 2026-11-27, `docs/continuous-contact-design.md`).
//!
//! Every pair the CCD finds colliding over the step's paths becomes a row on the velocities at
//! its impact normal, Σ wⱼ n·vⱼ ≥ −b. Positions follow the velocity change (x1 += h·Δv); nothing
//! moves a position alone. One step:
//!
//! A row's bound is the larger of two: closing at most to its gap by the step's end,
//! b = max(s₀ − ξ, 0)/h, and Newton's impact law on the closing it had before this step's kick:
//! J v⁺ ≥ −e·min(J v⁻, 0), v⁻ the velocity before the kick. In symplectic Euler an impulse at the
//! kick does work Σ m·Δv·(v⁻ + v⁺)/2 on the integrator's conserved energy. Per row that is
//! ½·(u⁺ − u_f)·(1 − e)·u⁻ in the row's mass, so it is 0 at e = 1 and ≤ 0 below. A contact
//! its beams press (u⁻ = 0) gets no bounce. Reflecting the kicked velocity instead (Cirak–West's
//! momentum reflection) bounces a pressed node at hF/m every step and creates m·u² each time:
//! +95 J on the elastic bars at 5 m/s, measured 2026-11-27.
//!
//! The solve is accelerated projected gradient descent (APGD, Mazhar et al. 2015), with Nesterov
//! momentum and a fixed restart every [`APGD_RESTART`] iterations (no global reduction, so it is
//! deterministic). Its preconditioner is the mass-splitting diagonal (Tonge 2012:
//! D = Σ cⱼ wⱼ²/mⱼ, cⱼ the node's row count, D ⪰ A). Every evaluation rebuilds the velocities
//! from v_f and the whole impulses, summed per node in fixed point, so momentum is kept to one
//! rounding and nothing accumulates.

use super::ccd::{closest, CcdPair, CcdStats, VEL_FIXED};
use super::ccd_rows::{ROW_GAP_SHARE, ROW_ITERS};
use glam::Vec3;
use std::collections::HashMap;

#[path = "ccd_exact.rs"]
mod exact;
#[path = "ccd_barrier.rs"]
mod barrier;
#[path = "ccd_active.rs"]
mod active;

/// Warm starts (`Dat::warm`): each pair's impulse at the end of the last step, keyed by its four
/// nodes, as the first iterate of the next step's solve (Box2D's and PhysX's accumulated
/// impulses): a contact a crush presses for many steps starts near its answer.
#[derive(Default, Clone, Debug)]
pub struct Warm {
    pub prev: HashMap<[(usize, u32); 4], f32>,
    pub next: HashMap<[(usize, u32); 4], f32>,
    /// The step's kicked velocities before any response (a measurement's reference: the
    /// phases' work, `CcdStats::work_rows`; empty when not measured).
    pub vf: Vec<Vec<Vec3>>,
    /// Every pair that was a row in the last step and in this one (keyed by its four nodes): a
    /// pair newly closing is one that was not ([`VRow::imp`]).
    pub touched_prev: std::collections::HashSet<[(usize, u32); 4]>,
    pub touched_next: std::collections::HashSet<[(usize, u32); 4]>,
}

/// A pushing row's work past its bound, λ·excess (J, about twice the energy it may add; `DAT_PUSH_TOL`),
/// at most this a step: 10 µJ, a car's 2,000 steps a second over its hundred-odd rows at most
/// about 2 J a second of 200 kJ.
pub(super) const PUSH_TOL: f32 = 1.0e-5;

/// The settle test's closing slack, a share of what a row may close to (`DAT_GAP_SHARE`, a
/// measurement; default [`ROW_GAP_SHARE`]): near 1 lets a row close nearly to the collision skin.
fn gap_share() -> f32 {
    std::env::var("DAT_GAP_SHARE").ok().and_then(|v| v.parse().ok()).unwrap_or(ROW_GAP_SHARE)
}

fn push_tol() -> f32 {
    std::env::var("DAT_PUSH_TOL").ok().and_then(|v| v.parse().ok()).unwrap_or(PUSH_TOL)
}

/// A pair already a row is linearised again only when it ends closer than this share of what it
/// may close to (`DAT_RELIN`): twice the settle test's slack ([`ROW_GAP_SHARE`]), so a row the
/// solve settled is not linearised again by its own rounding.
fn relin_share() -> f32 {
    std::env::var("DAT_RELIN").ok().and_then(|v| v.parse().ok()).unwrap_or(1.0 - 2.0 * ROW_GAP_SHARE)
}

/// Or a pushing row parts past its bound by at most this share of the bound's speed (`DAT_PUSH_SHARE`):
/// the work bound alone asks a 55 m/s impact's row for 1e-6 m/s, below an f32's resolution there.
fn push_share() -> f32 {
    std::env::var("DAT_PUSH_SHARE").ok().and_then(|v| v.parse().ok()).unwrap_or(1.0e-5)
}

/// The exact cluster solve (`ccd_exact`), a measurement behind `DAT_EXACT=1`, off: it replaces
/// most rigid zones (head 100: 5,187 → 435 in 0.3 s) but lets panels deform where the zones held
/// them, and the paint, which does not follow the collision skin there yet, shows it: ball 100
/// 42 → 133 mm, side 90 → 86 mm, side 60 0 → 37 mm (the door top's paint, bound across a
/// half-metre triangle), 2026-11-27. On once the generator's paint meets the skin there.
fn settle_sum() -> bool {
    std::env::var("DAT_SETTLE").is_ok_and(|v| v == "sum")
}

fn lever() -> bool {
    std::env::var("DAT_LEVER").is_ok_and(|v| v == "1")
}

fn lever_shift() -> bool {
    std::env::var("DAT_LEVER").is_ok_and(|v| v == "2")
}

fn exact_on() -> bool {
    std::env::var("DAT_EXACT").is_ok_and(|v| v == "1")
}

fn pgs() -> bool {
    std::env::var("DAT_PGS").is_ok_and(|v| v == "1")
}

/// `DAT_BLOCK=n`, a measurement: block Jacobi ([`Ctx::solve_block`]) with `n` inner sweeps.
fn block_sweeps() -> u32 {
    std::env::var("DAT_BLOCK").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
}

/// Units in the last place a row's closing may sit past its bound by rounding ([`Ctx::precision`]).
pub(super) const ROUND_ULPS: f32 = 4.0;

static TRACED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// APGD's momentum restarts every this many iterations.
pub(super) const APGD_RESTART: u32 = 16;

/// Nesterov's momentum β after the k-th iteration since a restart (k = 1..15): θ₀ = 1,
/// θ' = ½(1 + √(1 + 4θ²)), β = (θ − 1)/θ', in f32 (as computed in the loop until 2026-11-27; a
/// table so the kernel's are the same bits, `apgd_beta_table` checks it).
pub(super) const APGD_BETA_BITS: [u32; 15] = [0x00000000, 0x3e9041ff, 0x3ede3adc, 0x3f07f3cc, 0x3f19498e, 0x3f261fd6, 0x3f30098f, 0x3f37ef9c, 0x3f3e6289, 0x3f43c112, 0x3f484bf8, 0x3f4c311d, 0x3f4f91e5, 0x3f528746, 0x3f552441];

/// The preconditioner's per-node |w| sums' unit (fixed point; exact below 256 rows a node).
pub(super) const GERSH_FIXED: f32 = 65536.0;

#[cfg(test)]
#[test]
fn apgd_beta_table() {
    let mut th = 1.0f32;
    for (k, &b) in APGD_BETA_BITS.iter().enumerate() {
        let t1 = 0.5 * (1.0 + (1.0 + 4.0 * th * th).sqrt());
        assert_eq!(((th - 1.0) / t1).to_bits(), b, "k {}", k + 1);
        th = t1;
    }
}

struct VRow {
    q: usize,
    k: [(usize, u32); 4],
    w: [f32; 4],
    n: Vec3,
    b: f32,
    l: f32,
    /// The pair's separation along `n` at the step's start.
    s0: f32,
    /// A true impact: the pair closes before the step's kick (u⁻ < 0) and was not a row in the
    /// last step (newly closing). Poisson's restitution applies to it alone: a pair a crush keeps
    /// closing step after step is pressed, and its restitution was the pressed contact's bounce
    /// (the guard lowered e in 2,700 of head 100's passes, 2026-11-27).
    imp: bool,
}

struct Ctx<'a> {
    pairs: &'a [CcdPair],
    x0: &'a [Vec<Vec3>],
    im: &'a [Vec<f32>],
    h: f32,
    iters: u32,
    /// Newton's law on newly closing rows (`DAT_RESTITUTE=newton`, a measurement): J v⁺ ≥ −e·u⁻
    /// on a row that is a true impact ([`VRow::imp`]), in place of Poisson's form; 0: off.
    newton_e: f32,
}

impl Ctx<'_> {
    fn mi(&self, k: (usize, u32)) -> f32 {
        self.im[k.0][k.1 as usize]
    }

    /// vel = base + M⁻¹Jᵀ·(s·λ), the impulses summed per node in fixed point (the kernels'
    /// scale, `VEL_FIXED`) as 64-bit integers: order free and exact, with no range to overflow.
    /// (In 32 bits, ±476 m/s, the accelerated iterates of a 130 km/h head-on's impact rows,
    /// many on one node, wrapped 902 times: 2026-11-27.) A term past 2⁶² units is counted.
    fn velocities(&self, rows: &[VRow], l: &[f32], s: f32, base: &[Vec<Vec3>], vel: &mut [Vec<Vec3>]) {
        let mut sums: Vec<Vec<[i64; 3]>> = base.iter().map(|x| vec![[0i64; 3]; x.len()]).collect();
        for (r, &l) in rows.iter().zip(l) {
            if l == 0.0 {
                continue;
            }
            for j in 0..4 {
                let m = self.mi(r.k[j]);
                if m > 0.0 && r.w[j] != 0.0 {
                    let d = r.n * (r.w[j] * m * l * s);
                    let e = &mut sums[r.k[j].0][r.k[j].1 as usize];
                    for (k, c) in d.to_array().into_iter().enumerate() {
                        let f = (c as f64 * VEL_FIXED as f64).round_ties_even();
                        if !(f.abs() < 4.6e18) {
                            super::ccd::FIXED_OVERFLOWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        }
                        e[k] = e[k].wrapping_add(f.clamp(-4.6e18, 4.6e18) as i64);
                    }
                }
            }
        }
        vel.clone_from_slice(base);
        for (v, row) in sums.iter().enumerate() {
            for (i, a) in row.iter().enumerate() {
                if *a != [0; 3] {
                    vel[v][i] += Vec3::new((a[0] as f64 / VEL_FIXED as f64) as f32, (a[1] as f64 / VEL_FIXED as f64) as f32, (a[2] as f64 / VEL_FIXED as f64) as f32);
                }
            }
        }
    }

    /// A row's closing speed J v (separating positive).
    fn normal(r: &VRow, vel: &[Vec<Vec3>]) -> f32 {
        (0..4).map(|j| r.w[j] * r.n.dot(vel[r.k[j].0][r.k[j].1 as usize])).sum()
    }

    /// No row closes past its bound by more than [`ROW_GAP_SHARE`] of its gap over the step, and
    /// no row pushing (λ > 0) does more than [`PUSH_TOL`] of work past its bound: a push past the
    /// bound does work λ·excess/2 on the conserved energy.
    fn settled(&self, rows: &[VRow], l: &[f32], vel: &[Vec<Vec3>]) -> bool {
        let prec = self.precision(rows, l, vel);
        if settle_sum() {
            return self.settled_sum(rows, l, vel, &prec);
        }
        rows.iter().zip(l).all(|(r, &l)| self.row_settled(r, l, vel, &prec))
    }

    fn row_settled(&self, r: &VRow, l: f32, vel: &[Vec<Vec3>], prec: &[Vec<f32>]) -> bool {
        let g = Self::normal(r, vel) + r.b;
        // Closing past the bound by at most ROW_GAP_SHARE of what it may close to: its gap, or its
        // start distance when it began inside the gap (as the re-linearisation's test: with the
        // gap alone here, a pair inside its gap settled where the rounds linearised it again
        // every round, and the rounds ran out into rigid zones, 2026-11-27).
        let rounding: f32 = (0..4).map(|j| r.w[j].abs() * prec[r.k[j].0][r.k[j].1 as usize]).sum();
        -g * self.h <= gap_share() * self.pairs[r.q].xi.min(r.s0.max(0.0)) && (l * g <= push_tol() || g <= push_share() * r.b.abs() || g <= rounding)
    }

    /// Each node's velocity as far as its storage and sums can tell it (m/s): [`ROUND_ULPS`] units
    /// in the last place of its largest component and the fixed point's unit for each row added.
    /// (Not the impulses' own rounding, f32's ε of Σ|λ·w/m|: it grows with λ, so a solve of huge
    /// opposing impulses passed by its own size, and their lever arms turned head 100's cars by
    /// 16 N·m·s in a step, 2026-11-27.) A row pushing past its bound by
    /// less than its nodes' share of this is rounding: no solve in f32 settles it. (Head 100's
    /// exact cluster solves left λ ≈ 9 N·s at g = 1.7e-6 m/s, one unit at 28 m/s: 1.6e-5 J
    /// against [`PUSH_TOL`]; and near-parallel rows' large opposing impulses, 3–14e-6 m/s,
    /// 2026-11-27.)
    fn precision(&self, rows: &[VRow], l: &[f32], vel: &[Vec<Vec3>]) -> Vec<Vec<f32>> {
        let mut sum: Vec<Vec<(f32, u32)>> = vel.iter().map(|v| vec![(0.0, 0); v.len()]).collect();
        for (r, &l) in rows.iter().zip(l) {
            for j in 0..4 {
                let m = self.mi(r.k[j]);
                if m > 0.0 && r.w[j] != 0.0 {
                    let e = &mut sum[r.k[j].0][r.k[j].1 as usize];
                    e.0 += (r.w[j] * m * l).abs();
                    e.1 += 1;
                }
            }
        }
        vel.iter().zip(sum).map(|(v, s)| v.iter().zip(s).map(|(v, (a, n))| {
            let x = v.abs().max_element().max(f32::MIN_POSITIVE);
            let _ = a;
            ROUND_ULPS * ((f32::from_bits(x.to_bits() + 1) - x) + n as f32 / VEL_FIXED)
        }).collect()).collect()
    }

    /// `DAT_DUMP_ROWS=dir`, a measurement: the largest solve so far written in
    /// `contact_phase_cost`'s format (rows.bin: 4 node indices, 4 weights, normal and bound;
    /// io.bin: velocity and inverse mass a node; wsum.bin: the solve's own step diagonal), to
    /// time the GPU on a real crash's rows.
    fn dump_rows(&self, dir: &str, rows: &[VRow], d: &[f32], base: &[Vec<Vec3>]) {
        static MOST: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        if rows.len() <= MOST.fetch_max(rows.len(), std::sync::atomic::Ordering::Relaxed) {
            return;
        }
        self.dump_rows_to(dir, rows, d, base);
    }

    fn dump_rows_to(&self, dir: &str, rows: &[VRow], d: &[f32], base: &[Vec<Vec3>]) {
        let mut at: HashMap<(usize, u32), u32> = HashMap::new();
        let (mut rb, mut io) = (Vec::<f32>::new(), Vec::<f32>::new());
        for r in rows {
            let k = r.k.map(|key| *at.entry(key).or_insert_with(|| {
                let v = base[key.0][key.1 as usize];
                io.extend([v.x, v.y, v.z, self.mi(key)]);
                (io.len() / 4 - 1) as u32
            }));
            rb.extend(k.map(f32::from_bits));
            rb.extend(r.w);
            rb.extend([r.n.x, r.n.y, r.n.z, r.b]);
        }
        let le = |x: &[f32]| x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
        let _ = std::fs::create_dir_all(dir);
        let _ = std::fs::write(format!("{dir}/rows.bin"), le(&rb));
        let _ = std::fs::write(format!("{dir}/io.bin"), le(&io));
        let _ = std::fs::write(format!("{dir}/wsum.bin"), le(d));
    }

    /// APGD on the rows from their current λ: λ ≥ 0 ⟂ J v + b ≥ 0, v = base + M⁻¹Jᵀλ. Leaves
    /// `vel` at the final λ; true when settled.
    fn solve(&self, rows: &mut [VRow], base: &[Vec<Vec3>], vel: &mut [Vec<Vec3>], st: &mut CcdStats) -> bool {
        if pgs() {
            return self.solve_pgs(rows, base, vel, st);
        }
        if block_sweeps() > 0 {
            return self.solve_block(rows, base, vel, st, block_sweeps());
        }
        if std::env::var("DAT_SOLVER").is_ok_and(|v| v == "mprgp") {
            return self.solve_mprgp(rows, base, vel, st);
        }
        if std::env::var("DAT_PRECOND").is_ok_and(|v| v == "active") {
            return self.solve_active(rows, base, vel, st);
        }
        // The preconditioner D ⪰ A (Gershgorin): row i's D is Σⱼ |wᵢⱼ|·sⱼ/mⱼ, sⱼ the sum of the
        // |w| of every row at node j. (Mass splitting's Σⱼ cⱼ·wᵢⱼ²/mⱼ, cⱼ the rows at j, falls
        // under A where barycentric weights are below 1, and the accelerated steps then
        // diverged on a head-on crush's 744 rows: 2026-11-27.)
        // (Duplicate rows, `DAT_DEDUP=1`, a measurement: a row that is an earlier row's constraint
        // takes no impulse and no share of the preconditioner; it is still tested to settle.)
        let dup: Vec<bool> = if std::env::var("DAT_DEDUP").is_ok_and(|v| v == "1") { dup_rows(rows) } else { vec![false; rows.len()] };
        for (r, &d) in rows.iter_mut().zip(&dup) {
            if d {
                r.l = 0.0;
            }
        }
        // (The |w| sums in fixed point, [`GERSH_FIXED`] units: order free, as the kernel's.)
        let mut sum: Vec<Vec<i32>> = base.iter().map(|x| vec![0; x.len()]).collect();
        for r in rows.iter().zip(&dup).filter(|x| !*x.1).map(|x| x.0) {
            for j in 0..4 {
                if self.mi(r.k[j]) > 0.0 {
                    sum[r.k[j].0][r.k[j].1 as usize] += (r.w[j].abs() * GERSH_FIXED).round_ties_even() as i32;
                }
            }
        }
        let d: Vec<f32> = rows.iter().zip(&dup).map(|(r, &u)| if u { 0.0 } else { (0..4).map(|j| r.w[j].abs() * self.mi(r.k[j]) * (sum[r.k[j].0][r.k[j].1 as usize] as f32 / GERSH_FIXED)).sum() }).collect();
        if std::env::var("DAT_DUPS").is_ok() {
            dups_dbg(rows);
        }
        // (`DAT_PRECOND=power`, a measurement: the exact diagonal Σ w²/m scaled by the largest
        // eigenvalue of D⁻¹A, from ten power iterations of a fixed start, times 1.05 — APGD's
        // step 1/L, where Gershgorin's bound is the rows-at-a-node times too small.)
        let d: Vec<f32> = match std::env::var("DAT_PRECOND").as_deref() {
            Ok("power") => self.power_diag(rows, base),
            Ok("scaled") => self.scaled_diag(rows, base, &dup),
            _ => d,
        };
        if let Ok(dir) = std::env::var("DAT_DUMP_ROWS") {
            self.dump_rows(&dir, rows, &d, base);
        }
        // (`DAT_DUMP_EVERY=n` with `DAT_DUMP_ROWS`: also every n-th solve, to `dir/s<number>`.)
        static SOLVES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let solve_no = SOLVES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if let (Ok(dir), Some(n)) = (std::env::var("DAT_DUMP_ROWS"), std::env::var("DAT_DUMP_EVERY").ok().and_then(|v| v.parse::<usize>().ok())) {
            if n > 0 && solve_no % n == 0 {
                self.dump_rows_to(&format!("{dir}/s{solve_no:05}"), rows, &d, base);
            }
        }
        let mut l: Vec<f32> = rows.iter().map(|r| r.l).collect();
        let mut y = l.clone();
        let mut vy = base.to_vec();
        self.velocities(rows, &l, 1.0, base, vel);
        let mut ok = self.settled(rows, &l, vel);
        let mut used = 0u32;
        // (`DAT_RESTART=adaptive`, a measurement: O'Donoghue and Candès's gradient restart, the
        // momentum reset when the step and the last move disagree, Σ (y − next)(next − λ) > 0;
        // `k` the iterations since the restart, capped at APGD_RESTART.)
        let adaptive = std::env::var("DAT_RESTART").is_ok_and(|v| v == "adaptive");
        let mut k = 0u32;
        while !ok && used < self.iters {
            used += 1;
            k += 1;
            self.velocities(rows, &y, 1.0, base, &mut vy);
            let next: Vec<f32> = rows.iter().zip(&y).zip(&d).map(|((r, &y), &d)| if d > 0.0 { (y - (Self::normal(r, &vy) + r.b) / d).max(0.0) } else { 0.0 }).collect();
            if adaptive {
                let test: f64 = y.iter().zip(&next).zip(&l).map(|((&y, &n), &o)| (y - n) as f64 * (n - o) as f64).sum();
                if test > 0.0 || k % APGD_RESTART == 0 {
                    k = 0;
                    y.clone_from(&next);
                } else {
                    let beta = f32::from_bits(APGD_BETA_BITS[k as usize - 1]);
                    for ((y, &n), &o) in y.iter_mut().zip(&next).zip(&l) {
                        *y = n + beta * (n - o);
                    }
                }
            } else if used % APGD_RESTART == 0 {
                y.clone_from(&next);
            } else {
                let beta = f32::from_bits(APGD_BETA_BITS[(used % APGD_RESTART) as usize - 1]);
                for ((y, &n), &o) in y.iter_mut().zip(&next).zip(&l) {
                    *y = n + beta * (n - o);
                }
            }
            l = next;
            self.velocities(rows, &l, 1.0, base, vel);
            ok = self.settled(rows, &l, vel);
        }
        st.row_iters += used as u64;
        // (`DAT_SOLVE_LOG=file`, a measurement: a line a solve, "solve rows nodes iterations".)
        if let Ok(f) = std::env::var("DAT_SOLVE_LOG") {
            let nodes: std::collections::HashSet<(usize, u32)> = rows.iter().flat_map(|r| r.k).collect();
            use std::io::Write;
            if let Ok(mut fh) = std::fs::OpenOptions::new().create(true).append(true).open(f) {
                let _ = writeln!(fh, "{solve_no} {} {} {used}", rows.len(), nodes.len());
            }
        }
        if !ok && std::env::var("DAT_SOLVE_TRACE").is_ok() && !TRACED.swap(true, std::sync::atomic::Ordering::Relaxed) {
            self.solve_trace(rows, &d, &l, base);
        }
        if !ok && std::env::var("DAT_CLUSTERS").is_ok() {
            self.clusters_dbg("apgd", rows, &l, vel);
        }
        if !ok && std::env::var("DAT_UNSET").is_ok() {
            // (A measurement: each unsettled row's start separation over its gap, its bound, and
            // which test it fails.)
            let prec = self.precision(rows, &l, vel);
            for (r, &lr) in rows.iter().zip(&l) {
                if !self.row_settled(r, lr, vel, &prec) {
                    let g = Self::normal(r, vel) + r.b;
                    let close = -g * self.h > gap_share() * self.pairs[r.q].xi.min(r.s0.max(0.0));
                    eprintln!("UNSET s0/xi {:.3e} s0 {:.3e} b {:.3e} g {:.3e} l {:.3e} fails {}", r.s0 / self.pairs[r.q].xi, r.s0, r.b, g, lr, if close { "close" } else { "push" });
                }
            }
        }
        // The clusters APGD left unsettled, solved exactly (all or only small anchored clusters).
        if !ok && (exact_on() || self.try_anchored(rows)) {
            // Kept only when it settles: a cluster too big, or a dependent row held bound, can
            // leave a row closing, and then APGD's answer stays for the zones.
            let mut lx = l.clone();
            self.exact(rows, &mut lx, vel, st);
            let mut vx = base.to_vec();
            self.velocities(rows, &lx, 1.0, base, &mut vx);
            ok = self.settled(rows, &lx, &vx);
            if std::env::var("DAT_CLUSTERS").is_ok() {
                let dv = |a: &[Vec<Vec3>]| a.iter().zip(base).flat_map(|(a, b)| a.iter().zip(b).map(|(a, b)| (*a - *b).length())).fold(0f32, f32::max);
                let lmax = |l: &[f32]| l.iter().fold(0f32, |a, &b| a.max(b));
                eprintln!("exactdv ok {ok} | apgd max dv {:.3} m/s, max l {:.3} | exact max dv {:.3} m/s, max l {:.3}", dv(vel), lmax(&l), dv(&vx), lmax(&lx));
            }
            if ok {
                l = lx;
                vel.clone_from_slice(&vx);
            } else {
                st.exact_left += 1;
                if std::env::var("DAT_CLUSTERS").is_ok() {
                    self.clusters_dbg("exact", rows, &lx, &vx);
                }
            }
        }
        // A solve whose every row keeps its gap but some row pushes past its bound (over-push:
        // a slightly faster parting) is taken as resolved (`DAT_OVERPUSH=1`, a measurement): the
        // pass's work on the conserved energy is checked by the energy tests.
        if !ok && std::env::var("DAT_OVERPUSH").is_ok_and(|v| v == "1") && rows.iter().all(|r| self.keeps_gap(r, vel)) {
            ok = true;
            st.overpush += 1;
        }
        for (r, l) in rows.iter_mut().zip(l) {
            r.l = l;
        }
        ok
    }

    /// Gershgorin on the Jacobi-scaled matrix D^-½ A D^-½ (`DAT_PRECOND=scaled`): row i's
    /// dᵢ = √Aᵢᵢ · Σⱼ |wᵢⱼ| mⱼ⁻¹ Tⱼ, Tⱼ = Σₖ |wₖⱼ| / √Aₖₖ over the rows at node j, Aᵢᵢ = Σⱼ wᵢⱼ² mⱼ⁻¹.
    /// diag(d) ⪰ A (the scaled matrix's rows dominated), and a row of small weights at a node
    /// many rows share is no longer held to those rows' pace.
    fn scaled_diag(&self, rows: &[VRow], base: &[Vec<Vec3>], dup: &[bool]) -> Vec<f32> {
        let aii: Vec<f32> = rows.iter().map(|r| (0..4).map(|j| r.w[j] * r.w[j] * self.mi(r.k[j])).sum()).collect();
        let mut t: Vec<Vec<f64>> = base.iter().map(|x| vec![0.0; x.len()]).collect();
        for ((r, &a), &u) in rows.iter().zip(&aii).zip(dup) {
            if u || a <= 0.0 {
                continue;
            }
            for j in 0..4 {
                if self.mi(r.k[j]) > 0.0 {
                    t[r.k[j].0][r.k[j].1 as usize] += (r.w[j].abs() / a.sqrt()) as f64;
                }
            }
        }
        rows.iter().zip(&aii).zip(dup).map(|((r, &a), &u)| if u || a <= 0.0 { 0.0 } else { a.sqrt() * (0..4).map(|j| r.w[j].abs() * self.mi(r.k[j]) * t[r.k[j].0][r.k[j].1 as usize] as f32).sum::<f32>() }).collect()
    }

    fn power_diag(&self, rows: &[VRow], base: &[Vec<Vec3>]) -> Vec<f32> {
        let dj: Vec<f32> = rows.iter().map(|r| (0..4).map(|j| r.w[j] * r.w[j] * self.mi(r.k[j])).sum()).collect();
        let zero: Vec<Vec<Vec3>> = base.iter().map(|x| vec![Vec3::ZERO; x.len()]).collect();
        let mut v: Vec<f32> = vec![1.0; rows.len()];
        let mut vel = zero.clone();
        let mut lmax = 1.0f32;
        for _ in 0..10 {
            self.velocities(rows, &v, 1.0, &zero, &mut vel);
            let u: Vec<f32> = rows.iter().zip(&dj).map(|(r, &d)| if d > 0.0 { Self::normal(r, &vel) / d } else { 0.0 }).collect();
            let n = u.iter().fold(0.0f32, |a, x| a.max(x.abs()));
            if !(n > 0.0) {
                break;
            }
            lmax = n / v.iter().fold(0.0f32, |a, x| a.max(x.abs()));
            v = u.iter().map(|x| x / n).collect();
        }
        dj.iter().map(|d| d * lmax * 1.05).collect()
    }

    /// A measurement (`DAT_SOLVE_TRACE=1`, the first unsettled solve of the process): APGD from
    /// `l` on to 20,000 iterations, the worst push past the bound, closing and settle count.
    fn solve_trace(&self, rows: &[VRow], d: &[f32], l0: &[f32], base: &[Vec<Vec3>]) {
        let (mut l, mut y) = (l0.to_vec(), l0.to_vec());
        let (mut vy, mut vel) = (base.to_vec(), base.to_vec());
        for used in 1..=20000u32 {
            self.velocities(rows, &y, 1.0, base, &mut vy);
            let next: Vec<f32> = rows.iter().zip(&y).zip(d).map(|((r, &y), &d)| if d > 0.0 { (y - (Self::normal(r, &vy) + r.b) / d).max(0.0) } else { 0.0 }).collect();
            if used % APGD_RESTART == 0 {
                y.clone_from(&next);
            } else {
                let beta = f32::from_bits(APGD_BETA_BITS[(used % APGD_RESTART) as usize - 1]);
                for ((y, &n), &o) in y.iter_mut().zip(&next).zip(&l) {
                    *y = n + beta * (n - o);
                }
            }
            if used <= 80 {
                self.velocities(rows, &next, 1.0, base, &mut vel);
                let (i, _) = rows.iter().zip(&next).enumerate().map(|(i, (r, &l))| (i, if l > 0.0 { (Self::normal(r, &vel) + r.b) / r.b.abs().max(1e-3) } else { 0.0 })).fold((0, f32::MIN), |a, b| if b.1 > a.1 { b } else { a });
                let g = Self::normal(&rows[i], &vel) + rows[i].b;
                let gy = Self::normal(&rows[i], &vy) + rows[i].b;
                eprintln!("ROW it {used} row {i} | l {:.6e} -> next {:.6e}, y {:.6e}, d {:.3e}, g(next) {g:.4e}, g(y) {gy:.4e}, b {:.3e}", l[i], next[i], y[i], d[i], rows[i].b);
            }
            l = next;
            if used.is_power_of_two() || used % 5000 == 0 {
                self.velocities(rows, &l, 1.0, base, &mut vel);
                let prec = self.precision(rows, &l, &vel);
                let unset = rows.iter().zip(&l).filter(|(r, &l)| !self.row_settled(r, l, &vel, &prec)).count();
                let push = rows.iter().zip(&l).map(|(r, &l)| { let g = Self::normal(r, &vel) + r.b; if l > 0.0 { g / r.b.abs().max(1e-3) } else { 0.0 } }).fold(0f32, f32::max);
                let close = rows.iter().map(|r| { let g = Self::normal(r, &vel) + r.b; -g * self.h / self.pairs[r.q].xi.min(r.s0.max(1e-9)) }).fold(0f32, f32::max);
                eprintln!("TRACE it {used} rows {} unsettled {unset} | worst push past bound / bound {push:.2e}, worst closing / gap {close:.2e}", rows.len());
            }
        }
    }

    /// The row closes past its bound by at most [`ROW_GAP_SHARE`] of what it may close to.
    fn keeps_gap(&self, r: &VRow, vel: &[Vec<Vec3>]) -> bool {
        -(Self::normal(r, vel) + r.b) * self.h <= gap_share() * self.pairs[r.q].xi.min(r.s0.max(0.0))
    }

    /// A measurement (`DAT_CLUSTERS=1`): the rows left unsettled and the sizes of the clusters
    /// that hold them.
    fn clusters_dbg(&self, tag: &str, rows: &[VRow], l: &[f32], vel: &[Vec<Vec3>]) {
        let comp = self.clusters(rows);
        let prec = self.precision(rows, l, vel);
        let mut size: HashMap<usize, (usize, usize)> = Default::default();
        for i in 0..rows.len() {
            let e = size.entry(comp[i]).or_default();
            e.0 += 1;
            if !self.row_settled(&rows[i], l[i], vel, &prec) {
                e.1 += 1;
            }
        }
        let mut v: Vec<(usize, usize)> = size.values().copied().filter(|x| x.1 > 0).collect();
        v.sort_unstable_by(|a, b| b.cmp(a));
        let worst = rows.iter().zip(l).filter(|(r, &l)| !self.row_settled(r, l, vel, &prec)).map(|(r, &l)| { let g = Self::normal(r, vel) + r.b; (-g * self.h / self.pairs[r.q].xi.min(r.s0.max(1e-9)), l * g, g, r.b) }).fold((0f32, 0f32, 0f32, 0f32), |a, b| if b.1 > a.1 { (a.0.max(b.0), b.1, b.2, b.3) } else { (a.0.max(b.0), a.1, a.2, a.3) });
        eprintln!("clusters {tag} rows {} | clusters with unsettled (rows, unsettled): {:?} | worst closing/xi {:.3}, push work {:.2e} (g {:.2e}, b {:.2e})", rows.len(), &v[..v.len().min(8)], worst.0, worst.1, worst.2, worst.3);
    }

    /// The rounds: rows from the pairs colliding over the paths, solved, positions following, until
    /// nothing new collides. True when resolved.
    #[allow(clippy::too_many_arguments)]
    fn rounds(&self, x1: &mut [Vec<Vec3>], vel: &mut [Vec<Vec3>], rounds: u32, st: &mut CcdStats, collide: &dyn Fn(&[Vec<Vec3>]) -> Vec<(usize, f32)>, vpre: &[Vec<Vec3>], e: f32, warm: &mut Warm) -> bool {
        // Poisson's restitution (Stronge; frictionless multi-contact: no energy gained for
        // e ≤ 1): the impact solved inelastic first, its compression impulses λ_c; then e·λ_c
        // added on the true impacts' rows alone, positions following; then the rounds again,
        // inelastic, for what that extra parting meets. The kinetic energy's change is then
        // (1 + e)(e − 1)/2·|Δv_c|²_M: 0 at e = 1. (Newton's law in the rows themselves,
        // J v⁺ ≥ −e·u⁻ on every row at once, let coupled rows do +591 kJ of work over head
        // 100 at e = 1, 2026-11-27.)
        let mut rows = Vec::new();
        let done = self.rounds_inner(x1, vel, rounds, st, collide, vpre, warm, &mut rows);
        if !done || e <= 0.0 || self.newton_e > 0.0 {
            return done;
        }
        let imp: Vec<VRow> = rows.into_iter().filter(|r| r.imp && r.l > 0.0).collect();
        if imp.is_empty() {
            return done;
        }
        let l: Vec<f32> = imp.iter().map(|r| r.l).collect();
        let base = vel.to_vec();
        self.velocities(&imp, &l, e, &base, vel);
        for v in 0..x1.len() {
            for i in 0..x1[v].len() {
                x1[v][i] += (vel[v][i] - base[v][i]) * self.h;
            }
        }
        st.restituted += imp.len() as u64;
        let mut more = Vec::new();
        self.rounds_inner(x1, vel, rounds, st, collide, &[], warm, &mut more)
    }

    /// Projected Gauss–Seidel (`DAT_PGS=1`, a CPU measurement): each row in order moves its λ to
    /// where its own constraint holds against the velocities the rows before it left (the exact
    /// diagonal, Σ wⱼ²/mⱼ), the changes summed per node in 64 bits; settled as [`Self::solve`].
    /// Sequential in a fixed order: deterministic on the CPU (a GPU needs colours).
    fn solve_pgs(&self, rows: &mut [VRow], base: &[Vec<Vec3>], vel: &mut [Vec<Vec3>], st: &mut CcdStats) -> bool {
        let d: Vec<f32> = rows.iter().map(|r| (0..4).map(|j| r.w[j] * r.w[j] * self.mi(r.k[j])).sum()).collect();
        let mut l: Vec<f32> = rows.iter().map(|r| r.l).collect();
        // Velocities as f64 while sweeping (base + M⁻¹Jᵀλ), rebuilt exactly at the end.
        let mut v: Vec<Vec<glam::DVec3>> = base.iter().map(|x| x.iter().map(|u| u.as_dvec3()).collect()).collect();
        for (r, &lr) in rows.iter().zip(&l) {
            for j in 0..4 {
                let m = self.mi(r.k[j]);
                if m > 0.0 && lr != 0.0 {
                    v[r.k[j].0][r.k[j].1 as usize] += (r.n * (r.w[j] * m * lr)).as_dvec3();
                }
            }
        }
        self.velocities(rows, &l, 1.0, base, vel);
        let mut ok = self.settled(rows, &l, vel);
        let mut used = 0u32;
        while !ok && used < self.iters {
            used += 1;
            for (i, r) in rows.iter().enumerate() {
                if d[i] <= 0.0 {
                    continue;
                }
                let cv: f64 = (0..4).map(|j| r.w[j] as f64 * r.n.as_dvec3().dot(v[r.k[j].0][r.k[j].1 as usize])).sum();
                let nl = (l[i] as f64 - (cv + r.b as f64) / d[i] as f64).max(0.0) as f32;
                let dl = nl - l[i];
                if dl != 0.0 {
                    for j in 0..4 {
                        let m = self.mi(r.k[j]);
                        if m > 0.0 {
                            v[r.k[j].0][r.k[j].1 as usize] += (r.n * (r.w[j] * m * dl)).as_dvec3();
                        }
                    }
                    l[i] = nl;
                }
            }
            self.velocities(rows, &l, 1.0, base, vel);
            ok = self.settled(rows, &l, vel);
        }
        st.row_iters += used as u64;
        for (r, l) in rows.iter_mut().zip(l) {
            r.l = l;
        }
        ok
    }

    /// Block Jacobi (`DAT_BLOCK=n`, a measurement): the rows grouped by their main node (the
    /// largest |w|: a node-against-triangle pair's node), each group's rows solved together by `n`
    /// projected Gauss-Seidel sweeps with every other group's impulses held, the groups combined
    /// as mass splitting does rows (each node's inverse mass times the groups it is in), so the
    /// sum of all groups' changes is a convergent Jacobi step. Impulses stay on rows, equal and
    /// opposite: momentum is kept. A group's rows at a crowded node are solved together, where
    /// Gershgorin's per-row step is hundreds of times too small (the stall traced 2026-11-27).
    fn solve_block(&self, rows: &mut [VRow], base: &[Vec<Vec3>], vel: &mut [Vec<Vec3>], st: &mut CcdStats, sweeps: u32) -> bool {
        let main = |r: &VRow| r.k[(0..4).max_by(|&a, &b| r.w[a].abs().total_cmp(&r.w[b].abs())).unwrap_or(0)];
        let mut groups: HashMap<(usize, u32), Vec<usize>> = HashMap::new();
        for (i, r) in rows.iter().enumerate() {
            groups.entry(main(r)).or_default().push(i);
        }
        let mut groups: Vec<Vec<usize>> = groups.into_values().collect();
        groups.sort();
        let mut in_groups: HashMap<(usize, u32), u32> = HashMap::new();
        for g in &groups {
            let nodes: std::collections::HashSet<(usize, u32)> = g.iter().flat_map(|&i| rows[i].k).collect();
            for k in nodes {
                *in_groups.entry(k).or_default() += 1;
            }
        }
        let ms = |k: (usize, u32)| self.mi(k) as f64 * in_groups.get(&k).copied().unwrap_or(1) as f64;
        let d: Vec<f64> = rows.iter().map(|r| (0..4).map(|j| (r.w[j] as f64).powi(2) * ms(r.k[j])).sum()).collect();
        let mut l: Vec<f32> = rows.iter().map(|r| r.l).collect();
        let at = |v: &[Vec<glam::DVec3>], k: (usize, u32)| v[k.0][k.1 as usize];
        let rebuild = |l: &[f32]| -> Vec<Vec<glam::DVec3>> {
            let mut v: Vec<Vec<glam::DVec3>> = base.iter().map(|x| x.iter().map(|u| u.as_dvec3()).collect()).collect();
            for (r, &lr) in rows.iter().zip(l) {
                for j in 0..4 {
                    v[r.k[j].0][r.k[j].1 as usize] += r.n.as_dvec3() * (r.w[j] as f64 * self.mi(r.k[j]) as f64 * lr as f64);
                }
            }
            v
        };
        self.velocities(rows, &l, 1.0, base, vel);
        let mut ok = self.settled(rows, &l, vel);
        let mut used = 0u32;
        while !ok && used < self.iters {
            used += 1;
            let v = rebuild(&l);
            let mut next = l.clone();
            for g in &groups {
                // This group's own change of velocity, by its split masses, over the held state.
                let mut dv: HashMap<(usize, u32), glam::DVec3> = HashMap::new();
                for _ in 0..sweeps {
                    for &i in g {
                        let r = &rows[i];
                        if d[i] <= 0.0 {
                            continue;
                        }
                        let n = r.n.as_dvec3();
                        let cv: f64 = (0..4).map(|j| r.w[j] as f64 * n.dot(at(&v, r.k[j]) + dv.get(&r.k[j]).copied().unwrap_or_default())).sum();
                        let nl = (next[i] as f64 - (cv + r.b as f64) / d[i]).max(0.0);
                        let dl = nl - next[i] as f64;
                        if dl != 0.0 {
                            for j in 0..4 {
                                *dv.entry(r.k[j]).or_default() += n * (r.w[j] as f64 * ms(r.k[j]) * dl);
                            }
                            next[i] = nl as f32;
                        }
                    }
                }
            }
            l = next;
            self.velocities(rows, &l, 1.0, base, vel);
            ok = self.settled(rows, &l, vel);
        }
        st.row_iters += used as u64;
        for (r, l) in rows.iter_mut().zip(l) {
            r.l = l;
        }
        ok
    }

    /// The rows' impulses into the next step's warm starts: pressed contacts only (an impact's
    /// impulse, b < 0, is no guess for the next step: seeded there, a node shared by many such
    /// rows started past 476 m/s and its fixed-point sums overflowed, head-on 100).
    fn keep(rows: &[VRow], warm: &mut Warm, done: bool) -> bool {
        // (`DAT_NOWARM=1`: none kept, a measurement.)
        let none = std::env::var("DAT_NOWARM").is_ok();
        for r in rows.iter().filter(|r| !none && r.l > 0.0 && r.b >= 0.0) {
            warm.next.insert(r.k, r.l);
        }
        done
    }

    #[allow(clippy::too_many_arguments)]
    fn rounds_inner(&self, x1: &mut [Vec<Vec3>], vel: &mut [Vec<Vec3>], rounds: u32, st: &mut CcdStats, collide: &dyn Fn(&[Vec<Vec3>]) -> Vec<(usize, f32)>, vpre: &[Vec<Vec3>], warm: &mut Warm, out: &mut Vec<VRow>) -> bool {
        let pos = |x: &[Vec<Vec3>], k: &[(usize, u32); 4]| k.map(|(v, i)| x[v][i as usize]);
        let (vb, xb) = (vel.to_vec(), x1.to_vec());
        let mut rows: Vec<VRow> = Vec::new();
        let mut listed: std::collections::HashMap<usize, usize> = Default::default();
        // (`DAT_BOUNDED=1`, a measurement; Fable's bounded rounds: a pair's row re-fitted at most
        // twice a pass, then its direction frozen and only its bound tightened, one way.)
        let bounded = std::env::var("DAT_BOUNDED").is_ok_and(|v| v == "1");
        let mut refits: std::collections::HashMap<usize, u32> = Default::default();
        let mut settled = false;
        let keep_rows = std::env::var("DAT_KEEPROWS").is_ok_and(|v| v == "1");
        // Speculative rows (`DAT_SPEC=1`, a measurement; Catto's speculative contact): every pair
        // whose start distance is within its gap and the two sides' paths this step is a row from
        // the first round, linearised at the start, bounded by its own gap (b ≥ 0: inactive until
        // the solve needs it), so a round's response does not cascade into pairs not yet rows.
        if std::env::var("DAT_SPEC").is_ok_and(|v| v == "1") {
            for (q, pr) in self.pairs.iter().enumerate() {
                let (a, b) = (pos(self.x0, &pr.k), pos(x1, &pr.k));
                let path = |r: std::ops::Range<usize>| r.map(|j| (b[j] - a[j]).length()).fold(0.0f32, f32::max);
                let (w, gv) = closest(pr.nn, a);
                let d0 = gv.length();
                if d0 <= 0.0 || d0 - pr.xi > path(0..pr.nn) + path(pr.nn..4) {
                    continue;
                }
                let n = gv / d0;
                let s0: f32 = (0..4).map(|j| w[j] * n.dot(a[j])).sum();
                let mut r = VRow { q, k: pr.k, w, n, b: (s0 - pr.xi).max(0.0) / self.h, l: warm.prev.get(&pr.k).copied().unwrap_or(0.0), s0, imp: false };
                r.imp = !vpre.is_empty() && Self::normal(&r, vpre) < 0.0 && !warm.touched_prev.contains(&pr.k);
                warm.touched_next.insert(pr.k);
                listed.insert(q, rows.len());
                rows.push(r);
            }
            st.spec_rows += rows.len() as u64;
        }
        for round_no in 0..rounds {
            let hit = collide(x1);
            st.rounds += 1;
            if hit.is_empty() {
                { let done = Self::keep(&rows, warm, true); *out = rows; return done; }
            }
            st.hits += hit.len() as u64;
            let mut fresh = 0usize;
            let mut relin = 0usize;
            let tips = (round_no == 0 && rounds > 1).then(|| super::ccd::strut::active_tips(self.pairs, &hit));
            for &(q, t) in &hit {
                let pr = &self.pairs[q];
                let (a, b) = (pos(self.x0, &pr.k), pos(x1, &pr.k));
                if tips.as_ref().is_some_and(|tips| pr.waits_for_tip(tips)) { continue; }
                // A pair already a row that ends at least (1 − ROW_GAP_SHARE) of what it may
                // close to (its gap, or its start distance when it began inside the gap) keeps
                // its row; one closer is linearised again at its impact now (its normal turns
                // with its features), keeping its λ.
                // The end separation is signed, along the row's own normal: a pair that passed
                // through within the step is as far apart unsigned as one that stopped short.
                let old = listed.get(&q).copied();
                // (A row built again only to follow its pair, `DAT_RELIN_ALL`: not a change.)
                let mut quiet = false;
                if let Some(i) = old {
                    let r = &rows[i];
                    let s_end: f32 = (0..4).map(|j| r.w[j] * r.n.dot(b[j])).sum();
                    // And the pair's true closest gap at the end, along the row's normal: the
                    // row's own weights are those of its impact, and a feature that turned since
                    // can let the node through while that stays positive (head 100: a node
                    // 0.5 mm through its own triangle with the rounds "resolved", 2026-11-27).
                    // (`DAT_RELIN_LEN=1`, a measurement: the true end gap's length while it is on
                    // the row's side; a torque-free row's normal is the start gap's, and the true
                    // gap projected onto it reads short by cos θ every round.)
                    let gt = closest(pr.nn, b).1;
                    let s_true = if std::env::var("DAT_RELIN_LEN").is_ok_and(|v| v == "1") && gt.dot(r.n) > 0.0 { gt.length() } else { gt.dot(r.n) };
                    // (`DAT_RELIN_ALL=1`, a measurement: every row on its side at the end is built
                    // again there each round, sequential linearisation of the true gap, so a
                    // sliding pair's row follows its closest points.)
                    let all = std::env::var("DAT_RELIN_ALL").is_ok_and(|v| v == "1");
                    let passes = s_end.min(s_true) > 0.0 && s_end.min(s_true) >= relin_share() * r.s0.min(pr.xi);
                    quiet = passes;
                    if passes && !(all && s_true > 0.0) {
                        continue;
                    }
                    if bounded && !passes {
                        let c = refits.entry(q).or_insert(0);
                        *c += 1;
                        if *c > 2 {
                            // b ← min(b/2, b − deficit/(h·κ)), κ the end gap's direction against
                            // the row's, at least 0.5; never below 0 (a row may stop closing, never
                            // push apart). Still a change: a pair failing at b = 0 runs the rounds
                            // out to the zones.
                            let lim = relin_share() * r.s0.min(pr.xi);
                            let deficit = (lim - s_end.min(s_true)).max(0.0);
                            let kappa = gt.normalize_or_zero().dot(r.n).max(0.5);
                            let nb = (0.5 * r.b).min(r.b - deficit / (self.h * kappa)).max(0.0);
                            rows[i].b = nb;
                            relin += 1;
                            fresh += 1;
                            continue;
                        }
                    }
                    if std::env::var("DAT_CORNERS").is_ok() && s_end > 0.0 && s_end >= relin_share() * r.s0.min(pr.xi) {
                        // (A measurement: a pair the true gap alone sends back; its corner pairs'
                        // separations along the row's normal at the start and the end, over ξ,
                        // and the true gap's length over ξ.)
                        let (a0, a1) = (pos(self.x0, &pr.k), b);
                        let nn = pr.nn;
                        let corners = |x: &[Vec3; 4]| -> Vec<f32> { let mut v = Vec::new(); for i in 0..nn { for j in nn..4 { v.push(r.n.dot(x[j] - x[i])); } } v };
                        let c0 = corners(&a0).iter().fold(f32::MAX, |m, &x| m.min(x));
                        let c1 = corners(&a1).iter().fold(f32::MAX, |m, &x| m.min(x));
                        eprintln!("CORNERS nn {nn} start-min/xi {:.3} end-min/xi {:.3} s_true/xi {:.3} |true|/xi {:.3} limit/xi {:.3}", c0 / pr.xi, c1 / pr.xi, s_true / pr.xi, closest(nn, a1).1.length() / pr.xi, relin_share() * r.s0.min(pr.xi) / pr.xi);
                    }
                    if std::env::var("DAT_RELINWHY").is_ok() {
                        let lim = relin_share() * r.s0.min(pr.xi);
                        eprintln!("RELINWHY end {} true {} | s_end/lim {:.4} s_true/lim {:.4} s0/xi {:.3}", s_end <= 0.0 || s_end < lim, s_true <= 0.0 || s_true < lim, s_end / lim, s_true / lim, r.s0 / pr.xi);
                    }
                }
                // A fresh row at its impact; a row linearised again at the step's end, where it
                // is tested (at its impact again, a turned feature's row settled each round with
                // the true end gap still under the test: the rounds ran out, 2026-11-27).
                // (Only while the end is on the row's side: a pair through at the end is
                // linearised at its impact, or its normal would point through.)
                let t = match old {
                    Some(i) if closest(pr.nn, b).1.dot(rows[i].n) > 0.0 => 1.0,
                    _ => t,
                };
                let at = [0, 1, 2, 3].map(|j| a[j] + (b[j] - a[j]) * t);
                let (mut w, gv) = closest(pr.nn, at);
                let mut n = gv.normalize_or_zero();
                if n == Vec3::ZERO {
                    continue;
                }
                // Torque-free rows (`DAT_LEVER=1`, a measurement): the step applies an impulse
                // from the start positions (x1 = x0 + h·v), so a row's torque is its start gap
                // g₀ = Σ wⱼ·x0ⱼ crossed with λn; along g₀ it is none (frictionless contact's line
                // of action through both points), taken where g₀ is within 60° of the impact's n.
                // Torque-free by the weights (`DAT_LEVER=2`, a measurement; Fable's design,
                // 2026-11-28, `active::shift_weights`): the natural normal kept, the weights moved
                // to the start feature's point under the node along it, so Σ wⱼ·x0ⱼ ∥ n (the
                // discrete Noether condition); the turned normal where that point does not exist.
                let shifted = if lever_shift() { active::shift_weights(pr.nn, a, n) } else { None };
                if let Some(ws) = shifted {
                    w = ws;
                    st.lever_shifted += 1;
                } else if lever() || lever_shift() {
                    let g0: Vec3 = (0..4).map(|j| a[j] * w[j]).sum();
                    let d = g0.normalize_or_zero();
                    if d.dot(n) > 0.5 {
                        n = d;
                    }
                }
                if !quiet {
                    fresh += 1;
                }
                let s0: f32 = (0..4).map(|j| w[j] * n.dot(a[j])).sum();
                // The bound on the end separation along n: close to the gap ξ and no further.
                // (Measured from the step's start, as the CCD's paths are: the same bound taken
                // from the rounds' start positions cut side 60's zones from 2,750 to 30 but let
                // head 100 cross 7 times, 2026-11-27.)
                let mut r = VRow { q, k: pr.k, w, n, b: (s0 - pr.xi).max(0.0) / self.h, l: warm.prev.get(&pr.k).copied().unwrap_or(0.0), s0, imp: false };
                r.imp = !vpre.is_empty() && Self::normal(&r, vpre) < 0.0 && !warm.touched_prev.contains(&pr.k);
                // (`DAT_E_SELF=1`, a measurement: Newton's law on a car's own pairs alone.)
                if self.newton_e > 0.0 && r.imp && (std::env::var("DAT_E_SELF").is_err() || pr.k.iter().all(|k| k.0 == pr.k[0].0)) {
                    r.b = r.b.min(self.newton_e * Self::normal(&r, vpre));
                }
                warm.touched_next.insert(pr.k);
                match old {
                    // Monotone rounds (`DAT_KEEPROWS=1`, a measurement): the pair's earlier row is
                    // kept beside its new one, so the constraint set only grows and a pair cannot
                    // cycle between its forms.
                    Some(_) if keep_rows => {
                        relin += 1;
                        listed.insert(q, rows.len());
                        rows.push(r);
                    }
                    Some(i) => {
                        relin += usize::from(!quiet);
                        r.l = rows[i].l;
                        rows[i] = r;
                    }
                    None => {
                        listed.insert(q, rows.len());
                        rows.push(r);
                    }
                }
            }
            // Every pair still meeting its gap is a row the last solve settled: resolved.
            if fresh == 0 && settled {
                { let done = Self::keep(&rows, warm, true); *out = rows; return done; }
            }
            if std::env::var("DAT_VDBG").is_ok() {
                eprintln!("vdbg round {} in {round_no} hits {} fresh {} relin {} settled {} rows {}", st.rounds, hit.len(), fresh, relin, settled, rows.len());
            }
            settled = self.solve(&mut rows, &vb, vel, st);
            for v in 0..x1.len() {
                for i in 0..x1[v].len() {
                    x1[v][i] = xb[v][i] + (vel[v][i] - vb[v][i]) * self.h;
                }
            }
        }
        let done = Self::keep(&rows, warm, false);
        *out = rows;
        done
    }
}

/// The step's velocity contact (module doc): `x0` the start, `x1` the end and `vel` the kicked
/// velocities (both moved by the impulses), `vpre` the velocities before the kick, `e` the impact
/// law's restitution. True when nothing collides any more.
#[allow(clippy::too_many_arguments)]
pub(super) fn velocity_rounds(pairs: &[CcdPair], x0: &[Vec<Vec3>], x1: &mut [Vec<Vec3>], vel: &mut [Vec<Vec3>], im: &[Vec<f32>], h: f32, rounds: u32, st: &mut CcdStats, collide: &dyn Fn(&[Vec<Vec3>]) -> Vec<(usize, f32)>, vpre: &[Vec<Vec3>], e: f32, warm: &mut Warm) -> bool {
    let iters = std::env::var("DAT_ROW_ITERS").ok().and_then(|v| v.parse().ok()).unwrap_or(ROW_ITERS);
    let newton_e = if std::env::var("DAT_RESTITUTE").is_ok_and(|v| v == "newton") { e } else { 0.0 };
    // Barrier contact in place of the rows (`ccd_barrier`, `DAT_BARRIER=1`, a measurement).
    if std::env::var("DAT_BARRIER").is_ok_and(|v| v == "1") {
        // Every iterate and every move between them is crossing-free, so the step's start and end
        // are joined by a path that never crosses: no tunnelling, whatever the straight line from
        // start to end meets (the CCD's paths). The crash tests count crossings at the end states.
        let _ = collide;
        barrier::barrier(pairs, x0, x1, vel, im, h, st);
        return true;
    }
    // (`DAT_PASS_LOG=file`, a measurement: a line a pass, "rounds iterations", the products.)
    let (r0, i0) = (st.rounds, st.row_iters);
    let done = Ctx { pairs, x0, im, h, iters, newton_e }.rounds(x1, vel, rounds, st, collide, vpre, e, warm);
    if let Ok(f) = std::env::var("DAT_PASS_LOG") {
        use std::io::Write;
        if let Ok(mut fh) = std::fs::OpenOptions::new().create(true).append(true).open(f) {
            let _ = writeln!(fh, "{} {}", st.rounds - r0, st.row_iters - i0);
        }
    }
    done
}

/// The contact's work m·(v − v_f)·(v⁻ + v)/2 is g(v) − g(v_f), g(v) = ½m(v·(v⁻ − v_f) + |v|²):
/// a phase's work is g's change over it. 0 when not measured (`vf` empty).
pub(super) fn shadow(vel: &[Vec<Vec3>], vpre: &[Vec<Vec3>], m: &[Vec<f32>], vf: &[Vec<Vec3>]) -> f64 {
    if vpre.is_empty() || vf.len() != vel.len() {
        return 0.0;
    }
    vel.iter().zip(vpre).zip(m).zip(vf).map(|(((v, p), m), f)| v.iter().zip(p).zip(m).zip(f).map(|(((v, p), &m), f)| 0.5 * m as f64 * (v.dot(*p - *f) as f64 + v.length_squared() as f64)).sum::<f64>()).sum()
}

/// [`velocity_rounds`] under the impact law's guard (the owner's rule: e never above the energy
/// before the pass): a pass whose rows did positive work (`g`'s change past
/// [`super::ccd::E_GUARD_TOL`]) is solved again from its start with e halved, then with e = 0.
/// (Coupled rows' Newton laws did +591 kJ over a head 100 run at e = 1, 2026-11-27.)
#[allow(clippy::too_many_arguments)]
pub(super) fn guarded_rounds(pairs: &[CcdPair], x0: &[Vec<Vec3>], x1: &mut [Vec<Vec3>], vel: &mut [Vec<Vec3>], im: &[Vec<f32>], h: f32, rounds: u32, st: &mut CcdStats, collide: &dyn Fn(&[Vec<Vec3>]) -> Vec<(usize, f32)>, vpre: &[Vec<Vec3>], e: f32, warm: &mut Warm, g: &dyn Fn(&[Vec<Vec3>]) -> f64, g_in: f64) -> bool {
    let (x1s, vels) = (x1.to_vec(), vel.to_vec());
    let mut e_now = e;
    loop {
        let done = velocity_rounds(pairs, x0, x1, vel, im, h, rounds, st, collide, vpre, e_now, warm);
        if e_now == 0.0 || warm.vf.is_empty() || g(vel) - g_in <= super::ccd::E_GUARD_TOL {
            return done;
        }
        st.e_scaled += 1;
        e_now = if e_now > 0.5 * e { 0.5 * e } else { 0.0 };
        x1.clone_from_slice(&x1s);
        vel.clone_from_slice(&vels);
    }
}

/// Rows that are an earlier row's constraint (as [`dups_dbg`] counts).
fn dup_rows(rows: &[VRow]) -> Vec<bool> {
    let key = |r: &VRow| { let mut k: Vec<((usize, u32), f32)> = (0..4).filter(|&j| r.w[j] != 0.0).map(|j| (r.k[j], r.w[j])).collect(); k.sort_by(|a, b| a.0.cmp(&b.0)); k };
    let keys: Vec<_> = rows.iter().map(key).collect();
    (0..rows.len()).map(|i| (0..i).any(|o| keys[o].len() == keys[i].len() && keys[o].iter().zip(&keys[i]).all(|(a, b)| a.0 == b.0 && (a.1 - b.1).abs() < 1e-5) && rows[o].n.dot(rows[i].n) > 1.0 - 5e-11 && !(0..o).any(|_| false))).collect()
}

/// A measurement (`DAT_DUPS=1`): rows that are the same constraint as an earlier row of the
/// solve (the same nodes with nonzero weights, weights within 1e-5, normals within 1e-5 rad).
fn dups_dbg(rows: &[VRow]) {
    let key = |r: &VRow| { let mut k: Vec<((usize, u32), f32)> = (0..4).filter(|&j| r.w[j] != 0.0).map(|j| (r.k[j], r.w[j])).collect(); k.sort_by(|a, b| a.0.cmp(&b.0)); k };
    let mut dup = 0usize;
    for (i, r) in rows.iter().enumerate() {
        let ki = key(r);
        if rows[..i].iter().any(|o| { let ko = key(o); ko.len() == ki.len() && ko.iter().zip(&ki).all(|(a, b)| a.0 == b.0 && (a.1 - b.1).abs() < 1e-5) && o.n.dot(r.n) > 1.0 - 5e-11 }) {
            dup += 1;
        }
    }
    eprintln!("DUPS rows {} duplicates {}", rows.len(), dup);
}
