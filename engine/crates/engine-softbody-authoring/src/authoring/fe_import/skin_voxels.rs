//! The voxel grid the outer surface is found on ([`super::skin_surface`]).
//!
//! Every included FE triangle is rasterised into [`VOXEL`] cells, and the grid closed by
//! one cell (dilated, then eroded: gaps under about 3 cm, shut lines and grille slots, are
//! solid). The ground (y = 0) is solid too: the car stands on it, so the slot under the
//! floor is no wider than the ground clearance and the envelope's ball never rolls under
//! the car. Without it the air under the floor was outer air seen sideways, and the walls
//! there (a tunnel's, a tank's, a sill's inner face 0.4 m inside the Camry's footprint)
//! took surface nodes and counted in coverage (C1). **Outer air** is air that is both:
//! * in the car's envelope: within [`ENVELOPE`] of the centre of a ball of that radius that
//!   rolls in from outside without touching the car (a closing by that ball). Openings
//!   narrower than the ball (window apertures without glass, a cage's sides, the gap behind
//!   a pickup's cab, the engine bay from below) are spanned; a concave corner of angle θ
//!   loses `R (1/sin(θ/2) - 1)` of depth (a windscreen's base at 140°: 3 cm);
//! * seen from outside: a straight line of envelope air runs from it out of the grid along
//!   one of the 17 lattice directions that do not point down (`dy` 0 or 1; a diagonal step
//!   needs its axis cells free too, so a line never slips between two cells that touch on
//!   an edge). Air seen only from below (the floor pan, the wheelhouses behind the tyres)
//!   is not: the skin is open underneath, as the generated cars' is.

use super::summary::Summary;
use glam::DVec3;

/// The grid's cell (m).
pub const VOXEL: f64 = 0.015;
/// The envelope ball's radius (m).
pub const ENVELOPE: f64 = 0.5;
pub const RAW: u8 = 1;
pub const CLOSED: u8 = 2;
pub const ENV: u8 = 4;
pub const OUTER: u8 = 8;

pub struct Vox {
    pub lo: DVec3,
    pub n: [usize; 3],
    pub f: Vec<u8>,
}

/// Squared distance transform along one line (Felzenszwalb and Huttenlocher's lower
/// envelope of parabolas): `out[q] = min_p (q - p)² + f[p]`.
fn edt_line(f: &[f64], v: &mut [usize], z: &mut [f64], out: &mut [f64]) {
    let n = f.len();
    let sect = |q: usize, p: usize| ((f[q] + (q * q) as f64) - (f[p] + (p * p) as f64)) / (2.0 * (q as f64 - p as f64));
    let mut k = 0usize;
    v[0] = 0;
    z[0] = f64::NEG_INFINITY;
    z[1] = f64::INFINITY;
    for q in 1..n {
        let mut s = sect(q, v[k]);
        while s <= z[k] {
            k -= 1;
            s = sect(q, v[k]);
        }
        k += 1;
        v[k] = q;
        z[k] = s;
        z[k + 1] = f64::INFINITY;
    }
    k = 0;
    for (q, o) in out.iter_mut().enumerate().take(n) {
        while z[k + 1] < q as f64 {
            k += 1;
        }
        let dq = q as f64 - v[k] as f64;
        *o = dq * dq + f[v[k]];
    }
}

impl Vox {
    pub fn cell(&self, p: DVec3) -> [i64; 3] {
        let q = (p - self.lo) / VOXEL;
        [q.x.floor() as i64, q.y.floor() as i64, q.z.floor() as i64]
    }
    pub fn at(&self, c: [i64; 3]) -> Option<usize> {
        if (0..3).all(|k| c[k] >= 0 && (c[k] as usize) < self.n[k]) {
            Some((c[0] as usize * self.n[1] + c[1] as usize) * self.n[2] + c[2] as usize)
        } else {
            None
        }
    }
    pub fn has(&self, c: [i64; 3], bit: u8) -> bool {
        self.at(c).is_some_and(|i| self.f[i] & bit != 0)
    }
    fn strides(&self) -> [usize; 3] {
        [self.n[1] * self.n[2], self.n[2], 1]
    }
    /// Dilate (`grow`) or erode by one cell along each axis in turn (a 3x3x3 box), from
    /// bit `from` into bit `to`. Outside the grid is empty.
    fn box_pass(&mut self, from: u8, to: u8, grow: bool) {
        let mut cur: Vec<bool> = self.f.iter().map(|x| x & from != 0).collect();
        for (axis, &st) in self.strides().iter().enumerate() {
            let len = self.n[axis];
            let mut next = cur.clone();
            for i in 0..cur.len() {
                let c = (i / st) % len;
                let lo = c > 0 && cur[i - st];
                let hi = c + 1 < len && cur[i + st];
                next[i] = if grow { cur[i] || lo || hi } else { cur[i] && lo && hi };
            }
            cur = next;
        }
        for (i, v) in cur.into_iter().enumerate() {
            if v {
                self.f[i] |= to;
            } else {
                self.f[i] &= !to;
            }
        }
    }
    /// The squared distance (cells²) of every cell to the nearest cell where `site` holds.
    fn edt(&self, site: impl Fn(usize) -> bool) -> Vec<f32> {
        let big = 1e12f64;
        let mut d: Vec<f32> = (0..self.f.len()).map(|i| if site(i) { 0.0 } else { big as f32 }).collect();
        let nmax = *self.n.iter().max().unwrap();
        let (mut line, mut v, mut z, mut out) = (vec![0f64; nmax], vec![0usize; nmax], vec![0f64; nmax + 1], vec![0f64; nmax]);
        for (axis, &st) in self.strides().iter().enumerate() {
            let len = self.n[axis];
            for start in 0..self.f.len() {
                if (start / st) % len != 0 {
                    continue;
                }
                for c in 0..len {
                    line[c] = (d[start + c * st] as f64).min(big);
                }
                edt_line(&line[..len], &mut v, &mut z, &mut out[..len]);
                for c in 0..len {
                    d[start + c * st] = out[c] as f32;
                }
            }
        }
        d
    }
    /// ENV: the closing by a ball of radius `ball` (m; see the module docs).
    fn envelope(&mut self, ball: f64) {
        let r = ball / VOXEL;
        let r2 = (r * r) as f32;
        let to_car = self.edt(|i| self.f[i] & CLOSED != 0);
        // the ball's centres it can reach from the grid's faces
        let mut reach = vec![false; self.f.len()];
        let mut stack: Vec<usize> = Vec::new();
        let [nx, ny, nz] = self.n;
        for x in 0..nx {
            for y in 0..ny {
                for z in 0..nz {
                    if x == 0 || y == 0 || z == 0 || x + 1 == nx || y + 1 == ny || z + 1 == nz {
                        let i = (x * ny + y) * nz + z;
                        if to_car[i] >= r2 && !reach[i] {
                            reach[i] = true;
                            stack.push(i);
                        }
                    }
                }
            }
        }
        let st = self.strides();
        while let Some(i) = stack.pop() {
            for (axis, &s) in st.iter().enumerate() {
                let c = (i / s) % self.n[axis];
                for j in [(c > 0).then(|| i - s), (c + 1 < self.n[axis]).then(|| i + s)].into_iter().flatten() {
                    if !reach[j] && to_car[j] >= r2 {
                        reach[j] = true;
                        stack.push(j);
                    }
                }
            }
        }
        let to_ball = self.edt(|i| reach[i]);
        for (i, f) in self.f.iter_mut().enumerate() {
            if *f & CLOSED == 0 && to_ball[i] <= r2 {
                *f |= ENV;
            }
        }
    }
    /// OUTER: envelope air with a free lattice line out (see the module docs); `down`: the
    /// lines that point down count too (the underside's air, [`under_grid`]).
    fn outer_air(&mut self, down: bool) {
        let env: Vec<u8> = self.f.iter().map(|f| u8::from(f & ENV != 0)).collect();
        let mut out = vec![0u8; env.len()];
        let mut esc = vec![0u8; env.len()];
        let dys: &[i64] = if down { &[-1, 0, 1] } else { &[0, 1] };
        for &dy in dys {
            for dx in [-1i64, 0, 1] {
                for dz in [-1i64, 0, 1] {
                    if [dx, dy, dz] != [0; 3] {
                        self.escapes(&env, [dx, dy, dz], &mut esc);
                        out.iter_mut().zip(&esc).for_each(|(o, e)| *o |= e);
                    }
                }
            }
        }
        for (f, o) in self.f.iter_mut().zip(out) {
            if o != 0 {
                *f |= OUTER;
            }
        }
    }
    /// `esc`: the envelope cells whose line along `d` leaves the grid through envelope air. A
    /// cell's line goes on in the next cell's, so rows (along z) are done from the side the line
    /// leaves by, a whole row at a time: it needs only the row before it, unless `d` is along z.
    fn escapes(&self, env: &[u8], d: [i64; 3], esc: &mut [u8]) {
        let [nx, ny, nz] = self.n;
        let [dx, dy, dz] = d;
        let order = |n: usize, s: i64| (0..n).map(move |k| if s > 0 { n - 1 - k } else { k });
        for x in order(nx, dx) {
            for y in order(ny, dy) {
                let r = (x * ny + y) * nz;
                let here = &env[r..r + nz];
                let row = |a: i64, b: i64| self.at([x as i64 + a, y as i64 + b, 0]);
                let Some(q) = row(dx, dy) else {
                    esc[r..r + nz].copy_from_slice(here);
                    continue;
                };
                if dx == 0 && dy == 0 {
                    let mut ok = 1;
                    for z in order(nz, dz) {
                        ok &= here[z];
                        esc[r + z] = ok;
                    }
                    continue;
                }
                // The cells of the row whose next cell is in the grid; the line of the one at the
                // end, if any, leaves it there.
                let (a, m) = (usize::from(dz < 0), nz - usize::from(dz != 0));
                let b = (a as i64 + dz) as usize;
                let mut line = vec![0u8; m];
                let and = |line: &mut [u8], with: &[u8]| line.iter_mut().zip(with).for_each(|(l, w)| *l &= w);
                line.copy_from_slice(&esc[q + b..q + b + m]);
                and(&mut line, &here[a..a + m]);
                // the axis cells of a diagonal step free too
                for (cx, cy) in [(0, 0), (dx, 0), (0, dy), (dx, dy)] {
                    let Some(c) = row(cx, cy) else { continue };
                    for (cz, k) in [(0, a), (dz, b)] {
                        if [cx, cy, cz] != [0; 3] && [cx, cy, cz] != d {
                            and(&mut line, &env[c + k..c + k + m]);
                        }
                    }
                }
                esc[r..r + nz].copy_from_slice(here);
                esc[r + a..r + a + m].copy_from_slice(&line);
            }
        }
    }
}

/// The grid with every triangle of `parts` in it, closed, its envelope and outer air marked.
pub fn grid(s: &Summary, parts: &[usize]) -> Vox {
    let mut v = raster(s, parts);
    ground(&mut v);
    v.envelope(ENVELOPE);
    v.outer_air(false);
    v
}

/// The underside's ball (m): it rolls in from below with no ground under the car, so the
/// floor pan, the sills' lower and inner faces, the tunnel and the frame are reached where
/// the gap is wider than its diameter (the wheelhouses behind the tyres are not).
pub const UNDER_BALL: f64 = 0.2;

/// The underside's grid: [`raster`]'s cells with no ground, closed by a ball of
/// [`UNDER_BALL`], outer air seen along every lattice line, down included. What it sees and
/// [`grid`] does not (or sees facing down) is the underside (`skin_surface::outer_samples`).
pub fn under_grid(v: &Vox) -> Vox {
    let mut u = Vox { lo: v.lo, n: v.n, f: v.f.iter().map(|f| f & (RAW | CLOSED)).collect() };
    // the cells the ground filled are air again (RAW marks the car's own)
    let below = ((-u.lo.y) / VOXEL - 0.5).ceil().max(0.0) as usize;
    for x in 0..u.n[0] {
        for y in 0..below.min(u.n[1]) {
            for z in 0..u.n[2] {
                let i = (x * u.n[1] + y) * u.n[2] + z;
                if u.f[i] & RAW == 0 {
                    u.f[i] &= !CLOSED;
                }
            }
        }
    }
    u.envelope(UNDER_BALL);
    u.outer_air(true);
    u
}

fn ground(v: &mut Vox) {
    // the ground (y = 0, the summary's frame) is solid: the car stands on it
    let below = ((-v.lo.y) / VOXEL - 0.5).ceil().max(0.0) as usize;
    for x in 0..v.n[0] {
        for y in 0..below.min(v.n[1]) {
            for z in 0..v.n[2] {
                let i = (x * v.n[1] + y) * v.n[2] + z;
                v.f[i] |= CLOSED;
            }
        }
    }
}

/// Every triangle of `parts` rasterised (RAW) and the grid closed by one cell (CLOSED).
fn raster(s: &Summary, parts: &[usize]) -> Vox {
    let (mut lo, mut hi) = (DVec3::splat(f64::MAX), DVec3::splat(f64::MIN));
    for &p in parts {
        for i in s.part_nodes(p) {
            lo = lo.min(s.pos(i));
            hi = hi.max(s.pos(i));
        }
    }
    // room for the envelope's ball to roll round the car
    let pad = DVec3::splat(ENVELOPE + 4.0 * VOXEL);
    let lo = lo - pad;
    let ext = hi + pad - lo;
    let n = [0, 1, 2].map(|k| (ext[k] / VOXEL).ceil() as usize + 1);
    let mut v = Vox { lo, n, f: vec![0; n[0] * n[1] * n[2]] };
    for &p in parts {
        for t in s.part_tris(p) {
            let [a, b, c] = s.tris[t].map(|i| s.pos(i as usize));
            let l = (a - b).length().max((b - c).length()).max((c - a).length());
            let m = ((l / (0.5 * VOXEL)).ceil() as usize).max(1);
            for i in 0..=m {
                for j in 0..=(m - i) {
                    let q = a + (b - a) * (i as f64 / m as f64) + (c - a) * (j as f64 / m as f64);
                    if let Some(k) = v.at(v.cell(q)) {
                        v.f[k] |= RAW;
                    }
                }
            }
        }
    }
    v.box_pass(RAW, CLOSED, true);
    v.box_pass(CLOSED, CLOSED, false);
    for f in v.f.iter_mut() {
        if *f & RAW != 0 {
            *f |= CLOSED;
        }
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Whether the straight line from `c` along `d` leaves the grid through envelope air alone,
    /// every step's axis cells included: the module docs' definition, one cell at a time.
    fn leaves(v: &Vox, mut c: [i64; 3], d: [i64; 3]) -> bool {
        loop {
            if !v.has(c, ENV) {
                return false;
            }
            let to = |mask: usize| [0, 1, 2].map(|k| if mask >> k & 1 == 1 { c[k] + d[k] } else { c[k] });
            if v.at(to(7)).is_none() {
                return true;
            }
            if !(1..7).all(|m| v.has(to(m), ENV)) {
                return false;
            }
            c = to(7);
        }
    }

    #[test]
    fn outer_air_is_the_air_with_a_free_line_out() {
        // Pseudo-random solids of three densities in grids with sides of 1 to 11 cells.
        let mut seed = 7u32;
        let mut next = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            seed >> 16
        };
        for (n, solid) in [([9, 7, 11], 30), ([5, 11, 6], 10), ([1, 6, 9], 20), ([8, 1, 7], 20), ([7, 8, 1], 20)] {
            for down in [false, true] {
                let f = (0..n[0] * n[1] * n[2]).map(|_| if next() % 100 < solid { RAW } else { ENV }).collect();
                let mut v = Vox { lo: DVec3::ZERO, n, f };
                v.outer_air(down);
                let mut seen = 0;
                for x in 0..n[0] as i64 {
                    for y in 0..n[1] as i64 {
                        for z in 0..n[2] as i64 {
                            let free = (0..27).any(|k| {
                                let d = [k / 9 - 1, k / 3 % 3 - 1, k % 3 - 1];
                                d != [0; 3] && (down || d[1] >= 0) && leaves(&v, [x, y, z], d)
                            });
                            assert_eq!(v.has([x, y, z], OUTER), free, "{n:?} {down} {x} {y} {z}");
                            seen += usize::from(free);
                        }
                    }
                }
                assert!(seen > 0);
            }
        }
    }
}
