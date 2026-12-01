//! Measurement: the self-collision pairs' census (car-step-floor.md §6), split from
//! `explicit_beams_gpu.rs`.

use super::ExplicitBeamsGpu;

impl ExplicitBeamsGpu {
    /// Measurement (car-step-floor.md, self-collision by triangle): a census of the
    /// self-collision pairs at the state now (the frame's last step), on the CPU from the
    /// buffers: what a list built now would hold (every triangle's box with its reach,
    /// padded by the list's margin), and of the pairs of the step's tested triangles inside
    /// their step box, how many pass each of the anti-clip rule's cheap tests. Counts,
    /// summed over vehicles: 0 triangles, 1 tested, 2 listed, 3 triangles with a listed
    /// pair, 4 most listed of one triangle, 5 in the step box, 6 |delta| within
    /// max(r, CLIP_DEPTH), 7 that and over the triangle, 8 the plane crossed over the step
    /// (signs), 9 7 or 8 (the cheap survivors), 10 crossed inside the triangle, 11 over and
    /// within r, 12 tested triangles with a pair in the box, 13 the last step's hits, 14
    /// tested triangles with a survivor, 15 listed pairs of tested triangles.
    #[doc(hidden)]
    pub fn self_pair_census(&self) -> [u64; 16] {
        let w = &self.planner.words;
        let tri_geo = w[89] as usize;
        if tri_geo == 0 {
            return [0; 16];
        }
        let f = |b: u32| f32::from_bits(b);
        let u32s = |b: &wgpu::Buffer| -> Vec<u32> { bytemuck::cast_slice(&self.read(b)).to_vec() };
        let stat = u32s(&self.bufs[1]);
        let lists = u32s(&self.bufs[2]);
        let nodes = u32s(&self.bufs[3]);
        let beams = u32s(&self.bufs[4]);
        let acc = u32s(&self.bufs[5]);
        let misc = u32s(&self.bufs[7]);
        let nveh = w[1] as usize;
        let tri_base = w[4] as usize;
        let margin = f(w[92]);
        let st4 = |i: usize| {
            [
                stat[i * 4],
                stat[i * 4 + 1],
                stat[i * 4 + 2],
                stat[i * 4 + 3],
            ]
        };
        let v3 = |a: &[u32], i: usize| glam::Vec3::new(f(a[i]), f(a[i + 1]), f(a[i + 2]));
        let node_p = |n: usize| v3(&nodes, n * 12);
        let node_v = |n: usize| v3(&nodes, n * 12 + 4);
        let rec = |gt: usize, k: usize| -> [f32; 4] {
            let at = (tri_geo + gt * 9 + k) * 4;
            [
                f(beams[at]),
                f(beams[at + 1]),
                f(beams[at + 2]),
                f(beams[at + 3]),
            ]
        };
        let dot = |a: glam::Vec3, b: glam::Vec3| (a.x * b.x + a.y * b.y) + a.z * b.z;
        let mut c = [0u64; 16];
        for v in 0..nveh {
            let r0 = st4(v * 4);
            let r1 = st4(v * 4 + 1);
            let r2 = st4(v * 4 + 2);
            let r3 = st4(v * 4 + 3);
            let range = if w[108] != 0 {
                f(stat[(w[108] as usize + v) * 4])
            } else {
                f(r3[2])
            };
            let anti = r3[0] & 2048 != 0;
            let origin = glam::Vec3::new(f(misc[v * 4]), f(misc[v * 4 + 1]), f(misc[v * 4 + 2]));
            let vmax = (r0[0]..r0[0] + r0[1])
                .map(|n| node_v(n as usize).length())
                .fold(0.0f32, f32::max);
            let cands: Vec<usize> = (0..r2[1])
                .map(|k| lists[(r2[0] + k) as usize] as usize)
                .collect();
            let reach_all = margin.max(range).max(0.1);
            for gt in r1[0] as usize..(r1[0] + r1[1]) as usize {
                c[0] += 1;
                let tn = st4(tri_base + gt);
                let tested = (misc[(nveh + gt) * 4] as i32) <= 0;
                let ps = [
                    node_p(tn[0] as usize),
                    node_p(tn[1] as usize),
                    node_p(tn[2] as usize),
                ];
                let tv = (0..3)
                    .map(|k| node_v(tn[k] as usize).length())
                    .fold(0.0f32, f32::max);
                let reach = if anti {
                    range + (tv + vmax) * 0.0005 + 0.1
                } else {
                    range
                } + margin;
                let lo = ps[0].min(ps[1]).min(ps[2]) - glam::Vec3::splat(reach);
                let hi = ps[0].max(ps[1]).max(ps[2]) + glam::Vec3::splat(reach);
                let r_0 = rec(gt, 0);
                let r_1 = rec(gt, 1);
                let r_2 = rec(gt, 2);
                let r_3 = rec(gt, 3);
                let r_4 = rec(gt, 4);
                let r_5 = rec(gt, 5);
                let r_6 = rec(gt, 6);
                let r_7 = rec(gt, 7);
                let r_8 = rec(gt, 8);
                let p0 = glam::Vec3::new(r_0[0], r_0[1], r_0[2]);
                let ra = glam::Vec3::new(r_1[2], r_1[3], r_2[0]);
                let rb = glam::Vec3::new(r_2[1], r_2[2], r_2[3]);
                let rn = glam::Vec3::new(r_3[0], r_3[1], r_3[2]);
                let flags = r_3[3] as u32;
                let solvable = flags & 1 != 0;
                let slo = glam::Vec3::new(r_4[0], r_4[1], r_4[2]);
                let shi = glam::Vec3::new(r_4[3], r_5[0], r_5[1]);
                let q0 = glam::Vec3::new(r_5[2], r_5[3], r_6[0]);
                let qra = glam::Vec3::new(r_6[1], r_6[2], r_6[3]);
                let qrb = glam::Vec3::new(r_7[0], r_7[1], r_7[2]);
                let qrn = glam::Vec3::new(r_7[3], r_8[0], r_8[1]);
                let qsolv = flags & 8 != 0;
                let (mut listed, mut boxed, mut surv) = (0u64, 0u64, 0u64);
                for &h in &cands {
                    if h as u32 == tn[0] || h as u32 == tn[1] || h as u32 == tn[2] {
                        continue;
                    }
                    let p = origin + node_p(h);
                    let p_lo = (p - origin).cmplt(lo).any() || (p - origin).cmpgt(hi).any();
                    if p_lo {
                        continue;
                    }
                    listed += 1;
                    if !tested {
                        continue;
                    }
                    if p.cmplt(slo).any() || p.cmpgt(shi).any() {
                        continue;
                    }
                    boxed += 1;
                    let q = p - p0;
                    let (alpha, beta, delta) = if solvable {
                        (dot(ra, q), dot(rb, q), dot(rn, q))
                    } else {
                        (0.0, 0.0, 0.0)
                    };
                    let gamma = (1.0 - alpha) - beta;
                    let over = alpha >= 0.0 && beta >= 0.0 && gamma >= 0.0;
                    let near = delta.abs() <= range.max(0.1);
                    let pp = p - node_v(h) * 0.0005;
                    let qq = pp - q0;
                    let (a0, b0, d0) = if qsolv {
                        (dot(qra, qq), dot(qrb, qq), dot(qrn, qq))
                    } else {
                        (0.0, 0.0, 0.0)
                    };
                    let cross = (d0 > 0.0 && delta < 0.0) || (d0 < 0.0 && delta > 0.0);
                    if near {
                        c[6] += 1;
                    }
                    if near && over {
                        c[7] += 1;
                    }
                    if cross {
                        c[8] += 1;
                        let sc = d0 / (d0 - delta);
                        let a = a0 + (alpha - a0) * sc;
                        let b = b0 + (beta - b0) * sc;
                        if a >= 0.0 && b >= 0.0 && (1.0 - a) - b >= 0.0 {
                            c[10] += 1;
                        }
                    }
                    if (near && over) || cross {
                        c[9] += 1;
                        surv += 1;
                    }
                    if over && delta.abs() <= range {
                        c[11] += 1;
                    }
                }
                let _ = reach_all;
                c[2] += listed;
                c[3] += u64::from(listed > 0);
                c[4] = c[4].max(listed);
                c[5] += boxed;
                if tested {
                    c[1] += 1;
                    c[15] += listed;
                    c[12] += u64::from(boxed > 0);
                    c[14] += u64::from(surv > 0);
                }
            }
            let ha = stat[(w[41] as usize + v) * 4 + 3] as usize;
            if ha != 0 {
                c[13] += u64::from(acc[ha]);
            }
        }
        c
    }

    /// Measurement (`PERF_SELF_NEAR`): since the last call (which clears them), summed over
    /// vehicles and frames: the steps that tested the near list, those of them that found
    /// self hits, and the steps that reused the kept list without it.
    #[doc(hidden)]
    pub fn take_near_stats(&mut self) -> [u64; 3] {
        let at = self.planner.words[91] as usize;
        if at == 0 {
            return [0; 3];
        }
        let nv = self.layout.spans.len();
        let rec = at + self.layout.total[0] as usize + nv;
        let beams: Vec<u32> = bytemuck::cast_slice(&self.read(&self.bufs[4])).to_vec();
        let mut out = [0u64; 3];
        for v in 0..nv {
            for k in 0..3 {
                out[k] += u64::from(beams[(rec + v) * 4 + 1 + k]);
            }
            self.queue.write_buffer(&self.bufs[4], ((rec + v) * 16 + 4) as u64, &[0u8; 12]);
        }
        out
    }

    /// Measurement (car-step-floor.md §7): the listed pairs (as [`Self::self_pair_census`]
    /// lists them) by their contacter's Euclidean distance to the closed triangle, and the
    /// vehicles' motion. Summed over vehicles: 0..=6 pairs within r, 0.02, 0.05, 0.07, 0.1,
    /// 0.15, 0.2 m; 7 listed; 8 the largest r; 9 the largest spread of node velocities
    /// (max over axes of max − min, m/s); 10 the smallest triangle altitude (m); 11 the
    /// largest |e1| + |e2| over 2·area (1/m); 12 triangles with an altitude under 1 cm.
    #[doc(hidden)]
    pub fn self_dist_census(&self) -> [f64; 13] {
        let w = &self.planner.words;
        let f = |b: u32| f32::from_bits(b);
        let u32s = |b: &wgpu::Buffer| -> Vec<u32> { bytemuck::cast_slice(&self.read(b)).to_vec() };
        let stat = u32s(&self.bufs[1]);
        let lists = u32s(&self.bufs[2]);
        let nodes = u32s(&self.bufs[3]);
        let nveh = w[1] as usize;
        let tri_base = w[4] as usize;
        let margin = f(w[92]) as f64;
        let st4 = |i: usize| [stat[i * 4], stat[i * 4 + 1], stat[i * 4 + 2], stat[i * 4 + 3]];
        let v3 = |n: usize, k: usize| {
            glam::DVec3::new(f(nodes[n * 12 + k]) as f64, f(nodes[n * 12 + k + 1]) as f64, f(nodes[n * 12 + k + 2]) as f64)
        };
        let mut c = [0f64; 13];
        c[10] = f64::MAX;
        let th = [0.0, 0.02, 0.05, 0.07, 0.1, 0.15, 0.2];
        for v in 0..nveh {
            let r0 = st4(v * 4);
            let r1 = st4(v * 4 + 1);
            let r2 = st4(v * 4 + 2);
            let r3 = st4(v * 4 + 3);
            let range = if w[108] != 0 { f(stat[(w[108] as usize + v) * 4]) } else { f(r3[2]) } as f64;
            c[8] = c[8].max(range);
            let anti = r3[0] & 2048 != 0;
            let (mut lo, mut hi) = (glam::DVec3::splat(f64::MAX), glam::DVec3::splat(f64::MIN));
            let mut vmax = 0.0f64;
            for n in r0[0]..r0[0] + r0[1] {
                let vel = v3(n as usize, 4);
                lo = lo.min(vel);
                hi = hi.max(vel);
                vmax = vmax.max(vel.length());
            }
            c[9] = c[9].max((hi - lo).max_element());
            let cands: Vec<usize> = (0..r2[1]).map(|k| lists[(r2[0] + k) as usize] as usize).collect();
            for gt in r1[0] as usize..(r1[0] + r1[1]) as usize {
                let tn = st4(tri_base + gt);
                let ps = [v3(tn[0] as usize, 0), v3(tn[1] as usize, 0), v3(tn[2] as usize, 0)];
                let e1 = ps[1] - ps[0];
                let e2 = ps[2] - ps[0];
                let a2 = e1.cross(e2).length();
                let edges = [(ps[1] - ps[2]).length(), (ps[2] - ps[0]).length(), (ps[0] - ps[1]).length()];
                let alt = edges.iter().map(|e| if *e > 0.0 { a2 / e } else { 0.0 }).fold(f64::MAX, f64::min);
                c[10] = c[10].min(alt);
                if alt < 0.01 {
                    c[12] += 1.0;
                }
                if a2 > 0.0 {
                    c[11] = c[11].max((e1.length() + e2.length()) / a2);
                }
                let tv = (0..3).map(|k| v3(tn[k] as usize, 4).length()).fold(0.0f64, f64::max);
                let reach = if anti { range + (tv + vmax) * 0.0005 + 0.1 } else { range } + margin;
                let blo = ps[0].min(ps[1]).min(ps[2]) - glam::DVec3::splat(reach);
                let bhi = ps[0].max(ps[1]).max(ps[2]) + glam::DVec3::splat(reach);
                for &h in &cands {
                    if h as u32 == tn[0] || h as u32 == tn[1] || h as u32 == tn[2] {
                        continue;
                    }
                    let p = v3(h, 0);
                    if p.cmplt(blo).any() || p.cmpgt(bhi).any() {
                        continue;
                    }
                    c[7] += 1.0;
                    let d = point_triangle_distance(p, ps[0], ps[1], ps[2]);
                    for (k, t) in th.iter().enumerate() {
                        if d <= if k == 0 { range } else { *t } {
                            c[k] += 1.0;
                        }
                    }
                }
            }
        }
        c
    }
}

/// The distance from `p` to the closed triangle (a, b, c) (Ericson, Real-Time Collision
/// Detection §5.1.5), in f64.
pub fn point_triangle_distance(p: glam::DVec3, a: glam::DVec3, b: glam::DVec3, c: glam::DVec3) -> f64 {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return ap.length();
    }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return bp.length();
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return (p - (a + ab * v)).length();
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return cp.length();
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return (p - (a + ac * w)).length();
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return (p - (b + (c - b) * w)).length();
    }
    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    (p - (a + ab * v + ac * w)).length()
}
