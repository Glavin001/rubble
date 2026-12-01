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
}
