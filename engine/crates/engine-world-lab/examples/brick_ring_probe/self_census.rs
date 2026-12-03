//! `BR_SELF_CENSUS=1` (CPU only, no GPU): car 0's self-collision node–triangle pairs by the
//! rest topology between the node and the triangle (`ring-impact.md` §5). A pair is what
//! the reused pair list holds: a candidate node (not one of the triangle's own nodes, not in
//! the triangle's self group, not in its spawn exclusion `tri_excl`) inside the triangle's
//! box padded by the collision range plus the pair list's margin
//! (`engine_exec::explicit_plan::PAIR_REUSE_MARGIN`). Its class is the fewest beams from the
//! node to any of the triangle's nodes at rest (1, 2, 3, 4+ or none). A pair "in range" has
//! the node within the collision range of the triangle (the hit test's distance; a hit
//! also needs the node on the triangle's face, so this counts at most the hits).
//! At rest, then at each portable state of `BR_PFX` (comma separated `.pfx` files: car 0's
//! node positions as saved).

use engine_softbody::explicit_beams::ExplicitBeams;
use glam::Vec3;

fn hops(car: &ExplicitBeams) -> Vec<Vec<(u32, u8)>> {
    // Per node the nodes within 3 beams, with their distance.
    let n = car.nodes.len();
    let mut adj = vec![Vec::new(); n];
    for b in &car.beams {
        adj[b.a as usize].push(b.b);
        adj[b.b as usize].push(b.a);
    }
    (0..n)
        .map(|s| {
            let mut seen = vec![u8::MAX; n];
            seen[s] = 0;
            let mut front = vec![s as u32];
            let mut out = Vec::new();
            for d in 1..=3u8 {
                let mut next = Vec::new();
                for &u in &front {
                    for &w in &adj[u as usize] {
                        if seen[w as usize] == u8::MAX {
                            seen[w as usize] = d;
                            out.push((w, d));
                            next.push(w);
                        }
                    }
                }
                front = next;
            }
            out
        })
        .collect()
}

fn point_tri(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> f32 {
    // Distance from p to triangle abc (Ericson's closest point).
    let (ab, ac, ap) = (b - a, c - a, p - a);
    let (d1, d2) = (ab.dot(ap), ac.dot(ap));
    if d1 <= 0.0 && d2 <= 0.0 {
        return ap.length();
    }
    let bp = p - b;
    let (d3, d4) = (ab.dot(bp), ac.dot(bp));
    if d3 >= 0.0 && d4 <= d3 {
        return bp.length();
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        return (p - (a + ab * (d1 / (d1 - d3)))).length();
    }
    let cp = p - c;
    let (d5, d6) = (ab.dot(cp), ac.dot(cp));
    if d6 >= 0.0 && d5 <= d6 {
        return cp.length();
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return (p - (a + ac * (d2 / (d2 - d6)))).length();
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        return (p - (b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6))))).length();
    }
    let denom = 1.0 / (va + vb + vc);
    (p - (a + ab * (vb * denom) + ac * (vc * denom))).length()
}

fn census(car: &ExplicitBeams, hop: &[Vec<(u32, u8)>], pos: &[Vec3], what: &str) {
    let r = car.collision_range;
    // With anti-clip (spec §36) the box also reaches CLIP_DEPTH behind the triangle (and
    // the step's travel, about zero at these speeds: left out).
    let clip = if car.anti_clip { engine_softbody::explicit_contact::CLIP_DEPTH } else { 0.0 };
    let pad = r + clip + engine_exec::explicit_plan::PAIR_REUSE_MARGIN;
    // [class][pairs, in range]; classes 1, 2, 3, 4+ (none within 3 beams).
    let mut c = [[0u64; 2]; 4];
    for (t, tri) in car.triangles.iter().enumerate() {
        if car.tri_dead.get(t).copied().unwrap_or(false) || car.tri_anti_only(t) {
            continue;
        }
        let [i0, i1, i2] = tri.nodes;
        let (a, b, cc) = (pos[i0 as usize], pos[i1 as usize], pos[i2 as usize]);
        let lo = a.min(b).min(cc) - Vec3::splat(pad);
        let hi = a.max(b).max(cc) + Vec3::splat(pad);
        let group = car.triangle_self_group(t);
        for &hn in &car.candidates {
            if hn == i0 || hn == i1 || hn == i2 {
                continue;
            }
            if group != 0 && car.self_groups[hn as usize] == group {
                continue;
            }
            if car.tri_excl.get(t).is_some_and(|e| e.contains(&hn)) {
                continue;
            }
            let p = pos[hn as usize];
            if p.cmplt(lo).any() || p.cmpgt(hi).any() {
                continue;
            }
            let d = hop[hn as usize]
                .iter()
                .filter(|(w, _)| *w == i0 || *w == i1 || *w == i2)
                .map(|(_, d)| *d)
                .min()
                .unwrap_or(4);
            let k = (d as usize).clamp(1, 4) - 1;
            c[k][0] += 1;
            c[k][1] += u64::from(point_tri(p, a, b, cc) < r);
        }
    }
    let total: u64 = c.iter().map(|x| x[0]).sum();
    println!(
        "self census {what}: anti-clip {}, {} candidates, {} triangles, range {r} m, pad {pad} m; pairs {total}: 1 beam {} ({} in range), 2 beams {} ({}), 3 beams {} ({}), 4+ {} ({})",
        car.anti_clip,
        car.candidates.len(),
        car.triangles.len(),
        c[0][0], c[0][1], c[1][0], c[1][1], c[2][0], c[2][1], c[3][0], c[3][1]
    );
}

pub fn run(car: &ExplicitBeams) -> anyhow::Result<()> {
    let hop = hops(car);
    let rest: Vec<Vec3> = car.nodes.iter().map(|n| n.pos).collect();
    let excl: usize = car.tri_excl.iter().map(Vec::len).sum();
    println!("spawn exclusions: {excl} node-triangle pairs (tri_excl), self groups {}", !car.self_groups.is_empty());
    census(car, &hop, &rest, "at rest");
    for f in std::env::var("BR_PFX").unwrap_or_default().split(',').filter(|s| !s.is_empty()) {
        let p = engine_exec::explicit_plan::portable::Portable::from_bytes(&std::fs::read(f)?).map_err(|e| anyhow::anyhow!("{f}: {e}"))?;
        let nodes = &p.bindings[engine_exec::explicit_plan::BIND_NODES as usize];
        let off = p.header.layout.spans[0].node_off as usize;
        let pos: Vec<Vec3> = (0..car.nodes.len())
            .map(|i| {
                let at = (off + i) * 48;
                let f = |k: usize| f32::from_le_bytes(nodes[at + 4 * k..at + 4 * k + 4].try_into().unwrap());
                Vec3::new(f(0), f(1), f(2))
            })
            .collect();
        census(car, &hop, &pos, f);
    }
    Ok(())
}
