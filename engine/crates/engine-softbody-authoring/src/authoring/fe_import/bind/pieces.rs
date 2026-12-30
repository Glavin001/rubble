/// Per vertex of `m` its piece: the connected parts of its triangles, vertices at one position
/// (to 0.1 mm) joined, numbered in first-vertex order.
pub fn components(m: &crate::glb::Mesh) -> Vec<usize> {
    fn find(p: &mut [usize], mut i: usize) -> usize {
        while p[i] != i {
            p[i] = p[p[i]];
            i = p[i];
        }
        i
    }
    let n: usize = m.prims.iter().map(|p| p.pos.len()).sum();
    let mut parent: Vec<usize> = (0..n).collect();
    let join = |p: &mut Vec<usize>, a: usize, b: usize| {
        let (ra, rb) = (find(p, a), find(p, b));
        if ra != rb {
            p[ra.max(rb)] = ra.min(rb);
        }
    };
    let mut at: std::collections::HashMap<[i64; 3], usize> = Default::default();
    let mut base = 0;
    for pr in &m.prims {
        for t in pr.idx.chunks_exact(3) {
            join(&mut parent, base + t[0] as usize, base + t[1] as usize);
            join(&mut parent, base + t[0] as usize, base + t[2] as usize);
        }
        for (i, p) in pr.pos.iter().enumerate() {
            let k = p.map(|x| (x as f64 * 1e4).round() as i64);
            match at.get(&k) {
                Some(&j) => join(&mut parent, j, base + i),
                None => {
                    at.insert(k, base + i);
                }
            }
        }
        base += pr.pos.len();
    }
    let mut label = vec![usize::MAX; n];
    let mut out = vec![0; n];
    let mut next = 0;
    for i in 0..n {
        let r = find(&mut parent, i);
        if label[r] == usize::MAX {
            label[r] = next;
            next += 1;
        }
        out[i] = label[r];
    }
    out
}
