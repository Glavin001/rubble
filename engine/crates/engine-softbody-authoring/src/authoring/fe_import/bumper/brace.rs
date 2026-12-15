//! Experimental Y3 budget for the virtual depth braces of a front beam.
//! The upper and lower B15 points at each station represent one section.
//! A diagonal to either can meet Y4's chord angle by geometry alone. In
//! an offset impact those stiff diagonals can swing the entire virtual
//! station through the face after other links have yielded.
//!
//! Keep Y4 as an upper bound. Give the face-to-station links together
//! at most Y3's share of the strongest physical chord at that face node.
//! This is a reduction hypothesis. It does not model a material failure.
use super::super::coarse::BeamRole;
use super::{Draft, BRACE_SHARE};

/// Returns the actual brace yields for the reduction report.
pub(super) fn share(d: &mut Draft, own: &[usize]) -> Vec<f64> {
    let virtual_point = |i: usize| d.rigid.contains(&i) && !d.nodes[i].contact;
    let mut strength = vec![0.0_f64; d.nodes.len()];
    let mut links = Vec::new();
    for &i in own {
        let b = &d.beams[i];
        match (virtual_point(b.a), virtual_point(b.b)) {
            (false, false) if b.role != BeamRole::Brace => {
                if let Some(y) = b.yield_n {
                    for n in [b.a, b.b] {
                        strength[n] = strength[n].max(y);
                    }
                }
            }
            (true, false) | (false, true) if b.role == BeamRole::Brace => {
                let (r, f) = if virtual_point(b.a) {
                    (b.a, b.b)
                } else {
                    (b.b, b.a)
                };
                // reduce::rigidifiers creates a pair with identical x,z
                // on the draft grid. Count the actual links at this face.
                let p = d.p(r);
                links.push((i, (f, p.x, p.z)));
            }
            _ => {}
        }
    }
    for &(i, station) in &links {
        let y = strength[station.0];
        if y > 0.0 {
            let n = links.iter().filter(|(_, s)| *s == station).count();
            let b = &mut d.beams[i];
            b.yield_n = b.yield_n.map(|force| force.min(BRACE_SHARE * y / n as f64));
        }
    }
    own.iter()
        .map(|&i| &d.beams[i])
        .filter(|b| b.role == BeamRole::Brace)
        .filter_map(|b| b.yield_n)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::DVec3;

    #[test]
    fn paired_links_share_one_brace_and_do_not_raise_a_lower_yield() {
        let mut d = Draft::default();
        let mut node = |x, y, z, contact| d.node(0, String::new(), DVec3::new(x, y, z), contact);
        let f = node(0.2, 0., 0., true);
        let g = node(0.5, 0., 0., true);
        let r = node(0.25, 0.1, -0.22, false);
        let s = node(0.25, -0.1, -0.22, false);
        let w = node(0.3, 0., -0.08, true);
        let opposite = node(-0.2, 0., 0., true);
        d.rigid.extend([r, s, w]);
        let panel = BeamRole::Panel;
        let brace = BeamRole::Brace;
        for (a, b, role, y) in [
            (f, g, panel, 20000.),
            (f, opposite, panel, 10000.),
            (r, f, brace, 15000.),
            (f, s, brace, 15000.),
            (g, r, brace, 800.),
            (r, opposite, brace, 6000.),
            (g, w, brace, 4000.),
            (r, s, brace, 5000.),
        ] {
            assert!(d.plain(a, b, 0, role, Some(y)));
        }
        let yields = share(&mut d, &[0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(yields, [1000., 1000., 800., 1000., 4000., 5000.]);
        assert_eq!(d.beams[0].yield_n, Some(20000.));
    }
}
