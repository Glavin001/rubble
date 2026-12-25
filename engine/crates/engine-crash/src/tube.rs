//! Members put into a model: stations along a path, lengths of section between them, and the
//! skin that things touch.

use crate::model::{Body, Member, Model, Section, Tie, Tri, Wall, Web, SKIN};
use glam::DVec3;

impl Section {
    /// Cut in two along the member, as the shells that real ones are pressed from: `first` says
    /// of each corner whether it goes with the first half, and each of the two walls between the
    /// halves goes half with each. Those two walls hold the halves apart ([`Web`]); which they
    /// are is returned too. Corner k is where wall k starts. Only a closed section can be cut,
    /// and only so that each half is in one piece.
    pub fn halves(&self, first: &[bool]) -> Option<([Section; 2], [usize; 2])> {
        let w = &self.walls;
        let n = w.len();
        let meets = |k: usize| {
            let (a, b) = (w[k].to, w[(k + 1) % n].from);
            (a[0] - b[0]).hypot(a[1] - b[1]) < 1e-6
        };
        let cut = |k: &usize| first[*k] != first[(k + 1) % n];
        let cuts: Vec<usize> = (0..n).filter(cut).collect();
        let [a, b] = cuts[..] else {
            return None;
        };
        if first.len() != n || !(0..n).all(meets) {
            return None;
        }
        // From the middle of one cut wall round to the middle of the other.
        let half = |from: usize, to: usize| {
            let middle = |k: usize| [0, 1].map(|c| 0.5 * (w[k].from[c] + w[k].to[c]));
            let mut walls = vec![Wall {
                from: middle(from),
                ..w[from]
            }];
            let mut k = (from + 1) % n;
            while k != to {
                walls.push(w[k]);
                k = (k + 1) % n;
            }
            walls.push(Wall {
                to: middle(to),
                ..w[to]
            });
            walls
        };
        let (one, other) = (half(a, b), half(b, a));
        let [one, other] = [(&one, &other), (&other, &one)].map(|(own, others)| Section {
            walls: own.clone(),
            others: others.clone(),
        });
        Some(if first[(a + 1) % n] {
            ([one, other], [a, b])
        } else {
            ([other, one], [a, b])
        })
    }
}

impl Model {
    /// A member through the points of `path`, a station at each, with its section's walls as the
    /// skin that things touch. Returns the stations' bodies and the skin's points, station by
    /// station.
    pub fn member(
        &mut self,
        path: &[[f64; 3]],
        side: [f64; 3],
        section: u16,
        material: u16,
        part: u16,
    ) -> (Vec<u32>, Vec<Vec<u32>>) {
        let (bodies, rings) = self.stations(path, side, section, None, material, part);
        (bodies.into_iter().map(|b| b[0]).collect(), rings)
    }

    /// A member of two halves, so that it can be pressed flat (see [`Section::halves`]). Returns
    /// the two bodies of each station, and the skin's points.
    pub fn halved(
        &mut self,
        path: &[[f64; 3]],
        side: [f64; 3],
        section: u16,
        first: &[bool],
        material: u16,
        part: u16,
    ) -> (Vec<[u32; 2]>, Vec<Vec<u32>>) {
        self.stations(path, side, section, Some(first), material, part)
    }

    fn stations(
        &mut self,
        path: &[[f64; 3]],
        side: [f64; 3],
        section: u16,
        first: Option<&[bool]>,
        material: u16,
        part: u16,
    ) -> (Vec<[u32; 2]>, Vec<Vec<u32>>) {
        let p: Vec<DVec3> = path.iter().map(|&p| p.into()).collect();
        let last = p.len() - 1;
        let whole = self.sections[section as usize].clone();
        let walls = &whole.walls;
        let mut nodes: Vec<[f64; 2]> = Vec::new();
        let mut node = |p: [f64; 2]| {
            let same = |q: &[f64; 2]| (q[0] - p[0]).hypot(q[1] - p[1]) < 1e-6;
            nodes.iter().position(same).unwrap_or_else(|| {
                nodes.push(p);
                nodes.len() - 1
            })
        };
        let edges: Vec<[usize; 2]> = walls.iter().map(|w| [node(w.from), node(w.to)]).collect();
        let split = first.map(|f| {
            let (halves, webs) = whole.halves(f).expect("a section that cannot be cut so");
            (halves.map(|h| self.section(h)), webs, f)
        });
        let on = |bodies: [u32; 2], n: usize| match &split {
            Some((.., f)) if !f[n] => bodies[1],
            _ => bodies[0],
        };
        let mut bodies: Vec<[u32; 2]> = Vec::new();
        let mut rings: Vec<Vec<u32>> = Vec::new();
        for (k, &at) in p.iter().enumerate() {
            let own: [u32; 2] = std::array::from_fn(|half| {
                if half == 0 || split.is_some() {
                    self.bodies.push(Body {
                        at: at.to_array(),
                        ..Default::default()
                    });
                }
                self.bodies.len() as u32 - 1
            });
            // The skin's rings stand half way round each bend.
            let ahead = (p[(k + 1).min(last)] - at).normalize_or_zero();
            let along = (ahead + (at - p[k.saturating_sub(1)]).normalize_or_zero()).normalize();
            let y = DVec3::from(side);
            let y = (y - along * y.dot(along)).normalize();
            let z = along.cross(y);
            let place = |n: &[f64; 2]| (at + y * n[0] + z * n[1]).to_array();
            let ring: Vec<u32> = nodes.iter().map(|n| self.point(place(n))).collect();
            let ties = ring.iter().enumerate();
            self.ties
                .extend(ties.map(|(n, &point)| Tie::new(point, on(own, n))));
            if let Some((_, webs, first)) = &split {
                let half = |a: DVec3, b: DVec3| 0.5 * a.distance(b);
                let length = half(p[k.saturating_sub(1)], at) + half(at, p[(k + 1).min(last)]);
                for &w in webs {
                    let [a, b] = edges[w];
                    let [a, b] = if first[a] { [a, b] } else { [b, a] };
                    self.webs.push(Web {
                        bodies: own,
                        at: [place(&nodes[a]), place(&nodes[b])],
                        along: along.to_array(),
                        length,
                        thick: walls[w].thick,
                        sheets: walls[w].sheets,
                        material,
                    });
                }
            }
            bodies.push(own);
            rings.push(ring);
        }
        for k in 1..=last {
            let mut length = |half: usize, section: u16| {
                self.members.push(Member {
                    ends: [bodies[k - 1][half], bodies[k][half]],
                    at: [path[k - 1], path[k]],
                    side,
                    section,
                    material,
                    part,
                })
            };
            match &split {
                Some((halves, ..)) => (0..2).for_each(|h| length(h, halves[h])),
                None => length(0, section),
            }
            for (w, e) in walls.iter().zip(&edges) {
                let (a, b) = (&rings[k - 1], &rings[k]);
                let [p, q, r, s] = [a[e[0]], a[e[1]], b[e[1]], b[e[0]]];
                let two = if k % 2 == 0 {
                    [[p, q, r], [p, r, s]]
                } else {
                    [[p, q, s], [q, r, s]]
                };
                self.tris.extend(two.map(|v| Tri {
                    v,
                    thick: w.thick,
                    material: SKIN,
                    part,
                }));
            }
        }
        (bodies, rings)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Its halves have a section's metal between them, and each keeps its own corners.
    #[test]
    fn halves_make_a_whole() {
        let whole = Section::boxed(0.1, 0.06, 1.5e-3);
        let round = |s: &Section| {
            let one = |w: &Wall| (w.from[0] - w.to[0]).hypot(w.from[1] - w.to[1]);
            s.walls.iter().map(one).sum::<f64>()
        };
        let (halves, webs) = whole.halves(&[true, true, false, false]).unwrap();
        assert_eq!(webs, [1, 3]);
        for (h, z) in halves.iter().zip([-0.03, 0.03]) {
            assert!((round(h) - 0.16).abs() < 1e-12);
            assert_eq!(h.walls.len(), 3);
            assert!(h.walls[1].from[1] == z && h.walls[1].to[1] == z);
        }
        // Two corners across from each other are no half.
        assert!(whole.halves(&[true, false, true, false]).is_none());
        assert!(whole.halves(&[true; 4]).is_none());
        let open = Section {
            walls: whole.walls[..3].to_vec(),
            others: Vec::new(),
        };
        assert!(open.halves(&[true, true, false]).is_none());
    }
}
