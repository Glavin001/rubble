//! What metal each triangle may count on at its corners.
//!
//! How stiff a triangle may be for a step depends on the mass that it has to move. If the metal at
//! every point is shared out among the triangles there, and none rings too fast with its portions
//! alone, then the whole sheet does not either (Irons 1971): however it is shared out. The third
//! that each brought is one way, and a poor one where a small triangle lies among large ones. It
//! has to move what they brought too, but would count on next to nothing, and be softened until it
//! was weaker than its metal.
//!
//! A triangle that is softened to `f` of its stiffness springs further, and takes 1/f of the energy
//! for the same load, so the sheet as a whole is softened the least if Σ V/f is. With what a point
//! can carry given, Σ K f, that makes f go as √(V/K), and the portion K f as √(K V): as its mass
//! times how fast it rings. Triangles that are all alike keep their thirds.

use crate::sim::Sim;
use crate::simd::L;

/// Rounds in which triangles that are short of metal at one corner leave the others what they
/// cannot use there.
const ROUNDS: usize = 9;

impl Sim {
    /// Share out the metal at every point.
    pub(crate) fn portion(&mut self) {
        let all = 0..self.metal.len() as u32;
        let corners: Vec<[u32; 3]> = all.clone().map(|l| self.corners(l)).collect();
        let thirds: Vec<f64> = all.map(|l| self.third(l)).collect();
        let sums = |of: &[f64]| {
            let mut at = vec![0.0; self.x.len()];
            for (v, kg) in corners.iter().zip(of) {
                v.iter().for_each(|&i| at[i as usize] += kg);
            }
            at
        };
        let has = sums(&thirds);
        let rings = self.blocks.iter().flat_map(|b| b.stiffest().0);
        let claims = thirds.iter().zip(rings);
        let mut claims: Vec<f64> = claims.map(|(kg, r)| kg * (r as f64).sqrt()).collect();
        for _ in 0..ROUNDS {
            // Each as much more, or less, as there is for it at the worst of its corners.
            let asked = sums(&claims);
            for (claim, v) in claims.iter_mut().zip(&corners) {
                let by = v.map(|i| has[i as usize] / asked[i as usize]);
                *claim *= by[0].min(by[1]).min(by[2]);
            }
        }
        let portion: Vec<f64> = claims.iter().zip(&thirds).map(|(c, kg)| c / kg).collect();
        for (b, p) in self.blocks.iter_mut().zip(portion.chunks(L)) {
            let lanes = b.portion.0.iter_mut().zip(p);
            lanes.for_each(|(to, p)| *to = *p as f32);
        }
    }

    /// Less of the metal that point `i` had is there now: what its triangles count on there is no
    /// more than that.
    pub(crate) fn portion_less(&mut self, i: u32) {
        let all: Vec<u32> = self.fan(i).collect();
        let at = |l: u32| (l as usize / L, l as usize % L);
        let has: f64 = all.iter().map(|&l| self.third(l)).sum();
        let asked = |&l: &u32| self.blocks[at(l).0].portion.0[at(l).1] as f64 * self.third(l);
        let by = has / all.iter().map(asked).sum::<f64>();
        for l in all.into_iter().filter(|_| by < 1.0) {
            self.blocks[at(l).0].portion.0[at(l).1] *= by as f32;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{model::Tri, Material, Model};
    use glam::DVec3;

    /// A sheet of `n` cells of 0.1 m each way, with a speck of a square in the middle one.
    fn sheet(n: usize, speck: Option<f64>) -> Model {
        let mut m = Model::default();
        let (steel, part) = (m.material(Material::mild()), m.part("sheet"));
        let at = |k: usize| k as f64 * 0.1;
        let grid = (0..=n).flat_map(|j| (0..=n).map(move |i| [at(i), at(j), 0.0]));
        let grid: Vec<u32> = grid.map(|p| m.point(p)).collect();
        m.grid(&grid, n, n, false, 1e-3, steel, part);
        if let Some(side) = speck {
            let at = |i: usize, j: usize| grid[j * (n + 1) + i];
            let k = n / 2;
            let out = [at(k, k), at(k + 1, k), at(k + 1, k + 1), at(k, k + 1)];
            m.tris.retain(|t| !t.v.iter().all(|i| out.contains(i)));
            let mid: DVec3 = out
                .iter()
                .map(|&i| DVec3::from(m.points[i as usize]) / 4.0)
                .sum();
            let round = [[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]];
            let inner = round.map(|[x, y]| m.point((mid + side * DVec3::new(x, y, 0.0)).into()));
            let mut all = vec![
                [inner[0], inner[1], inner[2]],
                [inner[0], inner[2], inner[3]],
            ];
            for (k, next) in (0..4).map(|k| (k, (k + 1) % 4)) {
                all.push([out[k], out[next], inner[next]]);
                all.push([out[k], inner[next], inner[k]]);
            }
            m.tris.extend(all.into_iter().map(|v| Tri {
                v,
                thick: 1e-3,
                material: steel,
                part,
            }));
        }
        m
    }

    /// Triangles that are alike count on what they brought. A small one among large ones counts on
    /// more, none on more than there is, and all on as much as there is for them.
    #[test]
    fn no_metal_is_counted_on_twice() {
        let all = |s: &Sim| -> Vec<f32> {
            let used = |l: usize| s.blocks[l / L].portion.0[l % L];
            (0..s.metal.len()).map(used).collect()
        };
        let even = all(&Sim::new(&sheet(5, None)));
        assert!(even.iter().all(|p| (p - 1.0).abs() < 1e-5), "{even:?}");

        let s = Sim::new(&sheet(5, Some(0.01)));
        let portions = all(&s);
        let most = portions.iter().copied().fold(0.0, f32::max);
        println!("up to {most:.1} times what one brought");
        assert!(most > 2.0);
        let full = |i: u32| {
            let asked = s.fan(i).map(|l| s.third(l) * portions[l as usize] as f64);
            asked.sum::<f64>() / s.fan(i).map(|l| s.third(l)).sum::<f64>()
        };
        for l in 0..portions.len() as u32 {
            let at = s.corners(l).map(full);
            assert!(at.iter().all(|f| *f < 1.0 + 1e-5), "{at:?}");
            assert!(at.iter().any(|f| *f > 0.99), "{at:?}");
        }
    }

    /// A step as long as the metal is said to carry, or a hundred times that with the metal
    /// softened for it, does not ring it up. If each counted on twice the metal it would.
    #[test]
    fn a_sheet_with_a_speck_does_not_ring_up() {
        let mut seed = 1u32;
        let mut any = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            0.2 * (seed as f64 / u32::MAX as f64 - 0.5)
        };
        let mut m = sheet(5, Some(0.01));
        (m.velocity.iter_mut()).for_each(|v| *v = [any(), any(), any()]);
        // How much of its energy is left, and the most it ever had.
        let shaken = |times: f64, counts_on: f32| {
            let mut s = Sim::new(&m);
            let dt = times * s.stable_step();
            let blocks = s.blocks.iter_mut();
            blocks.for_each(|b| b.portion.0.iter_mut().for_each(|p| *p *= counts_on));
            let has = (0..20_000).map(|_| {
                s.step(dt);
                (s.ledger.kinetic + s.ledger.elastic) / s.ledger.start
            });
            has.fold([0.0, 0.0], |[_, most], e| [e, e.max(most)])
        };
        for times in [1.0, 100.0] {
            let [left, most] = shaken(times, 1.0);
            println!("steps {times} times as long: {left:.2} left, {most:.2} at most");
            assert!(left < 1.0 && most < 1.1);
        }
        let [_, most] = shaken(100.0, 2.0);
        println!("counting on twice the metal: {most:.1e} at most");
        assert!(most > 10.0);
    }
}
