//! A strike's verdict on the load path's bonds, the pulse's own rules (opt-in:
//! `capability::PulseModel::{Split, Pulse, Energy}`; fracture.slang `gi_verdict_*`). The
//! f64 twin of the GPU's, and what engine/stress-oracle/findings/load-path-strike-overbreak.md
//! measured them with.
//!
//! The load path solves a strike's peak as a static load through the struck structure
//! (`impact_response`): a structure in equilibrium with the peak, everywhere at once. Two
//! things a pulse does that this does not, each from the reference's own physics:
//!
//! - **Near and far.** Within the struck member's own thickness of the point struck
//!   (Saint-Venant's distance, the depth of the member along the strike) the stresses are
//!   the contact's: they follow the contact force as it rises, the peak as a static load.
//!   Beyond it the member answers the pulse by its own period: the peak's solution times
//!   the dynamic load factor (`impact_response::dynamic_factor` at Rayleigh's frequency of
//!   the solved shape). `PulseModel::Dynamic` scales both by the factor; `Split` only the
//!   far field.
//! - **Fracture energy.** The reference's bonds soften once their index passes 1 and break
//!   when they have taken their fracture energy (joint.rs: brittle linear softening, damage
//!   1 once the index reaches the ductility `r = G_f A lambda^2 / psi`, `psi` the elastic
//!   energy at the deformation of index `lambda`). Under a sustained load an index past 1
//!   runs away (the load stays while the bond softens): the strength rule, the load path's.
//!   Under a pulse the deformation passes: the bond breaks only if its peak reaches the
//!   ductility, `psi >= G_f A lambda` (tension or shear by the larger index, their own
//!   `G_f`; crushing by the compression index and `G_c`). `Pulse` judges the far field so;
//!   `Energy` every bond (with no factor).

use crate::bond::{BondGeometry, BondStiffness, Local6};
use crate::capability::PulseModel;
use crate::joint::{failure_indices, stress_measures, JointStrength};
use crate::load_path::Network;
use crate::math::Vec3;

/// The most chunks the member's depth walk passes (`member_depth`; the GPU's cap, a status
/// bit past it).
pub const DEPTH_HOPS: usize = 64;

/// Whether a bond under the generalised force `q` (local, tension positive) is at its
/// strength: its largest failure index at least 1 (the load path's rule).
pub fn strength_breaks(s: &JointStrength, g: &BondGeometry, q: &Local6, multiplier: f64) -> bool {
    failure_indices(s, &stress_measures(g, q), multiplier).max() >= 1.0
}

/// Whether a bond whose deformation peaks at the force `q` has taken its fracture energy
/// (the reference's brittle law at its ductility, see the module docs).
pub fn energy_breaks(s: &JointStrength, g: &BondGeometry, k: &BondStiffness, q: &Local6, multiplier: f64) -> bool {
    let idx = failure_indices(s, &stress_measures(g, q), multiplier);
    let sq = |f: f64, k: f64| if k > 0.0 { f * f / k } else { 0.0 };
    let psi_ts = 0.5 * (sq(q.lin.x, k.ks) + sq(q.lin.y, k.ks) + sq(q.ang.x, k.kb_t1) + sq(q.ang.y, k.kb_t2) + sq(q.ang.z, k.kt) + if q.lin.z > 0.0 { sq(q.lin.z, k.kn) } else { 0.0 });
    let psi_c = if q.lin.z < 0.0 { 0.5 * sq(q.lin.z, k.kn) } else { 0.0 };
    let (l_ts, g_ts) = if idx.tension >= idx.shear { (idx.tension, s.g_tension) } else { (idx.shear, s.g_shear) };
    let l_c = idx.compression.max(idx.buckling);
    (l_ts > 1.0 && psi_ts >= g_ts * g.area * l_ts) || (l_c > 1.0 && psi_c >= s.g_compression * g.area * l_c)
}

/// The struck member's depth along `u` from `contact`: from the struck chunk `k`, each
/// step to the intact-bonded neighbour furthest along `u` among those within 60 degrees of `u`,
/// until there is none; the last chunk's advance past the
/// contact and the first's (the same half extent on the far side). At most `DEPTH_HOPS`
/// steps (`None` past it).
pub fn member_depth(net: &Network, alive: &[bool], k: usize, contact: Vec3, u: Vec3) -> Option<f64> {
    let first = (net.chunks[k].centre - contact).dot(u).max(0.0);
    let mut at = k;
    for _ in 0..DEPTH_HOPS {
        let c = net.chunks[at].centre;
        let mut next = None;
        let mut best = 0.0;
        for &i in &net.list[net.start[at]..net.start[at + 1]] {
            if !alive[i] {
                continue;
            }
            let b = &net.bonds[i];
            let o = if b.a == at { b.b } else { b.a };
            let d = net.chunks[o].centre - c;
            let along = d.dot(u);
            if along > 0.0 && along * along >= 0.25 * d.norm2() && along > best {
                best = along;
                next = Some(o);
            }
        }
        match next {
            Some(o) => at = o,
            None => return Some((net.chunks[at].centre - contact).dot(u) + first),
        }
    }
    None
}

/// A bond's verdict under a strike: its standing force `standing` (the load path's state)
/// and the strike's static increment `increment` (the peak solved as a static load), the
/// pulse's dynamic load factor `dlf`, whether the bond is in the near field (`near`: its
/// centroid within the member's depth of the point struck). `PulseModel::Static` and
/// `Dynamic` as fracture.slang `gi_break` judges an in-step strike's bonds. `Window` has no
/// verdict on a pulse (`strike_window` solves the hit itself): an error to ask for one.
#[allow(clippy::too_many_arguments)]
pub fn breaks(pulse: PulseModel, near: bool, dlf: f64, s: &JointStrength, g: &BondGeometry, k: &BondStiffness, multiplier: f64, standing: &Local6, increment: &Local6) -> bool {
    let at = |f: f64| standing.add(&increment.scale(f));
    match pulse {
        PulseModel::Static => strength_breaks(s, g, &at(1.0), multiplier),
        PulseModel::Dynamic => strength_breaks(s, g, &at(dlf), multiplier),
        PulseModel::Split => strength_breaks(s, g, &at(if near { 1.0 } else { dlf }), multiplier),
        PulseModel::Pulse | PulseModel::PulseLine | PulseModel::PulsePlug => {
            if near {
                strength_breaks(s, g, &at(1.0), multiplier)
            } else {
                energy_breaks(s, g, k, &at(dlf), multiplier)
            }
        }
        PulseModel::Energy => energy_breaks(s, g, k, &at(1.0), multiplier),
        PulseModel::Window => panic!("the strike window has no pulse to judge"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builders::{auto_bonds, body, grid, grid_index, new_scene, oracle_concrete};
    use crate::joint::{JointModel, JointState};
    use crate::load_path::{Bond, Chunk};
    use crate::solver::ReferenceSolver;

    /// A 0.1 m concrete bond of the oracle's wall, its strength, geometry and stiffness.
    fn concrete_bond() -> (JointStrength, BondGeometry, BondStiffness) {
        let mut scene = new_scene("pair", "two chunks");
        scene.materials.insert("concrete".into(), oracle_concrete(None));
        let chunks = grid(Vec3::ZERO, [2, 1, 1], Vec3::splat(0.1), "concrete");
        let bonds = auto_bonds(&chunks, |_, _| "concrete".into());
        scene.bodies.push(body("pair", chunks, bonds));
        let sv = ReferenceSolver::new(&scene.with_derived());
        let b = &sv.bonds[0][0];
        (b.strength.clone(), b.geometry.clone(), b.stiffness)
    }

    /// The energy rule is the reference's law: a bond pulled monotonically in tension (or
    /// bent, or sheared) breaks, by joint.rs's own evaluation, at the first deformation the
    /// rule says it breaks at (to the step); and the rule never breaks a bond below its
    /// strength.
    #[test]
    fn the_energy_rule_breaks_where_the_reference_law_does() {
        let (s, g, k) = concrete_bond();
        let model = JointModel { geometry: &g, stiffness: &k, strength: &s, rebar: None, weibull: 1.0 };
        let kl = k.as_local();
        for (name, dir) in [("tension", Local6 { lin: Vec3::new(0.0, 0.0, 1.0), ang: Vec3::ZERO }), ("bending", Local6 { lin: Vec3::ZERO, ang: Vec3::new(1.0, 0.0, 0.0) }), ("shear", Local6 { lin: Vec3::new(1.0, 0.0, 0.0), ang: Vec3::ZERO })] {
            // The deformation at onset along `dir` (index 1), then steps of 0.1 % of it.
            let unit = failure_indices(&s, &stress_measures(&g, &dir.mul_elem(&kl)), 1.0).max();
            let onset = dir.scale(1.0 / unit);
            let mut st = JointState::new();
            let (mut law_at, mut rule_at) = (None, None);
            for step in 1usize..=200_000 {
                let d = onset.scale(1.0 + 1e-3 * step as f64);
                let q = d.mul_elem(&kl);
                if rule_at.is_none() && energy_breaks(&s, &g, &k, &q, 1.0) {
                    rule_at = Some(step);
                }
                let resp = model.evaluate(&st, &d, 0.0, true);
                st = resp.state;
                if law_at.is_none() && st.damage >= 1.0 {
                    law_at = Some(step);
                }
                if law_at.is_some() && rule_at.is_some() {
                    break;
                }
            }
            let (law, rule) = (law_at.expect("the law breaks it"), rule_at.expect("the rule breaks it"));
            println!("{name}: the law breaks at index {:.3}, the rule at {:.3}", 1.0 + 1e-3 * law as f64, 1.0 + 1e-3 * rule as f64);
            assert!(law.abs_diff(rule) <= 1, "{name}: law at step {law}, rule at {rule}");
            assert!(!energy_breaks(&s, &g, &k, &onset.scale(0.999).mul_elem(&kl), 1.0), "{name}: nothing below strength");
        }
    }

    /// The depth walk measures a wall's thickness along its normal from the face struck,
    /// whatever the chunk struck within it, and stops at an opening.
    #[test]
    fn the_member_depth_is_the_wall_thickness() {
        let mut scene = new_scene("wall", "a wall three chunks thick");
        scene.materials.insert("concrete".into(), oracle_concrete(None));
        let counts = [6, 3, 5];
        let chunks = grid(Vec3::new(-0.3, 0.0, 0.0), counts, Vec3::splat(0.1), "concrete");
        let bonds = auto_bonds(&chunks, |_, _| "concrete".into());
        scene.bodies.push(body("wall", chunks, bonds));
        let sv = ReferenceSolver::new(&scene.with_derived());
        let st = &sv.structures[0];
        let net = Network::new(
            st.chunks.iter().map(|c| Chunk { centre: c.center, mass: c.mass, inertia: c.inertia, body: 0, support: false }).collect(),
            st.bonds.iter().map(|b| Bond::new(b.geometry.a, b.geometry.b, &b.geometry, &b.stiffness)).collect(),
        );
        let mut alive = vec![true; net.bonds.len()];
        let u = Vec3::new(0.0, 1.0, 0.0);
        for (i, k) in [(2, 2), (0, 0), (5, 4)] {
            let c = grid_index(counts, i, 0, k);
            let contact = net.chunks[c].centre - u * 0.05 + Vec3::new(0.02, 0.0, -0.03);
            let d = member_depth(&net, &alive, c, contact, u).unwrap();
            assert!((d - 0.3).abs() < 1e-12, "chunk ({i}, {k}): depth {d}");
        }
        // Cut the struck chunk from the one behind it: the depth is its own.
        let c = grid_index(counts, 2, 0, 2);
        let behind = grid_index(counts, 2, 1, 2);
        for (b, bond) in net.bonds.iter().enumerate() {
            if (bond.a == c && bond.b == behind) || (bond.a == behind && bond.b == c) {
                alive[b] = false;
            }
        }
        let d = member_depth(&net, &alive, c, net.chunks[c].centre - u * 0.05, u).unwrap();
        assert!((d - 0.1).abs() < 1e-12, "cut: depth {d}");
    }

    /// Each verdict on one bond: the near field by the peak, the far field by the factor;
    /// the energy rule keeps a bond the strength rule breaks between strength and ductility.
    #[test]
    fn verdicts_take_their_own_load_and_rule() {
        let (s, g, k) = concrete_bond();
        let kl = k.as_local();
        let tension = Local6 { lin: Vec3::new(0.0, 0.0, 1.0), ang: Vec3::ZERO }.mul_elem(&kl);
        let unit = failure_indices(&s, &stress_measures(&g, &tension), 1.0).max();
        // An increment at 3 times strength (tension's ductility here is about 8).
        let inc = tension.scale(3.0 / unit);
        let zero = Local6::ZERO;
        let v = |p, near, dlf| breaks(p, near, dlf, &s, &g, &k, 1.0, &zero, &inc);
        assert!(v(PulseModel::Static, false, 0.1));
        assert!(!v(PulseModel::Dynamic, true, 0.1));
        assert!(v(PulseModel::Split, true, 0.1) && !v(PulseModel::Split, false, 0.1));
        assert!(v(PulseModel::Pulse, true, 0.1) && !v(PulseModel::Pulse, false, 1.0));
        assert!(!v(PulseModel::Energy, true, 1.0));
        // Past the ductility (index 10) the energy rule breaks it too.
        assert!(breaks(PulseModel::Energy, true, 1.0, &s, &g, &k, 1.0, &zero, &inc.scale(10.0 / 3.0)));
    }
}
