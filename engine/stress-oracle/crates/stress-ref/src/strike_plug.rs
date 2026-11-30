//! A strike's plug and the striker's in-step outcome, two opt-in additions to the pulse's
//! verdict (`capability::PulseModel::{PulseLine, PulsePlug}`; fracture.slang `gp_*`). The
//! f64 twin, and what engine/stress-oracle/findings/strike-plug-and-passage.md measured
//! them with.
//!
//! - **The near field through the member.** `strike_verdict`'s near field (`Split`,
//!   `Pulse`) is a sphere of the member's depth about the point struck: at the back face it
//!   reaches only the chunk on the strike's line, so a perforating strike frees a crater and
//!   a one-chunk column behind it, a hole as wide as the striker. Saint-Venant's principle
//!   puts the contact's own stresses within the member's depth `H` of the loaded patch (the
//!   Hertz contact, radius `a`), and the patch is on the face struck: the zone is the patch
//!   widened by `H`, through the member's depth. So the near field is the cylinder about the
//!   line of the contact force (the contact normal, into the member), from the face struck
//!   to the depth `H` along it, of radius `H + a` (`near_radius`), joined with the sphere
//!   (which it contains within the member). `H` is the member's depth walked along the
//!   contact normal (`strike_verdict::member_depth`), not along the striker's path: the
//!   contact force acts along the normal, and on an oblique strike the path runs along the
//!   wall's plane. No parameter: `H` and `a` are the strike's own; the chunk size only
//!   resolves the cylinder.
//! - **The striker's outcome within the step.** Once the verdict has freed what it frees,
//!   the striker and the pieces it has to push out of its path (those its path through the
//!   member crosses, with whatever is still bonded to them) leave together: Recht and
//!   Ipson's premise, as `impact_local`'s carry. The striker first does the fracture work of
//!   the bonds the verdict broke (`E_f = sum G A`: the reference's softening law dissipates
//!   exactly `G_f A` a bond, joint.rs), against the structure, which takes the momentum that
//!   work removes; then it meets the pieces perfectly inelastically, their momentum kept:
//!   `v_out = m / (m + M) sqrt(v^2 - 2 E_f / m)` (`exchange`). With `E_f >= 1/2 m v^2` it
//!   stops. Momentum: the striker and the pieces carry `(m + M) v_out`, the structure the
//!   rest; energy only falls.

use crate::bond::{BondGeometry, BondStiffness, Local6};
use crate::joint::{failure_indices, stress_measures, JointStrength};
use crate::math::Vec3;

/// The near field's radius about the strike's line: the member's depth `depth` beyond the
/// Hertz contact's radius `contact_radius` (Saint-Venant's zone of the loaded patch).
pub fn near_radius(depth: f64, contact_radius: f64) -> f64 {
    depth + contact_radius
}

/// The Hertz contact's radius at the peak, `a = sqrt(r h0)`, `h0 = (15 m v^2 / (16 E*
/// sqrt r))^(2/5)` (Johnson, Contact Mechanics, 1985, section 11.4; `impact_local`).
pub fn hertz_contact_radius(m_eff: f64, radius: f64, e_star: f64, speed: f64) -> f64 {
    let v = speed.abs().max(1e-3);
    let h0 = (15.0 * m_eff * v * v / (16.0 * e_star * radius.sqrt())).powf(0.4);
    (radius * h0).sqrt()
}

/// Whether a point (a bond's centroid) is in the cylinder about the line through `contact`
/// along unit `axis`, from the face (0) to `depth` along it, of radius `radius`.
pub fn in_cylinder(point: Vec3, contact: Vec3, axis: Vec3, depth: f64, radius: f64) -> bool {
    let d = point - contact;
    let along = d.dot(axis);
    along >= -1e-9 && along <= depth + 1e-9 && (d - axis * along).norm() <= radius + 1e-9
}

/// The near field of `PulseLine`: the cylinder, joined with `strike_verdict`'s sphere of the
/// member's depth about the point struck.
pub fn line_near(point: Vec3, contact: Vec3, axis: Vec3, depth: f64, contact_radius: f64) -> bool {
    (point - contact).norm() <= depth || in_cylinder(point, contact, axis, depth, near_radius(depth, contact_radius))
}

/// The energy a bond's softening dissipates when it breaks (joint.rs: `G A`, whatever the
/// chunk size), in the family that broke it under the force `q`: by the fracture-energy
/// rule (`energy_rule`, `strike_verdict::energy_breaks`) the family whose energy is the
/// further past its ductility (tension or shear by the larger index, `G_t` or `G_s`;
/// crushing `G_c`), by the strength rule the family of the larger index.
pub fn fracture_energy(s: &JointStrength, g: &BondGeometry, k: &BondStiffness, q: &Local6, multiplier: f64, energy_rule: bool) -> f64 {
    let idx = failure_indices(s, &stress_measures(g, q), multiplier);
    let (l_ts, g_ts) = if idx.tension >= idx.shear { (idx.tension, s.g_tension) } else { (idx.shear, s.g_shear) };
    let l_c = idx.compression.max(idx.buckling);
    let crushing = if energy_rule {
        let sq = |f: f64, k: f64| if k > 0.0 { f * f / k } else { 0.0 };
        let psi_ts = 0.5 * (sq(q.lin.x, k.ks) + sq(q.lin.y, k.ks) + sq(q.ang.x, k.kb_t1) + sq(q.ang.y, k.kb_t2) + sq(q.ang.z, k.kt) + if q.lin.z > 0.0 { sq(q.lin.z, k.kn) } else { 0.0 });
        let psi_c = if q.lin.z < 0.0 { 0.5 * sq(q.lin.z, k.kn) } else { 0.0 };
        let r_ts = if l_ts > 1.0 && g_ts > 0.0 { psi_ts / (g_ts * g.area * l_ts) } else { 0.0 };
        let r_c = if l_c > 1.0 && s.g_compression > 0.0 { psi_c / (s.g_compression * g.area * l_c) } else { 0.0 };
        r_c > r_ts
    } else {
        l_c > l_ts
    };
    (if crushing { s.g_compression } else { g_ts }) * g.area
}

/// The striker's in-step outcome (module docs).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Exchange {
    /// The striker's closing speed after the fracture work, before it meets the pieces.
    pub after_work: f64,
    /// The common speed of the striker and its pieces along the strike.
    pub out: f64,
    /// The momentum the structure takes along the strike (the work's, `m (v - after_work)`,
    /// and none from the inelastic meeting, which keeps the pair's).
    pub structure_impulse: f64,
    /// Kinetic energy before and after (the striker's, the pair's), and what the meeting
    /// itself dissipates beyond the fracture work.
    pub kinetic_before: f64,
    pub kinetic_after: f64,
    pub meeting_loss: f64,
    /// Whether the striker stops (the work takes all its energy).
    pub stops: bool,
}

/// The exchange of a striker of mass `m` closing at `v` with pieces of mass `plug_mass` (at
/// rest relative to the structure), after the fracture work `work`.
pub fn exchange(m: f64, v: f64, plug_mass: f64, work: f64) -> Exchange {
    let ke = 0.5 * m * v * v;
    let after = (v * v - 2.0 * work / m).max(0.0).sqrt();
    let out = m * after / (m + plug_mass);
    let ka = 0.5 * (m + plug_mass) * out * out;
    Exchange { after_work: after, out, structure_impulse: m * (v - after), kinetic_before: ke, kinetic_after: ka, meeting_loss: 0.5 * m * after * after - ka, stops: work >= ke }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Momentum is kept with the structure's share, energy never rises, and the limits:
    /// no work is the inelastic meeting, no plug the work alone, enough work stops it.
    #[test]
    fn the_exchange_keeps_momentum_and_loses_energy() {
        for &(m, v, mp, w) in &[(4.11, 250.0, 43.2, 0.0), (4.11, 250.0, 43.2, 900.0), (4.11, 100.0, 40.8, 50.0), (30.7, 25.0, 19.2, 3000.0), (1000.0, 10.0, 24.0, 1.0e4)] {
            let e = exchange(m, v, mp, w);
            let p_after = (m + mp) * e.out + e.structure_impulse;
            assert!((p_after - m * v).abs() <= 1e-9 * m * v, "{m} {v} {mp} {w}: momentum {p_after} against {}", m * v);
            assert!(e.kinetic_after <= e.kinetic_before - w.min(e.kinetic_before) + 1e-9 * e.kinetic_before, "energy rises");
            assert!(e.meeting_loss >= -1e-9 * e.kinetic_before);
            assert!(e.out <= v && e.out >= 0.0);
        }
        let none = exchange(4.11, 250.0, 43.2, 0.0);
        assert!((none.out - 4.11 * 250.0 / 47.31).abs() < 1e-9 && none.structure_impulse == 0.0);
        let bare = exchange(4.11, 250.0, 0.0, 1000.0);
        assert!((0.5 * 4.11 * bare.out * bare.out - (0.5 * 4.11 * 250.0 * 250.0 - 1000.0)).abs() < 1e-6);
        let stop = exchange(4.11, 100.0, 10.0, 0.5 * 4.11 * 100.0 * 100.0);
        assert!(stop.stops && stop.out == 0.0 && (stop.structure_impulse - 411.0).abs() < 1e-9);
    }

    /// The cylinder runs from the face through the depth: a point on the line behind the
    /// member is out, one at the back face within the radius is in, and the near field holds
    /// every point of the sphere that lies within the member.
    #[test]
    fn the_cylinder_holds_the_sphere_within_the_member() {
        let (c, u, h, a) = (Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0), 0.2, 0.03);
        assert!(in_cylinder(Vec3::new(0.2, 0.2, 0.0), c, u, h, near_radius(h, a)));
        assert!(!in_cylinder(Vec3::new(0.0, 0.25, 0.0), c, u, h, near_radius(h, a)));
        assert!(!in_cylinder(Vec3::new(0.24, 0.1, 0.0), c, u, h, near_radius(h, a)));
        for i in 0..=20 {
            for j in 0..=20 {
                let p = Vec3::new(-0.2 + 0.02 * i as f64, 0.01 * j as f64, 0.05);
                if (p - c).norm() <= h {
                    assert!(line_near(p, c, u, h, a) && in_cylinder(p, c, u, h, near_radius(h, a)), "{p:?}");
                }
            }
        }
    }

    /// A bond's fracture energy is its breaking family's `G A`: tension past its ductility
    /// `G_t A`, crushing `G_c A`, by either rule.
    #[test]
    fn the_fracture_energy_is_the_breaking_familys() {
        use crate::builders::{auto_bonds, body, grid, new_scene, oracle_concrete};
        use crate::solver::ReferenceSolver;
        let mut scene = new_scene("pair", "two chunks");
        scene.materials.insert("concrete".into(), oracle_concrete(None));
        let chunks = grid(Vec3::ZERO, [2, 1, 1], Vec3::splat(0.1), "concrete");
        let bonds = auto_bonds(&chunks, |_, _| "concrete".into());
        scene.bodies.push(body("pair", chunks, bonds));
        let sv = ReferenceSolver::new(&scene.with_derived());
        let b = &sv.bonds[0][0];
        let (s, g, k) = (&b.strength, &b.geometry, &b.stiffness);
        let axial = |f: f64| Local6 { lin: Vec3::new(0.0, 0.0, f), ang: Vec3::ZERO };
        let unit_t = failure_indices(s, &stress_measures(g, &axial(1.0)), 1.0).tension;
        let unit_c = failure_indices(s, &stress_measures(g, &axial(-1.0)), 1.0).compression;
        for rule in [false, true] {
            let t = fracture_energy(s, g, k, &axial(50.0 / unit_t), 1.0, rule);
            let c = fracture_energy(s, g, k, &axial(-50.0 / unit_c), 1.0, rule);
            assert!((t - s.g_tension * g.area).abs() < 1e-12 && (c - s.g_compression * g.area).abs() < 1e-12, "rule {rule}: {t} {c}");
        }
    }

    /// The contact radius grows with the strike (Hertz: as `(m v^2)^(1/5)`).
    #[test]
    fn the_contact_radius_is_hertz() {
        let a1 = hertz_contact_radius(4.11, 0.05, 2.7e10, 100.0);
        let a2 = hertz_contact_radius(4.11, 0.05, 2.7e10, 250.0);
        assert!(a1 > 0.0 && a2 > a1);
        assert!(((a2 / a1) - 2.5f64.powf(0.4)).abs() < 1e-12);
    }
}
