//! What doors and lids hang on. The Kit fastens a hinge to the sheet nearest it, which is the
//! car's painted side. A real one is bolted through that to the pillar behind.

use super::parts::{Parts, Shape};
use engine_vehiclegen::kit::asm::Role;

/// A pillar's middle is no further than this from a hinge that is bolted to it (m): half of a
/// deep pillar.
const BEHIND: f64 = 0.15;

/// The Kit's own settings, but for doors that hang where they were measured to, and lids that keep
/// the pieces of their edges.
pub const KIT: &str = r#"{"closure_places": true, "closure_centre": true}"#;

/// Moves each hinge and latch from the sheet that it sits on to the member behind it.
pub fn hang(of: &mut Parts) {
    let Parts { parts, joins, .. } = of;
    for j in joins.iter_mut().filter(|j| j.gives()) {
        let at = j.points[0];
        for end in &mut j.parts {
            if parts[*end].role != Role::Body || parts[*end].rigid() {
                continue;
            }
            let rods = parts
                .iter()
                .enumerate()
                .filter_map(|(k, p)| match &p.shape {
                    Shape::Rod(r) if p.role == Role::Body => Some((k, r.off(at))),
                    _ => None,
                });
            let near = rods.min_by(|a, b| a.1.total_cmp(&b.1));
            if let Some((k, _)) = near.filter(|n| n.1 < BEHIND) {
                *end = k;
            }
        }
    }
}
