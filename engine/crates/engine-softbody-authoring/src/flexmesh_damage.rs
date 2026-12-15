//! Translate JBeam damage groups to visual triggers and seed debris on glass and lenses.
use super::*;
use crate::authoring::skin::{shatters, unit_kind};
use engine_softbody::crash_reference::metrics::beams::is_link;

pub(super) fn kind(mesh: &str, materials: &[u8]) -> u8 {
    let name = mesh.to_ascii_lowercase();
    if name.contains("windshield") || name.contains("windscreen") {
        unit_kind::LAMINATED
    } else if materials.iter().any(|m| optical(*m)) {
        unit_kind::LAMP
    } else {
        unit_kind::TEMPERED
    }
}

fn optical(m: u8) -> bool {
    matches!(m, mat::LENS | mat::TAIL_LENS | mat::DRL | mat::TAIL_LED)
}

/// A generated lamp mesh can include its chrome lining, plastic housing
/// and emitters. Only the optics fail when the lens breaks.
pub(super) fn affected(kind: u8, m: u8) -> bool {
    kind != unit_kind::LAMP || optical(m)
}

pub(super) fn bind(
    out: &mut ShowcaseVisual,
    unit_of: &HashMap<String, u32>,
    sim_of: &[Option<u32>],
    desc: &SoftVehicleDesc,
    sim: &engine_softbody::explicit_beams::ExplicitBeams,
) {
    // The units' beams: the desc beams in each deform group, as solver beams
    // (by node pair), and the group's trigger ratio.
    let mut by_pair: HashMap<(u32, u32), Vec<u32>> = HashMap::new();
    for (j, b) in sim.beams.iter().enumerate() {
        // Triangle records can share the same two node IDs. They carry
        // pressure or aerodynamic loads, never the frame's plastic strain.
        if !is_link(b.kind) {
            continue;
        }
        by_pair
            .entry((b.a.min(b.b), b.a.max(b.b)))
            .or_default()
            .push(j as u32);
    }
    for (i, b) in desc.beams.iter().enumerate() {
        let (deform, _) = desc.beam_group_names(i);
        for g in deform {
            let Some(&u) = unit_of.get(g) else { continue };
            let (Some(a), Some(c)) = (sim_of[b.a as usize], sim_of[b.b as usize]) else {
                continue;
            };
            if let Some(js) = by_pair.get(&(a.min(c), a.max(c))) {
                let un = &mut out.units[u as usize];
                un.beams.extend(js.iter().copied());
                let r = b
                    .jbeam
                    .map_or(f32::INFINITY, |j| j.deformation_trigger_ratio);
                un.strain = un.strain.min(r);
            }
        }
    }
    for u in &mut out.units {
        u.beams.sort_unstable();
        u.beams.dedup();
    }
    // Shard seeds over the breaking units' glass and lenses.
    out.shard = vec![0; out.positions.len()];
    let mut acc = vec![0.0f32; out.units.len()];
    for t in out.indices.chunks(3) {
        let u = out.unit[t[0] as usize];
        if u == u32::MAX || !shatters(out.units[u as usize].kind, out.material[t[0] as usize]) {
            continue;
        }
        let p = |k: u32| Vec3::from_array(out.positions[k as usize]);
        acc[u as usize] += 0.5
            * (p(t[1]) - p(t[0])).cross(p(t[2]) - p(t[0])).length()
            * crate::authoring::skin::SHARD_DENSITY;
        while acc[u as usize] >= 1.0 {
            let Some(&v) = t.iter().find(|&&v| out.shard[v as usize] == 0) else {
                break;
            };
            out.shard[v as usize] = 1;
            out.units[u as usize].shards += 1;
            acc[u as usize] -= 1.0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lamp_activates_only_its_optical_parts() {
        let lamp = kind("tail", &[mat::CHROME, mat::TRIM, mat::TAIL_LED]);
        assert_eq!(lamp, unit_kind::LAMP);
        assert!(affected(lamp, mat::TAIL_LED));
        assert!(!affected(lamp, mat::CHROME));
        assert!(shatters(lamp, mat::TAIL_LENS));
        assert!(!shatters(lamp, mat::TAIL_LED));
        assert_eq!(
            kind("glass_windshield_c", &[mat::SCREEN]),
            unit_kind::LAMINATED
        );
        assert_eq!(kind("glass", &[mat::PRIVACY]), unit_kind::TEMPERED);
    }
}
