//! Vehicle-local extension records and their passive break dependencies.
use engine_softbody::explicit_beams::ExplicitBeams;

#[allow(clippy::too_many_arguments)]
pub(super) fn append(
    v: &ExplicitBeams,
    node_off: u32,
    beam_off: u32,
    deform_first: u32,
    total_beams: usize,
    ext_recs: &mut Vec<[u32; 4]>,
    ext_state: &mut Vec<[f32; 4]>,
    passive_lists: &mut Vec<u32>,
) {
    for x in &v.beam_ext {
        use engine_softbody::explicit_beams::ExplicitKind as K;
        let kind = v.beams[x.beam as usize].kind;
        let mut e1 = x.e1.map(f32::to_bits);
        match kind {
            K::JbeamLbeam => e1[0] += node_off,
            K::JbeamPressureTri => {
                e1[0] += node_off;
                e1[1] += beam_off;
            }
            K::JbeamPressureGroup => e1[0] += beam_off,
            K::JbeamAeroTri => e1[0] += node_off,
            _ => {}
        }
        let dg = |g: u32| if g == 0 { 0 } else { deform_first + g };
        // Passive lists cannot initiate a cascade. Reuse the two inline
        // slots for a range in the tail of the extension index. The
        // primary group stays on the beam, exactly as for short lists.
        let mut mask = x.mask;
        let mut groups = x.extra_groups.map(|g| g as u32);
        if let Some(tail) = v.passive_groups.get(&(x.beam as usize)) {
            const PASSIVE_LIST: u32 = 64;
            mask = (mask & !engine_softbody::explicit_jbeam_ext::EXT_GROUPS) | PASSIVE_LIST;
            let start = total_beams + passive_lists.len();
            passive_lists.extend(x.extra_groups.map(i32::unsigned_abs));
            passive_lists.extend_from_slice(tail);
            groups = [start, total_beams + passive_lists.len()]
                .map(|i| u32::try_from(i).expect("passive break list index overflow"));
        }
        ext_recs.push([mask, dg(x.deform[0]), dg(x.deform[1]), x.trigger.to_bits()]);
        ext_recs.push(e1);
        ext_recs.push(x.e2.map(f32::to_bits));
        ext_recs.push([x.ramp_delta.to_bits(), x.ramp_steps, groups[0], groups[1]]);
        ext_state.push([x.ramp_left as f32, x.pressure[0], x.pressure[1], 0.0]);
    }
}
