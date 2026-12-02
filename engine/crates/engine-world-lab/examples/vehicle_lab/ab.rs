//! `--ab-switch perf=MASK` / `perf2=MASK` (`hoist`, `keeppile`): the kernels' lossless schedule
//! switches in the callers' first or second word (split from `vehicle_lab.rs`).

use engine_webgpu::ExplicitBeamsGpu;

/// The switch's word (true: the second, `explicit_plan::PERF2_*`) and mask.
pub(super) fn perf_ab(switch: Option<String>) -> Option<(bool, u32)> {
    let s = switch?.replace("keeppile", "perf2=2").replace("hoist", "perf2=1");
    match s.strip_prefix("perf2=") {
        Some(m) => m.parse().ok().map(|m| (true, m)),
        None => s.strip_prefix("perf=")?.parse().ok().map(|m| (false, m)),
    }
}

/// The run's flags with the mask's bits on (`on`) or off.
pub(super) fn set_perf_ab(x: &mut ExplicitBeamsGpu, (second, mask): (bool, u32), on: bool) {
    let f = if second { x.perf_flags2() } else { x.perf_flags() };
    let f = if on { f | mask } else { f & !mask };
    if second {
        x.set_perf_flags2(f);
    } else {
        x.set_perf_flags(f);
    }
}
