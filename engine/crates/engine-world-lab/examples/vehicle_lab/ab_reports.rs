//! The A/B's optional printouts after a half's frames (split from `vehicle_lab.rs`).

/// After the `on` (or off) half's frames:
/// - `AB_COUNTS=1`: the path's contact groups' counts;
/// - `AB_NONFINITE=1`: per state buffer, the words that read as a float that is not finite
///   (NaN, infinite; an integer buffer's word can too), and the first few: where a NaN is,
///   before the halves are compared.
pub(crate) fn ab_reports(x: &engine_webgpu::ExplicitBeamsGpu, on: bool) {
    let env_u = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<u32>().ok()).unwrap_or(0);
    let side = if on { "on" } else { "off" };
    if env_u("AB_COUNTS") != 0 {
        println!("     counts ({side}): {:?}", x.contact_group_counts());
    }
    if env_u("AB_NONFINITE") != 0 {
        for (name, w) in x.state_words() {
            let bad: Vec<usize> = w.iter().enumerate().filter(|(_, b)| !f32::from_bits(**b).is_finite()).map(|(i, _)| i).collect();
            if !bad.is_empty() {
                let first: Vec<String> = bad.iter().take(8).map(|&i| format!("[{i}] {:#x}", w[i])).collect();
                println!("     non-finite ({side}): {name}: {} of {} words: {}", bad.len(), w.len(), first.join(", "));
            }
        }
    }
}
