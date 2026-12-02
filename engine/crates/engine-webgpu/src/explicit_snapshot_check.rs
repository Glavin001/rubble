//! A saved state's layout checked on the host before it reaches the GPU
//! ([`ExplicitBeamsGpu::snapshot_from_bytes`]).

use super::ExplicitBeamsGpu;

impl ExplicitBeamsGpu {
    /// Why `bytes` ([`Self::snapshot_to_bytes`]) cannot be restored into this fleet, checked
    /// on the host before any copy or kernel ([`snapshot_layout_error_for`]). `None`: it fits.
    #[doc(hidden)]
    pub fn snapshot_layout_error(&self, bytes: &[u8]) -> Option<String> {
        snapshot_layout_error_for(&self.snapshot_sources().iter().map(|b| b.size()).collect::<Vec<_>>(), bytes)
    }
}

/// Why a snapshot (`bytes`) cannot be restored into a fleet whose snapshot buffers are
/// `sizes` bytes, the last the indirect arguments. Every state buffer must have exactly its
/// size: a state of another fleet or an older layout, restored, puts records at offsets the
/// kernels do not expect, and on Metal such a frame can run away on the GPU and outlive the
/// process that launched it. Only the indirect arguments may be shorter (a build with fewer
/// dispatches, the rest zero). Host only: no device.
pub fn snapshot_layout_error_for(sizes: &[u64], bytes: &[u8]) -> Option<String> {
    if bytes.len() % 4 != 0 || bytes.len() < 24 {
        return Some(format!("a snapshot of {} bytes is not one", bytes.len()));
    }
    let w: Vec<u32> = bytemuck::pod_collect_to_vec(bytes);
    let n = w[5] as usize;
    if n != sizes.len() {
        return Some(format!("a snapshot of {n} buffers, this build has {} (another layout: remake the fixture)", sizes.len()));
    }
    let mut at = 6;
    for (k, &size) in sizes.iter().enumerate() {
        let Some(&len) = w.get(at) else { return Some(format!("a snapshot cut short at buffer {k}")) };
        let len = u64::from(len) * 4;
        let args = k + 1 == sizes.len();
        if (args && len > size) || (!args && len != size) {
            return Some(format!(
                "a snapshot of another fleet or layout: buffer {k} is {len} bytes, this fleet's is {size} (remake the fixture)"
            ));
        }
        at += 1 + len as usize / 4;
    }
    if at != w.len() {
        return Some(format!("a snapshot of {} words, its buffers account for {at}", w.len()));
    }
    None
}

#[cfg(test)]
mod tests {
    use super::snapshot_layout_error_for as check;

    /// A snapshot's bytes: 5 planner words, the buffer count, then each buffer's length and words.
    fn snap(lens: &[u32]) -> Vec<u8> {
        let mut w = vec![0u32; 5];
        w.push(lens.len() as u32);
        for &l in lens {
            w.push(l);
            w.extend(std::iter::repeat(7u32).take(l as usize));
        }
        bytemuck::cast_slice(&w).to_vec()
    }

    /// A fixture of another fleet or layout is refused on the host, before any GPU write:
    /// a one-car state offered to a two-car run (the stale `side.fx`: its buffers shorter),
    /// a buffer longer or shorter than this fleet's, another buffer count, trailing or
    /// missing words. The indirect arguments (the last buffer) alone may be shorter.
    #[test]
    fn fixtures_of_another_layout_fail_on_the_host() {
        let two_cars = [64u64, 128, 32, 16, 8];
        assert_eq!(check(&two_cars, &snap(&[16, 32, 8, 4, 2])), None);
        assert_eq!(check(&two_cars, &snap(&[16, 32, 8, 4, 1])), None, "shorter indirect arguments are fine");
        let one_car = snap(&[8, 16, 4, 4, 2]);
        assert!(check(&two_cars, &one_car).unwrap().contains("buffer 0 is 32 bytes, this fleet's is 64"));
        assert!(check(&two_cars, &snap(&[16, 33, 8, 4, 2])).unwrap().contains("buffer 1"), "longer");
        assert!(check(&two_cars, &snap(&[16, 31, 8, 4, 2])).unwrap().contains("buffer 1"), "shorter");
        assert!(check(&two_cars, &snap(&[16, 32, 8, 4, 3])).unwrap().contains("buffer 4"), "longer arguments");
        assert!(check(&two_cars, &snap(&[16, 32, 8, 4])).unwrap().contains("4 buffers"));
        let mut extra = snap(&[16, 32, 8, 4, 2]);
        extra.extend_from_slice(&[0; 4]);
        assert!(check(&two_cars, &extra).unwrap().contains("account for"));
        let mut cut = snap(&[16, 32, 8, 4, 2]);
        cut.truncate(40);
        assert!(check(&two_cars, &cut).is_some());
        assert!(check(&two_cars, &[0; 10]).is_some());
    }
}
