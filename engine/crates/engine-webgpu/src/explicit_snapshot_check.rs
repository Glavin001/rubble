//! A saved state's layout checked on the host before it reaches the GPU
//! ([`ExplicitBeamsGpu::snapshot_from_bytes`]).

use super::ExplicitBeamsGpu;

impl ExplicitBeamsGpu {
    /// Why `bytes` ([`Self::snapshot_to_bytes`]) cannot be restored into this fleet, checked
    /// on the host before any copy or kernel: every state buffer must have exactly this
    /// layout's size (a state of another fleet or an older layout, restored, puts records at
    /// offsets the kernels do not expect, and on Metal such a frame can run away on the GPU
    /// and outlive its process); only the last, the indirect arguments, may be shorter (a
    /// build with fewer dispatches, the rest zero). `None`: it fits.
    #[doc(hidden)]
    pub fn snapshot_layout_error(&self, bytes: &[u8]) -> Option<String> {
        if bytes.len() % 4 != 0 || bytes.len() < 24 {
            return Some(format!("a snapshot of {} bytes is not one", bytes.len()));
        }
        let w: Vec<u32> = bytemuck::pod_collect_to_vec(bytes);
        let sources = self.snapshot_sources();
        let n = w[5] as usize;
        if n != sources.len() {
            return Some(format!("a snapshot of {n} buffers, this build has {} (another layout: remake the fixture)", sources.len()));
        }
        let mut at = 6;
        for (k, b) in sources.iter().enumerate() {
            let Some(&len) = w.get(at) else { return Some(format!("a snapshot cut short at buffer {k}")) };
            let (len, size) = (len as u64 * 4, b.size());
            let args = k + 1 == sources.len();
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

}
