//! `RUBBLE_GPU_TRACE=1` (diagnostic): every kernel of World's step runs alone, its name printed
//! before it starts and the GPU waited for after it. When a kernel never ends, the last name
//! printed is that kernel's, and the program ends there after [`LONGEST`], before the machine's
//! driver gives up too. (`RUBBLE_GPU_TRACE=n`: from the nth launch on; before it nothing is
//! split or waited for, so that a long run is quick up to where it stops.)

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::Duration;

/// No kernel alone takes this long, on the slowest device there is.
const LONGEST: Duration = Duration::from_secs(20);

static LAUNCHES: AtomicU64 = AtomicU64::new(0);

fn from() -> Option<u64> {
    static FROM: OnceLock<Option<u64>> = OnceLock::new();
    *FROM.get_or_init(|| std::env::var("RUBBLE_GPU_TRACE").ok().and_then(|v| v.parse().ok()).filter(|&n| n > 0))
}

/// Whether the hosts are to call [`ran`] after every dispatch.
pub fn on() -> bool {
    from().is_some()
}

/// After `name` was encoded into `enc`: all of `enc` so far submitted and waited for, and `enc`
/// a new encoder. No pass may be open on it.
pub fn ran(device: &wgpu::Device, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder, name: &str) {
    let Some(from) = from() else { return };
    let launch = LAUNCHES.fetch_add(1, Ordering::Relaxed) + 1;
    if launch < from {
        return;
    }
    eprintln!("gpu trace {launch}: {name}");
    let next = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("gpu trace") });
    let at = queue.submit([std::mem::replace(enc, next).finish()]);
    let ended = device.poll(wgpu::PollType::Wait { submission_index: Some(at), timeout: Some(LONGEST) });
    if let Err(e) = ended {
        eprintln!("gpu trace {launch}: {name} has not ended in {} s: {e}", LONGEST.as_secs());
        std::process::exit(101);
    }
}
