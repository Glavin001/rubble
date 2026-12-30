//! The banks a stage entry is launched with (`fracture_host.rs`).

use stress_layout::{fracture_setup as setup, plan};

/// Which bank of an entry: its own, the free slots' scan (`Cmd::Indirect::scan`), or the
/// ingest's behind the quiet gate (its gate slot bound to the fracture's sizes).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Variant {
    Base,
    ScanFree,
    Gated,
    /// One of the strike window's substeps (`plan::WINDOW_SCAN`): their parameters' slot.
    Window(u8),
}

impl Variant {
    /// The bank an indirect launch's `scan` names.
    pub fn of_scan(scan: u8) -> Variant {
        scan.checked_sub(plan::WINDOW_SCAN).map_or(Variant::ScanFree, Variant::Window)
    }

    /// The slot's own buffer in this bank.
    pub(super) fn scan(self) -> setup::Buffer {
        match self {
            Variant::Window(i) => setup::Buffer::WINDOW_STEPS[i as usize],
            Variant::ScanFree => setup::Buffer::ScanFree,
            _ => setup::Buffer::ScanNew,
        }
    }
}
