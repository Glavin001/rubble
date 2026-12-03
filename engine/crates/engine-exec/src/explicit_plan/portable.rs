//! A portable explicit-beams state: one moment of a fleet that any host replays with
//! no vehicles, no World and no GPU API of the host that saved it.
//!
//! A `.fx` fixture (vehicle_lab `--save-fixtures`) holds the state bindings and is
//! restored into a World built the same way (the same scene, cars and options): only the
//! wgpu host can read it. A portable fixture holds instead every binding's bytes (the
//! uploads and the host's writes into them as well: piece labels, retired nodes, sleep
//! thresholds, the coupling's header and frozen proxies, drive inputs), the layout, the
//! planner's settings and the host's frame paths ([`HostSwitches`]): a CUDA host replays
//! the scenario matrix's rows from it (`engine-cuda`'s `explicit_replay`).
//!
//! File: [`MAGIC`], the header's length (u32 LE), the header as JSON, then each binding's
//! bytes in order (their lengths in the header).

use super::{ExplicitLayout, PlannerSettings, BIND_COUNT};

pub const MAGIC: &[u8; 8] = b"RUBBLEPF";
/// 2: the drive region's tyre records ten a wheel ([`super::drive::TYRE_PRE_RECS`], eight in 1). A
/// version 1 state reads as before with no drive region; with one, its region is laid out again at
/// gMisc's end with this build's stride ([`upgrade_v1_drive`]), so it still replays.
pub const VERSION: u32 = 2;
/// Version 1's tyre records a wheel.
const TYRE_PRE_RECS_V1: u32 = 8;

/// The frame paths a host had on (engine_exec's frame schedule, `schedule::Switches`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct HostSwitches {
    pub group_split: bool,
    pub group_split_tests: bool,
    pub self_split: bool,
    pub wide_list: bool,
    pub wide_fused: bool,
    pub vv_grid: bool,
    /// Raycast wheels see bodies (`schedule::Switches::wheels_bodies`; absent in older
    /// fixtures: off).
    #[serde(default)]
    pub wheels_bodies: bool,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct Header {
    pub version: u32,
    /// Simulated time (s) of the moment.
    pub t: f64,
    /// What it is (e.g. the matrix row and the host that saved it).
    pub note: String,
    pub layout: ExplicitLayout,
    pub planner: PlannerSettings,
    pub switches: HostSwitches,
    /// Bytes of each binding ([`BIND_COUNT`]).
    pub binding_bytes: Vec<u64>,
}

#[derive(Clone, Debug)]
pub struct Portable {
    pub header: Header,
    /// Every binding's bytes, [`BIND_COUNT`] of them.
    pub bindings: Vec<Vec<u8>>,
}

impl Portable {
    pub fn new(t: f64, note: &str, layout: ExplicitLayout, planner: PlannerSettings, switches: HostSwitches, bindings: Vec<Vec<u8>>) -> Self {
        assert_eq!(bindings.len(), BIND_COUNT, "a portable state holds every binding");
        let header = Header {
            version: VERSION,
            t,
            note: note.to_string(),
            layout,
            planner,
            switches,
            binding_bytes: bindings.iter().map(|b| b.len() as u64).collect(),
        };
        Self { header, bindings }
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let head = serde_json::to_vec(&self.header).expect("the header serialises");
        let mut out = Vec::with_capacity(12 + head.len() + self.bindings.iter().map(Vec::len).sum::<usize>());
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&(head.len() as u32).to_le_bytes());
        out.extend_from_slice(&head);
        for b in &self.bindings {
            out.extend_from_slice(b);
        }
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 12 || &bytes[..8] != MAGIC {
            return Err("not a portable explicit-beams state (no RUBBLEPF magic)".into());
        }
        let n = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        let head = bytes.get(12..12 + n).ok_or("the header runs past the file")?;
        let mut header: Header = serde_json::from_slice(head).map_err(|e| format!("header: {e}"))?;
        if header.version != VERSION && header.version != 1 {
            return Err(format!("version {} (this build reads {VERSION})", header.version));
        }
        if header.binding_bytes.len() != BIND_COUNT {
            return Err(format!("{} bindings, not {BIND_COUNT}", header.binding_bytes.len()));
        }
        let mut at = 12 + n;
        let mut bindings = Vec::with_capacity(BIND_COUNT);
        for &len in &header.binding_bytes {
            let b = bytes.get(at..at + len as usize).ok_or("a binding runs past the file")?;
            bindings.push(b.to_vec());
            at += len as usize;
        }
        if at != bytes.len() {
            return Err(format!("{} bytes past the last binding", bytes.len() - at));
        }
        if header.version == 1 {
            upgrade_v1_drive(&mut header, &mut bindings)?;
        }
        Ok(Self { header, bindings })
    }
}

/// A version 1 state's drive region in this build's layout: each vehicle's region copied (its
/// tyre records each into the first [`TYRE_PRE_RECS_V1`] of this build's) to a region appended at
/// gMisc's end with this build's stride ([`super::drive::DriveLayout::stride_for`]), and the drive
/// header (in gMisc) and the layout pointed at it. Nothing else moves: the old region stays,
/// unread, and the partner records stay where they are. Then the header is this version's.
fn upgrade_v1_drive(header: &mut Header, bindings: &mut [Vec<u8>]) -> Result<(), String> {
    use super::drive::{DriveLayout, TYRE_PRE_RECS, VEHICLE_RECS, WHEEL_RECS};
    header.version = VERSION;
    let Some(old) = header.layout.drive else { return Ok(()) };
    let per = WHEEL_RECS + TYRE_PRE_RECS_V1;
    if old.stride < VEHICLE_RECS || (old.stride - VEHICLE_RECS) % per != 0 {
        return Err(format!("version 1 drive stride {} is not {VEHICLE_RECS} + {per}·wheels", old.stride));
    }
    let wheels = (old.stride - VEHICLE_RECS) / per;
    let misc = &mut bindings[super::BIND_MISC as usize];
    if misc.len() % 16 != 0 {
        return Err("gMisc is not whole records".into());
    }
    let nv = header.layout.spans.len();
    let new = DriveLayout { base: (misc.len() / 16) as u32, stride: DriveLayout::stride_for(wheels as usize), ..old };
    let head = VEHICLE_RECS + WHEEL_RECS * wheels;
    // (Region record → old record.)
    let mut moves = Vec::new();
    for v in 0..nv {
        let (from, to) = (old.vehicle(v), v as u32 * new.stride);
        moves.extend((0..head).map(|r| (to + r, from + r)));
        for w in 0..wheels {
            moves.extend((0..TYRE_PRE_RECS_V1).map(|r| (to + head + TYRE_PRE_RECS * w + r, from + head + TYRE_PRE_RECS_V1 * w + r)));
        }
    }
    let mut region = vec![0u8; nv * new.stride as usize * 16];
    for (dst, src) in moves {
        let b = misc
            .get(src as usize * 16..src as usize * 16 + 16)
            .ok_or_else(|| format!("version 1 drive record {src} past gMisc"))?;
        region[dst as usize * 16..dst as usize * 16 + 16].copy_from_slice(b);
    }
    misc.extend_from_slice(&region);
    let h = old.header as usize * 16;
    misc[h + 4..h + 8].copy_from_slice(&new.base.to_le_bytes());
    misc[h + 8..h + 12].copy_from_slice(&new.stride.to_le_bytes());
    header.layout.drive = Some(new);
    header.binding_bytes[super::BIND_MISC as usize] = misc.len() as u64;
    Ok(())
}

/// A fixture's bindings for this build's layout where a region was added at the end of the
/// fleet's gNext words since it was saved (the kept candidates' pile region,
/// [`super::fleet_pile_words`]): gNext padded with zeros to the region's end (a stale epoch
/// there: a pass with the switch builds).
pub fn pad_fleet_next(layout: &ExplicitLayout, bindings: &mut [Vec<u8>]) {
    let at = layout.words[super::W_VV_FLEET_NEXT] as usize;
    if at != 0 {
        let end = 4 * (at + super::fleet_next_words(layout.spans.len(), layout.words[49] as usize, layout.total[2] as usize));
        let next = &mut bindings[super::BIND_NEXT as usize];
        if next.len() < end {
            next.resize(end, 0);
        }
    }
    // (And PERF_FLEET_HOIST's gAcc words, added after the fleet's.)
    super::pad_hoist_acc(layout, bindings);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fleet's layout and planner through the file and back: the planner rebuilt from
    /// the layout and the settings writes the same parameters and commands.
    #[test]
    fn portable_state_round_trips() {
        use engine_softbody::explicit_beams::{ExplicitBeams, ExplicitBeamsSettings};
        let text = "nodes\n0, 0.0, 0.0, 0.0\n1, 0.3, 0.0, 0.0\n2, 0.0, 0.3, 0.0\nbeams\n0, 1\n1, 2\n2, 0\nend\n";
        let car = |dx: f32| {
            ExplicitBeams::from_truck(text, glam::Vec3::new(dx, 1.0, 0.0), glam::Vec3::ZERO, ExplicitBeamsSettings::default())
                .expect("the truck parses")
        };
        let up = super::super::ExplicitUpload::new(&[car(0.0), car(5.0)], None);
        let mut planner = super::super::FramePlanner::new(&up.layout);
        planner.set_contact_margin(0.05);
        let _ = planner.write_params(17);
        let bindings: Vec<Vec<u8>> = (0..BIND_COUNT as u32).map(|b| up.bytes(b)).collect();
        let p = Portable::new(1.5, "test", up.layout.clone(), planner.settings(), HostSwitches { group_split: true, ..Default::default() }, bindings.clone());
        let q = Portable::from_bytes(&p.to_bytes()).expect("reads back");
        assert_eq!(q.bindings, bindings);
        assert_eq!(q.header.switches, p.header.switches);
        assert_eq!(q.header.planner, planner.settings());
        let mut again = super::super::FramePlanner::new(&q.header.layout);
        again.apply(&q.header.planner);
        assert_eq!(again.write_params(17), planner.write_params(17));
        assert_eq!(again.commands(17, true), planner.commands(17, true));
    }

    /// A version 1 state with a drive region (two vehicles, two wheels, eight tyre records a
    /// wheel) reads as this version's: every vehicle and wheel record and every old tyre
    /// record at its new place, the new tyre records zero, the header and layout at the new
    /// region, nothing else changed.
    #[test]
    fn version_1_drive_region_is_laid_out_again() {
        use super::super::drive::{DriveLayout, TYRE_PRE_RECS, VEHICLE_RECS, WHEEL_RECS};
        use engine_softbody::explicit_beams::{ExplicitBeams, ExplicitBeamsSettings};
        let text = "nodes\n0, 0.0, 0.0, 0.0\n1, 0.3, 0.0, 0.0\n2, 0.0, 0.3, 0.0\nbeams\n0, 1\n1, 2\n2, 0\nend\n";
        let car = |dx: f32| {
            ExplicitBeams::from_truck(text, glam::Vec3::new(dx, 1.0, 0.0), glam::Vec3::ZERO, ExplicitBeamsSettings::default())
                .expect("the truck parses")
        };
        let up = super::super::ExplicitUpload::new(&[car(0.0), car(5.0)], None);
        let planner = super::super::FramePlanner::new(&up.layout);
        let mut bindings: Vec<Vec<u8>> = (0..BIND_COUNT as u32).map(|b| up.bytes(b)).collect();
        let misc = &mut bindings[super::super::BIND_MISC as usize];
        let header = (misc.len() / 16) as u32;
        let (wheels, stride1) = (2u32, VEHICLE_RECS + (WHEEL_RECS + TYRE_PRE_RECS_V1) * 2);
        let old = DriveLayout { header, partner: header + 1 + 2 * stride1, base: header + 1, stride: stride1 };
        // Record r of the region: (r, r, r, 7); the header (on, base, stride, partner).
        misc.extend(bytemuck::cast_slice(&old.header_words(false)));
        for r in 0..2 * stride1 {
            misc.extend(bytemuck::cast_slice(&[r, r, r, 7u32]));
        }
        let before = misc.clone();
        let mut layout = up.layout.clone();
        layout.drive = Some(old);
        let mut p = Portable::new(0.5, "v1", layout, planner.settings(), HostSwitches::default(), bindings.clone());
        p.header.version = 1;
        let q = Portable::from_bytes(&p.to_bytes()).expect("a version 1 state reads");
        assert_eq!(q.header.version, VERSION);
        let new = q.header.layout.drive.expect("its drive region");
        assert_eq!((new.base as usize, new.stride), (before.len() / 16, DriveLayout::stride_for(2)));
        let words = |b: &[u8]| -> Vec<u32> { b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect() };
        let m = words(&q.bindings[super::super::BIND_MISC as usize]);
        let rec = |r: u32| &m[r as usize * 4..r as usize * 4 + 4];
        assert_eq!(rec(header), &[1, new.base, new.stride, old.partner]);
        let head = VEHICLE_RECS + WHEEL_RECS * wheels;
        for v in 0..2usize {
            for r in 0..head {
                assert_eq!(rec(new.vehicle(v) + r), rec(old.vehicle(v) + r));
            }
            for w in 0..wheels {
                for r in 0..TYRE_PRE_RECS {
                    let at = rec(new.vehicle(v) + head + TYRE_PRE_RECS * w + r);
                    if r < TYRE_PRE_RECS_V1 {
                        assert_eq!(at, rec(old.vehicle(v) + head + TYRE_PRE_RECS_V1 * w + r));
                    } else {
                        assert_eq!(at, &[0, 0, 0, 0]);
                    }
                }
            }
        }
        let tail = words(&before);
        assert_eq!(&m[..tail.len()][..header as usize * 4], &tail[..header as usize * 4]);
        assert_eq!(&m[(header as usize + 1) * 4..tail.len()], &tail[(header as usize + 1) * 4..]);
        for (b, (x, y)) in q.bindings.iter().zip(&bindings).enumerate() {
            if b != super::super::BIND_MISC as usize {
                assert_eq!(x, y);
            }
        }
    }
}
