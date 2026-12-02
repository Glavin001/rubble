//! Lone vehicles on the solo frame on unsplit contact frames ([`FramePlanner::set_solo_singletons`]).
//!
//! With vehicle contact the grouping pass makes a vehicle without partners a contact group
//! of one (`explicit_beams_vv_group`), so that the split group path's members' module needs
//! no solo step. On the contact path unsplit (native Metal; wgpu and CUDA without the split
//! group path) the solo frame is the cheaper kernel for such a vehicle: 8 to 64 procedural
//! sedans parked apart ran 27 % faster on Metal (`explicit_bench`). Only in a frame with no
//! pair at all: there every vehicle is solo and the frame has no group. With a pair the
//! lone vehicles stay groups of one, because the solo frame would then be a second
//! dispatch beside the groups' frame and the two run one after the other (CUDA, rear-end
//! pairs beside lone cars: 18-20 % slower when lone ones ran solo). The step is the same bit
//! for bit (`engine-metal` `tests/explicit_solo_singletons.rs`, `engine-webgpu`
//! `tests/explicit_solo_singletons_gpu.rs`). On by default (PR #173); `RUBBLE_SOLO_SINGLETONS=0`
//! turns it off, an opt-out for bisecting.

use super::{FramePlanner, PARAM_STRIDE, W_VV_ON};

/// [`W_VV_ON`] bit: the grouping pass leaves a vehicle without partners solo (stepped by
/// the solo frame) instead of making it a contact group of one. The kernel's VV_SOLO_ONES.
pub const VV_ON_SOLO_ONES: u32 = 8;

/// The start value of [`FramePlanner::set_solo_singletons`]: on, unless
/// `RUBBLE_SOLO_SINGLETONS=0` (the opt-out, for bisecting).
pub fn solo_singletons_default() -> bool {
    std::env::var("RUBBLE_SOLO_SINGLETONS").as_deref() != Ok("0")
}

impl FramePlanner {
    pub fn set_solo_singletons(&mut self, on: bool) {
        self.solo_singletons = on;
    }

    pub fn solo_singletons(&self) -> bool {
        self.solo_singletons
    }

    /// With [`Self::set_solo_singletons`] on and vehicle contact active, sets
    /// [`VV_ON_SOLO_ONES`] in every parameter copy `bytes` holds (from [`Self::write_params`]
    /// for `steps`, or a schedule's frame trimmed to the copies its dispatches read). Only
    /// for a frame that runs the contact path unsplit ([`Self::commands`]' solo, contact
    /// and big-group dispatches): the split group path's members' module would not step a
    /// solo vehicle.
    pub fn mark_solo_singletons(&self, bytes: &mut [u8], steps: u32) {
        if !(self.solo_singletons && self.contact_active()) {
            return;
        }
        let at = 4 * W_VV_ON;
        let copies = (bytes.len() / PARAM_STRIDE as usize).min(steps as usize + 1);
        for k in 0..copies {
            let i = PARAM_STRIDE as usize * k + at;
            let w = u32::from_le_bytes(bytes[i..i + 4].try_into().unwrap()) | VV_ON_SOLO_ONES;
            bytes[i..i + 4].copy_from_slice(&w.to_le_bytes());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::schedule::{frame, Switches};
    use super::super::{ExplicitUpload, FramePlanner, PARAM_STRIDE, W_VV_ON};
    use super::VV_ON_SOLO_ONES;
    use engine_softbody::explicit_beams::{ExplicitBeams, ExplicitBeamsSettings};
    use engine_softbody::procedural::{car_truck_bare, CarParams};
    use glam::Vec3;

    /// `n` procedural sedans 8 m apart (as `engine-metal`'s `explicit_bench`).
    fn fleet(n: usize) -> Vec<ExplicitBeams> {
        let text = car_truck_bare(&CarParams::sedan());
        (0..n)
            .map(|k| {
                ExplicitBeams::from_truck(
                    &text,
                    Vec3::new(8.0 * k as f32, 0.5, 0.0),
                    Vec3::ZERO,
                    ExplicitBeamsSettings::default(),
                )
                .unwrap()
            })
            .collect()
    }

    /// The unsplit hosts' frame switches (native Metal; wgpu and CUDA by default).
    fn unsplit(ready: &dyn Fn(&str) -> bool, vehicles: usize, lanes: u32) -> Switches<'_> {
        Switches {
            group_split: false,
            group_split_tests: true,
            self_split: false,
            wide_list: false,
            wide_fused: false,
            wheels_bodies: false,
            vv_grid: true,
            group_apart: true,
            current: true,
            ablate: false,
            debug: false,
            wide_allowed: true,
            aero: false,
            lanes,
            vehicles,
            level_want: 0,
            self_split_skip: 0,
            ready,
        }
    }

    fn words(p: &[u8]) -> Vec<u32> {
        p.chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }

    /// Off against on, the frames the hosts would launch from the same planner state: the
    /// wgpu and CUDA hosts' `schedule::frame` (its parameter bytes and every launch) and
    /// native Metal's `write_params` + `mark_solo_singletons` + `commands`. With one car
    /// (vehicle contact not active) both halves are the same bytes and the same launches;
    /// with more, the same launches and the bytes differing only in the parameter word's
    /// `VV_ON_SOLO_ONES` bit (the vv group kernel then picks the solo frame on the GPU).
    #[test]
    fn the_halves_launch_the_same_and_differ_only_in_the_bit() {
        let stride = PARAM_STRIDE as usize / 4;
        for n in [1usize, 2, 8] {
            let up = ExplicitUpload::new(&fleet(n), None);
            let ready = |_: &str| true;
            let sw = unsplit(&ready, n, up.layout.lanes);
            let (mut off, mut on) = (FramePlanner::new(&up.layout), FramePlanner::new(&up.layout));
            off.set_solo_singletons(false);
            on.set_solo_singletons(true);
            assert_eq!(on.contact_active(), n > 1);
            for (i, steps) in [33u32, 34, 33, 1, 34].into_iter().enumerate() {
                let (a, b) = (frame(&mut off, &sw, steps), frame(&mut on, &sw, steps));
                assert!(
                    !a.kind.split() && !b.kind.split(),
                    "{n} cars: a split frame"
                );
                assert_eq!(
                    format!("{:?}", a.launches),
                    format!("{:?}", b.launches),
                    "{n} cars, frame {i}: launches differ"
                );
                let (mut pa, mut pb) = (off.write_params(steps), on.write_params(steps));
                off.mark_solo_singletons(&mut pa, steps);
                on.mark_solo_singletons(&mut pb, steps);
                assert_eq!(
                    format!("{:?}", off.commands(steps, true)),
                    format!("{:?}", on.commands(steps, true)),
                    "{n} cars: Metal's commands differ"
                );
                if n == 1 {
                    assert_eq!(
                        a.params, b.params,
                        "1 car, frame {i}: parameter bytes differ"
                    );
                    assert_eq!(pa, pb, "1 car, frame {i}: Metal's parameter bytes differ");
                    continue;
                }
                // Every word the same but the bit, which is set in every parameter copy.
                for (x, y) in [(&a.params, &b.params), (&pa, &pb)] {
                    let (wx, wy) = (words(x), words(y));
                    assert_eq!(wx.len(), wy.len());
                    let mut marked = 0;
                    for (k, (p, q)) in wx.iter().zip(&wy).enumerate() {
                        if p != q {
                            assert_eq!(
                                k % stride,
                                W_VV_ON,
                                "{n} cars, frame {i}: word {k} differs"
                            );
                            assert_eq!(
                                p | VV_ON_SOLO_ONES,
                                *q,
                                "{n} cars, frame {i}: word {k} differs beyond the bit"
                            );
                            marked += 1;
                        }
                    }
                    assert!(marked > 0, "{n} cars, frame {i}: the bit is never set");
                }
            }
        }
    }
}
