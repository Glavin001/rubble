//! The drive's ring laid at the World's designed contact depth (`RingSpec::resting`) starts
//! at rest: no brick reaches the sleep speed at any step, and every brick is asleep within
//! the sleep time (0.5 s, the page's) plus two steps. The default layout (courses one
//! brick height apart) is not at rest: its contacts close to −contact_offset over seconds
//! (engine/docs/measurements/ring-opening.md, "Why the wall sinks").
//!
//!   cargo test --release -p engine-world --test ring_rest_depth -- --nocapture

use rubble::brick_ring_drive::{brick_ring_drive, drive_ring, ring_coupling, ring_world_def};
use rubble::*;

const SLEEPING: u32 = 4;

#[test]
fn a_ring_laid_at_rest_depth_never_moves_and_sleeps_within_the_dwell() {
    let sleep_time = 0.5;
    let tweak = |d: &mut WorldDef| {
        d.solver.sleep_time = sleep_time;
        d.solver.sleep_lin = 0.15;
        d.solver.sleep_ang = 0.15;
    };
    let mut def = ring_world_def(110_442);
    tweak(&mut def);
    let ring = drive_ring().resting(&def);
    assert_eq!(ring.rest_depth, def.solver.contact_offset);
    let mut s = brick_ring_drive(
        GpuContext::Default,
        ring,
        tweak,
        &[],
        &[],
        &ring_coupling(1024),
    )
    .unwrap();
    let slot: Vec<usize> = s.brick_ids.iter().map(|id| id.index() as usize).collect();
    let w = &mut s.world;
    let (lin, ang, dt) = (w.solver().sleep_lin, w.solver().sleep_ang, w.solver().dt);
    let dwell = (sleep_time / dt).round() as u32;
    let mut all_asleep_at = None;
    for k in 1..=dwell + 4 {
        w.step().unwrap();
        w.poll_blocking().unwrap();
        let all = w.sim().download_bodies();
        let (mut fastest, mut awake) = (0.0f32, 0u32);
        for &i in &slot {
            let b = all[i];
            let v = glam::Vec3::from(b.linear_vel).length();
            let o = glam::Vec3::from(b.angular_vel).length();
            assert!(
                v < lin && o < ang,
                "step {k}: a brick moves at {v} m/s, {o} rad/s (sleep speeds {lin}, {ang})"
            );
            fastest = fastest.max(v);
            awake += u32::from(b.flags & SLEEPING == 0);
        }
        if k % 10 == 0 || awake == 0 {
            println!("step {k}: fastest brick {fastest:.4} m/s, awake {awake}");
        }
        if awake == 0 && all_asleep_at.is_none() {
            all_asleep_at = Some(k);
        }
    }
    let at = all_asleep_at.expect("every brick asleep within the dwell");
    assert!(
        at <= dwell + 2,
        "every brick asleep at step {at}, the dwell is {dwell} steps"
    );
}
