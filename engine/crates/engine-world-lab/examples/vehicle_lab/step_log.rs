//! `RUBBLE_LAB_STEP_LOG=FILE` (with `--timing step|phases`): a line per delivered frame:
//! its step, the rigid segments' GPU ms (those not the vehicles': not explicit*, not
//! cpl_*), the vehicles' ms, its counters and what happened that step, for finding what
//! goes with a slow rigid step. Measurement only.

/// Appends a line per frame to the file `RUBBLE_LAB_STEP_LOG` names (nothing when unset).
pub fn write(frames: &[rubble::Frame], t: f64) -> anyhow::Result<()> {
    let Ok(path) = std::env::var("RUBBLE_LAB_STEP_LOG") else { return Ok(()) };
    {
        use std::io::Write as _;
        let mut out = std::fs::OpenOptions::new().create(true).append(true).open(&path)?;
        for f in frames {
            let Some(g) = &f.gpu_time else { continue };
            let rigid: Vec<String> = g
                .segments
                .iter()
                .filter(|(l, _)| !l.starts_with("explicit") && !l.starts_with("cpl_"))
                .map(|(l, ms)| format!("{l}={ms:.3}"))
                .collect();
            let rigid_ms: f64 = g.segments.iter().filter(|(l, _)| !l.starts_with("explicit") && !l.starts_with("cpl_")).map(|x| x.1).sum();
            let veh_ms: f64 = g.segments.iter().filter(|(l, _)| l.starts_with("explicit") || l.starts_with("cpl_")).map(|x| x.1).sum();
            let c = f.counters.map(|c| {
                format!(
                    "bodies {} colliders {} awake {} contacts {} candidates {} manifolds {} colors {} rounds {}/{} sleep {} wake {} deferred {} overflow {:#x}",
                    c.body_count, c.collider_count, c.awake_count, c.contact_count, c.candidate_count, c.manifold_count, c.color_count,
                    c.color_rounds, c.color_round_limit, c.sleep_events, c.wake_events, c.narrowphase_deferred, c.overflow_flags
                )
            });
            writeln!(
                out,
                "t {:.4} step {} ran {} rigid {:.3} veh {:.3} span {:.3} | {} | moves {} left {} destruction {} terrain {} bakes {} tdebris {} vsleep {} lost {} dropped {} resynced {} | {}",
                t,
                f.step,
                f.ran,
                rigid_ms,
                veh_ms,
                g.span_ms,
                rigid.join(" "),
                f.body_events.moves.len(),
                f.body_events.left_world.len(),
                f.destruction_events.len(),
                f.terrain.is_some(),
                f.terrain_bakes.len(),
                f.terrain_debris.len(),
                f.explicit_sleep.len(),
                f.lost_events,
                f.dropped,
                f.resynced,
                c.unwrap_or_default()
            )?;
        }
    }
    Ok(())
}
