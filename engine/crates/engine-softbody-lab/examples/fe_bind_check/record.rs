//! Crash reference sample selection and synchronized physics data for a flexbody film.
//! One frame is one actual sample. Rendering a different view never steps the car.
use super::{cr, json, skin, Path, Vec3};

/// Round the f32 clock to microseconds so, e.g., 60 ms is not 60.000003 ms.
pub(super) fn ms(t: f32) -> f64 {
    (f64::from(t) * 1e6).round() / 1e3
}

/// CLI windows use a whole number of recorder ticks. The older FE_FILM_EVERY_MS
/// environment variable can also request other periods (e.g. 6 ms), in which case
/// each time gets the first sample on or after it, with the actual times recorded.
pub(super) struct Window {
    next_ms: f64,
    end_ms: f64,
    step_ms: f64,
}

impl Window {
    pub(super) fn parse(args: &[String]) -> Result<Option<Self>, String> {
        let value = |flag: &str| {
            args.iter()
                .position(|a| a == flag)
                .map(|i| {
                    args.get(i + 1)
                        .and_then(|a| a.parse::<i32>().ok())
                        .ok_or_else(|| format!("{flag} needs integer milliseconds"))
                })
                .transpose()
        };
        let (start, end) = (value("--start-ms")?, value("--end-ms")?);
        let (start_ms, end_ms) = (start.unwrap_or(-20), end.unwrap_or(200));
        if start_ms > end_ms {
            return Err("--start-ms must be at or before --end-ms".into());
        }
        let step_ms = if let Some(step) = value("--every-ms")? {
            let tick = ms(cr::DT * cr::SAMPLE_STEPS as f32) as i32;
            if step <= 0 || step % tick != 0 {
                return Err(format!("--every-ms must be a positive multiple of {tick} ms (one recorded sample)"));
            }
            f64::from(step)
        } else if let Ok(s) = std::env::var("FE_FILM_EVERY_MS") {
            s.parse::<f64>().ok().filter(|x| x.is_finite() && *x > 0.).ok_or("FE_FILM_EVERY_MS must be positive")?
        } else if start.is_some() || end.is_some() {
            return Err("--start-ms and --end-ms need --every-ms".into());
        } else {
            return Ok(None);
        };
        Ok(Some(Self { next_ms: f64::from(start_ms), end_ms: f64::from(end_ms), step_ms }))
    }

    fn take(&mut self, now: f64) -> bool {
        if now < self.next_ms || now > self.end_ms {
            return false;
        }
        // Skip any times before the beginning of the simulation. Never duplicate a sample.
        let periods = ((now - self.next_ms) / self.step_ms).floor() + 1.;
        self.next_ms += periods * self.step_ms;
        true
    }
}

/// The kit evaluates strain at the current instant. During a crash a beam can yield
/// again in reverse and the instantaneous strain can drop below the trigger. Keep a
/// pane's first observed damage in the film, including triggers before the film window.
/// E.g. the right quarter pane in the mid-size 72 km/h wall would return at +104 ms.
/// This changes only the recorded display. The live shader computes instantaneous
/// breakage in `showcase-car-render.mjs`, and the solver never reads this state.
pub(super) fn film_units(
    visual: &skin::ShowcaseVisual,
    beams: &[skin::BeamState],
    first: &[Option<(f32, String)>],
) -> Vec<skin::UnitState> {
    let mut states = skin::unit_states(visual, beams);
    for ((st, unit), trigger) in states.iter_mut().zip(&visual.units).zip(first) {
        if matches!(unit.kind, skin::unit_kind::TEMPERED | skin::unit_kind::LAMINATED) && trigger.is_some() {
            st.broken = true;
        }
    }
    states
}

pub(super) struct Frame {
    pub time: f32,
    pub pos: Vec<Vec3>,
    pub units: Option<Vec<skin::UnitState>>,
    pub beams: Vec<skin::BeamState>,
    spin: Vec<f32>,
    flags: Vec<u8>,
}

pub(super) struct Movie {
    pub frames: Vec<Frame>,
    pub metadata: serde_json::Value,
    window: Option<Window>,
    broken_ms: Vec<Option<f64>>,
    members: serde_json::Value,
}

impl Movie {
    pub(super) fn new(window: Option<Window>, built: &cr::Built) -> Self {
        Self { members: json!(null), window, frames: Vec::new(), metadata: json!({}), broken_ms: vec![None; built.fleet[0].beams.len()] }
    }

    pub(super) fn sample(&mut self, x: &cr::Sample, built: &cr::Built, units: Option<Vec<skin::UnitState>>) {
        let Some(w) = &mut self.window else { return };
        let t = ms(x.t - built.layout.impact_s);
        for (b, at) in x.beams[0].iter().zip(&mut self.broken_ms) {
            if b.broken && at.is_none() {
                *at = Some(t);
            }
        }
        if !w.take(t) {
            return;
        }
        // Match crash_reference::metrics: bent = intact length beam with >0.1% permanent set.
        let flags = x.beams[0]
            .iter()
            .zip(&built.fleet[0].beams)
            .map(|(b, beam)| {
                let bent = !b.broken
                    && cr::metrics::beams::is_length(beam.kind)
                    && (b.rest - beam.rest0).abs() > 1e-3 * beam.rest0.abs();
                u8::from(b.broken) | (u8::from(bent) << 1)
            })
            .collect();
        self.frames.push(Frame {
            time: x.t,
            pos: x.pos[0].clone(),
            units,
            beams: x.beams[0].iter().map(|b| skin::BeamState { broken: b.broken, rest: b.rest }).collect(),
            spin: x.wheel_spin.first().cloned().unwrap_or_default(),
            flags,
        });
    }

    pub(super) fn finish(
        &mut self,
        built: &cr::Built,
        metadata: serde_json::Value,
        stills: &[(String, f32, Vec<Vec3>)],
    ) -> Result<(), String> {
        let times: Vec<_> = if self.window.is_some() {
            if self.frames.is_empty() {
                return Err("film window contains no recorded samples".into());
            }
            self.frames.iter().map(|f| f.time).collect()
        } else {
            stills.iter().map(|f| f.1).collect()
        };
        let dt = match times.windows(2).map(|p| ms(p[1] - p[0])).collect::<Vec<_>>().as_slice() {
            [first, rest @ ..] if rest.iter().all(|d| first == d) => first / 1000.,
            _ => 0.,
        };
        let impact = built.layout.impact_s;
        self.metadata = metadata;
        self.metadata["dt"] = json!(dt);
        self.metadata["damage_mode"] = if self.window.is_some() {
            json!("film: glass retains its first sampled damage trigger")
        } else {
            json!("stills: preserve panes for geometry inspection")
        };
        self.metadata["times_s"] = json!(times.iter().map(|&t| ms(t) / 1000.).collect::<Vec<_>>());
        self.metadata["times_ms"] = json!(times.iter().map(|&t| ms(t - impact)).collect::<Vec<_>>());
        if self.window.is_some() {
            let car = &built.fleet[0];
            self.metadata["node_count"] = json!(car.nodes.len());
            self.metadata["beams"] = json!(car.beams.iter().map(|b| [b.a, b.b]).collect::<Vec<_>>());
            self.metadata["beam_is_length"] =
                json!(car.beams.iter().map(|b| cr::metrics::beams::is_length(b.kind)).collect::<Vec<_>>());
            self.metadata["wheel_axles"] =
                json!(car.drive.iter().flat_map(|d| &d.config.wheels).map(|w| [w.node1, w.node2]).collect::<Vec<_>>());
            self.metadata["skin"] = json!(car.triangles.iter().map(|t| t.nodes).collect::<Vec<_>>());
            self.metadata["beam_broken_ms"] = json!(self.broken_ms);
            self.metadata["wheel_spin_rad_s"] = json!(self.frames.iter().map(|f| &f.spin).collect::<Vec<_>>());
        }
        Ok(())
    }

    /// Describe the actual solver records in index order. A non-finite threshold
    /// serializes as null. Support travel limits and group cuts are separate.
    pub(super) fn members(&mut self, built: &cr::Built, desc: &engine_softbody::desc::SoftVehicleDesc) {
        if self.window.is_none() {
            return;
        }
        let car = &built.fleet[0];
        let nodes: Vec<_> = car.nodes.iter().enumerate().map(|(i, n)| {
            let spec = desc.nodes.get(i);
            let group = spec.and_then(|x| x.self_group.checked_sub(1))
                .and_then(|g| desc.node_groups.get(g as usize));
            json!({"name": spec.map(|x| &x.name), "group": group, "kg": n.mass,
                   "collision": !n.has(engine_softbody::explicit_beams::NODE_NO_GROUND)})
        }).collect();
        let beams: Vec<_> = car.beams.iter().map(|b| {
            json!({"ends": [b.a, b.b], "kind": format!("{:?}", b.kind), "rest_m": b.rest0,
                "spring_n_m": b.k, "damping_ns_m": b.c, "compression_n": b.tc,
                "tension_n": b.tt, "strength_n": b.strength, "group": b.group})
        }).collect();
        self.members = json!({"nodes": nodes, "beams": beams});
    }

    pub(super) fn write_physics(&self, out: &Path) -> Result<(), String> {
        if self.frames.is_empty() {
            return Ok(());
        }
        let nodes: Vec<u8> =
            self.frames.iter().flat_map(|f| &f.pos).flat_map(|v| v.to_array()).flat_map(f32::to_le_bytes).collect();
        let flags: Vec<u8> = self.frames.iter().flat_map(|f| f.flags.iter().copied()).collect();
        let rest: Vec<u8> = self.frames.iter().flat_map(|f| &f.beams).flat_map(|b| b.rest.to_le_bytes()).collect();
        let members = serde_json::to_vec(&self.members).map_err(|e| e.to_string())?;
        for (file, data) in [("nodes.bin", nodes), ("beam_flags.bin", flags), ("beam_rest.bin", rest), ("members.json", members)] {
            std::fs::write(out.join(file), data).map_err(|e| format!("{file}: {e}"))?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(s: &str) -> Vec<String> {
        s.split_whitespace().map(String::from).collect()
    }

    #[test]
    fn shattered_glass_does_not_reappear_when_a_beam_yields_back() {
        let pane = |kind| skin::DamageUnit { kind, strain: 0.02, beams: vec![0], ..Default::default() };
        let visual = skin::ShowcaseVisual {
            beam_rest0: vec![1.0],
            units: vec![pane(skin::unit_kind::TEMPERED), pane(skin::unit_kind::LAMINATED)],
            ..Default::default()
        };
        let displaced = [skin::BeamState { rest: 1.028, broken: false }];
        let relaxed = [skin::BeamState { rest: 1.005, broken: false }];
        let mut first = vec![None, None];
        assert!(film_units(&visual, &relaxed, &first).iter().all(|s| !s.broken));
        for (i, state) in film_units(&visual, &displaced, &first).iter().enumerate() {
            if state.broken {
                first[i] = Some((0.156, "test trigger".into()));
            }
        }
        assert!(skin::unit_states(&visual, &relaxed).iter().all(|s| !s.broken));
        let held = film_units(&visual, &relaxed, &first);
        assert!(held.iter().all(|s| s.broken && s.strain < 0.02));
        assert!(skin::shatters(visual.units[0].kind, skin::mat::GLASS));
        assert!(!skin::shatters(visual.units[1].kind, skin::mat::GLASS));
    }

    #[test]
    fn every_recorded_sample_including_impact_and_endpoints() {
        let mut w = Window::parse(&args("--every-ms 4 --start-ms -100 --end-ms 300")).unwrap().unwrap();
        let times: Vec<_> =
            (0..=101).map(|k| ms(k as f32 * cr::DT * cr::SAMPLE_STEPS as f32 - 0.1)).filter(|&t| w.take(t)).collect();
        assert_eq!(times.len(), 101);
        assert_eq!((times[0], times[25], times[100]), (-100., 0., 300.));
    }

    #[test]
    fn smaller_window_takes_only_its_own_samples() {
        let mut w = Window::parse(&args("--every-ms 8 --start-ms 0 --end-ms 16")).unwrap().unwrap();
        let times: Vec<_> = (-4..=20).step_by(4).filter(|&k| w.take(f64::from(k))).collect();
        assert_eq!(times, [0, 8, 16]);
    }

    #[test]
    fn invalid_capture_options_fail_loudly() {
        for text in [
            "--every-ms",
            "--every-ms 0",
            "--every-ms -8",
            "--every-ms 6",
            "--every-ms 4 --end-ms -30",
            "--every-ms 4 --start-ms NaN",
        ] {
            assert!(Window::parse(&args(text)).is_err(), "{text}");
        }
    }
}
