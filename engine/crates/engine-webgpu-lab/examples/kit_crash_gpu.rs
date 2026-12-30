//! Run the kit flexbody recorder on the native wgpu explicit solver.
//! Pass the same arguments as fe_bind_check. --bit-exact uses strict floats.
//! A second, independent CPU run observes the same fleet with the same contact mode.
//! Its samples never feed the GPU or the recorded drawing.
#[allow(dead_code)]
#[path = "../../engine-softbody-lab/examples/fe_bind_check.rs"]
mod recorder;

use engine_softbody::crash_reference::{self as cr, BeamState, Contact, CpuRunner, Runner, Sample};
use engine_softbody::explicit_drive::Drive;
use engine_webgpu::{default_device, ExplicitBeamsGpu};
use serde_json::json;

struct Gpu {
    solver: ExplicitBeamsGpu,
    drives: Vec<Option<Drive>>,
    control: CpuRunner,
    elapsed: u32,
}

fn backend(built: &cr::Built) -> Result<(Box<dyn Runner>, serde_json::Value), String> {
    if !matches!(built.contact, Contact::Edge | Contact::Continuous) || built.fleet.len() != 1 {
        return Err("Use one car with edge or continuous contact.".into());
    }
    let exact = std::env::args().any(|s| s == "--bit-exact");
    let (info, device, queue) = default_device().map_err(|e| e.to_string())?;
    if matches!(info.device_type, wgpu::DeviceType::Cpu) {
        return Err("A hardware GPU is required".into());
    }
    eprintln!("GPU {} {:?} bit_exact={exact}", info.name, info.backend);
    let mut solver =
        ExplicitBeamsGpu::with_settings(&device, &queue, &built.fleet, None, None, exact);
    solver.set_vehicle_contact(true);
    if built.contact == Contact::Continuous {
        solver.set_continuous(true)?;
        solver.set_group_split(true);
        solver.set_self_split(false);
        solver.set_wide(false);
    } else if !solver.set_wide(true) || !solver.is_wide() {
        return Err("wide GPU passes unavailable".into());
    }
    let metadata = json!({
        "executor": "wgpu", "adapter": info.name, "backend": format!("{:?}", info.backend),
        "bit_exact": solver.bit_exact(), "wide": solver.is_wide(),
    });
    let drives = built
        .fleet
        .iter()
        .map(|v| v.drive.as_deref().cloned())
        .collect();
    Ok((
        Box::new(Gpu {
            solver,
            drives,
            control: CpuRunner::new(built),
            elapsed: 0,
        }),
        metadata,
    ))
}

impl Runner for Gpu {
    fn frame(&mut self, steps: u32) -> Result<(), String> {
        self.solver.frame(steps);
        self.control.frame(steps)?;
        self.solver.wait();
        self.elapsed += steps;
        self.solver.kernel_status()?;
        let (on, [asked, scheduled]) = self.solver.continuous_schedule();
        if on && (asked != u64::from(self.elapsed) || scheduled != asked) {
            return Err(format!("continuous contact scheduled {scheduled} of {asked} requested substeps at step {}", self.elapsed));
        }
        Ok(())
    }

    fn sample(&mut self) -> Result<Sample, String> {
        let sample = Sample {
            t: 0.,
            pos: self.solver.positions(),
            vel: self.solver.velocities(),
            beams: self
                .solver
                .beams()
                .into_iter()
                .map(|bs| {
                    bs.into_iter()
                        .map(|b| BeamState {
                            rest: b.rest,
                            broken: b.broken,
                        })
                        .collect()
                })
                .collect(),
            wheel_spin: self
                .solver
                .drive_states(&self.drives)
                .into_iter()
                .map(|d| {
                    d.iter()
                        .flat_map(|d| d.wheels.iter().map(|w| w.omega))
                        .collect()
                })
                .collect(),
        };
        let cpu = self.control.sample()?;
        if sample.pos[0].len() != cpu.pos[0].len()
            || sample.vel[0].len() != cpu.vel[0].len()
            || sample.beams[0].len() != cpu.beams[0].len()
            || sample.wheel_spin[0].len() != cpu.wheel_spin[0].len()
        {
            return Err("GPU readback length mismatch".into());
        }
        let mut peak = 0.0_f32;
        let mut sum = 0.0_f64;
        let mut changed = 0;
        for (a, b) in sample.pos[0].iter().zip(&cpu.pos[0]) {
            let d = a.distance(*b) * 1000.;
            if !d.is_finite() {
                return Err("non-finite displacement".into());
            }
            peak = peak.max(d);
            sum += f64::from(d).powi(2);
            changed +=
                usize::from(a.to_array().map(f32::to_bits) != b.to_array().map(f32::to_bits));
        }
        let velocities = sample.vel[0]
            .iter()
            .zip(&cpu.vel[0])
            .filter(|(a, b)| a.to_array().map(f32::to_bits) != b.to_array().map(f32::to_bits))
            .count();
        let rest = sample.beams[0]
            .iter()
            .zip(&cpu.beams[0])
            .filter(|(a, b)| a.rest.to_bits() != b.rest.to_bits())
            .count();
        let breaks = sample.beams[0]
            .iter()
            .zip(&cpu.beams[0])
            .filter(|(a, b)| a.broken != b.broken)
            .count();
        let spin = sample.wheel_spin[0]
            .iter()
            .zip(&cpu.wheel_spin[0])
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        println!(
            "CONTROL {}",
            json!({"step":self.elapsed, "peak_mm":peak, "rms_mm": (sum/cpu.pos[0].len() as f64).sqrt(),
            "positions":changed,"velocities":velocities,"rest":rest,"break_flags":breaks,"wheel_spin":spin})
        );
        Ok(sample)
    }

    fn continuous_engaged(&mut self) -> Option<bool> {
        Some(self.solver.continuous_schedule().1[1] > 0)
    }
}

fn main() -> Result<(), String> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    recorder::check_with(&args, backend).map(|_| ())
}
