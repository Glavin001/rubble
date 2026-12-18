//! Breakable paths for the CPU's direct wheel motors. A hub has a single
//! torque path, possibly sharing a shaft segment with another hub. This
//! models availability, without torque redistribution or shaft torsion.
use super::{Drive, ExplicitBeams};

impl Drive {
    pub(super) fn transmits(&self, hub: usize, vehicle: &ExplicitBeams) -> bool {
        self.config.wheels[hub].driven
            && self.shafts.as_ref().is_none_or(|paths| {
                !paths[hub].is_empty() && paths[hub].iter().all(|&i| !vehicle.beams[i].broken)
            })
    }

    /// GPU plans cannot represent these paths yet.
    pub fn has_drive_paths(&self) -> bool {
        self.shafts.is_some()
    }
}

impl ExplicitBeams {
    /// Bind all driven wheels to physical shafts on the finished CPU rig.
    /// Each entry gives a wheel index and the ordered beam indices from
    /// the source node to that wheel's hub. Unrelated suspension links
    /// never transmit torque. A break interrupts drive and slip feedback
    /// starting at the next wheel solve. Hub brakes still work.
    ///
    /// Call after building the wheel and beam arrays, before stepping.
    /// Beam and wheel indices must remain stable. Unbound rigs keep their
    /// existing direct motors. Bindings are CPU-only, not exported to GPU.
    pub fn bind_drive_paths(
        &mut self,
        source: u32,
        paths: &[(usize, &[usize])],
    ) -> Result<(), String> {
        let drive = self.drive.as_mut().ok_or("no raycast drive")?;
        let wheels = &drive.config.wheels;
        let mut by_wheel = vec![Vec::new(); wheels.len()];
        if paths.is_empty() || source as usize >= self.nodes.len() {
            return Err("expected a source node and at least one drive path".into());
        }
        for &(hub, path) in paths {
            let wheel = wheels.get(hub).ok_or("unknown drive wheel")?;
            if !wheel.driven || !by_wheel[hub].is_empty() || path.is_empty() {
                return Err(format!(
                    "expected one path per driven wheel, got invalid wheel {hub}"
                ));
            }
            let mut nodes = vec![source];
            let mut current = source;
            for &index in path {
                let beam = self.beams.get(index).ok_or("unknown shaft beam")?;
                if beam.broken || !beam.k.is_finite() || beam.k <= 0. {
                    return Err(format!("shaft beam {index} cannot transmit at spawn"));
                }
                let next = if beam.a == current {
                    beam.b
                } else if beam.b == current {
                    beam.a
                } else {
                    return Err(format!("shaft beam {index} disconnected from {current}"));
                };
                if nodes.contains(&next) || next as usize >= self.nodes.len() {
                    return Err(format!("invalid shaft node {next}"));
                }
                current = next;
                nodes.push(next);
            }
            if current != wheel.node1 && current != wheel.node2 {
                return Err(format!("path misses wheel {hub}"));
            }
            by_wheel[hub].extend_from_slice(path);
        }
        if wheels
            .iter()
            .zip(&by_wheel)
            .any(|(w, p)| w.driven && p.is_empty())
        {
            return Err("missing driven wheel path".into());
        }
        drive.shafts = Some(by_wheel);
        Ok(())
    }
}
