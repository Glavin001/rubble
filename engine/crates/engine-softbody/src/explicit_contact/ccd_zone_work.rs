//! Optional per-step trace of rigid projection. Keep absolute velocities
//! so a reader can recompute each increment without the solver's meter.
use glam::Vec3;

#[derive(Clone, Debug)]
pub struct ZoneMember {
    pub body: usize,
    pub node: u32,
    pub mass: f32,
    /// Incoming, after the force kick, entering this projection, leaving it.
    pub velocities: [Vec3; 4],
}

#[derive(Clone, Debug)]
pub struct ZoneWork {
    pub round: u32,
    pub members: Vec<ZoneMember>,
}

impl ZoneWork {
    // g(out) - g(in) = m/2 (out-in) · (out+in+incoming-free).
    // With a previous contact in the same drift, in differs from free.
    pub fn increment(&self) -> f64 {
        self.members
            .iter()
            .map(|m| {
                let [pre, free, before, after] = m.velocities.map(|v| v.as_dvec3());
                0.5 * f64::from(m.mass) * (after - before).dot(after + before + pre - free)
            })
            .sum()
    }
}

pub(super) struct Trace<'a> {
    pub pre: &'a [Vec<Vec3>],
    pub free: &'a [Vec<Vec3>],
    pub output: &'a mut Vec<ZoneWork>,
}

impl Trace<'_> {
    pub fn record(
        &mut self,
        round: u32,
        nodes: &[(usize, u32)],
        mass: &[Vec<f32>],
        before: &[Vec3],
        post: &[Vec<Vec3>],
    ) {
        let members = nodes
            .iter()
            .zip(before)
            .map(|(&(body, node), &v)| {
                let i = node as usize;
                ZoneMember {
                    body,
                    node,
                    mass: mass[body][i],
                    velocities: [self.pre[body][i], self.free[body][i], v, post[body][i]],
                }
            })
            .collect();
        self.output.push(ZoneWork { round, members });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn repeated_projection_counts_only_incremental_work() {
        // One 2 kg mass with incoming 1 m/s and free speed 5 m/s.
        // Its first contact takes it to 3 m/s. The second takes it to
        // rest. Total centred work is -5 J, kinetic change is -25 J.
        let mut output = vec![];
        let mut trace = Trace {
            pre: &[vec![Vec3::X]],
            free: &[vec![5. * Vec3::X]],
            output: &mut output,
        };
        for (round, (u, v)) in [(5., 3.), (3., 0.)].into_iter().enumerate() {
            trace.record(
                round as u32,
                &[(0, 0)],
                &[vec![2.]],
                &[u * Vec3::X],
                &[vec![v * Vec3::X]],
            );
        }
        assert_eq!(output[0].increment(), -8.);
        assert_eq!(output[1].increment(), 3.);
        assert_eq!(output.iter().map(ZoneWork::increment).sum::<f64>(), -5.);
    }
}
