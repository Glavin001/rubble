//! What a run did, step by step, and its file.

/// A step: per piece its body's pose (position, rotation x y z w; the World's frame) and its
/// load over its strength; per shot its pose and speed (0: not there yet; -1: it
/// stands still, a ramp).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Step {
    pub pieces: Vec<[f32; 8]>,
    pub body: Vec<u32>,
    pub shots: Vec<[f32; 8]>,
    pub broken: u32,
    pub strikes: u32,
    /// Per joint (every part's, in its scene's order) what it carries: along its two tangents
    /// and its normal (N), and its largest failure index (`JointForce`); then the solver's
    /// forces left over and the loads it balances, summed over the pieces (N).
    pub joints: Vec<[f32; 4]>,
    pub balance: [f32; 2],
}

pub struct Recorded {
    pub name: String,
    /// The platform and device the World ran on (the film may be drawn on another).
    pub device: String,
    /// Pieces of each part.
    pub chunks: Vec<u32>,
    pub shots: u32,
    /// Joints of all parts, when the take has their forces.
    pub joints: usize,
    pub steps: Vec<Step>,
}

impl Recorded {
    pub fn new(name: &str, device: String, chunks: Vec<u32>, shots: u32) -> Recorded {
        Recorded { name: name.into(), device, chunks, shots, joints: 0, steps: Vec::new() }
    }

    /// A line of JSON, then each step's records.
    pub fn save(&self, path: &str) -> anyhow::Result<()> {
        let counts: Vec<[u32; 2]> = self.steps.iter().map(|s| [s.broken, s.strikes]).collect();
        let mut out = serde_json::to_vec(&serde_json::json!({ "take": self.name, "device": self.device, "chunks": self.chunks, "shots": self.shots, "joints": self.joints, "steps": counts }))?;
        out.push(b'\n');
        for s in &self.steps {
            out.extend_from_slice(bytemuck::cast_slice(&s.pieces));
            out.extend_from_slice(bytemuck::cast_slice(&s.body));
            out.extend_from_slice(bytemuck::cast_slice(&s.shots));
            if self.joints > 0 {
                out.extend_from_slice(bytemuck::cast_slice(&s.joints));
                out.extend_from_slice(bytemuck::cast_slice(&s.balance));
            }
        }
        Ok(engine_gpu_wait::write_file(path, out)?)
    }

    pub fn load(path: &str) -> anyhow::Result<Recorded> {
        let all = std::fs::read(path)?;
        let end = all.iter().position(|&b| b == b'\n').ok_or_else(|| anyhow::anyhow!("{path}: no header"))?;
        let head: serde_json::Value = serde_json::from_slice(&all[..end])?;
        let chunks: Vec<u32> = serde_json::from_value(head["chunks"].clone())?;
        let shots = head["shots"].as_u64().unwrap_or(0) as u32;
        let counts: Vec<[u32; 2]> = serde_json::from_value(head["steps"].clone())?;
        let joints = head["joints"].as_u64().unwrap_or(0) as usize;
        let n = chunks.iter().sum::<u32>() as usize;
        let mut rest = &all[end + 1..];
        let mut next = |bytes: usize| -> anyhow::Result<Vec<u8>> {
            anyhow::ensure!(rest.len() >= bytes, "{path}: cut short");
            let (a, b) = rest.split_at(bytes);
            rest = b;
            Ok(a.to_vec())
        };
        let steps = counts
            .iter()
            .map(|c| {
                let pieces = bytemuck::pod_collect_to_vec(&next(32 * n)?);
                let body = bytemuck::pod_collect_to_vec(&next(4 * n)?);
                let shots = bytemuck::pod_collect_to_vec(&next(32 * shots as usize)?);
                let mut step = Step { pieces, body, shots, broken: c[0], strikes: c[1], ..Step::default() };
                if joints > 0 {
                    step.joints = bytemuck::pod_collect_to_vec(&next(16 * joints)?);
                    step.balance = bytemuck::pod_read_unaligned(&next(8)?);
                }
                Ok(step)
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        let text = |key: &str| head[key].as_str().unwrap_or_default().to_string();
        Ok(Recorded { name: text("take"), device: text("device"), chunks, shots, joints, steps })
    }
}
