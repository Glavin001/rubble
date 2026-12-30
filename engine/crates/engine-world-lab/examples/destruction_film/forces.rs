//! The force view: what every joint carries, step by step, drawn as lines from piece to piece,
//! and how far the solver is from balance. With `--since STEP`, only what changed since then: a
//! building's own weight is there all the time, a ball that comes to lean on it is not.

use glam::DVec3;
use stress_rubble::render::{CameraPose, Overlay};
use stress_ref::math::Vec3;

use crate::draw::{Placed, SIZE};
use crate::take::Recorded;

const INK: [u8; 3] = [240, 240, 235];

pub struct Forces {
    /// Per joint its two pieces, counted over the take's parts.
    ends: Vec<[usize; 2]>,
    since: Option<usize>,
    /// The force drawn at full width (N), and the largest change of a load over its strength.
    full: f64,
    /// Per step the sum of what the joints carry (or its change) and what is left over, over the
    /// loads.
    curves: Vec<[f64; 2]>,
}

impl Forces {
    pub fn new(rec: &Recorded, ends: Vec<[usize; 2]>, since: Option<usize>, shown: std::ops::Range<usize>) -> anyhow::Result<Forces> {
        anyhow::ensure!(rec.joints == ends.len() && rec.joints > 0, "a take of its joints' forces (run --forces)");
        let mut f = Forces { ends, since, full: 1.0, curves: Vec::new() };
        for k in 0..rec.steps.len() {
            let mut sizes: Vec<f64> = f.carried(rec, k).iter().map(|c| c.length()).collect();
            f.curves.push([sizes.iter().sum(), rec.steps[k].balance[0] as f64 / rec.steps[k].balance[1].max(1e-9) as f64]);
            if shown.contains(&k) {
                sizes.sort_by(f64::total_cmp);
                f.full = f.full.max(sizes[(sizes.len() - 1) * 995 / 1000]);
            }
        }
        Ok(f)
    }

    /// What each joint carries in step `k`, or how much more than in step `since`.
    fn carried(&self, rec: &Recorded, k: usize) -> Vec<DVec3> {
        let v = |j: &[f32; 4]| DVec3::new(j[0] as f64, j[1] as f64, j[2] as f64);
        let now = rec.steps[k].joints.iter().map(v);
        match self.since {
            Some(s) if k >= s => now.zip(&rec.steps[s].joints).map(|(a, b)| a - v(b)).collect(),
            Some(_) => vec![DVec3::ZERO; rec.joints],
            None => now.collect(),
        }
    }

    pub fn draw(&self, o: &mut Overlay, rec: &Recorded, k: usize, poses: &[Placed], camera: &CameraPose) {
        let at = |p: DVec3| camera.project(Vec3::new(p.x, p.y, p.z), SIZE.0, SIZE.1);
        let mut lines: Vec<(f64, usize, DVec3)> = self.carried(rec, k).into_iter().enumerate().map(|(i, c)| (c.length() / self.full, i, c)).filter(|l| l.0 > 0.02).collect();
        lines.sort_by(|a, b| a.0.total_cmp(&b.0));
        for (size, i, c) in lines {
            let [a, b] = self.ends[i];
            if let (Some(a), Some(b)) = (poses[a].and_then(|p| at(p.0)), poses[b].and_then(|p| at(p.0))) {
                let color = if c.z > 0.6 * c.length() { [255, 140, 50] } else if c.z < -0.6 * c.length() { [120, 220, 255] } else { [255, 255, 255] };
                o.line((a.0, a.1), (b.0, b.1), 1.0 + 4.5 * size.min(1.3).sqrt(), color, (0.2 + 0.7 * size.min(1.0).sqrt()) as f32);
            }
        }
        o.rect(16, 16, 380, 78, [10, 12, 16], 0.55);
        o.text(26, 24, 2, INK, if self.since.is_some() { "What the ball adds" } else { "What each joint carries" });
        for (y, color, text) in [(50, [120, 220, 255], "pressed"), (64, [255, 140, 50], "pulled apart"), (78, [255, 255, 255], "sheared")] {
            o.line((26.0, y as f64), (66.0, y as f64), 5.0, color, 0.9);
            let text = if y == 50 { format!("{text}: {:.1} kN at this width", self.full * 1e-3) } else { text.into() };
            o.text(76, y - 4, 1, INK, &text);
        }
        // The curves: the forces, and what the solver has left over.
        let (w, _) = (o.width as i32, o.height as i32);
        let (x0, y0, gw, gh) = (w - 326, 16, 310, 120);
        o.rect(x0, y0, gw, gh, [10, 12, 16], 0.55);
        let first = self.since.unwrap_or(1);
        let last = self.curves.len() - 1;
        let top = self.curves[first..].iter().map(|c| c[0]).fold(1e-9, f64::max);
        let left = self.curves[first..].iter().map(|c| c[1]).fold(1e-9, f64::max);
        let px = |k: usize| x0 as f64 + 10.0 + (gw - 20) as f64 * (k - first) as f64 / (last - first).max(1) as f64;
        let py = |v: f64| (y0 + gh - 10) as f64 - (gh - 50) as f64 * v.min(1.0);
        for i in first + 1..=k.max(first) {
            for (c, most, color) in [(0, top, [120, 200, 255]), (1, left, [255, 210, 90])] {
                o.line((px(i - 1), py(self.curves[i - 1][c] / most)), (px(i), py(self.curves[i][c] / most)), 2.5, color, 1.0);
            }
        }
        o.text(x0 + 10, y0 + 8, 1, [120, 200, 255], &format!("forces in the joints, summed: {:.1} kN", self.curves[k][0] * 1e-3));
        o.text(x0 + 10, y0 + 22, 1, [255, 210, 90], &format!("still out of balance: {:.2}% of the load", self.curves[k][1] * 100.0));
    }
}
