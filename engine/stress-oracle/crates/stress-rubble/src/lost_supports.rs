//! The lost-support group (`stress_bench --set lost_supports`): the scenes whose chunks or
//! supports are removed by scheduled events, and the house under its roof load struck by a
//! sphere, each at its own duration; and their outcome, the same function on both sides
//! (the reference's chunks and the fracture world's): when the first bond broke, which chunks
//! fell and when. stress-ref and serde_json only (engine/tools/modal/cpu_run.py compiles it
//! into `stress_bench_oracle`).

use stress_ref::scene::Scene;

use crate::scenes::realtime as configure;

/// A chunk has fallen once its centre is this far below where it started (m).
pub const FALL: f64 = 0.1;
/// The record's time series: one sample per this many seconds.
pub const SERIES_DT: f64 = 0.01;

/// The scenes, each in the real-time configuration at its own duration (events and loads as
/// the reference has them).
pub fn lost_supports() -> Vec<(&'static str, Scene)> {
    let named = |n: &str| stress_ref::builders::catalog().into_iter().chain(stress_ref::showcases::catalog()).find(|s| s.name == n).unwrap_or_else(|| panic!("no scene {n}"));
    let mut out = Vec::new();
    for n in ["b4_support_loss_sudden", "b4_support_loss_gradual", "b8_frame_sudden", "b8_frame_gradual", "s_arch_keystone_removed", "s_supports_one_by_one", "s_house_settlement"] {
        let s = named(n);
        let d = s.sim.duration;
        let mut s = configure(s, d);
        s.name = n.into();
        out.push((n, s));
    }
    // The house's roof load under a strike: `s_house_car`'s car as the impacts set gives its
    // box rams (a sphere of its mass and smallest half extent, started as the
    // shots set starts its balls: `aimed_ball`), on both sides.
    let mut s = named("s_house_car");
    let car = s.impactors.remove(0);
    let radius = match car.shape {
        stress_ref::scene::ImpactorShape::Box { half_extents } => half_extents.iter().copied().fold(f64::INFINITY, f64::min),
        stress_ref::scene::ImpactorShape::Sphere { radius } => radius,
    };
    let mut ball = crate::scenes::aimed_ball(&s, radius, car.mass, car.position, car.velocity);
    ball.material = car.material.clone();
    s.impactors.push(ball);
    let d = s.sim.duration;
    let mut s = configure(s, d);
    s.name = "house_car_ball".into();
    out.push(("house_car_ball", s));
    out
}

/// The time of the scene's first scheduled event (None without one).
pub fn first_event(scene: &Scene) -> Option<f64> {
    use stress_ref::scene::EventDesc;
    scene.events.iter().map(|e| match e {
        EventDesc::RemoveChunks { time, .. } | EventDesc::RemoveSupports { time, .. } => *time,
    }).reduce(f64::min)
}

/// The outcome's record, sampled after every frame. Chunks are numbered structure by
/// structure in scene order (the fracture world's own numbering).
pub struct Sampler {
    start: Vec<f64>,
    mass: Vec<f64>,
    first_break: Option<f64>,
    fallen_at: Vec<Option<f64>>,
    removed: Vec<bool>,
    broken: f64,
    series: Vec<[f64; 3]>,
    next: f64,
}

impl Sampler {
    /// Each chunk's starting height (the stress frame's z) and mass.
    pub fn new(start: Vec<f64>, mass: Vec<f64>) -> Sampler {
        let n = start.len();
        Sampler { start, mass, first_break: None, fallen_at: vec![None; n], removed: vec![false; n], broken: 0.0, series: Vec::new(), next: 0.0 }
    }

    /// After the frame that ends at `t`: the bonds broken so far by the physics (not by a
    /// removal), and each chunk's height (`None`: removed).
    pub fn sample(&mut self, t: f64, broken: f64, z: &[Option<f64>]) {
        if broken > 0.0 && self.first_break.is_none() {
            self.first_break = Some(t);
        }
        self.broken = broken;
        for (k, h) in z.iter().enumerate() {
            match h {
                None => self.removed[k] = true,
                Some(h) => {
                    let fell = self.start[k] - h >= FALL;
                    if fell && self.fallen_at[k].is_none() {
                        self.fallen_at[k] = Some(t);
                    } else if !fell {
                        self.fallen_at[k] = None;
                    }
                }
            }
        }
        if t + 1e-9 >= self.next {
            let fallen = self.fallen_at.iter().filter(|f| f.is_some()).count();
            self.series.push([(t * 1e4).round() / 1e4, broken, fallen as f64]);
            self.next += SERIES_DT;
        }
    }

    /// The record: the first event's time, the first break's, the fall's onset (the first
    /// chunk to drop [`FALL`]) and its half (half the chunks fallen at the end dropped), the
    /// fallen chunks and their share of the kept mass, the removed chunks' count and mass.
    pub fn finish(&self, scene: &Scene) -> serde_json::Value {
        let fallen: Vec<usize> = (0..self.start.len()).filter(|&k| !self.removed[k] && self.fallen_at[k].is_some()).collect();
        let mut times: Vec<f64> = fallen.iter().filter_map(|&k| self.fallen_at[k]).collect();
        times.sort_by(f64::total_cmp);
        let kept: f64 = (0..self.mass.len()).filter(|&k| !self.removed[k]).map(|k| self.mass[k]).sum();
        let fallen_mass: f64 = fallen.iter().map(|&k| self.mass[k]).fold(0.0, |a, m| a + m);
        let removed_mass: f64 = (0..self.mass.len()).filter(|&k| self.removed[k]).map(|k| self.mass[k]).fold(0.0, |a, m| a + m);
        serde_json::json!({
            "fall_m": FALL,
            "event_s": first_event(scene),
            "first_break_s": self.first_break,
            "fall_onset_s": times.first(),
            "fall_half_s": (!times.is_empty()).then(|| times[(times.len() - 1) / 2]),
            "fallen": fallen,
            "fallen_mass_fraction": if kept > 0.0 { fallen_mass / kept } else { 0.0 },
            "removed": self.removed.iter().filter(|&&r| r).count(),
            "removed_mass": removed_mass,
            "broken": self.broken,
            "series": self.series,
        })
    }
}

/// The reference's chunks for the [`Sampler`]: each chunk's height (`None` when removed)
/// and mass, structure by structure.
pub fn reference_chunks(w: &stress_ref::world::World) -> (Vec<Option<f64>>, Vec<f64>) {
    let m = &w.solver;
    let mut z = Vec::new();
    let mut mass = Vec::new();
    for s in 0..m.structures.len() {
        for c in 0..m.structures[s].chunks.len() {
            z.push((!m.chunks[s][c].removed).then(|| m.chunk_position(s, c).z));
            mass.push(m.structures[s].chunks[c].mass);
        }
    }
    (z, mass)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The sampler on a hand-made history: the first break, the onset and the half of the
    /// fall, a chunk that dropped and came back not counted, a removed chunk out of the kept
    /// mass.
    #[test]
    fn the_record_of_a_hand_made_history() {
        let scene = stress_ref::builders::catalog().into_iter().find(|s| s.name == "b8_frame_sudden").unwrap();
        let mut s = Sampler::new(vec![1.0; 4], vec![1.0, 2.0, 3.0, 4.0]);
        s.sample(0.01, 0.0, &[Some(1.0), Some(1.0), Some(1.0), Some(1.0)]);
        s.sample(0.02, 3.0, &[Some(0.95), Some(0.85), Some(1.0), None]);
        s.sample(0.03, 5.0, &[Some(0.85), Some(0.8), Some(0.95), None]);
        s.sample(0.04, 5.0, &[Some(0.8), Some(0.7), Some(0.99), None]);
        let r = s.finish(&scene);
        assert_eq!(r["first_break_s"], 0.02);
        assert_eq!(r["fall_onset_s"], 0.02);
        assert_eq!(r["fall_half_s"], 0.02);
        assert_eq!(r["fallen"], serde_json::json!([0, 1]));
        assert_eq!(r["removed"], 1);
        assert_eq!(r["removed_mass"], 4.0);
        assert!((r["fallen_mass_fraction"].as_f64().unwrap() - 0.5).abs() < 1e-12);
        assert_eq!(r["event_s"], 0.05);
        assert_eq!(r["series"].as_array().unwrap().len(), 4);
    }
}
