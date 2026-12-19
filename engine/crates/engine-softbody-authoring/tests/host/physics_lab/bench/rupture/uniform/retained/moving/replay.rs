use super::*;
use serde_json::Value;
use std::path::PathBuf;

pub(super) struct Recording {
    dir: Option<PathBuf>,
    trials: Vec<Vec<Value>>,
    patches: Vec<TornPatch>,
}
impl Recording {
    pub(super) fn new() -> Self {
        Self {
            dir: std::env::var_os("RUBBLE_LAB_OUT").map(PathBuf::from),
            trials: Vec::new(),
            patches: Vec::new(),
        }
    }
    pub(super) fn start(&mut self, w: &ExplicitBeamsWorld) {
        if self.dir.is_some() {
            self.trials.push(vec![]);
            self.patches = (0..6)
                .map(|i| TornPatch::new(&w.vehicles[0], i).unwrap())
                .collect();
            self.sample(w, None);
        }
    }
    pub(super) fn sample(&mut self, w: &ExplicitBeamsWorld, hit: Option<&SectorStrike>) {
        let Some(frames) = self.trials.last_mut() else {
            return;
        };
        let s = &w.vehicles[0];
        let coord = |p: DVec3| p.to_array().map(|v| (v * 1e6).round() / 1000.);
        let mut sectors = vec![];
        let mut live = vec![];
        for (i, patch) in self.patches.iter_mut().enumerate() {
            patch.update(s).unwrap();
            if s.tri_torn(i) {
                sectors.extend(patch.triangles(s).unwrap().map(|t| t.map(coord)));
            } else {
                live.push(
                    s.triangles[i]
                        .nodes
                        .map(|j| coord(s.nodes[j as usize].pos.as_dvec3())),
                );
            }
        }
        let probe = w.vehicles[1]
            .nodes
            .iter()
            .map(|n| coord(n.pos.as_dvec3()))
            .collect::<Vec<_>>();
        let sheet = s
            .nodes
            .iter()
            .map(|n| coord(n.pos.as_dvec3()))
            .collect::<Vec<_>>();
        let broken = s.beams.iter().filter(|b| b.broken).count();
        frames.push(
            json!({"probe":probe,"sheet":sheet,"sectors":sectors,"live":live,"broken":broken,
        "work":total_contact_work(w),"vz":w.vehicles[1].nodes[0].vel.z,
        "impulse":hit.map(|h|h.impulse_ns),"toi":hit.map(|h|(w.steps as f64-1.+h.fraction)*0.5)}),
        );
    }
    pub(super) fn finish(self) {
        if let Some(dir) = self.dir {
            std::fs::create_dir_all(&dir).unwrap();
            let raw = serde_json::to_string(&self.trials).unwrap();
            std::fs::write(dir.join("moving.json"), &raw).unwrap();
            std::fs::write(
                dir.join("index.html"),
                include_str!("moving.html").replace("__DATA__", &raw),
            )
            .unwrap();
        }
    }
}
