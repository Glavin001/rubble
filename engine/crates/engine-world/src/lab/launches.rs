//! A scene pack's launches in the lab (the stress models): each a free island (a car, a
//! bus, an aircraft) set moving by [`World::destructible_launch_island`], asked for by
//! [`LabAction::Launch`](super::LabAction::Launch) and released at its delay after the
//! action's step. A child of `lab.rs`, so that file stays within its size allowance.

use crate::*;
use stress_ref::launch::Launch;

/// A pack's launches and those asked for, in release order (the step each is released at,
/// and which launch).
#[derive(Clone, Debug, Default)]
pub(super) struct Launches {
    list: Vec<Launch>,
    armed: Vec<(u64, usize)>,
}

impl Launches {
    /// A scene pack's launches (none for a pack without them).
    pub(super) fn of_pack(bytes: &[u8]) -> anyhow::Result<Self> {
        let json: serde_json::Value = serde_json::from_slice(bytes)?;
        let list = stress_ref::launch::launches_of(&json).map_err(|e| anyhow::anyhow!("{e}"))?;
        Ok(Self { list, armed: Vec::new() })
    }

    /// The same launches, none asked for.
    pub(super) fn fresh(&self) -> Self {
        Self { list: self.list.clone(), armed: Vec::new() }
    }

    /// The launches by name, in order.
    pub(super) fn names(&self) -> Vec<String> {
        self.list.iter().map(|l| l.name.clone()).collect()
    }

    /// Ask for launch `name` (`""`: every launch), each released its delay after step
    /// `base` at `physics_hz`. A name the scene has none of is an error.
    pub(super) fn arm(&mut self, name: &str, base: u64, physics_hz: f64) -> anyhow::Result<()> {
        let picked: Vec<usize> = (0..self.list.len())
            .filter(|&k| name.is_empty() || self.list[k].name == name)
            .collect();
        anyhow::ensure!(!picked.is_empty(), "no launch {name:?} (the scene has {:?})", self.names());
        for k in picked {
            let at = base + (self.list[k].delay * physics_hz).round() as u64;
            self.armed.push((at, k));
        }
        self.armed.sort();
        Ok(())
    }

    /// Launches asked for and not yet released.
    pub(super) fn armed(&self) -> usize {
        self.armed.len()
    }

    /// Forget the launches asked for.
    pub(super) fn disarm(&mut self) {
        self.armed.clear();
    }

    /// Release every launch due at step `now` in every copy in `destructibles`.
    pub(super) fn release_due(
        &mut self,
        world: &mut World,
        now: u64,
        destructibles: &[DestructibleId],
    ) -> anyhow::Result<()> {
        let n = self.armed.iter().take_while(|a| a.0 <= now).count();
        let due: Vec<usize> = self.armed.drain(..n).map(|a| a.1).collect();
        for k in due {
            self.release(world, k, destructibles)?;
        }
        Ok(())
    }

    /// Set launch `k` moving in every copy: its island's chunks, velocity and spin turned
    /// from the stress frame (Z up) into the world's (the asset frame is the stress frame
    /// turned Y up; the copies are not rotated), its strike spheres as built.
    fn release(&self, world: &mut World, k: usize, destructibles: &[DestructibleId]) -> anyhow::Result<()> {
        let l = &self.list[k];
        let y_up = |v: [f64; 3]| [v[0], v[2], -v[1]];
        let chunks: Vec<u32> = l.chunks.iter().map(|&c| c as u32).collect();
        let strikes: Vec<IslandStrike> = l
            .strikes
            .iter()
            .map(|s| IslandStrike {
                centre: s.centre,
                radius: s.radius,
            })
            .collect();
        for &d in destructibles {
            world
                .destructible_launch_island(d, &chunks, y_up(l.velocity), y_up(l.angular_velocity), &strikes)
                .map_err(|e| anyhow::anyhow!("launch {}: {e}", l.name))?;
        }
        Ok(())
    }
}
