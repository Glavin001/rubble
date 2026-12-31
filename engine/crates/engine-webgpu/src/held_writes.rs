//! A scene's body and collider records on their way to the GPU: held by the host and sent in
//! one write per run of consecutive rows, before anything else uses the queue.
//!
//! Native wgpu makes a buffer of its own for every `write_buffer` and keeps them all until the
//! next submission has ended. A ship built chunk by chunk wrote its rows in 158,000 of them:
//! gigabytes of host memory, and on Metal a first submission that never ended (measured on
//! GitHub's virtual Macs; Chrome packs its writes and ran the same scene). What the GPU ends up
//! with is the same, byte for byte, as if each row had been written at once.

use bytemuck::Pod;
use engine_schema::{BodyState, Collider};
use std::sync::Mutex;

/// The simulation's queue. Every use of it (it derefs to wgpu's) sends the held rows first, so
/// writes and submissions keep the order the host made them in.
pub(crate) struct SceneQueue {
    queue: wgpu::Queue,
    /// The body records, current then previous (`max_bodies` rows further).
    bodies: wgpu::Buffer,
    max_bodies: u32,
    colliders: wgpu::Buffer,
    held: Mutex<Held>,
}

#[derive(Default)]
struct Held {
    bodies: Vec<(u32, BodyState)>,
    colliders: Vec<(u32, Collider)>,
    /// Writes sent so far.
    writes: u64,
}

impl SceneQueue {
    pub(crate) fn new(queue: wgpu::Queue, bodies: &wgpu::Buffer, max_bodies: u32, colliders: &wgpu::Buffer) -> Self {
        Self { queue, bodies: bodies.clone(), max_bodies, colliders: colliders.clone(), held: Mutex::default() }
    }

    /// Rows `first..` of the body records, current and previous alike.
    pub(crate) fn hold_bodies(&self, first: u32, rows: &[BodyState]) {
        self.held.lock().unwrap().bodies.extend((first..).zip(rows.iter().copied()));
    }

    /// Rows `first..` of the collider records.
    pub(crate) fn hold_colliders(&self, first: u32, rows: &[Collider]) {
        self.held.lock().unwrap().colliders.extend((first..).zip(rows.iter().copied()));
    }

    /// The held rows sent. For a caller about to use its own clone of the queue.
    pub(crate) fn send(&self) {
        let held = &mut *self.held.lock().unwrap();
        runs(&mut held.bodies, |first, rows| {
            for region in [0, self.max_bodies] {
                held.writes += 1;
                self.queue.write_buffer(&self.bodies, byte::<BodyState>(region + first), bytemuck::cast_slice(rows));
            }
        });
        runs(&mut held.colliders, |first, rows| {
            held.writes += 1;
            self.queue.write_buffer(&self.colliders, byte::<Collider>(first), bytemuck::cast_slice(rows));
        });
    }
}

impl SceneQueue {
    pub(crate) fn writes(&self) -> u64 {
        self.held.lock().unwrap().writes
    }
}

impl std::ops::Deref for SceneQueue {
    type Target = wgpu::Queue;

    fn deref(&self) -> &wgpu::Queue {
        self.send();
        &self.queue
    }
}

fn byte<T>(row: u32) -> u64 {
    u64::from(row) * std::mem::size_of::<T>() as u64
}

/// Empties `rows` into `put(first, consecutive rows)`; of a row held twice, the later one.
fn runs<T: Pod>(rows: &mut Vec<(u32, T)>, mut put: impl FnMut(u32, &[T])) {
    rows.sort_by_key(|r| r.0); // (Stable: a row's writes stay in order.)
    let (mut first, mut run) = (0, Vec::<T>::new());
    for (at, row) in rows.drain(..) {
        let end = first + run.len() as u32;
        if !run.is_empty() && at + 1 == end {
            *run.last_mut().expect("a run") = row;
            continue;
        }
        if at != end || run.is_empty() {
            if !run.is_empty() {
                put(first, &run);
            }
            run.clear();
            first = at;
        }
        run.push(row);
    }
    if !run.is_empty() {
        put(first, &run);
    }
}

#[cfg(test)]
mod tests {
    use super::runs;

    #[test]
    fn rows_go_in_runs_and_the_last_write_of_a_row_stays() {
        let mut rows = vec![(4u32, 40u32), (0, 1), (5, 50), (1, 11), (4, 41), (9, 90), (0, 2), (0, 3)];
        let mut sent = Vec::new();
        runs(&mut rows, |first, run| sent.push((first, run.to_vec())));
        assert_eq!(sent, [(0, vec![3, 11]), (4, vec![41, 50]), (9, vec![90])]);
        assert!(rows.is_empty());
        runs(&mut rows, |_, _| panic!("nothing is held"));
    }
}
