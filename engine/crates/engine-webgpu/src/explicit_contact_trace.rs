//! Optional readback for one frame-locked paired recording. Preserve all launches
//! in order, splitting compute passes only to copy their inputs and outputs.
//! Disabled in ordinary play, benchmarks and profiles.
use super::{AltPipes, ExplicitBeamsGpu, GroupOp, Launch, Op, PARAM_STRIDE};
use engine_exec::explicit_plan::continuous::{SPLIT_CC_NODES, SPLIT_CC_PART_SHIFT, SPLIT_CC_REST};
use std::cell::Cell;

// Room for one 60 Hz World frame (33/34 substeps). Refuse overflow at readback.
const LIMIT: u32 = 34;

pub(super) struct Trace {
    staging: wgpu::Buffer,
    steps: Cell<u32>,
    nodes: u64,
    beams: u64,
    stride: u64,
    incidence: u64,
    car_lists: u64,
    group_bytes: u64,
    centred_dv: u64,
}

impl ExplicitBeamsGpu {
    /// Record two matching vehicles' continuous response only. Read once per
    /// frame and finish mapping before submitting the next one.
    pub fn enable_contact_trace(&mut self) -> Result<(), String> {
        let spans = &self.layout.spans;
        if spans.len() != 2
            || spans[0].nodes != spans[1].nodes
            || spans[0].beams != spans[1].beams
            || self.layout.group_spans[0].1 != self.layout.group_spans[1].1
            || !self.planner.continuous.on
            || self.timing.is_some()
            || self.marks.is_some()
        {
            return Err("continuous trace requires a matching car pair without profiling".into());
        }
        let nodes = u64::from(self.layout.total[0]) * 48;
        let beams = u64::from(self.layout.total[1]) * 32;
        // Include the material update and the two sides of ordinary pair
        // contact. The force accumulator has three i32 words per node.
        // incBase..gridBase holds two identical blocks, each beginning with
        // the beam incidences (two float4s per beam), then candidates and
        // contact points. Copy only the incidences, plus both group parities.
        let incidence = u64::from(self.layout.words[7]) * 16;
        let lists = u64::from(self.layout.words[9]) * 16 - incidence;
        if lists < beams || lists % 32 != 0 {
            return Err("unexpected paired incidence layout".into());
        }
        let group_bytes = u64::from(self.layout.total[4]) * 8;
        // explicit_plan W_CENTRED_DV. With identical vehicles a nonzero
        // offset means both have the correction enabled.
        let centred_dv = u64::from(self.layout.words[84]) * 16;
        let correction = if centred_dv == 0 {
            0
        } else {
            beams + nodes / 3
        };
        let stride = 3 * nodes + 3 * beams + 32 + nodes / 2 + group_bytes + correction;
        let size = stride * u64::from(LIMIT);
        if size > self.device.limits().max_buffer_size {
            return Err("continuous trace exceeds device buffer limit".into());
        }
        self.contact_trace = Some(Trace {
            staging: self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("continuous contact substeps"),
                size,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            steps: Cell::new(0),
            nodes,
            beams,
            stride,
            incidence,
            car_lists: lists / 2,
            group_bytes,
            centred_dv,
        });
        Ok(())
    }

    /// Packed per substep in fleet order: nodes before integration, before
    /// continuous response and after it, then beam states and both origins,
    /// updated beam states, force accumulators around ordinary pair contact,
    /// then each car's start-of-step incidence records and both group parities.
    /// Centred damping appends its incidence and node integration deltas.
    pub fn take_contact_trace(&self) -> Result<(wgpu::Buffer, u32), String> {
        let trace = self
            .contact_trace
            .as_ref()
            .ok_or("contact trace not enabled")?;
        let count = trace.steps.replace(0);
        if count == 0 || count > LIMIT {
            return Err(format!(
                "expected 1..={LIMIT} continuous steps, got {count}"
            ));
        }
        Ok((trace.staging.clone(), count))
    }
}

#[derive(PartialEq, Debug)]
enum Stage {
    Start,
    Respond,
    Material,
    Pair,
}

fn stage(op: Op, params: &[u8]) -> Option<Stage> {
    let copy = match op {
        Op::Group(GroupOp::Member(c) | GroupOp::Edge { copy: c, .. }) => c,
        _ => return None,
    };
    // Match explicit_plan::continuous::copies and explicit_beams_split_edges.
    let at = (u64::from(copy) * PARAM_STRIDE) as usize + 11 * 4;
    let flags = u32::from_le_bytes(params[at..at + 4].try_into().unwrap());
    match (op, flags & (SPLIT_CC_NODES | SPLIT_CC_REST)) {
        (Op::Group(GroupOp::Member(_)), SPLIT_CC_NODES) => Some(Stage::Start),
        (Op::Group(GroupOp::Edge { .. }), bits)
            if bits == SPLIT_CC_NODES | SPLIT_CC_REST && flags >> SPLIT_CC_PART_SHIFT & 15 == 0 =>
        {
            Some(Stage::Respond)
        }
        (Op::Group(GroupOp::Member(_)), SPLIT_CC_REST) => Some(Stage::Material),
        (Op::Group(GroupOp::Edge { .. }), 0) => Some(Stage::Pair),
        _ => None,
    }
}

impl Trace {
    pub(super) fn capture(
        &self,
        gpu: &ExplicitBeamsGpu,
        enc: &mut wgpu::CommandEncoder,
        params: &[u8],
        run: &[Launch],
        alt: Option<&AltPipes>,
    ) {
        let mut first = 0;
        let mut expected = Stage::Start;
        let dispatch = |enc: &mut wgpu::CommandEncoder, launches: &[Launch]| {
            if launches.is_empty() {
                return;
            }
            let mut pass = enc.begin_compute_pass(&Default::default());
            for launch in launches {
                gpu.launch(&mut pass, launch.op, alt);
            }
        };
        for (j, launch) in run.iter().enumerate() {
            let Some(step) = stage(launch.op, params) else {
                continue;
            };
            dispatch(enc, &run[first..j]);
            first = j;
            let index = self.steps.get();
            if index >= LIMIT || step != expected {
                self.steps.set(LIMIT + 1);
                continue;
            }
            let offset = u64::from(index) * self.stride;
            let copy = |enc: &mut wgpu::CommandEncoder, at: u64| {
                enc.copy_buffer_to_buffer(
                    &gpu.nodes,
                    0,
                    &self.staging,
                    offset + at * self.nodes,
                    self.nodes,
                );
            };
            let groups = offset + 3 * self.nodes + 3 * self.beams + 32 + self.nodes / 2;
            let copy_incidence = |enc: &mut wgpu::CommandEncoder, dst: u64| {
                if self.beams > 0 {
                    for i in 0..2 {
                        enc.copy_buffer_to_buffer(
                            &gpu.beams,
                            self.incidence + i * self.car_lists,
                            &self.staging,
                            dst + i * (self.beams / 2),
                            self.beams / 2,
                        );
                    }
                }
            };
            if step == Stage::Start {
                copy(enc, 0);
                // Before nodeUpdate consumes beamSum. No extra dispatches.
                copy_incidence(enc, groups - self.beams);
                if self.group_bytes > 0 {
                    enc.copy_buffer_to_buffer(
                        &gpu.bufs[engine_exec::explicit_plan::BIND_GROUPS as usize],
                        0,
                        &self.staging,
                        groups,
                        self.group_bytes,
                    );
                }
                expected = Stage::Respond;
            } else if step == Stage::Respond {
                copy(enc, 1);
                if self.centred_dv != 0 {
                    // The member's node phase replaced its force entries
                    // with the damping correction. Read before member rest.
                    let dst = groups + self.group_bytes;
                    copy_incidence(enc, dst);
                    enc.copy_buffer_to_buffer(
                        &gpu.beams,
                        self.centred_dv,
                        &self.staging,
                        dst + self.beams,
                        self.nodes / 3,
                    );
                }
                dispatch(enc, &run[j..=j]);
                first += 1;
                copy(enc, 2);
                let dst = offset + 3 * self.nodes;
                enc.copy_buffer_to_buffer(&gpu.beams, 0, &self.staging, dst, self.beams);
                enc.copy_buffer_to_buffer(&gpu.misc, 0, &self.staging, dst + self.beams, 32);
                expected = Stage::Material;
            } else {
                dispatch(enc, &run[j..=j]);
                first += 1;
                let end = offset + 3 * self.nodes + self.beams + 32;
                let acc = end + self.beams;
                let size = self.nodes / 4;
                if step == Stage::Material {
                    enc.copy_buffer_to_buffer(&gpu.beams, 0, &self.staging, end, self.beams);
                    enc.copy_buffer_to_buffer(gpu.acc_buffer(), 0, &self.staging, acc, size);
                    expected = Stage::Pair;
                } else {
                    enc.copy_buffer_to_buffer(gpu.acc_buffer(), 0, &self.staging, acc + size, size);
                    self.steps.set(index + 1);
                    expected = Stage::Start;
                }
            }
        }
        if expected != Stage::Start {
            self.steps.set(LIMIT + 1);
        }
        dispatch(enc, &run[first..]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn select_contact_and_material_boundaries() {
        let mut params = vec![0; 2 * PARAM_STRIDE as usize];
        let at = PARAM_STRIDE as usize + 44;
        let edge = Op::Group(GroupOp::Edge {
            copy: 1,
            wide: 0,
            vel: false,
        });
        let member = Op::Group(GroupOp::Member(1));
        assert_eq!(stage(edge, &params), Some(Stage::Pair));
        params[at..at + 4].copy_from_slice(&SPLIT_CC_REST.to_le_bytes());
        assert_eq!(stage(member, &params), Some(Stage::Material));
        params[at..at + 4].copy_from_slice(&SPLIT_CC_NODES.to_le_bytes());
        assert_eq!(stage(member, &params), Some(Stage::Start));
        for part in 0..=5 {
            let bits = SPLIT_CC_NODES | SPLIT_CC_REST | (part << SPLIT_CC_PART_SHIFT);
            params[at..at + 4].copy_from_slice(&bits.to_le_bytes());
            assert_eq!(stage(edge, &params), (part == 0).then_some(Stage::Respond));
            assert_eq!(stage(member, &params), None);
        }
    }
}
