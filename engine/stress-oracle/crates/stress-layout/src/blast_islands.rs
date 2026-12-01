//! The largest island the stress solver's topology can ever build over its graph (vibe-land's
//! GPU stress solver, `blast_topology.slang`), computed on the CPU from the solver's own
//! set-up records, and whether its wide path (`blast_native_wide.slang`) can ever have a row.
//!
//! The topology's islands are the components over live bonds between two dynamic nodes
//! (`bt_union`: health over zero, both ends' `w_lin` over zero), each holding its dynamic
//! nodes (`bt_count_nodes`); an island is wide when it holds more than `wide_min` of them
//! (`w_classify`, `blast_native.slang`). [`largest_island`] unions over *every* bond between
//! two dynamic nodes, whatever its health, so it bounds every island any frame can build:
//! breaking bonds only splits components, and a host's health write (`blast_writes::health`)
//! can at most restore a bond counted here. The bound needs only what is fixed for the
//! solver's life: the nodes' weights (no write after set-up touches `Buffer::Nodes`) and the
//! bonds' ends (only the health word of a bond is ever written). A structure placed later
//! makes a new solver (`blast_gpu` is not appendable: stress-rubble `ProfileSetup::appendable`).
//!
//! When the bound is at most `wide_min`, `w_classify` lists no row on any frame, so every wide
//! launch dispatches no groups past `w_reset`, `w_classify` and `w_args`, whose writes only
//! the wide kernels and their gate read: leaving the whole wide group out of the list
//! (`plan::solver::Opts::wide` false) changes no result.

use crate::blast_setup::{BondGpu, Buffer, NodeGpu};
use crate::fracture_setup::{BufferSpec, Init};

/// The most dynamic nodes any island over these records can hold (see the module comment).
/// `u32::MAX` when a bond names a node past `nodes` (no bound is claimed).
pub fn largest_island(nodes: &[NodeGpu], bonds: &[BondGpu]) -> u32 {
    let n = nodes.len();
    let dynamic = |i: usize| nodes[i].w_lin > 0.0;
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(parent: &mut [usize], mut i: usize) -> usize {
        while parent[i] != i {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    }
    for b in bonds {
        let (a, c) = (b.n0 as usize, b.n1 as usize);
        if a >= n || c >= n {
            return u32::MAX;
        }
        if !dynamic(a) || !dynamic(c) {
            continue;
        }
        let (ra, rc) = (find(&mut parent, a), find(&mut parent, c));
        if ra != rc {
            parent[ra.max(rc)] = ra.min(rc);
        }
    }
    let mut count = vec![0u32; n];
    for i in 0..n {
        if dynamic(i) {
            let r = find(&mut parent, i);
            count[r] += 1;
        }
    }
    count.into_iter().max().unwrap_or(0)
}

/// Whether an island of the bound's size can take the wide path (`w_classify`: an island
/// of more than `wide_min` nodes is a row).
pub fn wide_reachable(largest: u32, wide_min: u32) -> bool {
    largest > wide_min
}

/// [`largest_island`] over the solver's set-up buffers (`blast_setup::solver`'s specs, or a
/// portable world's, read back): its node and bond records.
pub fn largest_island_of_specs(specs: &[BufferSpec<Buffer>]) -> Result<u32, String> {
    // A spec's bytes may stop short of its size (the rest zero: `Init::Bytes`); a saved
    // world's trailing zeros are left off.
    let bytes = |b: Buffer| -> Result<Vec<u8>, String> {
        match specs.iter().find(|s| s.buf == b) {
            Some(s) => match &s.init {
                Init::Bytes(v) => {
                    let mut v = v.clone();
                    v.resize(v.len().max(s.size as usize), 0);
                    Ok(v)
                }
                Init::Zeroed => Err(format!("the stress solver's {b:?}: no contents")),
            },
            None => Err(format!("the stress solver's {b:?}: absent")),
        }
    };
    let (nb, bb) = (bytes(Buffer::Nodes)?, bytes(Buffer::Bonds)?);
    let (ns, bs) = (std::mem::size_of::<NodeGpu>(), std::mem::size_of::<BondGpu>());
    let nodes: Vec<NodeGpu> = nb.chunks_exact(ns).map(bytemuck::pod_read_unaligned).collect();
    let bonds: Vec<BondGpu> = bb.chunks_exact(bs).map(bytemuck::pod_read_unaligned).collect();
    Ok(largest_island(&nodes, &bonds))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::{self, solver, Cmd, Module};

    fn node(dynamic: bool) -> NodeGpu {
        NodeGpu { w_lin: if dynamic { 1.0 } else { 0.0 }, ..Default::default() }
    }

    fn bond(n0: u32, n1: u32, health: f32) -> BondGpu {
        BondGpu { n0, n1, health, ..Default::default() }
    }

    /// The bound against the topology's rule on small graphs: supports split islands, broken
    /// bonds still count, a lone dynamic node is one.
    #[test]
    fn the_largest_island() {
        // A chain 0-1-2-3 and a pair 4-5, all dynamic: 4.
        let nodes: Vec<NodeGpu> = (0..6).map(|_| node(true)).collect();
        let bonds = [bond(0, 1, 1.0), bond(1, 2, 1.0), bond(2, 3, 0.0), bond(4, 5, 1.0)];
        assert_eq!(largest_island(&nodes, &bonds), 4, "a broken bond still counts (an upper bound)");
        // Node 2 a support: 0-1 and 3 apart, the pair 4-5: 2.
        let mut with_support = nodes.clone();
        with_support[2] = node(false);
        assert_eq!(largest_island(&with_support, &bonds), 2, "a support joins no island");
        // Two walls on one shared support stay two islands.
        let mut walls: Vec<NodeGpu> = (0..7).map(|_| node(true)).collect();
        walls[6] = node(false);
        let bonds = [bond(0, 1, 1.0), bond(1, 2, 1.0), bond(3, 4, 1.0), bond(4, 5, 1.0), bond(2, 6, 1.0), bond(5, 6, 1.0)];
        assert_eq!(largest_island(&walls, &bonds), 3);
        // No bonds: a lone dynamic node; no nodes: 0; a bond past the nodes: no bound.
        assert_eq!(largest_island(&walls, &[]), 1);
        assert_eq!(largest_island(&[], &[]), 0);
        assert_eq!(largest_island(&walls, &[bond(0, 9, 1.0)]), u32::MAX);
        assert!(wide_reachable(4097, 4096) && !wide_reachable(4096, 4096) && wide_reachable(1, 0));
    }

    /// The bound read from set-up specs equals the one over the records.
    #[test]
    fn the_bound_from_specs() {
        let nodes: Vec<NodeGpu> = (0..5).map(|i| node(i != 4)).collect();
        let bonds = [bond(0, 1, 1.0), bond(1, 2, 1.0), bond(3, 4, 1.0)];
        let spec = |buf, bytes: &[u8]| BufferSpec { buf, label: "", size: bytes.len() as u64, kind: crate::fracture_setup::Kind::Storage, init: Init::Bytes(bytes.to_vec()) };
        let specs = vec![spec(Buffer::Nodes, bytemuck::cast_slice(&nodes)), spec(Buffer::Bonds, bytemuck::cast_slice(&bonds))];
        assert_eq!(largest_island_of_specs(&specs), Ok(3));
        // Trailing zeros left off a saved spec (the last bond's health, here) still count.
        let mut short = specs.clone();
        if let Init::Bytes(v) = &mut short[1].init {
            v.truncate(v.len() - 4);
        }
        assert_eq!(largest_island_of_specs(&short), Ok(3));
        assert!(largest_island_of_specs(&specs[..1]).is_err());
    }

    fn launches(cmds: &[Cmd], module: Module) -> usize {
        cmds.iter()
            .filter(|c| matches!(c, Cmd::Dispatch { module: m, .. } | Cmd::Groups { module: m, .. } | Cmd::IndirectAt { module: m, .. } if *m == module))
            .count()
    }

    /// The solver's list with and without the wide path: without it, exactly the wide
    /// group's launches and copies are gone and every other command is the same, in order.
    #[test]
    fn the_list_without_the_wide_path() {
        let o = solver::Opts { nodes: 3711, bonds: 9000, native: true, iterations: 16, virial: true, stress_view: false, wide: true };
        let with = solver::frame(&o);
        let without = solver::frame(&solver::Opts { wide: false, ..o });
        assert_eq!(launches(&with, Module::BlastNativeWide), 3 + 4 + 16 * 28 + 2);
        assert_eq!(launches(&with, Module::BlastWideGate), 16);
        assert_eq!(launches(&without, Module::BlastNativeWide) + launches(&without, Module::BlastWideGate), 0);
        let wide_part = |c: &Cmd| match c {
            Cmd::Dispatch { module, .. } | Cmd::Groups { module, .. } | Cmd::IndirectAt { module, .. } => matches!(module, Module::BlastNativeWide | Module::BlastWideGate),
            Cmd::Copy { src, .. } => *src == plan::Buf::WideMeta,
            _ => false,
        };
        // The wide group's passes are the passes before its launches; drop them too.
        let kept: Vec<&Cmd> = with
            .iter()
            .enumerate()
            .filter(|&(i, c)| !wide_part(c) && !(matches!(c, Cmd::Pass { .. }) && with.get(i + 1).is_some_and(wide_part)))
            .map(|(_, c)| c)
            .collect();
        assert_eq!(kept, without.iter().collect::<Vec<_>>());
        // The host path never has it.
        assert_eq!(solver::frame(&solver::Opts { native: false, ..o }), solver::frame(&solver::Opts { native: false, wide: false, ..o }));
    }
}
