// Shared by the Blast-model kernels (blast_cgls.slang, blast_material.slang): the solver's
// data layout and group reductions. The model is NVIDIA Blast's bond-impulse stress solver
// as the PhysX fork's GPU backend runs it (stressgpu/NvBlastExtStressGpu.cu); its f64
// reference is stress-ref blast_bond.rs, whose module docs give the math.
//
// Layout (src/blast.rs): nodes and bonds keep their indices for good (the structure's chunks
// and bonds; a support is a node whose weights in D are 0). Islands are Blast's (dynamic nodes
// over live bonds, cut at supports), each a list of its nodes and of its bonds, ascending
// (blast_topology.slang). Vectors are float4 with w unused, two per node or bond (angular,
// then linear).

module blast_common;

public static const uint BLAST_THREADS = 1024;
public static const uint NO_NODE = 0xFFFFFFFFu;
// A CSR ref's top bit: the node is the bond's second endpoint.
public static const uint REF_SECOND = 0x80000000u;

// Island report flags.
public static const uint REPORT_CONVERGED = 1u;
public static const uint REPORT_SKIPPED = 2u;
// The island's last solve converged or was skipped: its input may be skipped next time.
public static const uint REPORT_SETTLED = 4u;

public struct BlastParams
{
    public uint island_count;
    public uint max_iterations;
    public uint warm;            // keep the solution of the last solve (else zero it)
    public uint skip_settled;    // skip an island whose input repeats a settled solve's
    public float tolerance;
    public float recip_length;   // 1 / length scale
    public uint node_count;      // node slots
    public uint bond_count;      // bond slots
    // blast_material.slang: physical impulse = x s (length mass, length^2 mass).
    public float linear_scale;
    public float angular_scale;
    public float bend_gain_max;
    public uint fibres;
    public float dt;
    public float damage_rate;
    public uint apply_damage;
    // blast_native.slang: also stop when a step moves the forces by at most this fraction (0 off).
    public float force_tolerance;
    // blast_fracture.slang: gravity (world, Z-up), and where fracture.slang's `work` and `atom`
    // keep the bonds' alive flags, the bodies' dirty marks and the counters.
    public float4 gravity;
    public uint w_alive;
    public uint a_dirty;
    public uint a_counters;
    // blast_native_wide.slang: islands over wide_min nodes are solved by many groups; it holds up
    // to wide_rows of them, each over at most wide_blocks blocks.
    public uint wide_min;
    public uint wide_rows;
    public uint wide_blocks;
    // 0, which the compiler cannot see: blast_motion.slang's error-free transformations XOR
    // their intermediates' bits with it so fast math cannot reassociate them away.
    public uint opaque_zero;
    // blast_native*.slang: the polynomial from the first iteration (BLAST_STRESS_FIRST_PRECONDITIONER;
    // 0: a projected steepest-descent step first).
    public uint first_polynomial;
    // Per-bond stiffness tensors (StressBondRotation.cuh) in `stiffness`: 0 none (s I), 1 the
    // rotational stiffness (s A on the angular rows), 2 also the shear stiffness (s Al).
    public uint rotation;
    // blast_native*.slang: float4s of scratch per node (more with the shear stiffness's block).
    public uint node_vectors;
    // blast_native*.slang: Krylov carry (BLAST_STRESS_CARRY_KRYLOV) on a warm solve.
    public uint carry;
    // blast_material.slang: bending from each bond's own section, the moment at its centroid
    // (sectionBending; on with the rotational stiffness).
    public uint section_bending;
    // blast_fracture.slang: this frame's chunk loads (the host's, for one frame) in `node_frame`.
    public uint chunk_loads;
    // blast_virial.slang: where the bonds' virial starts in the fracture's `crush_rw` (float4s).
    public uint r_virial;
    // blast_fracture.slang: where fracture.slang's broken-bond event list starts in `atom`, and
    // its room (0: no list).
    public uint a_events;
    public uint ev_broken_cap;
};

// `topo` (blast_topology.slang): the totals after the per-node and per-block words: islands,
// nodes, bonds, a union that did not settle, and whether a bond broke since the islands were
// built.
public uint topo_total(uint node_count)
{
    return 10 * node_count + 3 * ((node_count + 1023) / 1024);
}
public uint topo_dirty(uint node_count)
{
    return topo_total(node_count) + 4;
}

// A free island's rigid-mode frame (blast_motion.slang) and its carry, FRAME_WORDS words in `islands` after
// the island records: whether anchored (dimension 0), its rotations (3, 1 or 0), construction
// errors, the axis of a single rotation, the Gram matrix's diagonal scale and its scaled
// Cholesky factor (packed lower triangle, row * (row + 1) / 2 + col), in solver precision.
public static const uint FRAME_WORDS = 40;
public static const uint F_ANCHORED = 0;
public static const uint F_ROTATIONS = 1;
public static const uint F_ERROR = 2;
public static const uint F_AXIS = 4;
public static const uint F_SCALE = 8;
public static const uint F_FACTOR = 14;
// The native solve's Krylov carry (blast_native*.slang): an unconverged solve's island node
// count, its recurrence's iterations, its last gamma. A rebuild zeroes them with the frame.
public static const uint F_CARRY_COUNT = 36;
public static const uint F_CARRY_ITERATIONS = 37;
public static const uint F_CARRY_GAMMA = 38;
public static const uint FRAME_ERROR_TOPOLOGY = 2;
public static const uint FRAME_ERROR_FRAME = 4;
public static const uint FRAME_ERROR_INEXACT = 16;
// The uint4 index of island k's frame.
public uint blast_frame(uint node_count, uint k)
{
    return node_count + (FRAME_WORDS / 4) * k;
}

// A dynamic node: its weights in D and its CSR range in `refs`.
public struct BlastNode
{
    public float w_ang;
    public float w_lin;
    public uint ref_begin;
    public uint ref_end;
    // Its position over the length scale until blast_motion.slang replaces it with its offset
    // from its island's centre in the rigid-mode frame (native solve).
    public float4 position;
};

// A bond: its endpoints, compliance column scale, health (remaining area; 0 broken), offsets
// in units of the length scale.
public struct BlastBond
{
    public uint n0;
    public uint n1;
    public float s;
    public float health;
    public float4 o0;
    public float4 o1;
};

// Scratch: per node (rho, pi, q, mu, last input) x (angular, linear); then per bond
// t = S C^T D rho, angular and linear.
public static const uint NODE_VECTORS = 10;
public uint node_slot(uint node, uint vector)
{
    return node * NODE_VECTORS + vector;
}
public uint bond_slot(uint node_count, uint bond)
{
    return node_count * NODE_VECTORS + bond * 2;
}
public static const uint RHO = 0;
public static const uint PI = 2;
public static const uint Q = 4;
public static const uint MU = 6;
public static const uint LAST = 8;

groupshared float2 g_blast_red[BLAST_THREADS];
groupshared float2 g_blast_part[32];
groupshared float2 g_blast_sum;

// Thread 0's sum, on every thread. WGSL's load is a barrier too; elsewhere Slang makes it a plain read.
float2 blast_sum_read()
{
    __target_switch
    {
    case wgsl:
        return workgroupUniformLoad(g_blast_sum);
    default:
        GroupMemoryBarrierWithGroupSync();
        return g_blast_sum;
    }
}

// A float2's sum over the group, the same on every thread and run: a fixed tree (read back so it may steer barriers); Metal: SIMD-group sums.
public float2 blast_group_sum(uint tid, float2 v)
{
    __target_switch
    {
    case metal:
        float2 w = WaveActiveSum(v);
        if (tid % 32 == 0)
            g_blast_part[tid / 32] = w;
        GroupMemoryBarrierWithGroupSync();
        float2 s = g_blast_part[0];
        for (uint k = 1; k < BLAST_THREADS / 32; k++)
            s += g_blast_part[k];
        GroupMemoryBarrierWithGroupSync();
        return s;
    default:
        g_blast_red[tid] = v;
        GroupMemoryBarrierWithGroupSync();
        for (uint k = BLAST_THREADS / 2; k > 0; k >>= 1)
        {
            if (tid < k)
                g_blast_red[tid] += g_blast_red[tid + k];
            GroupMemoryBarrierWithGroupSync();
        }
        if (tid == 0)
            g_blast_sum = g_blast_red[0];
        float2 s = blast_sum_read();
        GroupMemoryBarrierWithGroupSync();
        return s;
    }
}

public float norm2(float3 a, float3 b)
{
    return dot(a, a) + dot(b, b);
}
