// The exact cluster solve's cost (`contact_cluster_cost.rs`; `docs/continuous-contact-design.md`,
// "A direct solve's cost"): Lawson-Hanson's changes on one workgroup. Each change: the product
// (every row's impulse scattered to its nodes, the nodes' velocities, every row's gradient), a
// workgroup argmin of the most closing bound row, then in the first subgroup alone (register
// shuffles, no workgroup barrier) the free set's Cholesky factor grown by one row (a triangular
// solve), and the free equations solved (forward and back), the impulses published. The work and
// its dependencies are the real solve's; the numbers are synthetic.
// (Chrome needs `enable subgroups;` here; naga rejects it and takes the built-ins without.)

const NODES: u32 = {NODES}u;
const ROWS: u32 = {ROWS}u;
const T: u32 = {T}u;
const PER: u32 = {PER}u;
const FMAX: u32 = 32u; // the free set's largest size (Apple's subgroup)
const SCALE: f32 = 65536.0;

struct Row { k: vec4<u32>, w: vec4<f32>, n: vec4<f32> }
@group(0) @binding(0) var<storage, read> rows: array<Row>;
@group(0) @binding(1) var<storage, read_write> io: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> wsum: array<f32>;
@group(0) @binding(3) var<uniform> P: vec4<u32>; // x: changes; y: 1 the subgroup's work skipped, 2 the product skipped; z: 1 the factor in registers

var<workgroup> vx: array<f32, NODES>;
var<workgroup> vy: array<f32, NODES>;
var<workgroup> vz: array<f32, NODES>;
var<workgroup> ax: array<atomic<i32>, NODES>;
var<workgroup> ay: array<atomic<i32>, NODES>;
var<workgroup> az: array<atomic<i32>, NODES>;
var<workgroup> best: atomic<u32>;
var<workgroup> flam: array<f32, FMAX>;
var<workgroup> frow: array<u32, FMAX>;
var<workgroup> nfree: u32;
var<workgroup> L: array<f32, 1024>; // FMAX × FMAX, row-major

fn ordered(x: f32) -> u32 {
    let b = bitcast<u32>(x);
    return select(b ^ 0x80000000u, ~b, (b & 0x80000000u) != 0u);
}

// A_fj = Σ_q Σ_q' w_fq w_jq' (n_f · n_j) m⁻¹ over shared nodes.
fn a_entry(a: Row, b: Row) -> f32 {
    var s = 0.0;
    for (var q = 0u; q < 4u; q++) {
        for (var r = 0u; r < 4u; r++) {
            if (a.k[q] == b.k[r]) { s += a.w[q] * b.w[r] * io[a.k[q]].w; }
        }
    }
    return s * dot(a.n.xyz, b.n.xyz);
}

@compute @workgroup_size({T})
fn main(@builtin(local_invocation_index) t: u32, @builtin(subgroup_invocation_id) lane: u32, @builtin(subgroup_size) sgs: u32) {
    for (var i = t; i < NODES; i += T) {
        atomicStore(&ax[i], 0); atomicStore(&ay[i], 0); atomicStore(&az[i], 0);
    }
    if (t == 0u) { atomicStore(&best, 0xffffffffu); nfree = 0u; }
    var lam: array<f32, {PER}>;
    var mine: array<Row, {PER}>;
    for (var j = 0u; j < PER; j++) {
        mine[j] = rows[min(t + j * T, ROWS - 1u)];
        lam[j] = 0.0;
    }
    // The first subgroup's registers: lane f holds free row f, its factor row L[f][·] and
    // column L[·][f], and its right-hand side.
    var lrow: array<f32, FMAX>;
    var lcol: array<f32, FMAX>;
    var myrow: Row;
    var rhs = 0.0;
    workgroupBarrier();
    let changes = min(P.x, 256u);
    let sub0 = t < sgs; // the first subgroup (invocations 0..sgs-1)
    for (var ch = 0u; ch < changes; ch++) {
        // The product: impulses to nodes, velocities, gradients.
        for (var j = 0u; j < select(PER, 0u, P.y == 2u); j++) {
            let r = t + j * T;
            if (r < ROWS && lam[j] != 0.0) {
                let row = mine[j];
                for (var q = 0u; q < 4u; q++) {
                    let f = row.n.xyz * (lam[j] * row.w[q] * SCALE);
                    let k = row.k[q];
                    atomicAdd(&ax[k], i32(f.x)); atomicAdd(&ay[k], i32(f.y)); atomicAdd(&az[k], i32(f.z));
                }
            }
        }
        workgroupBarrier();
        for (var i = t; i < NODES; i += T) {
            let v = io[i];
            let im = v.w / SCALE;
            vx[i] = v.x + im * f32(atomicExchange(&ax[i], 0));
            vy[i] = v.y + im * f32(atomicExchange(&ay[i], 0));
            vz[i] = v.z + im * f32(atomicExchange(&az[i], 0));
        }
        workgroupBarrier();
        for (var j = 0u; j < PER; j++) {
            let r = t + j * T;
            if (r < ROWS && lam[j] == 0.0) {
                let row = mine[j];
                var g = row.n.w;
                for (var q = 0u; q < 4u; q++) {
                    let k = row.k[q];
                    g += row.w[q] * dot(row.n.xyz, vec3<f32>(vx[k], vy[k], vz[k]));
                }
                // (Synthetic rows all close: every bound row is a candidate.)
                atomicMin(&best, (ordered(-abs(g)) & 0xfffffc00u) | r);
            }
        }
        workgroupBarrier();
        // (`P.y == 3`: the first subgroup runs a chain of 100 dependent shuffles alone; 4: a chain
        // of 100 dependent multiply-adds alone.)
        if (sub0 && (P.y == 3u || P.y == 4u)) {
            var z = f32(lane);
            if (P.y == 3u) {
                for (var c = 0u; c < 100u; c++) { z = subgroupShuffle(z, c & 31u) * 0.999 + 1.0; }
            } else {
                for (var c = 0u; c < 100u; c++) { z = z * 0.999 + 1.0; }
            }
            if (lane == 0u) { flam[0] = z; atomicStore(&best, 0xffffffffu); }
        }
        if (sub0 && P.y != 1u && P.y < 3u) {
            let jrow = atomicLoad(&best) & 0x3ffu;
            let n = min(nfree, FMAX - 1u);
            let rj = rows[jrow];
            // The new column a_f = A(f, j) on the free lanes, and A(j, j).
            var a = 0.0;
            if (lane < n) { a = a_entry(myrow, rj); }
            let ajj = max(a_entry(rj, rj), 1e-6);
            // L y = a, column by column. (`P.z == 1`: the factor in register arrays; 0: in
            // workgroup memory, each lane writing only its own row within a change, so every
            // read across lanes is of rows an earlier change wrote, before its barrier.)
            let regs = {REGS};
            for (var c = 0u; c < n; c++) {
                var lfc: f32; if (regs) { lfc = lrow[c]; } else { lfc = L[lane * FMAX + c]; }
                if (lane == c) { a = a / lfc; }
                let yc = subgroupShuffle(a, c);
                if (lane > c && lane < n) { a -= lfc * yc; }
                if (lane == n) { if (regs) { lrow[c] = yc; } else { L[n * FMAX + c] = yc; } }
                if (lane == c && regs) { lcol[n] = yc; }
            }
            let ynew = a; // lane f < n: L[n][f]
            let yy = subgroupAdd(select(0.0, a * a, lane < n));
            if (lane == n) {
                let d = sqrt(max(ajj - yy, 1e-6 * ajj));
                if (regs) { lrow[n] = d; lcol[n] = d; } else { L[n * FMAX + n] = d; }
                myrow = rj;
                rhs = -rj.n.w * wsum[jrow] / max(wsum[jrow], 1e-30);
            }
            let m = n + 1u;
            // L z = rhs, then Lᵀ x = z.
            var z = rhs;
            for (var c = 0u; c < m; c++) {
                var lfc: f32; if (regs) { lfc = lrow[c]; } else { lfc = L[lane * FMAX + c]; }
                if (lane == c) { z = z / lfc; }
                let zc = subgroupShuffle(z, c);
                if (lane > c && lane < m) { z -= lfc * zc; }
            }
            for (var cc = 0u; cc < m; cc++) {
                let c = m - 1u - cc;
                // L[c][lane]: row n is this lane's own ynew; earlier rows are published.
                var lcf: f32; if (regs) { lcf = lcol[c]; } else { lcf = L[c * FMAX + lane]; }
                if (!regs && c == n && lane < n) { lcf = ynew; }
                if (lane == c) { z = z / lcf; }
                let xc = subgroupShuffle(z, c);
                if (lane < c) { z -= lcf * xc; }
            }
            if (lane < m) {
                flam[lane] = max(z, 0.0);
                if (lane == n) { frow[lane] = jrow; }
            }
            if (lane == 0u) { nfree = m; atomicStore(&best, 0xffffffffu); }
        }
        workgroupBarrier();
        // The free rows' impulses back to the threads that hold them.
        let nf = nfree;
        for (var f = 0u; f < nf; f++) {
            let r = frow[f];
            if (r % T == t && r / T < PER) { lam[r / T] = flam[f]; }
        }
        workgroupBarrier();
    }
    for (var i = t; i < NODES; i += T) {
        io[i] = vec4<f32>(vx[i], vy[i], vz[i], io[i].w);
    }
}
