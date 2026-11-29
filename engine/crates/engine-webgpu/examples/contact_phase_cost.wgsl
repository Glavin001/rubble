// The contact solve timed by `contact_phase_cost.rs` and `tools/contact-phase-cost/chrome.mjs`
// ({NODES}, {ROWS}, {T}, {PER} are filled in by the runner).
const NODES: u32 = {NODES}u;
const ROWS: u32 = {ROWS}u;
const T: u32 = {T}u;
const PER: u32 = {PER}u; // rows per thread: ceil(700 / T)
const SCALE: f32 = 65536.0;

struct Row { k: vec4<u32>, w: vec4<f32>, n: vec4<f32> } // n.xyz normal, n.w = b
@group(0) @binding(0) var<storage, read> rows: array<Row>;
@group(0) @binding(1) var<storage, read_write> io: array<vec4<f32>>; // NODES: xyz velocity, w inverse mass
@group(0) @binding(2) var<storage, read> wsum: array<f32>;            // ROWS
@group(0) @binding(3) var<uniform> P: vec4<u32>;                      // x: iterations

var<workgroup> vx: array<f32, NODES>;
var<workgroup> vy: array<f32, NODES>;
var<workgroup> vz: array<f32, NODES>;
var<workgroup> ax: array<atomic<i32>, NODES>;
var<workgroup> ay: array<atomic<i32>, NODES>;
var<workgroup> az: array<atomic<i32>, NODES>;
var<workgroup> red: array<atomic<i32>, 3>;

@compute @workgroup_size({T})
fn main(@builtin(local_invocation_index) t: u32) {
    for (var i = t; i < NODES; i += T) {
        let v = io[i];
        vx[i] = v.x; vy[i] = v.y; vz[i] = v.z;
        atomicStore(&ax[i], 0); atomicStore(&ay[i], 0); atomicStore(&az[i], 0);
    }
    workgroupBarrier();
    var lam: array<f32, {PER}>;
    // Each thread's rows and their effective masses, read once (`P.y == 1`: re-read every
    // iteration from device memory instead).
    var mine: array<Row, {PER}>;
    var mw: array<f32, {PER}>;
    for (var j = 0u; j < PER; j++) {
        let r = min(t + j * T, ROWS - 1u);
        mine[j] = rows[r];
        mw[j] = wsum[r];
    }
    let iters = min(P.x, 4096u); // a bound, whatever the host sends
    // (`P.y == 4`: a conjugate-gradient step of MPRGP on the scaled rows, `ccd_active.rs`: the
    // product Ãp (scatter, nodes, gather), two reductions (pᵀÃp, gᵀp), the update, a third
    // (φᵀÃp), the direction: four barriers an iteration.)
    if (P.y == 4u) {
        var p: array<f32, {PER}>;
        var g: array<f32, {PER}>;
        var ap: array<f32, {PER}>;
        for (var j = 0u; j < PER; j++) { p[j] = -mine[j].n.w; g[j] = mine[j].n.w; lam[j] = 0.0; }
        if (t < 3u) { atomicStore(&red[t], 0); }
        workgroupBarrier();
        for (var it = 0u; it < iters; it++) {
            for (var j = 0u; j < PER; j++) {
                let r = t + j * T;
                if (r < ROWS) {
                    let row = mine[j];
                    let c = p[j] * inverseSqrt(max(mw[j], 1e-30)) * SCALE;
                    for (var q = 0u; q < 4u; q++) {
                        let k = row.k[q];
                        let f = row.n.xyz * (c * row.w[q]);
                        atomicAdd(&ax[k], i32(f.x)); atomicAdd(&ay[k], i32(f.y)); atomicAdd(&az[k], i32(f.z));
                    }
                }
            }
            workgroupBarrier();
            for (var i = t; i < NODES; i += T) {
                let im = io[i].w / SCALE;
                vx[i] = im * f32(atomicExchange(&ax[i], 0));
                vy[i] = im * f32(atomicExchange(&ay[i], 0));
                vz[i] = im * f32(atomicExchange(&az[i], 0));
            }
            workgroupBarrier();
            var pap = 0.0;
            var gp = 0.0;
            for (var j = 0u; j < PER; j++) {
                let r = t + j * T;
                if (r < ROWS) {
                    let row = mine[j];
                    var jv = 0.0;
                    for (var q = 0u; q < 4u; q++) {
                        let k = row.k[q];
                        jv += row.w[q] * dot(row.n.xyz, vec3<f32>(vx[k], vy[k], vz[k]));
                    }
                    ap[j] = jv * inverseSqrt(max(mw[j], 1e-30));
                    pap += p[j] * ap[j];
                    gp += g[j] * p[j];
                }
            }
            atomicAdd(&red[0], i32(clamp(pap * SCALE, -2e9, 2e9)));
            atomicAdd(&red[1], i32(clamp(gp * SCALE, -2e9, 2e9)));
            workgroupBarrier();
            let alpha = f32(atomicLoad(&red[1])) / max(f32(atomicLoad(&red[0])), 1.0);
            var fap = 0.0;
            for (var j = 0u; j < PER; j++) {
                lam[j] = max(lam[j] - alpha * p[j], 0.0);
                g[j] -= alpha * ap[j];
                let phi = select(0.0, g[j], lam[j] > 0.0);
                fap += phi * ap[j];
            }
            atomicAdd(&red[2], i32(clamp(fap * SCALE, -2e9, 2e9)));
            workgroupBarrier();
            let gamma = f32(atomicLoad(&red[2])) / max(f32(atomicLoad(&red[0])), 1.0);
            for (var j = 0u; j < PER; j++) {
                let phi = select(0.0, g[j], lam[j] > 0.0);
                p[j] = phi - gamma * p[j];
            }
            workgroupBarrier();
            if (t < 3u) { atomicStore(&red[t], 0); }
        }
        for (var i = t; i < NODES; i += T) {
            io[i] = vec4<f32>(vx[i] + lam[0], vy[i], vz[i], io[i].w);
        }
        return;
    }
    for (var it = 0u; it < iters; it++) {
        // (`P.y == 3`: the barriers alone.)
        for (var j = 0u; j < PER; j++) {
            let r = t + j * T;
            if (r < ROWS && P.y != 3u) {
                var row = mine[j];
                var ws = mw[j];
                if (P.y == 1u) { row = rows[r]; ws = wsum[r]; }
                let n = row.n.xyz;
                var jv = 0.0;
                for (var q = 0u; q < 4u; q++) {
                    let k = row.k[q];
                    jv += row.w[q] * dot(n, vec3<f32>(vx[k], vy[k], vz[k]));
                }
                let nl = max(lam[j] - (jv + row.n.w) / ws, 0.0);
                let d = nl - lam[j];
                lam[j] = nl;
                // (`P.y == 2`: no scatter, the rows' computation and the barriers only.)
                for (var q = 0u; q < 4u; q++) {
                    if (P.y == 2u) { break; }
                    let k = row.k[q];
                    let f = n * (d * row.w[q] * SCALE);
                    atomicAdd(&ax[k], i32(f.x)); atomicAdd(&ay[k], i32(f.y)); atomicAdd(&az[k], i32(f.z));
                }
            }
        }
        workgroupBarrier();
        for (var i = t; i < select(NODES, 0u, P.y == 3u); i += T) {
            let im = io[i].w / SCALE;
            vx[i] += im * f32(atomicExchange(&ax[i], 0));
            vy[i] += im * f32(atomicExchange(&ay[i], 0));
            vz[i] += im * f32(atomicExchange(&az[i], 0));
        }
        workgroupBarrier();
    }
    for (var i = t; i < NODES; i += T) {
        io[i] = vec4<f32>(vx[i], vy[i], vz[i], io[i].w);
    }
}
