#!/usr/bin/env node
// The contact solve's cost in Chrome's WebGPU (Dawn/Tint), the web lab's target: the same
// kernel and data as `engine-webgpu --example contact_phase_cost`
// (`docs/continuous-contact-design.md`, "Can the GPU solve it in real time?").
//
//   DUMP_DIR=out/meas/phase-data cargo run --release -p engine-webgpu --example contact_phase_cost
//   python3 scripts/with-gpu-lock.py --limit 300 -- node --experimental-websocket \
//     tools/contact-phase-cost/chrome.mjs out/meas/phase-data [iterations] [dispatches]
//
// Runs at 256 threads (Chrome's default maxComputeInvocationsPerWorkgroup) and, when the
// adapter allows it, at 1,024. Each run: `dispatches` single-workgroup dispatches in one
// submit, timed from submit to onSubmittedWorkDone, best of 5; 0 iterations subtracted.
import { createServer } from 'node:http';
import { spawn } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = dirname(fileURLToPath(import.meta.url));
const DATA = process.argv[2];
const ITERS = Number(process.argv[3] || 120);
const DISPATCHES = Number(process.argv[4] || 200);
if (!DATA) throw new Error('usage: chrome.mjs DATA_DIR [iterations] [dispatches]');
const WGSL = readFileSync(join(HERE, '../../crates/engine-webgpu/examples/contact_phase_cost.wgsl'), 'utf8');
const files = { '/rows.bin': join(DATA, 'rows.bin'), '/io.bin': join(DATA, 'io.bin'), '/wsum.bin': join(DATA, 'wsum.bin') };
const CHROME = process.env.CHROME || (process.platform === 'darwin'
  ? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome' : 'google-chrome');

const PAGE = `<!doctype html><meta charset="utf-8"><script type="module">
window.__run = async (wgslSrc, iters, dispatches) => {
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  const bin = async (p) => new Uint8Array(await (await fetch(p)).arrayBuffer());
  const [rows, io, wsum] = [await bin('/rows.bin'), await bin('/io.bin'), await bin('/wsum.bin')];
  const nRows = rows.byteLength / 48, nNodes = io.byteLength / 16;
  const out = { adapter: (adapter.info && (adapter.info.vendor + ' ' + adapter.info.architecture)) || '?', maxThreads: adapter.limits.maxComputeInvocationsPerWorkgroup, runs: [] };
  for (const threads of [256, 1024]) {
    if (threads > adapter.limits.maxComputeInvocationsPerWorkgroup) continue;
    const ad = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    const device = await ad.requestDevice({ requiredLimits: threads > 256 ? { maxComputeInvocationsPerWorkgroup: threads, maxComputeWorkgroupSizeX: threads } : {} });
    const errors = [];
    device.addEventListener('uncapturederror', (e) => errors.push(e.error.message));
    const code = wgslSrc.split('{NODES}').join(String(nNodes)).split('{ROWS}').join(String(nRows))
      .split('{T}').join(String(threads)).split('{PER}').join(String(Math.ceil(nRows / threads)));
    const module = device.createShaderModule({ code });
    const info = await module.getCompilationInfo();
    for (const m of info.messages) if (m.type === 'error') errors.push(m.message);
    const pipe = await device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'main' } });
    const mk = (data, usage) => { const b = device.createBuffer({ size: data.byteLength, usage: usage | GPUBufferUsage.COPY_DST }); device.queue.writeBuffer(b, 0, data); return b; };
    const S = GPUBufferUsage.STORAGE;
    const bRows = mk(rows, S), bIo = mk(io, S), bWs = mk(wsum, S);
    const bP = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const bg = device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: bRows } }, { binding: 1, resource: { buffer: bIo } },
      { binding: 2, resource: { buffer: bWs } }, { binding: 3, resource: { buffer: bP } }] });
    const run = async (n) => {
      device.queue.writeBuffer(bIo, 0, io);
      device.queue.writeBuffer(bP, 0, new Uint32Array([n, 0, 0, 0]));
      await device.queue.onSubmittedWorkDone();
      const enc = device.createCommandEncoder();
      for (let i = 0; i < dispatches; i++) {
        const pass = enc.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(1); pass.end();
      }
      const t = performance.now();
      device.queue.submit([enc.finish()]);
      await device.queue.onSubmittedWorkDone();
      return (performance.now() - t) * 1000 / dispatches;
    };
    await run(iters);
    let base = Infinity, full = Infinity;
    for (let k = 0; k < 5; k++) { base = Math.min(base, await run(0)); full = Math.min(full, await run(iters)); }
    out.runs.push({ threads, base, full, perIter: (full - base) / iters, errors });
    device.destroy();
  }
  return out;
};
</script>`;

const server = createServer((req, res) => {
  if (files[req.url]) { res.writeHead(200, { 'content-type': 'application/octet-stream' }); res.end(readFileSync(files[req.url])); return; }
  res.writeHead(200, { 'content-type': 'text/html' }); res.end(PAGE);
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));
const port = server.address().port;
const debugPort = 9300 + Math.floor(Math.random() * 500);
const profile = mkdtempSync(join(tmpdir(), 'phase-cost-'));
const chrome = spawn(CHROME, ['--headless=new', `--remote-debugging-port=${debugPort}`, `--user-data-dir=${profile}`,
  '--enable-unsafe-webgpu', '--no-first-run', '--no-default-browser-check', `http://127.0.0.1:${port}/`], { stdio: 'ignore' });
const done = (code) => { try { chrome.kill('SIGKILL'); } catch {} server.close(); rmSync(profile, { recursive: true, force: true }); process.exit(code); };
setTimeout(() => { console.error('timed out'); done(2); }, 240_000);
let targets = [];
for (let i = 0; i < 100 && !targets.some((t) => t.type === 'page'); i++) {
  await new Promise((r) => setTimeout(r, 200));
  try { targets = await (await fetch(`http://127.0.0.1:${debugPort}/json`)).json(); } catch {}
}
const page = targets.find((t) => t.type === 'page');
if (!page) { console.error('no Chrome page'); done(2); }
const ws = new WebSocket(page.webSocketDebuggerUrl);
await new Promise((r) => ws.addEventListener('open', r));
let id = 0;
const send = (method, params) => new Promise((resolve) => {
  const my = ++id;
  const on = (e) => { const m = JSON.parse(e.data); if (m.id === my) { ws.removeEventListener('message', on); resolve(m); } };
  ws.addEventListener('message', on);
  ws.send(JSON.stringify({ id: my, method, params }));
});
for (let i = 0; i < 50; i++) {
  const r = await send('Runtime.evaluate', { expression: 'typeof window.__run', returnByValue: true });
  if (r.result?.result?.value === 'function') break;
  await new Promise((r) => setTimeout(r, 100));
}
const r = await send('Runtime.evaluate', { expression: `window.__run(${JSON.stringify(WGSL)}, ${ITERS}, ${DISPATCHES})`, awaitPromise: true, returnByValue: true, timeout: 200_000 });
const v = r.result?.result?.value;
if (!v || !v.runs) { console.error(JSON.stringify(r).slice(0, 2000)); done(1); }
console.log(`Chrome WebGPU: ${v.adapter}, max ${v.maxThreads} threads a workgroup`);
for (const x of v.runs) {
  console.log(`${x.threads} threads: per dispatch 0 iterations ${x.base.toFixed(1)} us, ${ITERS} iterations ${x.full.toFixed(1)} us; per iteration ${x.perIter.toFixed(2)} us; a step ${(x.full / 1000).toFixed(3)} ms${x.errors.length ? '; errors: ' + x.errors.join(' | ') : ''}`);
}
done(0);
