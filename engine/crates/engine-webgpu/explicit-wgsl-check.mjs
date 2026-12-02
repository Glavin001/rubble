#!/usr/bin/env node
// Compile every shipped explicit-beams WGSL module in Chrome's WebGPU (Tint): the
// shader module (its compilation messages, uniformity included) and a compute
// pipeline (layout "auto"), on a device with the adapter's limits as the page
// requests them. Native wgpu (naga) accepts barriers under non-uniform control flow
// that Chrome rejects, so run this after kernel changes.
//
//   cargo run -p engine-webgpu-lab --release --example explicit_wgsl_dump
//   node --experimental-websocket explicit-wgsl-check.mjs
// The fast setting's modules (bit-exact results off, the World's default):
//   cargo run -p engine-webgpu-lab --release --example explicit_wgsl_dump -- --fast
//   EXPLICIT_WGSL_DIR=generated/explicit-wgsl-fast node --experimental-websocket explicit-wgsl-check.mjs
//
// Needs Chrome (CHROME env to override). Exits non-zero when a module fails.
// Prints each module's compile time (shader module and async pipeline). With
// EXPLICIT_WGSL_COLD=1 each module's entry point is renamed with a nonce first, so
// no shader cache (Chrome's or the driver's, keyed by source) can serve it: the
// times are a user's first load. EXPLICIT_WGSL_ONLY=a,b compiles only the modules
// whose names contain one of them; EXPLICIT_WGSL_DIR another directory of
// modules with its manifest.json. EXPLICIT_WGSL_PARALLEL=a,b (exact names) compiles
// those at once, as a page's load does, and prints when each finishes.
// EXPLICIT_WGSL_MODULES_ONLY=1: the shader modules only (Tint's validation, uniformity
// included), no pipelines: seconds, not the driver's compile. Then a directory without a
// manifest.json is read as is: every .wgsl file in it (the build's own WGSL, CI's check).
// EXPLICIT_WGSL_CHROME_FLAGS: more Chrome flags (CI: SwiftShader's WebGPU, CONTRIBUTING.md).
import { createServer } from 'node:http';
import { spawn } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync, existsSync, openSync, readdirSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, normalize } from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = dirname(fileURLToPath(import.meta.url));
const DIR = process.env.EXPLICIT_WGSL_DIR || join(ROOT, 'generated', 'explicit-wgsl');
const CHROME = process.env.CHROME || (process.platform === 'darwin'
  ? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome' : 'google-chrome');
// EXPLICIT_WGSL_DUMP=<file>: Chrome's log with the MSL Dawn generates for each
// pipeline (dump_shaders), for timing Apple's compiler on it offline.
const DUMP = process.env.EXPLICIT_WGSL_DUMP;
const PAGE = `<!doctype html><meta charset="utf-8"><title>explicit wgsl</title><script type="module">
window.__run = async (nonce, only, exact, moduleOnly) => {
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  const L = adapter.limits;
  const device = await adapter.requestDevice({ requiredLimits: {
    maxComputeWorkgroupStorageSize: L.maxComputeWorkgroupStorageSize,
    maxComputeInvocationsPerWorkgroup: L.maxComputeInvocationsPerWorkgroup,
    maxComputeWorkgroupSizeX: L.maxComputeWorkgroupSizeX,
    maxStorageBuffersPerShaderStage: L.maxStorageBuffersPerShaderStage,
    maxStorageBufferBindingSize: L.maxStorageBufferBindingSize,
    maxBufferSize: L.maxBufferSize,
  } });
  const errors = [];
  device.addEventListener('uncapturederror', (e) => errors.push(e.error.message));
  const list = await (await fetch('/manifest.json')).json();
  const out = [];
  for (const m of list) {
    if (only.length && !only.some((o) => (exact ? m.name === o : m.name.includes(o)))) continue;
    let code = await (await fetch('/' + m.name + '.wgsl')).text();
    const entry = nonce ? m.entry + '_n' + nonce : m.entry;
    if (nonce) code = code.split('fn ' + m.entry + '(').join('fn ' + entry + '(');
    const t0 = performance.now();
    device.pushErrorScope('validation');
    const mod = device.createShaderModule({ code, label: m.name });
    const info = await mod.getCompilationInfo();
    const msgs = info.messages.filter((x) => x.type === 'error').map((x) => x.lineNum + ':' + x.linePos + ' ' + x.message);
    let pipe = null;
    if (!moduleOnly) try {
      await device.createComputePipelineAsync({ layout: 'auto', compute: { module: mod, entryPoint: entry }, label: m.name });
    } catch (e) { pipe = String(e.message || e); }
    const scope = await device.popErrorScope();
    out.push({ name: m.name, errors: msgs, pipeline: pipe, scope: scope ? scope.message : null, ms: performance.now() - t0, kb: code.length / 1024 });
  }
  return { adapter: (adapter.info && adapter.info.description) || '', limits: { wg: L.maxComputeWorkgroupStorageSize, inv: L.maxComputeInvocationsPerWorkgroup }, out, errors };
};
// All of \`names\` at once, as a page's load does (createComputePipelineAsync each,
// then wait for all): each one's time from the common start, and the whole.
window.__parallel = async (nonce, names) => {
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  const L = adapter.limits;
  const device = await adapter.requestDevice({ requiredLimits: {
    maxComputeWorkgroupStorageSize: L.maxComputeWorkgroupStorageSize,
    maxComputeInvocationsPerWorkgroup: L.maxComputeInvocationsPerWorkgroup,
    maxStorageBuffersPerShaderStage: L.maxStorageBuffersPerShaderStage,
    maxStorageBufferBindingSize: L.maxStorageBufferBindingSize,
    maxBufferSize: L.maxBufferSize,
  } });
  const list = await (await fetch('/manifest.json')).json();
  const jobs = [];
  for (const name of names) {
    const m = list.find((x) => x.name === name);
    let code = await (await fetch('/' + m.name + '.wgsl')).text();
    const entry = nonce ? m.entry + '_n' + nonce : m.entry;
    if (nonce) code = code.split('fn ' + m.entry + '(').join('fn ' + entry + '(');
    jobs.push({ name, code, entry });
  }
  const t0 = performance.now();
  const out = await Promise.all(jobs.map(async (j) => {
    const mod = device.createShaderModule({ code: j.code, label: j.name });
    let err = null;
    try { await device.createComputePipelineAsync({ layout: 'auto', compute: { module: mod, entryPoint: j.entry }, label: j.name }); }
    catch (e) { err = String(e.message || e); }
    return { name: j.name, ms: performance.now() - t0, err, kb: j.code.length / 1024 };
  }));
  return { out, ms: performance.now() - t0 };
};
window.__ready = true;
</script>`;
// The modules' list: the manifest, or (modules only) every .wgsl file of the directory.
let MANIFEST;
if (existsSync(join(DIR, 'manifest.json'))) {
  MANIFEST = readFileSync(join(DIR, 'manifest.json'), 'utf8');
} else if (process.env.EXPLICIT_WGSL_MODULES_ONLY === '1') {
  MANIFEST = JSON.stringify(readdirSync(DIR).filter((f) => f.endsWith('.wgsl')).sort()
    .map((f) => ({ name: f.slice(0, -5), entry: '' })));
} else {
  console.error(`no ${DIR}/manifest.json: run the explicit_wgsl_dump example first`);
  process.exit(2);
}
const server = createServer((req, res) => {
  const p = decodeURIComponent(new URL(req.url, 'http://x').pathname);
  if (p === '/' || p === '/index.html') { res.writeHead(200, { 'content-type': 'text/html' }).end(PAGE); return; }
  if (p === '/manifest.json') { res.writeHead(200, { 'content-type': 'application/json' }).end(MANIFEST); return; }
  const path = normalize(join(DIR, p));
  if (!path.startsWith(DIR) || !existsSync(path)) { res.writeHead(404).end(); return; }
  res.writeHead(200, { 'content-type': p.endsWith('.json') ? 'application/json' : 'text/plain' }).end(readFileSync(path));
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));
const base = `http://127.0.0.1:${server.address().port}`;
const profile = mkdtempSync(join(tmpdir(), 'explicit-wgsl-chrome-'));
const debugPort = 9300 + Math.floor(Math.random() * 500);
const chrome = spawn(CHROME, [
  '--headless=new', `--remote-debugging-port=${debugPort}`, `--user-data-dir=${profile}`,
  '--enable-unsafe-webgpu', '--no-first-run',
  ...(process.env.EXPLICIT_WGSL_CHROME_FLAGS || '').split(/\s+/).filter(Boolean),
  // Dawn renames every symbol before Metal sees it, so a renamed entry point alone
  // would still hit the driver's shader cache: keep the names (EXPLICIT_WGSL_COLD).
  ...(DUMP ? ['--enable-dawn-features=disable_symbol_renaming,dump_shaders', '--enable-logging=stderr', '--v=0']
    : process.env.EXPLICIT_WGSL_COLD === '1' ? ['--enable-dawn-features=disable_symbol_renaming'] : []), '--no-default-browser-check', 'about:blank',
], { stdio: DUMP ? ['ignore', 'ignore', openSync(DUMP, 'w')] : ['ignore', 'ignore', 'pipe'], detached: true });
// Chrome's last words, for a launch that never comes up (CI: a slow or failed start).
let chromeErr = '';
let chromeExit = null;
chrome.stderr?.on('data', (d) => { chromeErr = (chromeErr + d).slice(-4000); });
chrome.on('exit', (code, signal) => { chromeExit = code ?? signal; });
chrome.on('error', (e) => { chromeExit = `not started (${e.message})`; });
const cleanup = () => { try { process.kill(-chrome.pid, 'SIGKILL'); } catch {} try { chrome.kill('SIGKILL'); } catch {} try { rmSync(profile, { recursive: true, force: true, maxRetries: 3 }); } catch {} server.close(); };
// The browser goes down with this process on every exit path (a normal exit, a thrown
// error, a time cap's SIGALRM, the GPU lock's SIGTERM, Ctrl-C): it runs in a process group
// of its own (detached) and the whole group is killed, so no headless Chrome outlives its
// run and drives the GPU outside the lock (an orphan did, 2026-12-01). A SIGKILL to this
// process cannot be caught: the shell wrappers kill the run's browser by its profile path.
process.on('exit', cleanup);
for (const sig of ['SIGTERM', 'SIGINT', 'SIGHUP', 'SIGALRM']) process.on(sig, () => { cleanup(); process.exit(128 + ({ SIGHUP: 1, SIGINT: 2, SIGALRM: 14, SIGTERM: 15 })[sig]); });
// A kill timer's signal (perl -e 'alarm N; exec ...' sends SIGALRM) or a TERM: close
// Chrome too, or its GPU process is left compiling.
for (const sig of ['SIGALRM', 'SIGTERM', 'SIGINT']) process.on(sig, () => { console.log(`${sig}: stopping`); process.exit(3); });
// Up to 60 s for the first page (a cold Chrome on a busy CI runner takes more than 10).
let targets = [];
for (let i = 0; i < 600 && !targets.length && chromeExit === null; i++) {
  try { targets = (await (await fetch(`http://127.0.0.1:${debugPort}/json`)).json()).filter((t) => t.type === 'page'); } catch {}
  if (!targets.length) await new Promise((r) => setTimeout(r, 100));
}
if (!targets.length) {
  console.error(`Chrome did not come up (${chromeExit === null ? 'no page in 60 s' : 'exited: ' + chromeExit}); ${CHROME}`);
  if (chromeErr) console.error(chromeErr);
  process.exit(2);
}
const ws = new WebSocket(targets[0].webSocketDebuggerUrl);
await new Promise((r) => ws.addEventListener('open', r));
let nextId = 0;
const waiting = new Map();
ws.addEventListener('message', (e) => { const m = JSON.parse(e.data); if (m.id && waiting.has(m.id)) { waiting.get(m.id)(m); waiting.delete(m.id); } });
const send = (method, params = {}) => new Promise((r) => { const id = ++nextId; waiting.set(id, r); ws.send(JSON.stringify({ id, method, params })); });
const evaluate = async (expression) => {
  const r = await send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true, timeout: 1_800_000 });
  if (r.result?.exceptionDetails) throw new Error(r.result.exceptionDetails.exception?.description || r.result.exceptionDetails.text);
  return r.result?.result?.value;
};
await send('Runtime.enable');
await send('Page.navigate', { url: `${base}/` });
for (let i = 0; i < 100; i++) {
  if (await evaluate('window.__ready === true').catch(() => false)) break;
  await new Promise((r) => setTimeout(r, 100));
}
const nonce = process.env.EXPLICIT_WGSL_COLD === '1' ? Date.now().toString(36) : '';
const only = (process.env.EXPLICIT_WGSL_ONLY || '').split(',').filter(Boolean);
// EXPLICIT_WGSL_PARALLEL=a,b,...: those modules (exact names) compiled at once, as a
// page's load does; prints each one's finish time from the start and the whole.
if (process.env.EXPLICIT_WGSL_PARALLEL) {
  const set = process.env.EXPLICIT_WGSL_PARALLEL.split(',').filter(Boolean);
  const p = await evaluate(`window.__parallel(${JSON.stringify(nonce)}, ${JSON.stringify(set)})`);
  for (const m of p.out.sort((a, b) => a.ms - b.ms)) console.log(`${m.err ? 'FAIL' : 'ok  '} ${m.name} ${m.kb.toFixed(0)} KB done at ${(m.ms / 1000).toFixed(2)} s${m.err ? ' ' + m.err : ''}`);
  console.log(`parallel total ${(p.ms / 1000).toFixed(2)} s for ${set.length} modules${nonce ? ' (cold: nonce ' + nonce + ')' : ''}`);
  process.exit(p.out.some((m) => m.err) ? 1 : 0);
}
// One module per call, each printed as it finishes (a long cold compile shows progress).
const names = JSON.parse(MANIFEST).map((m) => m.name)
  .filter((n) => !only.length || only.some((o) => n.includes(o)));
const r = { out: [], errors: [] };
let bad = 0;
for (const name of names) {
  const one = await evaluate(`window.__run(${JSON.stringify(nonce)}, ${JSON.stringify([name])}, true, ${process.env.EXPLICIT_WGSL_MODULES_ONLY === '1'})`);
  if (r.adapter === undefined) {
    r.adapter = one.adapter;
    console.log(`Chrome WebGPU: ${one.adapter}; workgroup storage ${one.limits.wg} B, invocations ${one.limits.inv}`);
  }
  r.errors.push(...one.errors);
  for (const m of one.out) {
    r.out.push(m);
    const fail = m.errors.length || m.pipeline || m.scope;
    if (fail) bad++;
    console.log(`${fail ? 'FAIL' : 'ok  '} ${m.name} ${m.kb.toFixed(0)} KB ${(m.ms / 1000).toFixed(2)} s${m.errors.length ? ' ' + m.errors.slice(0, 3).join(' | ') : ''}${m.pipeline ? ' pipeline: ' + m.pipeline : ''}${m.scope ? ' scope: ' + m.scope : ''}`);
  }
}
if (r.errors.length) { bad++; console.log('device errors:', r.errors.slice(0, 5)); }
console.log(`compile total ${(r.out.reduce((a, m) => a + m.ms, 0) / 1000).toFixed(2)} s${nonce ? ' (cold: nonce ' + nonce + ')' : ''}`);
console.log(bad ? `${bad} failed` : `all ${r.out.length} modules compile in Chrome`);
process.exit(bad ? 1 : 0);
