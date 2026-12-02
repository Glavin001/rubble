// Where every millisecond of a browser frame goes: headless Chrome (the system's, real
// WebGPU on this machine's GPU) loads a page, runs its own real-time loop, and records
//   - the page's visibility and rAF rate (asserted: a hidden or throttled page runs rAF at
//     ~1 Hz and every number would be wrong),
//   - per frame: the rAF callbacks' JS time, the World's host spans from Rust
//     (engine_webgpu::host_profile: world.step and its parts, sim.encode_dispatches,
//     world.poll; a span suspended by a JSPI GPU wait is kept apart), the page's named
//     spans (page.draw) — profiler.mjs,
//   - GPU timestamps per step and per phase (World gpuTiming, from the page's query),
//   - a Chrome trace (CDP Tracing: gpu, dawn, v8, User Timing, toplevel) with a table of
//     where each process's threads spent their time,
//   - optionally the kernel replay (every GPU dispatch of one step timed alone),
// and writes `summary.json`, `table.txt` and `trace.json` to the run's out directory.
//
// Run it through tools/webgpu-profile/run.sh (the GPU lock, the time limit, the repo's Node):
//   run.sh --page vehicle-lab.html --query 'mode=mountain&cars=8&terrain=ledges&timing=step' --name lab8
//   run.sh --page brick-ring-drive.html --query 'car=sedan&timing=phases' --replay 15 --name ring
// Options: --secs N (measured, default 10), --warm N (seconds before, default 5), --trace S
// (seconds of trace, default 3; 0: none), --replay REPS (0: none), --labels (debug groups),
// --size WxH, --peak (record every step from the moment the page is ready, no warm-up
// sleep, and write peaklog.json: tools/webgpu-profile/peak-gate.sh splits it at --warm),
// --size WxH, --out DIR (default <repo>/out/webgpu-profile/<name>), --startLimit S,
// --preload FILE (repeatable: a script run before the page's own, e.g.
// tools/webgpu-profile/pipeline-log.js, whose `window.__pipeLog` is saved in peaklog.json),
// --profileDir DIR (a Chrome profile kept between runs, so its shader cache is warm; default
// a fresh one each run: a cold load),
// --locked FROM,TO (frame-locked: the page opened with `record=1` steps one 1/60 s frame a
// call, each step's readback awaited; it is stepped to FROM s of simulated time unrecorded,
// then every step to TO s is recorded with its GPU ms: the late moments a real-time run
// never reaches in its window. With --peak.)
import { createServer } from 'node:http';
import { spawn } from 'node:child_process';
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync, existsSync, statSync, realpathSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, extname, join, normalize, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = dirname(fileURLToPath(import.meta.url));
const REPO = resolve(ROOT, '../../..');
const args = process.argv.slice(2);
const opt = (k, d) => { const i = args.indexOf(k); return i >= 0 ? args[i + 1] : d; };
const PAGE = opt('--page', 'vehicle-lab.html');
const QUERY = opt('--query', '');
const NAME = opt('--name', PAGE.replace(/\.html$/, ''));
const OUT = resolve(opt('--out', join(REPO, 'out', 'webgpu-profile', NAME)));
const SECS = Number(opt('--secs', '10'));
const WARM = Number(opt('--warm', '5'));
const TRACE = Number(opt('--trace', '3'));
const REPLAY = Number(opt('--replay', '0'));
const [W, H] = opt('--size', '1280x720').split('x').map(Number);
const LIMIT_MIN = Number(opt('--limit', '10'));
const PRELOADS = args.flatMap((a, i) => (a === '--preload' ? [args[i + 1]] : []));
const PROFILE_DIR = opt('--profileDir', null);
const LOCKED = opt('--locked', null)?.split(',').map(Number) ?? null;
// --eval FILE: an expression (a promise is awaited) evaluated once the page is ready, before
// anything is measured; its JSON result is printed and saved as summary.json `eval`.
const EVAL = opt('--eval', null);
// --planLog: the rigid plan's per-step inputs and choices (profiler planLog), saved in
// peaklog.json `planLog` with the counters each poll brought back (`counts`).
const PLAN_LOG = args.includes('--planLog');
const CHROME = process.env.CHROME || (process.platform === 'darwin'
  ? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome' : 'google-chrome');
mkdirSync(OUT, { recursive: true });
setTimeout(() => { console.error(`time limit (${LIMIT_MIN} min)`); process.exit(9); }, LIMIT_MIN * 60_000).unref();

const TYPES = { '.html': 'text/html', '.mjs': 'text/javascript', '.js': 'text/javascript', '.json': 'application/json', '.wasm': 'application/wasm', '.png': 'image/png', '.dds': 'application/octet-stream' };
const server = createServer((req, res) => {
  const p = decodeURIComponent(new URL(req.url, 'http://x').pathname);
  const path = normalize(join(ROOT, p));
  if (!path.startsWith(ROOT) || !existsSync(path) || statSync(path).isDirectory()) { res.writeHead(404).end(); return; }
  // Cross-origin isolated (COOP + COEP): performance.now() at 5 µs instead of 100 µs, so
  // host spans are measurable. Every asset is same-origin; set COEP=credentialless if a
  // page ever loads a cross-origin one.
  res.writeHead(200, { 'content-type': TYPES[extname(path)] || 'application/octet-stream', 'cache-control': 'no-store',
    'cross-origin-opener-policy': 'same-origin', 'cross-origin-embedder-policy': process.env.COEP || 'require-corp',
    'cross-origin-resource-policy': 'same-origin' });
  res.end(readFileSync(realpathSync(path)));
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));
const base = `http://127.0.0.1:${server.address().port}`;

// Timestamps unquantised (developer features; Dawn's timestamp_quantization off) and the
// unsafe APIs (the experimental timestamp features, to report what exists). No flag here
// changes the work the page does.
const profile = PROFILE_DIR ? (mkdirSync(resolve(PROFILE_DIR), { recursive: true }), resolve(PROFILE_DIR)) : mkdtempSync(join(tmpdir(), 'rubble-profile-chrome-'));
const debugPort = 9300 + Math.floor(Math.random() * 500);
const chrome = spawn(CHROME, [
  '--headless=new', `--remote-debugging-port=${debugPort}`, `--user-data-dir=${profile}`,
  '--enable-unsafe-webgpu', '--enable-webgpu-developer-features',
  '--enable-dawn-features=allow_unsafe_apis', '--disable-dawn-features=timestamp_quantization',
  `--window-size=${W},${H}`, '--no-first-run', '--no-default-browser-check',
  '--disable-background-timer-throttling', '--disable-renderer-backgrounding', '--disable-backgrounding-occluded-windows', 'about:blank',
], { stdio: 'ignore', detached: true });
const cleanup = () => { try { process.kill(-chrome.pid, 'SIGKILL'); } catch {} try { chrome.kill('SIGKILL'); } catch {} if (!PROFILE_DIR) try { rmSync(profile, { recursive: true, force: true, maxRetries: 3 }); } catch {} };
// The browser goes down with this process on every exit path (a normal exit, a thrown
// error, a time cap's SIGALRM, the GPU lock's SIGTERM, Ctrl-C): it runs in a process group
// of its own (detached) and the whole group is killed, so no headless Chrome outlives its
// run and drives the GPU outside the lock (an orphan did, 2026-12-01). A SIGKILL to this
// process cannot be caught: the shell wrappers kill the run's browser by its profile path.
process.on('exit', cleanup);
for (const sig of ['SIGTERM', 'SIGINT', 'SIGHUP', 'SIGALRM']) process.on(sig, () => { cleanup(); process.exit(128 + ({ SIGHUP: 1, SIGINT: 2, SIGALRM: 14, SIGTERM: 15 })[sig]); });

let targets = [];
for (let i = 0; i < 100 && !targets.length; i++) {
  try { targets = (await (await fetch(`http://127.0.0.1:${debugPort}/json`)).json()).filter((t) => t.type === 'page'); } catch {}
  if (!targets.length) await new Promise((r) => setTimeout(r, 100));
}
const browserWs = (await (await fetch(`http://127.0.0.1:${debugPort}/json/version`)).json()).webSocketDebuggerUrl;
const connect = async (url) => {
  const ws = new WebSocket(url);
  await new Promise((r) => ws.addEventListener('open', r));
  let nextId = 0; const waiting = new Map(); const listeners = [];
  ws.addEventListener('message', (e) => {
    const m = JSON.parse(e.data);
    if (m.id && waiting.has(m.id)) { waiting.get(m.id)(m); waiting.delete(m.id); }
    for (const l of listeners) l(m);
  });
  const send = (method, params = {}) => new Promise((r) => { const id = ++nextId; waiting.set(id, r); ws.send(JSON.stringify({ id, method, params })); });
  return { send, on: (f) => listeners.push(f) };
};
const page = await connect(targets[0].webSocketDebuggerUrl);
const browser = await connect(browserWs);
const pageErrors = [];
page.on((m) => {
  if (m.method === 'Runtime.exceptionThrown') pageErrors.push(m.params.exceptionDetails.exception?.description || m.params.exceptionDetails.text);
  if (m.method === 'Runtime.consoleAPICalled' && m.params.type === 'error') pageErrors.push(m.params.args.map((a) => a.value ?? a.description).join(' '));
});
const evaluate = async (expression) => {
  const r = await page.send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true, timeout: 300_000 });
  if (r.result?.exceptionDetails) throw new Error(r.result.exceptionDetails.exception?.description || r.result.exceptionDetails.text);
  return r.result?.result?.value;
};
await page.send('Runtime.enable');
await page.send('Page.enable');
for (const f of PRELOADS) await page.send('Page.addScriptToEvaluateOnNewDocument', { source: readFileSync(resolve(f), 'utf8') });
await page.send('Emulation.setDeviceMetricsOverride', { width: W, height: H, deviceScaleFactor: 1, mobile: false });

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const Q = LOCKED ? [QUERY, 'record=1'].filter(Boolean).join('&') : QUERY;
const url = `${base}/${PAGE}${Q ? `?${Q}` : ''}`;
console.log(`profile ${NAME}: ${url}`);
await page.send('Page.navigate', { url });
const t0 = Date.now();
for (;;) {
  await sleep(250);
  const err = await evaluate('window.__failed ? String(window.__failed) : (document.getElementById("err")?.textContent || "")').catch(() => '');
  if (err) throw new Error(`page error: ${err}\n${pageErrors.join('\n')}`);
  if (await evaluate('window.__ready === true && !!window.__rubbleProfiler').catch(() => false)) break;
  if (Date.now() - t0 > Number(opt('--startLimit', '180')) * 1000) {
    // (Where the load stood: the page's own text and the last pipelines it asked for, with
    // their start time and duration (-1: still compiling), pipeline-log.js.)
    const where = await evaluate(`JSON.stringify({ text: (document.body?.innerText || '').slice(-400), pipes: (window.__pipeLog || []).slice(-6).map((r) => [r[0], r[1], Math.round(r[2]), Math.round(r[3])]) })`).catch((e) => String(e));
    throw new Error(`the page did not start\n${where}\n${pageErrors.join('\n')}`);
  }
}
const readyS = (Date.now() - t0) / 1000;
// --peak (not frame-locked): record from the moment the page is ready, before the checks
// below (they take about a second, and the page steps meanwhile: those first steps are
// part of the first-load window).
const PEAK_EARLY = args.includes('--peak') && !LOCKED;
const stepsAtReady = PEAK_EARLY ? await evaluate('window.__world?.stepCount?.() ?? null').catch(() => null) : null;
if (PEAK_EARLY) await evaluate('window.__rubbleProfiler.start(false)');

// The adapter: what this browser's WebGPU offers for timing.
const adapter = await evaluate(`(async () => { const a = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  const i = a.info || {}; return { vendor: i.vendor, architecture: i.architecture, description: i.description,
  features: [...a.features].sort(), userAgent: navigator.userAgent, jspi: 'Suspending' in WebAssembly }; })()`);

// Timer resolution: without cross-origin isolation Chrome rounds performance.now() to 0.1 ms
// and every host span reads 0.0 or 0.1. Measured, and refused unless isolated.
const timer = await evaluate(`(() => { const d = new Set(); let a = performance.now();
  for (let i = 0; i < 200000 && d.size < 50; i++) { const b = performance.now(); if (b > a) { d.add(+(b - a).toFixed(4)); a = b; } }
  return { crossOriginIsolated: self.crossOriginIsolated, resolutionMs: Math.min(...d) }; })()`);
console.log(`  crossOriginIsolated ${timer.crossOriginIsolated}, performance.now() resolution ${timer.resolutionMs} ms`);
if (!timer.crossOriginIsolated && !args.includes('--allow-coarse-timer')) throw new Error('the page is not cross-origin isolated: performance.now() is 0.1 ms coarse (COOP/COEP headers missing)');

// Visibility and the rAF rate, before anything is measured.
const raf = await evaluate(`new Promise((done) => { let n = 0; const t0 = performance.now();
  const f = () => { n++; if (performance.now() - t0 < 1000) requestAnimationFrame(f); else done({ hz: n * 1000 / (performance.now() - t0), visibility: document.visibilityState }); };
  requestAnimationFrame(f); })`);
console.log(`  ready in ${readyS.toFixed(1)} s; ${raf.visibility}, rAF ${raf.hz.toFixed(0)} Hz; ${adapter.description || adapter.vendor}`);
// --peak: a slow page (GPU-bound, rAF below 30 Hz) is still measured, and its rAF is reported;
// a hidden or throttled one (about 1 Hz) is refused all the same.
if (raf.visibility !== 'visible' || raf.hz < (args.includes('--peak') ? 5 : 30)) throw new Error(`the page is ${raf.visibility} at ${raf.hz.toFixed(1)} Hz rAF: timing would be throttled`);

const PEAK = args.includes('--peak');
if (args.includes('--labels')) await evaluate('window.__rubbleProfiler.setDebugLabels(true)');
if (PLAN_LOG) console.log(`  rigid plan log: ${await evaluate('window.__rubbleProfiler.planLog(true)')}`);
let evalResult = null;
if (EVAL) {
  evalResult = await evaluate(readFileSync(resolve(EVAL), 'utf8'));
  console.log(`  eval ${EVAL}: ${JSON.stringify(evalResult)}`);
}
// The steps the page took before the recording started (none, unless it steps while loading).
const stepsBefore = PEAK_EARLY ? stepsAtReady : await evaluate('window.__world?.stepCount?.() ?? null').catch(() => null);
let locked = null;
let traceFile = null;
const traceTable = [];
if (LOCKED) {
  // Frame-locked: unrecorded to FROM, then recorded to TO (simulated seconds).
  const [from, to] = LOCKED;
  const run = (until) => evaluate(`(async () => { const w0 = performance.now(); let r = null, n = 0;
    do { r = await window.__rec.frame(60); n++; if (r?.failed) break; } while ((r?.t ?? 1e9) < ${until});
    return { t: r?.t ?? null, frames: n, wallS: (performance.now() - w0) / 1000, failed: r?.failed ?? null }; })()`);
  const a = await run(from);
  console.log(`  frame-locked to t=${a.t?.toFixed(2)} s in ${a.wallS.toFixed(1)} s (unrecorded)`);
  await evaluate(`window.__rubbleProfiler.start(false)`);
  const b = await run(to);
  console.log(`  frame-locked t=${a.t?.toFixed(2)} -> ${b.t?.toFixed(2)} s recorded in ${b.wallS.toFixed(1)} s`);
  locked = { from, to, reached: a.t, end: b.t, toFromS: a.wallS, recordS: b.wallS, failed: b.failed || a.failed };
} else await (async () => {
if (!PEAK) await sleep(WARM * 1000);
if (!PEAK_EARLY) await evaluate(`window.__rubbleProfiler.start(${TRACE > 0})`);
await evaluate('window.__cmdCount?.()');

// The trace: the last TRACE seconds of the measured window.
const measureMs = (SECS + (PEAK ? WARM : 0)) * 1000; // --peak records the warm-up window too
if (TRACE > 0) await sleep(Math.max(0, measureMs - TRACE * 1000));
else await sleep(measureMs);
if (TRACE > 0) {
  const cats = ['gpu', 'dawn', 'v8', 'blink.user_timing', 'toplevel', 'devtools.timeline', 'disabled-by-default-gpu.dawn', 'disabled-by-default-devtools.timeline', 'gpu.dawn', 'webgpu', 'renderer.scheduler', 'viz'];
  await browser.send('Tracing.start', { transferMode: 'ReturnAsStream', traceConfig: { includedCategories: cats, recordMode: 'recordContinuously' } });
  await sleep(TRACE * 1000);
  const done = new Promise((r) => browser.on((m) => { if (m.method === 'Tracing.tracingComplete') r(m.params); }));
  await browser.send('Tracing.end');
  const { stream } = await done;
  let text = '';
  for (;;) {
    const r = await browser.send('IO.read', { handle: stream, size: 1 << 20 });
    text += r.result.base64Encoded ? Buffer.from(r.result.data, 'base64').toString() : r.result.data;
    if (r.result.eof) break;
  }
  await browser.send('IO.close', { handle: stream });
  traceFile = join(OUT, 'trace.json');
  writeFileSync(traceFile, text);
  traceTable.push(...analyzeTrace(JSON.parse(text)));
}
})();
// (--preload tools/webgpu-profile/command-count.js: the WebGPU calls of the measured window.)
const commands = await evaluate('window.__cmdCount?.() ?? null').catch(() => null);
const summary = await evaluate('window.__rubbleProfiler.summary()');
// What the page's World runs, from its own state (WebWorld.runConfig; an older build: null).
const runConfig = await evaluate('(() => { try { return JSON.parse(window.__world?.runConfig?.() ?? "null"); } catch { return null; } })()').catch(() => null);
const pipeLog = await evaluate('window.__pipeLog ?? null').catch(() => null);
const loadTimes = await evaluate('window.__loadTimes ?? null').catch(() => null);
const planLog = PLAN_LOG ? await evaluate('window.__rubbleProfiler.planLogDrain()') : null;
if (PEAK) writeFileSync(join(OUT, 'peaklog.json'), JSON.stringify({ ...(await evaluate('window.__rubbleProfiler.recording()')), pipeLog, runConfig, stepsBefore, locked, readyS, loadTimes, planLog }));
await evaluate('window.__rubbleProfiler.stop()');
let replay = null;
if (REPLAY > 0) {
  replay = await evaluate(`window.__rubbleProfiler.replay(${REPLAY})`);
  if (replay?.error) console.log(`  kernel replay: ${replay.error}`);
}
const pageState = await evaluate('JSON.stringify(window.__state?.() ?? null)').then((s) => JSON.parse(s)).catch(() => null);

const result = {
  name: NAME, page: PAGE, query: QUERY, at: new Date().toISOString(), readyS, raf, timer, adapter,
  flags: { labels: args.includes('--labels'), warmS: WARM, secs: SECS, traceS: TRACE, locked: LOCKED, profileDir: PROFILE_DIR, preloads: PRELOADS },
  summary, trace: traceTable, replay, pageErrors: pageErrors.slice(0, 20), pageState, runConfig, locked, stepsBefore, commands, eval: evalResult,
};
writeFileSync(join(OUT, 'summary.json'), JSON.stringify(result, null, 1));
const table = textTable(result);
writeFileSync(join(OUT, 'table.txt'), table);
console.log(table);
console.log(`  wrote ${OUT}/summary.json, table.txt${traceFile ? ', trace.json' : ''}`);
process.exit(0);

/** Per process and thread, the trace's complete events by self-inclusive time (top 12 each). */
function analyzeTrace(trace) {
  const ev = Array.isArray(trace) ? trace : trace.traceEvents || [];
  const pname = new Map(), tname = new Map();
  for (const e of ev) if (e.ph === 'M') {
    if (e.name === 'process_name') pname.set(e.pid, e.args?.name);
    if (e.name === 'thread_name') tname.set(`${e.pid}:${e.tid}`, e.args?.name);
  }
  let lo = Infinity, hi = -Infinity;
  for (const e of ev) if (e.ts) { if (e.ts < lo) lo = e.ts; if (e.ts > hi) hi = e.ts; }
  const spanUs = hi > lo ? hi - lo : 1;
  const per = new Map(); const open = new Map();
  const add = (e, dur) => {
    const key = `${pname.get(e.pid) || e.pid} / ${tname.get(`${e.pid}:${e.tid}`) || e.tid}`;
    if (!per.has(key)) per.set(key, new Map());
    const m = per.get(key); const k = `${e.name}`;
    const v = m.get(k) || { ms: 0, n: 0, cat: e.cat }; v.ms += dur / 1000; v.n++; m.set(k, v);
  };
  for (const e of ev) {
    if (e.ph === 'X' && e.dur != null) add(e, e.dur);
    else if (e.ph === 'B') { const k = `${e.pid}:${e.tid}`; if (!open.has(k)) open.set(k, []); open.get(k).push(e); }
    else if (e.ph === 'E') { const s = open.get(`${e.pid}:${e.tid}`)?.pop(); if (s) add(s, e.ts - s.ts); }
  }
  const rows = [];
  for (const [thread, m] of per) {
    const top = [...m].sort((a, b) => b[1].ms - a[1].ms).slice(0, 12);
    if (!top.length || top[0][1].ms < 1) continue;
    rows.push({ thread, events: top.map(([name, v]) => ({ name, cat: v.cat, msPerSecond: v.ms / (spanUs / 1e6), count: v.n })) });
  }
  return rows.sort((a, b) => b.events[0].msPerSecond - a.events[0].msPerSecond).slice(0, 10);
}

function textTable(r) {
  const s = r.summary; const f = (x) => (x ?? 0).toFixed(3);
  const L = [];
  L.push(`${r.name}: ${r.page}?${r.query}`);
  L.push(`  ${r.adapter.description || r.adapter.vendor} · ${r.raf.visibility} · rAF ${s.rafHz.toFixed(1)} Hz · ${s.frames} frames in ${s.seconds.toFixed(1)} s · ${s.stepsTimed} GPU-timed steps`);
  L.push(`  host timer: crossOriginIsolated ${r.timer.crossOriginIsolated}, resolution ${r.timer.resolutionMs} ms`);
  L.push(`  timestamp features: ${r.adapter.features.filter((x) => x.includes('timestamp')).join(', ') || 'none'}`);
  L.push('  per display frame (ms)            median      p90      max');
  const row = (k, v) => L.push(`    ${k.padEnd(32)} ${f(v.median).padStart(7)} ${f(v.p90).padStart(8)} ${f(v.max).padStart(8)}`);
  row('frame interval (dt)', s.frameDt);
  row('JS in rAF callbacks', s.js);
  for (const [k, v] of Object.entries(s.host).sort((a, b) => b[1].median - a[1].median)) row(`  ${k}`, v);
  for (const [k, v] of Object.entries(s.page)) row(`  ${k}`, v);
  row('  other JS', s.jsOther);
  if (s.suspendedMs.max > 0) row('suspended in GPU waits (JSPI)', s.suspendedMs);
  L.push('  GPU per step (ms)');
  row('step (timestamps)', s.gpuStep);
  for (const [k, v] of Object.entries(s.gpuSegments).sort((a, b) => b[1].median - a[1].median).slice(0, 20)) row(`  ${k}`, v);
  if (r.trace.length) {
    L.push('  trace: busiest threads (ms per second of trace)');
    for (const t of r.trace.slice(0, 6)) {
      L.push(`    ${t.thread}`);
      for (const e of t.events.slice(0, 6)) L.push(`      ${e.name.slice(0, 48).padEnd(48)} ${e.msPerSecond.toFixed(2).padStart(8)}  (${e.count})`);
    }
  }
  if (r.replay?.table) L.push(r.replay.table);
  return L.join('\n') + '\n';
}
