// Where a browser frame's milliseconds go: the pages' profiler panel and the headless
// harness (tools/webgpu-profile/run.sh) read the same numbers from here.
//
//   import { attachProfiler } from './profiler.mjs';
//   const prof = attachProfiler(() => W?.world, { parent: controlsElement });
//   prof.span('page.draw', () => draw(...));   // page work worth naming
//
// Per display frame it keeps: the rAF callbacks' JS time, the World's host spans (Rust,
// engine_webgpu::host_profile: world.step and its parts, sim.encode_dispatches, world.poll,
// ...), the page's named spans, and the GPU times of the steps whose results arrived
// (World gpuTiming 'step' or 'phases'). A span that waited on the GPU through JSPI (it
// suspended to the event loop) is counted apart, never inside the frame's JS time.
// Kernel replay (WgpuSim::kernel_replay) runs from here with the page's frame loop held.
// No physics here: the numbers come from Rust; this file collects and shows them.
import { setHostProfile, hostSpans, wasmExports } from './rubble-world.mjs';

const median = (a) => { if (!a.length) return 0; const s = [...a].sort((x, y) => x - y); return s[(s.length - 1) >> 1]; };
const quant = (a, q) => { if (!a.length) return 0; const s = [...a].sort((x, y) => x - y); return s[Math.min(s.length - 1, Math.round((s.length - 1) * q))]; };
const stat = (a) => ({ median: median(a), p90: quant(a, 0.9), max: a.length ? Math.max(...a) : 0, n: a.length });

let installed = null;

/**
 * Attach the profiler to a page whose World is `getWorld()` (a getter: pages that restart
 * build a new World). `opts.parent`: where the panel's toggle goes (a UI control, so the
 * profiler never needs a URL flag); `opts.keep`: frames kept (default 600); `opts.device`:
 * a getter of the World's GPUDevice, for the recording's draw-overlap fences (none without).
 */
export function attachProfiler(getWorld, opts = {}) {
  if (installed) return installed;
  const keep = opts.keep ?? 600;
  const frames = [];
  let on = false, measures = false, held = null, cur = null, wrapped = new WeakSet();
  const rafNative = window.requestAnimationFrame.bind(window);
  const pageSpans = new Map();
  let gpuPending = [];
  // The whole recording, unbounded by `keep` (capped at LOG_CAP): one entry per timed step
  // and per display frame, so a run can report its peak, not only its median
  // (tools/webgpu-profile/peak-gate.sh). `t` is seconds since start().
  const LOG_CAP = 200000;
  let log = { steps: [], frames: [], calls: [], draws: [], fences: [], t0: 0 }, logT0 = 0;
  // The drawing's overlap with the next frame's steps (measurement only, while recording):
  // the page reports each picture's GPU interval (drawTimes) and, before the first step a
  // frame takes, a fence: an empty timed pass submitted on its own, whose begin timestamp
  // is where the queue reached that frame's steps. A picture still on the GPU past that
  // point overlaps the step's timed passes (the GPU shares itself, or the step waits on the
  // picture's reads), and its time lands in the step's timestamps. Timestamps are kept as
  // ms from the first one seen (one device: one clock).
  let gpuBase = null;
  const gpuMs = (raw) => { if (gpuBase === null) gpuBase = raw; return Number(raw - gpuBase) / 1e6; };
  let fence = null;
  // Whether the fence is submitted (on by default; ?fence=0 or the panel's checkbox: off, to
  // record the step without it, the A/B that shows what the fence changes).
  let fenceOn = new URLSearchParams(location.search).get('fence') !== '0';

  // Every rAF callback timed; callbacks of one display frame share its timestamp.
  window.requestAnimationFrame = (cb) => rafNative((now) => {
    if (held) { held.push(cb); return; }
    if (!on) { cb(now); return; }
    if (!cur || cur.now !== now) { finishFrame(); cur = { now, js: 0, callbacks: 0, drew: 0 }; }
    const t0 = performance.now();
    try { cb(now); } finally { cur.js += performance.now() - t0; cur.callbacks++; }
  });

  // The World's frames carry their steps' GPU times: read them as the page polls.
  // Each step call is logged too (measurement only: the call is forwarded unchanged):
  // its index, when it was taken and its host ms, so a step's GPU time can be joined
  // with the frame that took it (several steps a frame: catch-up) and with a pipeline
  // created during it (tools/webgpu-profile/pipeline-log.js).
  let stepsInFrame = 0;
  function watchWorld() {
    const w = getWorld?.();
    if (!w || wrapped.has(w)) return;
    wrapped.add(w);
    if (typeof w.step === 'function' && typeof w.stepCount === 'function') {
      const step = w.step.bind(w);
      w.step = (...a) => {
        if (!on) return step(...a);
        const i = w.stepCount();
        if (fenceOn && cur && stepsInFrame === 0 && (typeof w.canStep !== 'function' || w.canStep())) fenceBefore(i);
        const t0 = performance.now();
        const r = step(...a);
        if (r !== false) {
          stepsInFrame++;
          if (log.calls.length < LOG_CAP) log.calls.push([i, +(t0 - logT0).toFixed(3), +(performance.now() - t0).toFixed(3)]);
        }
        return r;
      };
    }
    const poll = w.poll.bind(w);
    w.poll = () => {
      const f = poll();
      if (on) { try { for (const t of f.gpuTimes() || []) gpuPending.push(t); } catch {} }
      return f;
    };
  }

  // The fence before the first step of a frame (see gpuBase): an empty pass with both
  // timestamps, in a submission of its own, on the World's device (opts.device()). Skipped
  // while its pipeline compiles or all 8 read slots are out.
  function fenceBefore(stepIndex) {
    const device = opts.device?.();
    if (!device || !device.features.has('timestamp-query')) return;
    if (!fence || fence.device !== device) {
      const f = { device, pipe: null, free: [] };
      fence = f;
      const module = device.createShaderModule({ label: 'profiler fence', code: '@compute @workgroup_size(1) fn main() {}' });
      device.createComputePipelineAsync({ label: 'profiler fence', layout: 'auto', compute: { module, entryPoint: 'main' } }).then((p) => { f.pipe = p; }, () => {});
      for (let k = 0; k < 8; k++) {
        f.free.push({ set: device.createQuerySet({ label: 'profiler fence', type: 'timestamp', count: 2 }),
          resolve: device.createBuffer({ label: 'profiler fence', size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC }),
          read: device.createBuffer({ label: 'profiler fence', size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }) });
      }
    }
    const f = fence;
    if (!f.pipe || !f.free.length) return;
    const q = f.free.pop();
    const enc = device.createCommandEncoder({ label: 'profiler fence' });
    const pass = enc.beginComputePass({ label: 'profiler fence', timestampWrites: { querySet: q.set, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } });
    pass.setPipeline(f.pipe);
    pass.dispatchWorkgroups(1);
    pass.end();
    enc.resolveQuerySet(q.set, 0, 2, q.resolve, 0);
    enc.copyBufferToBuffer(q.resolve, 0, q.read, 0, 16);
    device.queue.submit([enc.finish()]);
    const t = (cur.now - logT0) / 1000;
    q.read.mapAsync(GPUMapMode.READ).then(() => {
      const v = new BigUint64Array(q.read.getMappedRange().slice(0));
      q.read.unmap();
      if (f === fence) f.free.push(q);
      if (on && log.fences.length < LOG_CAP) log.fences.push([stepIndex, t, gpuMs(v[0]), gpuMs(v[1])]);
    }, () => { if (f === fence) f.free.push(q); });
  }

  // Per fence (the first step of a frame): how long the last picture drawn before that
  // frame was still on the GPU after the fence began (ms, 0 when it had finished; null when
  // that picture was not timed). `[[step index, overlap ms | null, picture end − fence
  // begin (ms, signed) | null]]`.
  function overlaps() {
    const drawnT = log.frames.filter((f) => f.d).map((f) => f.t);
    const byT = new Map(log.draws.map((d) => [d[0], d]));
    return log.fences.map(([i, t, b]) => {
      let lo = 0, hi = drawnT.length - 1, k = -1;
      while (lo <= hi) { const m = (lo + hi) >> 1; if (drawnT[m] < t) { k = m; lo = m + 1; } else hi = m - 1; }
      const d = k >= 0 ? byT.get(drawnT[k]) : null;
      if (!d) return [i, null, null];
      const gap = d[5] - b;
      return [i, +Math.max(0, gap).toFixed(4), +gap.toFixed(4)];
    });
  }

  function finishFrame() {
    if (!cur) {
      // Steps polled outside a display frame (a frame-locked page steps from a call, not
      // from rAF): logged at the time they arrived.
      if (on && gpuPending.length) {
        const t = (performance.now() - logT0) / 1000;
        for (const g of gpuPending) pushStep(t, g);
        gpuPending = [];
      }
      return;
    }
    const spans = JSON.parse(hostSpans());
    const host = {}; let suspendedMs = 0, suspended = 0;
    for (const s of spans) {
      if (s.y > 0) { suspended++; suspendedMs += s.d; host[`${s.n} (suspended)`] = (host[`${s.n} (suspended)`] || 0) + s.d; continue; }
      host[s.n] = (host[s.n] || 0) + s.d;
    }
    const page = Object.fromEntries(pageSpans); pageSpans.clear();
    const gpu = gpuPending; gpuPending = [];
    const prev = frames[frames.length - 1];
    if (on) {
      const t = (cur.now - logT0) / 1000;
      const top = Object.entries({ ...host, ...page }).sort((a, b) => b[1] - a[1]).slice(0, 6);
      // (dt: ms since the previous display frame; n: steps taken in this frame.)
      // (d: the frame drew a picture, when the page reports it: drawn().)
      if (log.frames.length < LOG_CAP) log.frames.push({ t, js: cur.js, spans: top, dt: prev ? +(cur.now - prev.now).toFixed(3) : 0, n: stepsInFrame, d: cur.drew });
      for (const g of gpu) pushStep(t, g);
    }
    stepsInFrame = 0;
    frames.push({ now: cur.now, dt: prev ? cur.now - prev.now : 0, js: cur.js, callbacks: cur.callbacks, host, page, suspended, suspendedMs,
      gpu: gpu.map((t) => ({ step: t.step, totalMs: t.totalMs, segments: t.segments })) });
    if (frames.length > keep) frames.shift();
    cur = null;
  }

  function pushStep(t, g) {
    const per = new Map();
    for (const [n, ms] of g.segments || []) per.set(n, (per.get(n) || 0) + ms);
    if (log.steps.length < LOG_CAP) log.steps.push({ t, step: g.step, ms: g.totalMs, seg: [...per].sort((a, b) => b[1] - a[1]) });
  }

  const api = {
    get on() { return on; },
    get frames() { return frames; },
    /** Start or stop recording; `withMeasures` also emits performance.measure per host span (traces). */
    start(withMeasures = false) { watchWorld(); measures = withMeasures; setHostProfile(true, measures); on = true; frames.length = 0; hostSpans(); logT0 = performance.now(); log = { steps: [], frames: [], calls: [], draws: [], fences: [], t0: logT0 }; },
    /**
     * Every timed step and frame since start(): `{ t0, steps: [{t, step, ms, seg}],
     * frames: [{t, js, spans, dt, n, d}], calls: [[step, t (ms since t0), host ms]],
     * draws: [[frame t, skin ms, shadow ms, picture ms, picture pass GPU begin ms, its end ms,
     * the drawing's first GPU begin ms]], fenceOn,
     * fences: [[step, frame t, GPU begin ms, GPU end ms]], overlap: [[step, ms, signed ms]] }`
     * (t0: performance.now() at start; calls: each step taken; d: the frame drew; draws and
     * fences: the drawing's overlap with the next frame's first step, see gpuBase).
     */
    recording() { finishFrame(); return { ...log, fenceOn, overlap: fenceOn ? overlaps() : null }; },
    get fence() { return fenceOn; },
    /** Submit the fence before each frame's first step while recording (default on). */
    setFence(v) { fenceOn = !!v; },
    /** The page drew a picture this frame. Returns the frame's token for drawTimes (null when not recording). */
    drawn() { if (!on || !cur) return null; cur.drew = 1; return (cur.now - logT0) / 1000; },
    /**
     * The picture of frame `token` (drawn()), timed on the GPU: `raw`, its timestamps
     * (BigUint64Array, ns) [skin begin, skin end, shadow begin, shadow end, picture begin, picture end].
     */
    drawTimes(token, raw) {
      // (An empty pass may leave its timestamps zero: a part not timed is null. The interval
      // is the picture pass's own, the last of the three.)
      if (!on || token == null || log.draws.length >= LOG_CAP || !raw[4] || raw[5] < raw[4]) return;
      const ms = (a, b) => (raw[a] && raw[b] >= raw[a] ? Number(raw[b] - raw[a]) / 1e6 : null);
      // (The drawing's first timestamp: the earliest written of the three passes' begins.)
      const first = [raw[0], raw[2], raw[4]].filter((x) => x && x <= raw[4]).reduce((a, b) => (b < a ? b : a));
      log.draws.push([token, ms(0, 1), ms(2, 3), ms(4, 5), gpuMs(raw[4]), gpuMs(raw[5]), gpuMs(first)]);
    },
    stop() { finishFrame(); on = false; setHostProfile(false, false); },
    reset() { frames.length = 0; hostSpans(); gpuPending = []; },
    /** Time page work `fn` as span `name` (also a performance.measure while recording). */
    span(name, fn) {
      if (!on) return fn();
      const t0 = performance.now();
      try { return fn(); } finally {
        const t1 = performance.now();
        pageSpans.set(name, (pageSpans.get(name) || 0) + (t1 - t0));
        if (measures) try { performance.measure(name, { start: t0, end: t1 }); } catch {}
      }
    },
    /** Aggregate of the kept frames: medians, p90s and max per key, plus rates. */
    summary() {
      finishFrame();
      const fr = frames.slice(1);
      const keys = (field) => [...new Set(fr.flatMap((f) => Object.keys(f[field])))];
      const col = (field, k) => fr.map((f) => f[field][k] || 0);
      const host = Object.fromEntries(keys('host').map((k) => [k, stat(col('host', k))]));
      const page = Object.fromEntries(keys('page').map((k) => [k, stat(col('page', k))]));
      const gpuTotal = fr.flatMap((f) => f.gpu.map((g) => g.totalMs));
      const segs = new Map();
      for (const f of fr) for (const g of f.gpu) {
        const per = new Map();
        for (const [n, ms] of g.segments || []) per.set(n, (per.get(n) || 0) + ms);
        for (const [n, ms] of per) { if (!segs.has(n)) segs.set(n, []); segs.get(n).push(ms); }
      }
      const steps = fr.reduce((a, f) => a + f.gpu.length, 0);
      const span = fr.length ? (fr[fr.length - 1].now - fr[0].now) / 1000 : 0;
      const hostTop = (f) => (f.host['world.step'] || 0) + (f.host['world.poll'] || 0);
      return {
        frames: fr.length, seconds: span, rafHz: span ? fr.length / span : 0, stepsTimed: steps,
        visibility: document.visibilityState, crossOriginIsolated: self.crossOriginIsolated,
        frameDt: stat(fr.map((f) => f.dt)),
        js: stat(fr.map((f) => f.js)),
        jsOther: stat(fr.map((f) => Math.max(0, f.js - hostTop(f) - Object.values(f.page).reduce((a, b) => a + b, 0)))),
        suspendedMs: stat(fr.map((f) => f.suspendedMs)),
        host, page,
        gpuStep: stat(gpuTotal),
        gpuSegments: Object.fromEntries([...segs].map(([n, a]) => [n, stat(a)])),
      };
    },
    /**
     * Kernel replay of the next step (WgpuSim::kernel_replay): holds the page's frame
     * loop, runs the replay through WebAssembly.promising (it waits on the GPU), releases
     * the loop. Returns the report (JSON object).
     */
    async replay(reps = 15) {
      const w = getWorld?.();
      if (!w) throw new Error('no world');
      if (!('Suspending' in WebAssembly)) throw new Error('kernel replay needs JSPI (Chrome 137+)');
      const wasm = await wasmExports();
      const raw = wasm.webworld_kernelReplayRun;
      if (!raw) throw new Error('this wasm build has no kernelReplayRun');
      held = [];
      // Let the frame in flight finish its callbacks before borrowing the world.
      await new Promise((r) => setTimeout(r, 50));
      try {
        await WebAssembly.promising(raw)(w.__wbg_ptr, reps);
        return JSON.parse(w.kernelReplayResult());
      } finally {
        const q = held; held = null;
        for (const cb of q) window.requestAnimationFrame(cb);
      }
    },
    /** Name the step's GPU work after the plan (debug groups `phase/kernel`, for GPU traces). */
    setDebugLabels(v) { getWorld?.()?.setDebugLabels(v); },
    setGpuTiming(mode) { getWorld?.()?.setGpuTiming(mode); },
  };
  installed = api;
  window.__rubbleProfiler = api;
  if (opts.parent) panel(api, opts.parent);
  return api;
}

const f2 = (x) => (x ?? 0).toFixed(2);

/** The in-page panel: a toggle in `parent`, a live table of the breakdown. */
function panel(prof, parent) {
  const btn = document.createElement('button');
  btn.textContent = 'Profiler';
  btn.title = 'Where each frame’s milliseconds go: JS, the World’s host work (Rust), the GPU per step and phase. Kernel replay times every GPU dispatch of one step alone.';
  const box = document.createElement('div');
  box.id = 'rubble-profiler';
  box.hidden = true;
  box.style.cssText = 'position:fixed;right:8px;bottom:8px;z-index:50;max-height:70vh;overflow:auto;font:11px/1.35 ui-monospace,monospace;background:rgba(10,12,16,.88);color:#dfe6ee;padding:8px 10px;border-radius:6px;min-width:300px;max-width:min(560px,calc(100vw - 32px))';
  box.innerHTML = `<div style="display:flex;gap:6px;flex-wrap:wrap;align-items:center;margin-bottom:6px">
    <b style="margin-right:auto">Profiler</b>
    <label title="GPU timestamps per step: one span, or a pass per phase (the split itself adds a little GPU time)">GPU <select data-k="timing"><option value="off">off</option><option value="step" selected>step</option><option value="phases">phases</option></select></label>
    <label title="Name every dispatch phase/kernel in GPU captures (no change to the work)"><input type="checkbox" data-k="labels"> labels</label>
    <label title="While profiling: an empty timed pass, submitted on its own just before each frame's first World step (part of the measurement: without it that step's timestamps can include GPU time that is not the step's, docs/profiling-webgpu.md). Off only to show that difference (URL: fence=0). No change to the physics."><input type="checkbox" data-k="fence"> fence</label>
    <button data-k="replay" title="Replay the next step one dispatch at a time (15 reps each) and time every kernel alone. Holds the page for a moment; the simulation is left exactly as it was.">Kernel replay</button>
    <button data-k="copy" title="Copy the breakdown as JSON">Copy</button></div><pre data-k="out" style="margin:0;white-space:pre-wrap"></pre><pre data-k="rep" style="margin:6px 0 0;white-space:pre"></pre>`;
  document.body.append(box);
  parent.append(btn);
  const q = (k) => box.querySelector(`[data-k="${k}"]`);
  let timer = null;
  btn.onclick = () => {
    box.hidden = !box.hidden;
    if (!box.hidden) { prof.start(false); prof.setGpuTiming(q('timing').value); timer = setInterval(render, 500); }
    else { clearInterval(timer); prof.stop(); }
  };
  q('timing').onchange = (e) => prof.setGpuTiming(e.target.value);
  q('labels').onchange = (e) => prof.setDebugLabels(e.target.checked);
  q('fence').checked = prof.fence;
  q('fence').onchange = (e) => {
    prof.setFence(e.target.checked);
    const u = new URLSearchParams(location.search);
    if (e.target.checked) u.delete('fence'); else u.set('fence', '0');
    history.replaceState(null, '', `${location.pathname}?${u}`);
  };
  q('copy').onclick = () => navigator.clipboard?.writeText(JSON.stringify(prof.summary(), null, 1));
  q('replay').onclick = async () => {
    q('rep').textContent = 'replaying…';
    try { const r = await prof.replay(15); q('rep').textContent = r.error ? `replay: ${r.error}` : r.table; }
    catch (e) { q('rep').textContent = `replay failed: ${e.message ?? e}`; }
  };
  function render() {
    const s = prof.summary();
    const rows = [
      self.crossOriginIsolated ? '' : 'not cross-origin isolated: performance.now() is 0.1 ms coarse (serve with COOP/COEP)',
      `frames ${s.frames} · rAF ${s.rafHz.toFixed(0)} Hz · ${s.visibility} · dt ${f2(s.frameDt.median)} ms`,
      `JS per frame ${f2(s.js.median)} ms (p90 ${f2(s.js.p90)}) · other JS ${f2(s.jsOther.median)}`,
      s.suspendedMs.median > 0 ? `suspended on GPU waits ${f2(s.suspendedMs.median)} ms` : '',
      'host (Rust)        median    p90',
      ...Object.entries(s.host).sort((a, b) => b[1].median - a[1].median).slice(0, 14).map(([k, v]) => `  ${k.padEnd(30)} ${f2(v.median).padStart(6)} ${f2(v.p90).padStart(6)}`),
      ...Object.entries(s.page).map(([k, v]) => `  ${k.padEnd(30)} ${f2(v.median).padStart(6)} ${f2(v.p90).padStart(6)}`),
      `GPU per step ${f2(s.gpuStep.median)} ms (p90 ${f2(s.gpuStep.p90)}, ${s.stepsTimed} steps)`,
      ...Object.entries(s.gpuSegments).sort((a, b) => b[1].median - a[1].median).slice(0, 12).map(([k, v]) => `  ${k.padEnd(30)} ${f2(v.median).padStart(6)} ${f2(v.p90).padStart(6)}`),
    ];
    q('out').textContent = rows.filter(Boolean).join('\n');
    prof.reset();
  }
}
