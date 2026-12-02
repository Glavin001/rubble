#!/usr/bin/env node
// The Chrome peak gate's numbers: per scenario, the PEAK GPU time of a physics step (not the
// median) against the real-time budget, from the browser harness's `--peak` recording.
//
//   node tools/webgpu-profile/peak-report.mjs OUT_DIR [--compare OLD_OUT_DIR] [--budget 8]
//
// OUT_DIR holds one folder per scenario run (each with summary.json and peaklog.json from
// `profile-webgpu.mjs --peak`) and a scenarios.json (name, scenario, car, page, query, warmS,
// locked, status). Writes OUT_DIR/summary.json and OUT_DIR/table.md. Nothing is dropped
// silently: steps before `warmS` (the first seconds after load) are the "first-load peak",
// reported with what their worst steps paid for and kept out of the verdict; every other
// step counts. A frame-locked row (`locked`) has no first-load window: every recorded step
// counts.
//
// Configuration: each row prints what its World ran, read from the page (WebWorld.runConfig:
// every car's self-collision candidates and triangles, surface contact, vehicle and rigid
// sleep, bit-exact, perf flags), not from the URL. A row whose cars have no self-collision
// FAILS loudly (AGENTS.md: the target holds with self-collision enabled).
import { readFileSync, writeFileSync, existsSync } from 'node:fs';
import { join } from 'node:path';

const args = process.argv.slice(2);
const opt = (k, d) => { const i = args.indexOf(k); return i >= 0 ? args[i + 1] : d; };
const OUT = args.find((a, i) => !a.startsWith('--') && (i === 0 || !args[i - 1].startsWith('--')));
if (!OUT) { console.error('usage: peak-report.mjs OUT_DIR [--compare OLD_OUT_DIR] [--budget MS]'); process.exit(2); }
const BUDGET = Number(opt('--budget', '8'));
const OLD = opt('--compare', null);
const RATE = 60; // World steps per simulated second (the pages' fixed step)

const sorted = (a) => [...a].sort((x, y) => x - y);
const quant = (s, q) => (s.length ? s[Math.min(s.length - 1, Math.max(0, Math.ceil(q * s.length) - 1))] : null);
const stats = (a) => {
  const s = sorted(a);
  return { n: s.length, median: quant(s, 0.5), p90: quant(s, 0.9), p99: quant(s, 0.99), max: s.length ? s[s.length - 1] : null };
};

/** What the row's World ran (runConfig), and whether self-collision is on for every car. */
function configOf(cfg) {
  if (!cfg) return { known: false, text: 'unverified (this build has no runConfig)' };
  const sc = cfg.selfColliders || [], tri = cfg.triangles || [];
  const n = cfg.vehicles ?? sc.length;
  const off = sc.map((c, k) => (c > 0 && (tri[k] ?? 0) > 0 ? -1 : k)).filter((k) => k >= 0);
  const selfOn = n > 0 && off.length === 0;
  const parts = [
    n ? `self-collision ${selfOn ? 'ON' : `OFF on ${off.length} of ${n} cars`} (${Math.min(...sc)}–${Math.max(...sc)} nodes, ${Math.min(...tri)}–${Math.max(...tri)} tris)` : 'no vehicles',
    `surface ${cfg.surface ? 'on' : 'off'}`,
    `vehicle sleep ${cfg.vehicleSleep ? 'on' : 'off'}`,
    `rigid sleep ${cfg.rigidSleep ? 'on' : 'off'}`,
    `bit-exact ${cfg.bitExact ? 'on' : 'off'}`,
    `perf flags 0x${(cfg.perfFlags ?? 0).toString(16)}`,
    ...(cfg.selfSplitUsed != null ? [`self split ${cfg.selfSplitUsed ? 'running' : 'not in last frame'}`] : []),
  ];
  // Which car the World runs (runConfig.cars: nodes, beams, fingerprint per vehicle).
  const kinds = [...new Map((cfg.cars || []).map((c) => [c.fingerprint, c])).values()];
  const car = kinds.length ? kinds.map((c) => `${c.nodes} nodes, ${c.beams} beams, #${c.fingerprint.slice(0, 8)}`).join(' + ') : null;
  if (car) parts.unshift(`car (World): ${car}`);
  return { known: true, selfOn, vehicles: n, car, fingerprints: kinds.map((c) => c.fingerprint), text: parts.join(', '), raw: cfg };
}

/**
 * Pipelines created after the simulation's first step (pipeline-log.js): synchronous ones
 * compile on Chrome's GPU-process main thread mid-run; async ones are compiles still in
 * flight. `firstStepAbs`: performance.now() of the first step (null: unknown).
 */
function pipelinesAfter(pipeLog, firstStepAbs) {
  if (!pipeLog || firstStepAbs == null) return null;
  const after = pipeLog.filter((r) => r[2] >= firstStepAbs);
  const sync = after.filter((r) => r[0] === 'compute' || r[0] === 'render');
  const asyncC = pipeLog.filter((r) => (r[0] === 'computeAsync' || r[0] === 'renderAsync') && (r[3] < 0 || r[2] + r[3] >= firstStepAbs));
  return {
    sync: sync.length, syncMs: sync.reduce((a, r) => a + r[3], 0), syncMax: sync.reduce((m, r) => (r[3] > (m?.[3] ?? -1) ? r : m), null),
    computeSync: sync.filter((r) => r[0] === 'compute').map((r) => ({ label: r[1], atMs: r[2] - firstStepAbs, ms: r[3] })),
    asyncInFlight: asyncC.map((r) => ({ label: r[1], startMs: r[2] - firstStepAbs, ms: r[3] })),
  };
}

/** Load-time compiles: async (warm-up) and synchronous pipelines before the first step. */
function loadCompiles(pipeLog, firstStepAbs) {
  if (!pipeLog) return null;
  const before = firstStepAbs == null ? pipeLog : pipeLog.filter((r) => r[2] < firstStepAbs);
  const asy = before.filter((r) => r[0] === 'computeAsync');
  const syn = before.filter((r) => r[0] === 'compute');
  const span = (rows) => (rows.length ? (Math.max(...rows.map((r) => r[2] + Math.max(0, r[3]))) - Math.min(...rows.map((r) => r[2]))) / 1000 : 0);
  return { asyncN: asy.length, asyncS: span(asy), asyncSumS: asy.reduce((a, r) => a + Math.max(0, r[3]), 0) / 1000, syncN: syn.length, syncSumS: syn.reduce((a, r) => a + r[3], 0) / 1000,
    slowest: [...asy, ...syn].sort((a, b) => b[3] - a[3]).slice(0, 3).map((r) => ({ kind: r[0], label: r[1], s: r[3] / 1000 })) };
}

/**
 * What each of the worst steps of the first-load window paid for. Per step: its simulated
 * time, the frame that took it (steps that frame: catch-up), its host ms, pipelines created
 * synchronously during its call or its frame, async compiles in flight, and its phases
 * against the measured window's medians. Primary cause, in order: (a) a synchronous pipeline
 * creation in its frame, (b) physics (a phase over 1.25 × its later median), (a') an async
 * compile in flight, (d) other. Catch-up (several steps in one frame) is shown, not counted
 * as a cause: a step's GPU time is its own passes' timestamps, and the second step of a
 * frame measured no slower than the first (`catchUp` below; first-load-peaks.md).
 */
function attribute(log, first, phaseMedian, measMedian) {
  const calls = new Map((log.calls || []).map(([i, t, ms]) => [i, { t, ms }]));
  const frames = log.frames || [];
  const fstart = frames.map((f) => f.t * 1000);
  const frameOf = (tMs) => { let lo = 0, hi = fstart.length - 1, k = -1; while (lo <= hi) { const m = (lo + hi) >> 1; if (fstart[m] <= tMs) { k = m; lo = m + 1; } else hi = m - 1; } return k; };
  const t0 = log.t0 ?? 0;
  const pipes = (log.pipeLog || []).map((r) => ({ kind: r[0], label: r[1], t: r[2] - t0, ms: r[3] }));
  const firstCallT = (log.calls || [])[0]?.[1] ?? Infinity;
  // World kernels created synchronously before the first recorded step that no async
  // compile warmed (a warm-up's are cache hits).
  const warmed = new Set(pipes.filter((p) => p.kind === 'computeAsync').map((p) => p.label));
  const worldSyncBefore = pipes.filter((p) => p.kind === 'compute' && p.t < firstCallT && !warmed.has(p.label) && !p.label.startsWith('explicit')).length;
  const rows = [...first].sort((a, b) => b.ms - a.ms).slice(0, 20).map((s) => {
    const c = calls.get(s.step);
    const fi = c ? frameOf(c.t) : -1;
    const f = fi >= 0 ? frames[fi] : null;
    const fEnd = fi >= 0 && fi + 1 < frames.length ? fstart[fi + 1] : (c ? c.t + 50 : 0);
    const inCall = c ? pipes.filter((p) => (p.kind === 'compute' || p.kind === 'render') && p.t >= c.t && p.t <= c.t + c.ms) : [];
    const inFrame = f ? pipes.filter((p) => (p.kind === 'compute' || p.kind === 'render') && p.t >= fstart[fi] && p.t < fEnd) : [];
    const flying = c ? pipes.filter((p) => (p.kind === 'computeAsync' || p.kind === 'renderAsync') && p.t <= c.t && (p.ms < 0 || p.t + p.ms >= c.t)) : [];
    const excess = s.seg.map(([n, ms]) => ({ name: n, ms, median: phaseMedian.get(n) ?? null }))
      .filter((p) => p.median != null && p.ms > 1.25 * p.median && p.ms - p.median > 0.3)
      .sort((a, b) => (b.ms - b.median) - (a.ms - a.median));
    const causes = [];
    // (A step taken before the recording started has no frame logged: its cause is read
    // from its phases like any other. An earlier 'a?' guess, "the World's synchronous
    // kernels", was wrong: the ring's 0.55 s step 1 was a plan from zeroed counters.)
    if (inCall.length || inFrame.length) causes.push('a');
    if (excess.length) causes.push('b');
    if (flying.length) causes.push("a'");
    if (!causes.length) causes.push('d');
    return {
      step: s.step, simT: s.step / RATE, t: s.t, ms: s.ms, overMedian: measMedian != null ? s.ms - measMedian : null,
      hostMs: c?.ms ?? null, stepsInFrame: f?.n ?? null, frameDt: f?.dt ?? null,
      syncPipes: [...new Map([...inCall, ...inFrame].map((p) => [p.label + p.t, p])).values()].map((p) => ({ label: p.label, ms: p.ms })),
      asyncInFlight: flying.length, phases: excess.slice(0, 3), top: s.seg.slice(0, 2), causes,
    };
  });
  const count = (k) => rows.filter((r) => r.causes[0] === k).length;
  // Catch-up's own effect: in frames that took 2 or more steps, the first step's GPU ms
  // against the later ones' (medians over the whole recording).
  const byFrame = new Map();
  for (const s of log.steps) {
    const c = calls.get(s.step);
    if (!c) continue;
    const k = frameOf(c.t);
    if (k < 0) continue;
    if (!byFrame.has(k)) byFrame.set(k, []);
    byFrame.get(k).push([s.step, s.ms]);
  }
  const firsts = [], laters = [];
  for (const v of byFrame.values()) if (v.length >= 2) { v.sort((x, y) => x[0] - y[0]); firsts.push(v[0][1]); for (const [, ms] of v.slice(1)) laters.push(ms); }
  const catchUp = { frames: firsts.length, firstMedian: quant(sorted(firsts), 0.5), laterMedian: quant(sorted(laters), 0.5) };
  return { rows, catchUp, worldSyncBefore, primary: { a: count('a'), b: count('b'), "a'": count("a'"), d: count('d') } };
}

/**
 * The drawing's overlap with the step (profiler.mjs `overlap`, from builds whose page
 * reports it; null otherwise). Before the first step of each frame the profiler submits a
 * fence (an empty timed pass); a picture of an earlier frame still on the GPU after the
 * fence began overlaps that step's timed passes, and its time can land in the step's
 * timestamps. Per measured step: `ms` is the step as timed, "incl. draw overlap"; the
 * estimate without it is `ms − overlap` (at least 0), a lower bound of the step's own GPU
 * time (the step may have worked while the picture ran). Steps that are not a frame's first
 * have no fence and no overlap; a first step whose previous picture was not timed counts
 * with its full `ms` (`unknown`).
 */
function drawOverlap(log, meas) {
  if (!log.overlap) return null;
  const ov = new Map(log.overlap.map(([i, ms, gap]) => [i, { ms, gap }]));
  const rigid = (s) => s.seg.reduce((a, [n, ms]) => a + (n.startsWith('explicit') || n.startsWith('cpl_') ? 0 : ms), 0);
  const excl = [], ovs = [], spikes = [];
  let fenced = 0, unknown = 0;
  for (const s of meas) {
    const o = ov.get(s.step);
    if (o) { fenced++; if (o.ms == null) unknown++; else ovs.push(o.ms); }
    const m = o?.ms ?? 0;
    excl.push(Math.max(0, s.ms - m));
    const rg = rigid(s);
    if (rg > 2) spikes.push({ rigid: rg, overlap: o ? o.ms : undefined });
  }
  const drawn = (log.frames || []).filter((f) => f.d).length;
  const dr = log.draws || [];
  const pic = dr.map((d) => (d[1] ?? 0) + (d[2] ?? 0) + (d[3] ?? 0));
  return {
    excl: stats(excl), overExcl: excl.filter((x) => x > BUDGET).length, overlap: stats(ovs), fenced, unknown, overlapped: ovs.filter((x) => x > 0.05).length,
    framesDrawn: drawn, frames: (log.frames || []).length, drawGpu: stats(pic),
    // Rigid steps over 2 ms: how many had a fence (a frame's first step), and of those how
    // many were overlapped by at least half their time over 0.3 ms.
    rigidSpikes: { n: spikes.length, fenced: spikes.filter((x) => x.overlap !== undefined).length,
      covered: spikes.filter((x) => x.overlap != null && x.overlap >= 0.5 * (x.rigid - 0.3)).length },
  };
}

/** One run's report from its recording. */
function analyze(sc, dir) {
  const r = { ...sc, ok: false };
  const sumPath = join(dir, 'summary.json'), logPath = join(dir, 'peaklog.json');
  if (!existsSync(sumPath) || !existsSync(logPath)) { r.verdict = 'no data'; r.reason = sc.status || 'the harness wrote no recording'; return r; }
  const run = JSON.parse(readFileSync(sumPath, 'utf8'));
  const log = JSON.parse(readFileSync(logPath, 'utf8'));
  const warm = sc.locked ? 0 : sc.warmS;
  r.crossOriginIsolated = run.timer?.crossOriginIsolated ?? null;
  r.visibility = run.raf?.visibility ?? null;
  r.rafHz = run.summary?.rafHz ?? run.raf?.hz ?? null;
  r.adapter = run.adapter?.description || run.adapter?.vendor || null;
  r.readyS = run.readyS;
  r.pageErrors = run.pageErrors?.length ?? 0;
  r.firstError = run.pageErrors?.[0]?.split('\n')[0] ?? null;
  r.config = configOf(log.runConfig ?? run.runConfig ?? null);
  r.lockedRun = log.locked ?? null;

  const steps = log.steps, frames = log.frames;
  const meas = steps.filter((s) => s.t >= warm), first = steps.filter((s) => s.t < warm);
  r.gpu = stats(meas.map((s) => s.ms));
  r.drawOverlap = drawOverlap(log, meas);
  r.over = meas.filter((s) => s.ms > BUDGET).length;
  r.overAll = steps.filter((s) => s.ms > BUDGET).length;
  r.simRange = steps.length ? [Math.min(...steps.map((s) => s.step)) / RATE, Math.max(...steps.map((s) => s.step)) / RATE] : null;
  r.firstLoad = { ...stats(first.map((s) => s.ms)), over: first.filter((s) => s.ms > BUDGET).length, seconds: warm };
  const byName = new Map();
  for (const s of meas) for (const [n, ms] of s.seg) { if (!byName.has(n)) byName.set(n, []); byName.get(n).push(ms); }
  const phaseMedian = new Map([...byName].map(([n, a]) => [n, quant(sorted(a), 0.5)]));
  const worst = meas.reduce((m, s) => (!m || s.ms > m.ms ? s : m), null);
  if (worst) {
    r.worst = { t: worst.t, step: worst.step, ms: worst.ms, phases: worst.seg.slice(0, 6).map(([n, ms]) => ({ name: n, ms, median: phaseMedian.get(n) ?? null })) };
    r.worstSteps = [...meas].sort((a, b) => b.ms - a.ms).slice(0, 5).map((s) => ({ t: s.t, step: s.step, ms: s.ms, top: s.seg[0] ? { name: s.seg[0][0], ms: s.seg[0][1] } : null }));
  }
  // Pipelines: the first step's performance.now(), from the step-call log.
  const firstCall = (log.calls || [])[0];
  // (Steps the page took before the recording started, `stepsBefore`, are not in the log:
  // then this is the first recorded step, and the row says how many came before.)
  const firstStepAbs = firstCall ? (log.t0 ?? 0) + firstCall[1] : null;
  r.stepsBefore = log.stepsBefore ?? null;
  r.pipelines = pipelinesAfter(log.pipeLog, firstStepAbs);
  r.load = loadCompiles(log.pipeLog, firstStepAbs);
  // Time to the first step's result: from navigation to ready (readyS), then to the first
  // GPU time polled (t is seconds after the recording started, which --peak starts at
  // ready). A synchronous compile in the first steps delays this, not the GPU ms.
  r.firstResultS = !sc.locked && steps.length ? r.readyS + steps[0].t : null;
  if (first.length) r.attribution = attribute(log, first, phaseMedian, r.gpu.median);
  // Catch-up in the first-load window: frames that took 2 or more steps.
  const ff = frames.filter((f) => f.t < warm && f.n != null);
  r.firstFrames = { frames: ff.length, multi: ff.filter((f) => f.n >= 2).length, maxSteps: ff.reduce((m, f) => Math.max(m, f.n), 0) };
  const mf = frames.filter((f) => f.t >= warm);
  r.js = stats(mf.map((f) => f.js));
  const wf = mf.reduce((m, f) => (!m || f.js > m.js ? f : m), null);
  if (wf) r.js.worst = { t: wf.t, ms: wf.js, spans: wf.spans.slice(0, 3).map(([n, ms]) => ({ name: n, ms })) };
  const sp = new Map();
  for (const f of mf) for (const [n, ms] of f.spans) { if (!sp.has(n)) sp.set(n, []); sp.get(n).push(ms); }
  const topSpan = [...sp].map(([n, a]) => [n, quant(sorted(a), 0.5)]).sort((a, b) => b[1] - a[1])[0];
  r.js.topSpan = topSpan ? { name: topSpan[0], median: topSpan[1] } : null;

  const problems = [];
  if (r.crossOriginIsolated !== true) problems.push('not cross-origin isolated');
  if (r.visibility !== 'visible') problems.push(`page ${r.visibility}`);
  if (r.gpu.n <= 100) problems.push(`only ${r.gpu.n} timed steps`);
  if (r.lockedRun?.failed) problems.push(`frame-locked run stopped: ${r.lockedRun.failed}`);
  // Another headless Chrome during the run (an orphaned harness browser, or a job that
  // bypassed the GPU lock): the GPU was shared, so the row's numbers are not this page's.
  // A module created synchronously after the first step before its compile finished (the
  // engine's count): compiled on the GPU process's main thread mid-run.
  const coldPipes = r.config?.raw?.coldPipelines;
  if (coldPipes?.length) problems.push(`${coldPipes.length} pipeline(s) created cold after the first step: ${coldPipes.join(', ')}`);
  if (sc.otherHeadless > 0) problems.push(`contaminated: ${sc.otherHeadless} other GPU user(s) (headless Chrome or an orphaned engine binary) running during the run`);
  if (r.pageErrors) r.note = `${r.note ? `${r.note}; ` : ''}page error: ${r.firstError}`;
  if (r.gpu.n && !(r.gpu.max >= r.gpu.p99 && r.gpu.p99 >= r.gpu.median)) problems.push('stats out of order');
  r.problems = problems;
  r.ok = problems.length === 0;
  r.verdict = !r.ok ? `invalid (${problems.join('; ')})`
    : r.pageErrors ? `${verdictOf(r)} (page error)` : verdictOf(r);
  // Self-collision off is a failure whatever the times (a bound for analysis at most).
  if (r.config.known && r.config.vehicles > 0 && !r.config.selfOn) r.verdict = `FAIL: SELF-COLLISION OFF (${r.verdict})`;
  return r;
}
function verdictOf(r) {
  return r.gpu.max <= BUDGET ? 'PASS'
    : r.gpu.p99 <= BUDGET ? 'FAIL: peak only'
    : r.gpu.median <= BUDGET ? 'FAIL: p99' : 'FAIL: median';
}

const scenarios = JSON.parse(readFileSync(join(OUT, 'scenarios.json'), 'utf8'));
const rows = scenarios.map((sc) => analyze({ scenario: sc.name, ...sc }, join(OUT, sc.name)));
const f = (x, d = 2) => (x == null ? '—' : x.toFixed(d));
const old = OLD && existsSync(join(OLD, 'summary.json')) ? JSON.parse(readFileSync(join(OLD, 'summary.json'), 'utf8')) : null;
const range = (a, d = 2) => (a.length ? (Math.min(...a) === Math.max(...a) ? f(a[0], d) : `${f(Math.min(...a), d)}–${f(Math.max(...a), d)}`) : '—');
const med = (a) => quant(sorted(a), 0.5);

const L = [];
const tag = OUT.split('/').filter(Boolean).pop();
L.push(`# Chrome peak gate: ${tag}`, '');
L.push(`Verdict is the PEAK GPU time of one physics step against ${BUDGET} ms (120 FPS), in WebGPU in Chrome. GPU ms per step from pass timestamps (World \`gpuTiming\`), after the first-load window (frame-locked rows: every recorded step). ${rows[0]?.adapter ? `Adapter: ${rows[0].adapter}.` : ''}`, '');
const selfOff = rows.filter((r) => r.config?.known && r.config.vehicles > 0 && !r.config.selfOn);
// The car each row declares against the car its World ran: rows that declare one car must
// run one fingerprint, and rows that declare different cars must not share one.
const carIssues = [];
{
  const byDeclared = new Map();
  for (const r of rows) if (r.config?.fingerprints?.length) {
    if (!byDeclared.has(r.car)) byDeclared.set(r.car, new Set());
    for (const fp of r.config.fingerprints) byDeclared.get(r.car).add(fp);
  }
  for (const [car, fps] of byDeclared) if (fps.size > 1) carIssues.push(`rows declaring "${car}" ran ${fps.size} different cars`);
  const decl = [...byDeclared];
  for (let i = 0; i < decl.length; i++) for (let j = i + 1; j < decl.length; j++) {
    if ([...decl[i][1]].some((fp) => decl[j][1].has(fp))) carIssues.push(`"${decl[i][0]}" and "${decl[j][0]}" rows ran the same car`);
  }
}
if (carIssues.length) L.push(`**CAR MISMATCH (from the World): ${carIssues.join('; ')}.**`, '');
if (selfOff.length) L.push(`**SELF-COLLISION OFF in ${selfOff.map((r) => r.name).join(', ')}: these rows do not measure the target (AGENTS.md: it holds with self-collision enabled).**`, '');
L.push('| Scenario | Car | Sim s | Steps | Median | p90 | p99 | **Max** | Over ' + BUDGET + ' ms | Verdict | First-load peak | Pipelines created after the first step |');
L.push('|---|---|---|---:|---:|---:|---:|---:|---:|---|---|---|');
for (const r of rows) {
  if (!r.gpu) { L.push(`| ${r.name} | ${r.car} | — | — | — | — | — | — | — | ${r.verdict}: ${r.reason} | — | — |`); continue; }
  const p = r.pipelines;
  // (cold: the engine's own count of modules created before their compile finished,
  // runConfig.coldPipelines, engine_webgpu::note_pipeline_creation; the other synchronous
  // creations after the first step re-create a module whose async compile has finished: a
  // cache hit.)
  const cold = r.config?.raw?.coldPipelines;
  const pt = !p ? '—' : `${r.stepsBefore ? `(from step ${r.stepsBefore}) ` : ''}${p.sync} sync (${f(p.syncMs, 0)} ms${p.syncMax ? `, worst ${p.syncMax[1]} ${f(p.syncMax[3], 0)} ms` : ''})${cold ? `, ${cold.length} cold${cold.length ? ` (${cold.join(', ')})` : ''}` : ''}; ${p.asyncInFlight.length} async in flight`;
  const fl = r.locked ? 'frame-locked' : `${f(r.firstLoad.max)} ms (${r.firstLoad.n} steps in first ${r.firstLoad.seconds} s${r.firstLoad.over ? `, ${r.firstLoad.over} over` : ''})`;
  L.push(`| ${r.name} | ${r.car}${r.config?.car ? ` (World: ${r.config.car})` : ''} | ${r.simRange ? `${f(r.simRange[0], 1)}–${f(r.simRange[1], 1)}` : '—'} | ${r.gpu.n} | ${f(r.gpu.median)} | ${f(r.gpu.p90)} | ${f(r.gpu.p99)} | **${f(r.gpu.max)}** | ${r.over} | ${r.verdict} | ${fl} | ${pt} |`);
}
if (rows.some((r) => r.drawOverlap)) {
  L.push('', '## The step with and without the drawing\'s overlap', '');
  L.push('The table above is the step as timed: **incl. draw overlap** (the player waits for it; the verdict counts it). A picture of an earlier frame still on the GPU when a frame\'s first step starts (the profiler\'s fence: an empty timed pass submitted just before that step) shares the GPU with the step, and its time can land in the step\'s timestamps. **Excl.** is each step minus that overlap (at least 0): a lower bound of the step\'s own GPU time. Verdict excl. is informational until the owner decides what the 8 ms verdict counts. Rigid > 2 ms: rigid steps over 2 ms; fenced: a frame\'s first step; covered: overlapped for at least half of their time over 0.3 ms.', '');
  L.push('| Scenario | Median incl. | Max incl. | Median excl. | p99 excl. | **Max excl.** | Over ' + BUDGET + ' ms excl. | Verdict excl. (informational) | First steps fenced (overlap unknown) | Overlapped | Overlap p50 / p99 / max | Frames drawn | Picture GPU ms p50 / max | Rigid > 2 ms: fenced, covered |');
  L.push('|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---|---:|---|---|');
  for (const r of rows) {
    const o = r.drawOverlap;
    if (!r.gpu || !o) { L.push(`| ${r.name} | ${f(r.gpu?.median)} | ${f(r.gpu?.max)} | — (no overlap record in this build) | — | — | — | — | — | — | — | — | — | — |`); continue; }
    const vx = o.excl.max <= BUDGET ? 'PASS' : o.excl.p99 <= BUDGET ? 'FAIL: peak only' : o.excl.median <= BUDGET ? 'FAIL: p99' : 'FAIL: median';
    L.push(`| ${r.name} | ${f(r.gpu.median)} | ${f(r.gpu.max)} | ${f(o.excl.median)} | ${f(o.excl.p99)} | **${f(o.excl.max)}** | ${o.overExcl} | ${vx} | ${o.fenced} (${o.unknown}) | ${o.overlapped} | ${f(o.overlap.median)} / ${f(o.overlap.p99)} / ${f(o.overlap.max)} | ${o.framesDrawn} of ${o.frames} | ${f(o.drawGpu.median)} / ${f(o.drawGpu.max)} | ${o.rigidSpikes.n}: ${o.rigidSpikes.fenced}, ${o.rigidSpikes.covered} |`);
  }
}
L.push('', '## Configuration each row ran (read from the page\'s World: `WebWorld.runConfig`)', '');
L.push('| Scenario | Configuration |', '|---|---|');
for (const r of rows) L.push(`| ${r.name} | ${r.config?.text ?? '—'} |`);

const groups = [...new Set(rows.map((r) => r.scenario))].map((s) => [s, rows.filter((r) => r.scenario === s && r.gpu && r.ok)]);
if (groups.some(([, g]) => g.length > 1)) {
  L.push('', '## Repeats (spread over runs)', '', 'Valid runs only (an invalid one, e.g. contaminated, is left out and listed above).', '');
  L.push('| Scenario | Runs | Median (each run) | Max (each run) | Max, median of runs | Steps over (each run) | First-load peak (each run) | First-load steps over | Ready (s) | First step result (s) |', '|---|---:|---|---|---:|---|---|---|---|---|');
  for (const [s, g] of groups) {
    if (!g.length) continue;
    L.push(`| ${s} | ${g.length} | ${range(g.map((r) => r.gpu.median))} | ${range(g.map((r) => r.gpu.max))} | ${f(med(g.map((r) => r.gpu.max)))} | ${g.map((r) => r.over).join(', ')} | ${g[0].locked ? '—' : range(g.map((r) => r.firstLoad.max ?? 0))} | ${g[0].locked ? '—' : g.map((r) => r.firstLoad.over).join(', ')} | ${g.map((r) => f(r.readyS, 1)).join(', ')} | ${g.map((r) => f(r.firstResultS, 1)).join(', ')} |`);
  }
}

L.push('', '## Worst step and JS per frame', '');
L.push('| Scenario | Worst step | At | Phase split of that step (phase ms, median of the phase) | JS/frame median | JS/frame max | Top JS span (median) |');
L.push('|---|---:|---:|---|---:|---:|---|');
for (const r of rows) {
  if (!r.gpu) continue;
  const ph = r.worst ? r.worst.phases.map((p) => `${p.name} ${f(p.ms)} (${f(p.median)})`).join('; ') : '—';
  L.push(`| ${r.name} | ${r.worst ? f(r.worst.ms) : '—'} ms | ${r.worst ? `t=${f(r.worst.t, 1)} s, sim ${f(r.worst.step / RATE, 2)} s` : '—'} | ${ph} | ${f(r.js.median)} ms | ${f(r.js.max)} ms (${r.js.worst ? r.js.worst.spans.map((s) => `${s.name} ${f(s.ms)}`).join(', ') : ''}) | ${r.js.topSpan ? `${r.js.topSpan.name} ${f(r.js.topSpan.median)} ms` : '—'} |`);
}
L.push('', '## Five worst steps', '');
for (const r of rows) if (r.worstSteps) L.push(`- **${r.name}**: ${r.worstSteps.map((s) => `${f(s.ms)} ms at sim ${f(s.step / RATE, 2)} s${s.top ? ` (${s.top.name} ${f(s.top.ms)})` : ''}`).join('; ')}`);

L.push('', '## First-load window: what its worst 20 steps paid for', '');
L.push('Primary cause per step, in order: **a** a synchronous pipeline creation in the frame that took it; **b** physics (a phase over 1.25 × its median after the window); **a\'** an async compile in flight (on another thread); **d** none of these. Catch-up (the frame took 2 or more steps) is a column, not a cause: a step’s GPU ms is its own passes’ timestamps, and the line under each table compares the first and later steps of such frames. The load: async compiles before the first step (count, wall s from first start to last end), synchronous creations before it.', '');
for (const r of rows) {
  if (!r.attribution) continue;
  const a = r.attribution, ld = r.load;
  L.push(`### ${r.name}`, '');
  L.push(`Primary causes of the worst 20: a ${a.primary.a}, b ${a.primary.b}, a' ${a.primary["a'"]}, d ${a.primary.d}. Frames in the window taking 2+ steps: ${r.firstFrames.multi} of ${r.firstFrames.frames} (most in one frame: ${r.firstFrames.maxSteps}); in all such frames of the run (${a.catchUp.frames}) the first step's median GPU ms ${f(a.catchUp.firstMedian)}, the later steps' ${f(a.catchUp.laterMedian)}. Ready in ${f(r.readyS, 1)} s${ld ? `; load: ${ld.asyncN} async compiles over ${f(ld.asyncS, 1)} s, ${ld.syncN} synchronous creations (${f(ld.syncSumS, 1)} s)` : ''}.`, '');
  L.push('| Step | Sim s | GPU ms | Over median | Steps that frame | Frame dt | Host ms | Sync pipelines in its frame | Async in flight | Phases over their median (ms, median) | Causes |');
  L.push('|---:|---:|---:|---:|---:|---:|---:|---|---:|---|---|');
  for (const x of a.rows) L.push(`| ${x.step} | ${f(x.simT, 2)} | ${f(x.ms)} | ${f(x.overMedian)} | ${x.stepsInFrame ?? '—'} | ${f(x.frameDt, 1)} | ${f(x.hostMs)} | ${x.syncPipes.map((p) => `${p.label} ${f(p.ms, 1)}`).join(', ') || '—'} | ${x.asyncInFlight} | ${x.phases.map((p) => `${p.name} ${f(p.ms)} (${f(p.median)})`).join('; ') || `top: ${x.top.map(([n, ms]) => `${n} ${f(ms)}`).join('; ')}`} | ${x.causes.join(' ')} |`);
  L.push('');
}

L.push('', '## Run quality', '');
L.push('| Scenario | crossOriginIsolated | visibility | rAF Hz | ready in | page errors | other GPU users seen (headless Chrome, orphaned engine binaries) | notes |', '|---|---|---|---:|---:|---:|---:|---|');
for (const r of rows) L.push(`| ${r.name} | ${r.crossOriginIsolated} | ${r.visibility} | ${f(r.rafHz, 0)} | ${f(r.readyS, 0)} s | ${r.pageErrors ?? '—'} | ${r.otherHeadless ?? 'not checked'} | ${[...(r.problems || []), ...(r.lockedRun ? [`frame-locked: to ${f(r.lockedRun.reached, 1)} s in ${f(r.lockedRun.toFromS, 0)} s, recorded to ${f(r.lockedRun.end, 1)} s in ${f(r.lockedRun.recordS, 0)} s`] : []), ...(r.pageErrors ? [`page error: ${(r.firstError || '').slice(0, 90)}`] : [])].join('; ') || 'ok'} |`);
if (old) {
  L.push('', `## Compared with ${OLD.split('/').filter(Boolean).pop()}`, '', '| Scenario | Max before | Max now | Δ max | p99 before | p99 now | Median before | Median now | First-load peak before | now | Verdict before | Verdict now |', '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|');
  for (const r of rows) {
    const o = old.scenarios?.find((x) => x.name === r.name);
    if (!r.gpu || !o?.gpu) { L.push(`| ${r.name} | — | — | — | — | — | — | — | — | — | ${o?.verdict ?? 'not in old run'} | ${r.verdict} |`); continue; }
    L.push(`| ${r.name} | ${f(o.gpu.max)} | ${f(r.gpu.max)} | ${r.gpu.max - o.gpu.max >= 0 ? '+' : ''}${f(r.gpu.max - o.gpu.max)} | ${f(o.gpu.p99)} | ${f(r.gpu.p99)} | ${f(o.gpu.median)} | ${f(r.gpu.median)} | ${f(o.firstLoad?.max)} | ${f(r.firstLoad?.max)} | ${o.verdict} | ${r.verdict} |`);
  }
}
const notes = rows.filter((r) => r.note && !r.note.startsWith('page error')).map((r) => `- **${r.name}**: ${r.note}`);
if (notes.length) L.push('', '## Notes', '', ...notes);
L.push('', '## Scenarios', '');
for (const r of rows) L.push(`- **${r.name}**: \`${r.page}?${r.query}\` (${r.locked ? `frame-locked, simulated ${r.locked} s` : `first-load window ${r.warmS} s, measured ${r.secs} s after it`})`);
writeFileSync(join(OUT, 'table.md'), L.join('\n') + '\n');
writeFileSync(join(OUT, 'summary.json'), JSON.stringify({ tag, budgetMs: BUDGET, at: new Date().toISOString(), scenarios: rows }, null, 1));
console.log(L.join('\n'));
process.exit(rows.some((r) => r.verdict.startsWith('invalid') || r.verdict === 'no data') ? 3 : selfOff.length ? 4 : 0);
