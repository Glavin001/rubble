#!/usr/bin/env node
// The Chrome peak gate's numbers: per scenario, the PEAK GPU time of a physics step (not the
// median) against the real-time budget, from the browser harness's `--peak` recording.
//
//   node tools/webgpu-profile/peak-report.mjs OUT_DIR [--compare OLD_OUT_DIR] [--budget 8]
//
// OUT_DIR holds one folder per scenario (each with summary.json and peaklog.json from
// `profile-webgpu.mjs --peak`) and a scenarios.json (name, label, car, page, query, warmS,
// status). Writes OUT_DIR/summary.json and OUT_DIR/table.md. Nothing is dropped silently:
// steps before `warmS` (pipeline compiles, the first frames) are reported as the
// "first-load peak" and kept out of the verdict; every other step counts.
import { readFileSync, writeFileSync, existsSync } from 'node:fs';
import { join } from 'node:path';

const args = process.argv.slice(2);
const opt = (k, d) => { const i = args.indexOf(k); return i >= 0 ? args[i + 1] : d; };
const OUT = args.find((a, i) => !a.startsWith('--') && (i === 0 || !args[i - 1].startsWith('--')));
if (!OUT) { console.error('usage: peak-report.mjs OUT_DIR [--compare OLD_OUT_DIR] [--budget MS]'); process.exit(2); }
const BUDGET = Number(opt('--budget', '8'));
const OLD = opt('--compare', null);

const sorted = (a) => [...a].sort((x, y) => x - y);
const quant = (s, q) => (s.length ? s[Math.min(s.length - 1, Math.max(0, Math.ceil(q * s.length) - 1))] : null);
const stats = (a) => {
  const s = sorted(a);
  return { n: s.length, median: quant(s, 0.5), p90: quant(s, 0.9), p99: quant(s, 0.99), max: s.length ? s[s.length - 1] : null };
};

/** One scenario's report from its recording. */
function analyze(sc, dir) {
  const r = { ...sc, ok: false };
  const sumPath = join(dir, 'summary.json'), logPath = join(dir, 'peaklog.json');
  if (!existsSync(sumPath) || !existsSync(logPath)) { r.verdict = 'no data'; r.reason = sc.status || 'the harness wrote no recording'; return r; }
  const run = JSON.parse(readFileSync(sumPath, 'utf8'));
  const log = JSON.parse(readFileSync(logPath, 'utf8'));
  const warm = sc.warmS;
  r.crossOriginIsolated = run.timer?.crossOriginIsolated ?? null;
  r.visibility = run.raf?.visibility ?? null;
  r.rafHz = run.summary?.rafHz ?? run.raf?.hz ?? null;
  r.adapter = run.adapter?.description || run.adapter?.vendor || null;
  r.readyS = run.readyS;
  r.pageErrors = run.pageErrors?.length ?? 0;
  r.firstError = run.pageErrors?.[0]?.split('\n')[0] ?? null;

  const steps = log.steps, frames = log.frames;
  const meas = steps.filter((s) => s.t >= warm), first = steps.filter((s) => s.t < warm);
  r.gpu = stats(meas.map((s) => s.ms));
  r.over = meas.filter((s) => s.ms > BUDGET).length;
  r.overAll = steps.filter((s) => s.ms > BUDGET).length;
  r.firstLoad = { ...stats(first.map((s) => s.ms)), over: first.filter((s) => s.ms > BUDGET).length, seconds: warm };
  const worst = meas.reduce((m, s) => (!m || s.ms > m.ms ? s : m), null);
  if (worst) {
    r.worst = { t: worst.t, step: worst.step, ms: worst.ms, phases: worst.seg.slice(0, 6).map(([n, ms]) => ({ name: n, ms })) };
    // The 3 worst steps, for whether the peak is one spike or a pattern.
    r.worstSteps = [...meas].sort((a, b) => b.ms - a.ms).slice(0, 5).map((s) => ({ t: s.t, step: s.step, ms: s.ms, top: s.seg[0] ? { name: s.seg[0][0], ms: s.seg[0][1] } : null }));
    // The same phase's median, so a spike's culprit stands out.
    const byName = new Map();
    for (const s of meas) for (const [n, ms] of s.seg) { if (!byName.has(n)) byName.set(n, []); byName.get(n).push(ms); }
    for (const p of r.worst.phases) p.median = quant(sorted(byName.get(p.name) || []), 0.5);
  }
  const mf = frames.filter((f) => f.t >= warm);
  r.js = stats(mf.map((f) => f.js));
  const wf = mf.reduce((m, f) => (!m || f.js > m.js ? f : m), null);
  if (wf) r.js.worst = { t: wf.t, ms: wf.js, spans: wf.spans.slice(0, 3).map(([n, ms]) => ({ name: n, ms })) };
  // The span with the largest median across the measured frames (spans overlap: world.step contains its parts).
  const sp = new Map();
  for (const f of mf) for (const [n, ms] of f.spans) { if (!sp.has(n)) sp.set(n, []); sp.get(n).push(ms); }
  const topSpan = [...sp].map(([n, a]) => [n, quant(sorted(a), 0.5)]).sort((a, b) => b[1] - a[1])[0];
  r.js.topSpan = topSpan ? { name: topSpan[0], median: topSpan[1] } : null;

  const problems = [];
  if (r.crossOriginIsolated !== true) problems.push('not cross-origin isolated');
  if (r.visibility !== 'visible') problems.push(`page ${r.visibility}`);
  if (r.gpu.n <= 100) problems.push(`only ${r.gpu.n} timed steps`);
  if (r.pageErrors) r.note = `${r.note ? `${r.note}; ` : ''}page error: ${r.firstError}`;
  if (r.gpu.n && !(r.gpu.max >= r.gpu.p99 && r.gpu.p99 >= r.gpu.median)) problems.push('stats out of order');
  r.problems = problems;
  r.ok = problems.length === 0;
  r.verdict = !r.ok ? `invalid (${problems.join('; ')})`
    : r.pageErrors ? `${verdictOf(r)} (page error)` : verdictOf(r);
  return r;
}
function verdictOf(r) {
  return r.gpu.max <= BUDGET ? 'PASS'
    : r.gpu.p99 <= BUDGET ? 'FAIL: peak only'
    : r.gpu.median <= BUDGET ? 'FAIL: p99' : 'FAIL: median';
}

const scenarios = JSON.parse(readFileSync(join(OUT, 'scenarios.json'), 'utf8'));
const rows = scenarios.map((sc) => analyze(sc, join(OUT, sc.name)));
const f = (x, d = 2) => (x == null ? '—' : x.toFixed(d));
const old = OLD && existsSync(join(OLD, 'summary.json')) ? JSON.parse(readFileSync(join(OLD, 'summary.json'), 'utf8')) : null;

const L = [];
const tag = OUT.split('/').filter(Boolean).pop();
L.push(`# Chrome peak gate: ${tag}`, '');
L.push(`Verdict is the PEAK GPU time of one physics step against ${BUDGET} ms (120 FPS), in WebGPU in Chrome. GPU ms per step from pass timestamps (World \`gpuTiming\`), after the first-load window. ${rows[0]?.adapter ? `Adapter: ${rows[0].adapter}.` : ''}`, '');
L.push('| Scenario | Car | Steps | Median | p90 | p99 | **Max** | Over ' + BUDGET + ' ms | Verdict | First-load peak |');
L.push('|---|---|---:|---:|---:|---:|---:|---:|---|---|');
for (const r of rows) {
  if (!r.gpu) { L.push(`| ${r.name} | ${r.car} | — | — | — | — | — | — | ${r.verdict}: ${r.reason} | — |`); continue; }
  L.push(`| ${r.name} | ${r.car} | ${r.gpu.n} | ${f(r.gpu.median)} | ${f(r.gpu.p90)} | ${f(r.gpu.p99)} | **${f(r.gpu.max)}** | ${r.over} | ${r.verdict} | ${f(r.firstLoad.max)} ms (${r.firstLoad.n} steps in first ${r.firstLoad.seconds} s${r.firstLoad.over ? `, ${r.firstLoad.over} over` : ''}) |`);
}
L.push('', '## Worst step and JS per frame', '');
L.push('| Scenario | Worst step | At | Phase split of that step (phase ms, median of the phase) | JS/frame median | JS/frame max | Top JS span (median) |');
L.push('|---|---:|---:|---|---:|---:|---|');
for (const r of rows) {
  if (!r.gpu) continue;
  const ph = r.worst ? r.worst.phases.map((p) => `${p.name} ${f(p.ms)} (${f(p.median)})`).join('; ') : '—';
  L.push(`| ${r.name} | ${r.worst ? f(r.worst.ms) : '—'} ms | ${r.worst ? `t=${f(r.worst.t, 1)} s, step ${r.worst.step}` : '—'} | ${ph} | ${f(r.js.median)} ms | ${f(r.js.max)} ms (${r.js.worst ? r.js.worst.spans.map((s) => `${s.name} ${f(s.ms)}`).join(', ') : ''}) | ${r.js.topSpan ? `${r.js.topSpan.name} ${f(r.js.topSpan.median)} ms` : '—'} |`);
}
L.push('', '## Five worst steps', '');
for (const r of rows) if (r.worstSteps) L.push(`- **${r.name}**: ${r.worstSteps.map((s) => `${f(s.ms)} ms at ${f(s.t, 1)} s${s.top ? ` (${s.top.name} ${f(s.top.ms)})` : ''}`).join('; ')}`);
L.push('', '## Run quality', '');
L.push('| Scenario | crossOriginIsolated | visibility | rAF Hz | ready in | page errors | notes |', '|---|---|---|---:|---:|---:|---|');
for (const r of rows) L.push(`| ${r.name} | ${r.crossOriginIsolated} | ${r.visibility} | ${f(r.rafHz, 0)} | ${f(r.readyS, 0)} s | ${r.pageErrors ?? '—'} | ${[...(r.problems || []), ...(r.pageErrors ? [`page error: ${(r.firstError || '').slice(0, 90)}`] : [])].join('; ') || 'ok'} |`);
if (old) {
  L.push('', `## Compared with ${OLD.split('/').filter(Boolean).pop()}`, '', '| Scenario | Max before | Max now | Δ max | p99 before | p99 now | Median before | Median now | Verdict before | Verdict now |', '|---|---:|---:|---:|---:|---:|---:|---:|---|---|');
  for (const r of rows) {
    const o = old.scenarios?.find((x) => x.name === r.name);
    if (!r.gpu || !o?.gpu) { L.push(`| ${r.name} | — | — | — | — | — | — | — | ${o?.verdict ?? 'not in old run'} | ${r.verdict} |`); continue; }
    L.push(`| ${r.name} | ${f(o.gpu.max)} | ${f(r.gpu.max)} | ${r.gpu.max - o.gpu.max >= 0 ? '+' : ''}${f(r.gpu.max - o.gpu.max)} | ${f(o.gpu.p99)} | ${f(r.gpu.p99)} | ${f(o.gpu.median)} | ${f(r.gpu.median)} | ${o.verdict} | ${r.verdict} |`);
  }
}
const notes = rows.filter((r) => r.note && !r.note.startsWith('page error')).map((r) => `- **${r.name}**: ${r.note}`);
if (notes.length) L.push('', '## Notes', '', ...notes);
L.push('', '## Scenarios', '');
for (const r of rows) L.push(`- **${r.name}**: \`${r.page}?${r.query}\` (warm/first-load window ${r.warmS} s, measured ${r.secs} s after it)`);
writeFileSync(join(OUT, 'table.md'), L.join('\n') + '\n');
writeFileSync(join(OUT, 'summary.json'), JSON.stringify({ tag, budgetMs: BUDGET, at: new Date().toISOString(), scenarios: rows }, null, 1));
console.log(L.join('\n'));
process.exit(rows.some((r) => r.verdict.startsWith('invalid') || r.verdict === 'no data') ? 3 : 0);
