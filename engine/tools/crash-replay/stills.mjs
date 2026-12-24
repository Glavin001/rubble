// Stills of a recording for looking at: node stills.mjs REC.json OUT.png [at=0.1,0.3,..] [yaw=..] [pitch=..] [far=..] [mesh=1] [dents=1] [w=1600] [h=900]
// Several moments (or yaws) make one contact sheet.
import { readFileSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
const { chromium } = createRequire(import.meta.url)('playwright');
const [rec, out, ...rest] = process.argv.slice(2);
const o = Object.fromEntries(rest.map(a => a.split('=')));
const list = (k, d) => (o[k] ?? d).split(',').map(Number);
const [ats, yaws] = [list('at', '0.25,0.5,0.75,1'), list('yaw', '-0.6')];
const [w, h] = [Number(o.w ?? 800), Number(o.h ?? 560)];
const browser = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
const page = await browser.newPage({ viewport: { width: w, height: h } });
page.on('pageerror', e => console.error(String(e)));
const html = readFileSync(new URL('./index.html', import.meta.url), 'utf8').replace(/<link rel="stylesheet"[^>]*>/, '');
await page.route('**/*', r => r.request().url().endsWith('/') ? r.fulfill({ contentType: 'text/html', body: html }) : r.request().url().endsWith('list.json') ? r.fulfill({ json: [['rec.json', 'x']] }) : r.request().url().endsWith('rec.json') ? r.fulfill({ contentType: 'application/json', body: readFileSync(rec) }) : r.abort());
await page.goto('http://replay.test/');
await page.waitForSelector('body[data-ready]', { timeout: 60000 });
if (!o.ui) await page.addStyleTag({ content: 'header,footer,#facts{display:none!important}body{grid-template-rows:minmax(0,1fr)!important}' });
const shots = [];
for (const yaw of yaws) for (const at of ats) {
  await page.evaluate(v => window.replay.set(v), { at, yaw, ...Object.fromEntries(['pitch', 'far', 'mesh', 'dents'].filter(k => o[k]).map(k => [k, Number(o[k])])), ...(o.mid ? { mid: list('mid') } : {}) });
  shots.push((await page.screenshot({ type: 'png' })).toString('base64'));
}
const cols = Math.min(Number(o.cols ?? 2), shots.length);
const sheet = await browser.newPage();
await sheet.setViewportSize({ width: w * cols, height: h * Math.ceil(shots.length / cols) });
await sheet.setContent(`<body style="margin:0;display:grid;grid-template-columns:repeat(${cols},1fr)">${shots.map(s => `<img style="width:100%;display:block" src="data:image/png;base64,${s}">`).join('')}`);
await sheet.waitForTimeout(200);
writeFileSync(out, await sheet.screenshot({ type: 'png' }));
await browser.close();
