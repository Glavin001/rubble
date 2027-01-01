// Stills of a recording for looking at: node stills.mjs REC.json OUT.png [at=0.1,0.3,..] [yaw=..] [pitch=..] [far=..] [mesh=1] [dents=1] [w=1600] [h=900]
// `own=1` paints them in the colours of their drawing, for one that has a livery.
// `debris=1` draws broken glass, pieces and dirt, `debris=0` does not; if neither is said, `own=1` does.
// `car=CAR.json` dresses the cars (the `paint` example of engine-crash-lab writes it); `bare=1` shows the metal all the same.
// `at` is a share of the recording's pictures, which are closest together while most happens.
// `film=DIR seconds=8 fps=30 turn=0.5` writes the pictures of a film of the whole crash instead, going `turn` radians round it
// (with `yaw`), from `far` to `to` metres away; `from=0.1 until=0.5` shows only that share of it.
// `beats=0:0,3:0.1,5:rest,7:end` says which moment (s) of the recording to show when (s) in the film instead of `seconds`; `rest`
// is when the wrecks lie still and `end` the last picture. A moment before 0 is before the first touch: all of it comes in as fast as it did then.
// `part=0,3` writes only every third of them, so that three can run at once. `ui=1` keeps the page's controls in, `scale=2` is for people.
// `clean=1` leaves the clock out.
// Several moments (or yaws) make one contact sheet.
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
const { chromium } = createRequire(import.meta.url)('playwright');
const [rec, out, ...rest] = process.argv.slice(2);
const o = Object.fromEntries(rest.map(a => a.split('=')));
const list = (k, d) => (o[k] ?? d).split(',').map(Number);
const [ats, yaws] = [list('at', '0.25,0.5,0.75,1'), o.yaw ? list('yaw') : [undefined]];
const [w, h] = [Number(o.w ?? 800), Number(o.h ?? 560)];
const scale = Number(o.scale ?? 1);
const browser = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
const page = await browser.newPage({ viewport: { width: w, height: h }, deviceScaleFactor: scale });
page.on('pageerror', e => console.error(String(e)));
const html = readFileSync(new URL('./index.html', import.meta.url), 'utf8').replace(/<link rel="stylesheet"[^>]*>/, '');
const files = { '/': ['text/html', html], '/list.json': ['application/json', '[["rec.json","x"]]'], '/rec.json': ['application/json', readFileSync(rec)], ...Object.fromEntries(['scene.js', 'folds.js', 'glass.js', 'torn.js', 'debris.js', 'litter.js'].map(f => [`/${f}`, ['text/javascript', readFileSync(new URL(f, import.meta.url))]])) };
if (o.car) files['/car.json'] = ['application/json', readFileSync(o.car)];
await page.route('**/*', r => { const f = files[new URL(r.request().url()).pathname]; return f ? r.fulfill({ contentType: f[0], body: f[1] }) : r.fulfill({ status: 404, body: '' }) });
await page.goto('http://replay.test/');
await page.waitForSelector('body[data-ready]', { timeout: 120000 });
if (!o.ui) await page.addStyleTag({ content: 'header,footer,#facts{display:none!important}body{grid-template-rows:minmax(0,1fr)!important}#clock{background:#0007;padding:6px 10px;border-radius:4px}#clock small{font-size:22px;color:inherit}' });
if (o.clean) await page.addStyleTag({ content: '#clock{display:none}' });
const still = { ...Object.fromEntries(['pitch', 'far', 'mesh', 'dents', 'bare'].filter(k => o[k]).map(k => [k, Number(o[k])])), ...(o.mid ? { mid: list('mid') } : {}), ...(o.own ? { body: [[-1, 0, 0]] } : {}), ...(o.debris ? { debris: Number(o.debris) } : {}) };
if (o.film) {
  const { t, marks = [] } = o.beats ? JSON.parse(files['/rec.json'][1]) : {};
  const named = { rest: marks[0]?.[0] ?? t?.at(-1), end: t?.at(-1) };
  const beats = o.beats?.split(',').map(b => b.split(':')).map(([a, b]) => [Number(a), named[b] ?? Number(b)]);
  const when = s => { const k = Math.max(1, beats.findIndex(b => b[0] >= s)), [a, b] = [beats[k - 1], beats[k]]; return a[1] + (b[1] - a[1]) * (s - a[0]) / (b[0] - a[0]); };
  const fps = Number(o.fps ?? 30), n = Math.round(fps * (beats?.at(-1)[0] ?? Number(o.seconds ?? 8))), [part, parts] = list('part', '0,1');
  mkdirSync(o.film, { recursive: true });
  // How fast it goes there, in words.
  const pace = s => { const by = Math.round((when(s + 1e-3) - when(s)) * 1e6) / 1e3; return by >= .95 && by < 1.05 ? 'real speed' : by > 0 ? `1/${Math.round(1 / by)} speed` : 'held'; };
  for (let k = 0; k <= n; k++) if (k % parts === part) {
    await page.evaluate(([v, pace]) => { window.replay.set(v); const unit = document.getElementById('unit'); if (pace) unit.textContent = `${unit.textContent.split(',')[0]}, ${pace}`; }, [{ ...still, ...(beats ? { time: when(k / fps) } : { at: Number(o.from ?? 0) + (Number(o.until ?? 1) - Number(o.from ?? 0)) * k / n }), yaw: yaws[0] + Number(o.turn ?? 0) * k / n, ...(o.to ? { far: Number(o.far) + (o.to - o.far) * k / n } : {}) }, beats && pace(Math.min(k / fps, beats.at(-1)[0] - 2e-3))]);
    writeFileSync(`${o.film}/${String(k).padStart(4, '0')}.jpg`, await page.screenshot({ type: 'jpeg', quality: 95 }));
  }
  await browser.close();
  process.exit();
}
const shots = [];
for (const yaw of yaws) for (const at of ats) {
  await page.evaluate(v => window.replay.set(v), { at, ...(yaw === undefined ? {} : { yaw }), ...still });
  shots.push((await page.screenshot({ type: 'png' })).toString('base64'));
}
const cols = Math.min(Number(o.cols ?? 2), shots.length);
const sheet = await browser.newPage();
await sheet.setViewportSize({ width: w * cols * scale, height: scale * h * Math.ceil(shots.length / cols) });
await sheet.setContent(`<body style="margin:0;display:grid;grid-template-columns:repeat(${cols},1fr)">${shots.map(s => `<img style="width:100%;display:block" src="data:image/png;base64,${s}">`).join('')}`);
await sheet.waitForTimeout(200);
writeFileSync(out, await sheet.screenshot({ type: 'png' }));
await browser.close();
