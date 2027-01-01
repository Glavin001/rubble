// Draws the films that `engine-softbody-lab`'s `footage` wrote, in headless Chromium, and joins them with ffmpeg.
//
//   node tools/crash-footage/render.mjs FILMS THREE OUT [only=id,id] [w=1280] [h=720] [every=1] [stills=0.5,1]
//
// FILMS: that example's OUT. THREE: an unpacked `three` package (npm pack three@0.180.0). Writes OUT/<id>.mp4, the
// frames at 30 a second: an eighth of real speed up to half a second after the touch (240 frames a second were
// filmed), half speed after it. `stills`: those shares of the film as PNGs alone, no film. It is a picture of what
// the physics did, and says nothing about how fast it ran.
import { createServer } from 'node:http';
import { createReadStream, existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { spawn } from 'node:child_process';
import { createRequire } from 'node:module';
import { dirname, join, normalize } from 'node:path';
import { fileURLToPath } from 'node:url';

const { chromium } = createRequire(import.meta.url)('playwright');
const [films, three, out, ...rest] = process.argv.slice(2), o = Object.fromEntries(rest.map(a => a.split('=')));
const here = dirname(fileURLToPath(import.meta.url)), [w, h, every] = [+(o.w ?? 1280), +(o.h ?? 720), +(o.every ?? 1)];
mkdirSync(out, { recursive: true });
const KIND = { html: 'text/html', js: 'text/javascript' };
const server = createServer((q, r) => {
  const p = normalize(decodeURIComponent(new URL(q.url, 'http://x').pathname));
  const f = p.startsWith('/film/') ? join(films, p.slice(6)) : p.startsWith('/three/') ? join(three, p.slice(7)) : join(here, p);
  if (p.includes('..') || !existsSync(f)) return r.writeHead(404).end();
  r.writeHead(200, { 'content-type': KIND[f.split('.').pop()] ?? 'application/octet-stream' });
  createReadStream(f).pipe(r);
}).listen(0, '127.0.0.1');
await new Promise(r => server.once('listening', r));
const ids = o.only?.split(',') ?? readdirSync(films).filter(d => existsSync(join(films, d, 'scene.json')));
const browser = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
for (const id of ids) {
  const t0 = Date.now(), page = await browser.newPage({ viewport: { width: w, height: h } });
  page.on('pageerror', e => console.error(id, e.message));
  page.on('console', m => m.type() === 'error' && console.error(id, m.text()));
  await page.goto(`http://127.0.0.1:${server.address().port}/render.html?id=${id}&w=${w}&h=${h}`);
  await page.waitForSelector('body[data-ready]', { timeout: 60000 });
  const n = JSON.parse(readFileSync(join(films, id, 'scene.json'))).times.length;
  // (The glass flies on from frame to frame, so stills draw the frames before them too, every eighth.)
  const shot = async (k, turn, type) => Buffer.from((await page.evaluate(async ([k, turn, type]) => { await window.draw(k, turn); return document.getElementById('view').toDataURL(type, 0.95); }, [k, turn, type])).split(',')[1], 'base64');
  const turn = k => 0.5 * (k / n - 0.35);
  if (o.stills) {
    for (const s of o.stills.split(',').map(Number)) { const k = Math.min(n - 1, Math.round(s * (n - 1))); await page.evaluate(async k => { for (let i = 0; i < k; i += 8) await window.draw(i, 0, 1, false); }, k); writeFileSync(join(out, `${id}-${s}.png`), await shot(k, turn(k), 'image/png')); }
  } else {
    const ff = spawn('ffmpeg', ['-v', 'error', '-y', '-f', 'image2pipe', '-c:v', 'mjpeg', '-framerate', String(30 / every), '-i', '-', '-c:v', 'libx264', '-crf', '20', '-pix_fmt', 'yuv420p', '-r', '30', join(out, `${id}.mp4`)], { stdio: ['pipe', 'inherit', 'inherit'] });
    for (let k = 0; k < n; k += every) if (!ff.stdin.write(await shot(k, turn(k), 'image/jpeg'))) await new Promise(r => ff.stdin.once('drain', r));
    ff.stdin.end();
    await new Promise(r => ff.once('close', r));
  }
  console.log(`${id}: ${n} frames, ${((Date.now() - t0) / 1e3).toFixed(0)} s`);
  await page.close();
}
await browser.close();
server.close();
