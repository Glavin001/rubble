// @ts-check
// Drives the sandbox page in Chrome on a real GPU, only through its WebMCP tools
// (document.modelContext), and records the page while it does:
//
//   node sandbox-drive-check.mjs <site dir> <out dir>
//
// It loads the `drive` example (two sedans, a brick wall, a pyramid), steps the World,
// drives the first vehicle at the wall and checks what an agent would see: the step count
// advances, no rigid body is lost or falls through the ground, and the driven vehicle
// moves forward under throttle. The recording is the page in real time on whatever GPU the
// machine has, so it shows that the page works, not how fast it is.
//
// Needs the `playwright` package (resolved through NODE_PATH too) and a Chrome with WebGPU:
// CHROME_CHANNEL (default "chrome") or CHROME (a path). It is run by hand on a machine with a
// physical GPU: GitHub's macOS runners have a virtual GPU whose Metal compiler rejects a vehicle
// kernel (explicit_beams_wide_list), so it is not a CI job.
import { createServer } from 'node:http';
import { createReadStream, existsSync, mkdirSync, statSync, writeFileSync, readdirSync, renameSync } from 'node:fs';
import { extname, join, normalize, resolve } from 'node:path';
import { createRequire } from 'node:module';

const [siteArg, outArg] = process.argv.slice(2);
if (!siteArg || !outArg) {
  console.error('usage: node sandbox-drive-check.mjs <site dir> <out dir>');
  process.exit(2);
}
const SITE = resolve(siteArg), OUT = resolve(outArg);
if (!existsSync(join(SITE, 'sandbox.html'))) {
  console.error(`${SITE} has no sandbox.html: build the site first (engine/scripts/build-web.sh)`);
  process.exit(2);
}
mkdirSync(OUT, { recursive: true });
const { chromium } = createRequire(import.meta.url)('playwright');

const TYPES = { '.html': 'text/html', '.mjs': 'text/javascript', '.js': 'text/javascript', '.json': 'application/json',
  '.wasm': 'application/wasm', '.css': 'text/css', '.png': 'image/png', '.svg': 'image/svg+xml', '.wgsl': 'text/plain' };

/** A static server for the built site (the page needs http for WebGPU and modules). */
function serve() {
  const server = createServer((req, res) => {
    const path = normalize(decodeURIComponent((req.url ?? '/').split('?')[0])).replace(/^(\.\.[/\\])+/, '');
    let file = join(SITE, path);
    if (!file.startsWith(SITE)) { res.writeHead(403).end(); return; }
    if (existsSync(file) && statSync(file).isDirectory()) file = join(file, 'index.html');
    if (!existsSync(file)) { res.writeHead(404).end('not found'); return; }
    res.writeHead(200, { 'content-type': TYPES[extname(file)] ?? 'application/octet-stream' });
    createReadStream(file).pipe(res);
  });
  return new Promise((done) => server.listen(0, '127.0.0.1', () => done(server)));
}

const report = { checks: [], adapter: null, notes: [] };
let failed = false;
function check(name, ok, detail) {
  report.checks.push({ name, ok: !!ok, detail });
  if (!ok) failed = true;
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}${detail === undefined ? '' : `  ${typeof detail === 'string' ? detail : JSON.stringify(detail)}`}`);
}

async function run() {
  const server = await serve();
  const port = /** @type {import('node:net').AddressInfo} */ (server.address()).port;
  const browser = await chromium.launch({
    ...(process.env.CHROME ? { executablePath: process.env.CHROME } : { channel: process.env.CHROME_CHANNEL || 'chrome' }),
    args: ['--enable-unsafe-webgpu', '--enable-features=Vulkan', '--ignore-gpu-blocklist'],
  });
  const context = await browser.newContext({ viewport: { width: 1280, height: 720 }, recordVideo: { dir: OUT, size: { width: 1280, height: 720 } } });
  const page = await context.newPage();
  const errors = [];
  page.on('pageerror', (e) => errors.push(e.message));
  try {
    await page.goto(`http://127.0.0.1:${port}/sandbox.html?scene=drive`);
    await page.waitForFunction(() => /** @type {any} */ (window).__sandboxReady || /** @type {any} */ (window).__sandboxError, null, { timeout: 120_000 });
    await drive(page);
  } finally {
    report.errors = errors;
    await page.screenshot({ path: join(OUT, 'final.png') }).catch(() => {});
    await context.close();
    await browser.close();
    server.close();
    const video = readdirSync(OUT).find((f) => f.endsWith('.webm'));
    if (video) renameSync(join(OUT, video), join(OUT, 'sandbox-drive.webm'));
    writeFileSync(join(OUT, 'report.json'), JSON.stringify(report, null, 2));
  }
}

/** Everything below goes through WebMCP, as an agent's calls would. */
async function drive(page) {
  /** @param {string} name @param {object} [input] */
  const call = (name, input = {}) => page.evaluate(async ([n, i]) => {
    const tools = await /** @type {any} */ (document).modelContext.getTools();
    const tool = tools.find((t) => t.name === n);
    if (!tool) return { ok: false, error: { code: 'notFound', message: `no tool ${n}` } };
    return JSON.parse(await /** @type {any} */ (document).modelContext.executeTool(tool, i));
  }, /** @type {[string, object]} */ ([name, input]));
  const caption = (text) => page.evaluate((t) => {
    let el = document.getElementById('check-caption');
    if (!el) {
      el = document.createElement('div');
      el.id = 'check-caption';
      el.style.cssText = 'position:fixed;left:50%;top:92px;transform:translateX(-50%);z-index:9999;background:rgba(0,0,0,.82);color:#fff;font:600 15px system-ui;padding:7px 14px;border-radius:8px;border:1px solid #555;pointer-events:none';
      document.body.appendChild(el);
    }
    el.textContent = t;
  }, text);

  report.adapter = await page.evaluate(async () => {
    const a = await navigator.gpu?.requestAdapter();
    return a ? { vendor: a.info.vendor, architecture: a.info.architecture, description: a.info.description,
      invocations: a.limits.maxComputeInvocationsPerWorkgroup } : null;
  });
  check('a WebGPU adapter', !!report.adapter, report.adapter);
  const scene = await call('sandbox_get_scene');
  check('the drive scene loaded', scene.ok && scene.counts?.vehicles >= 1 && scene.counts?.objects > 10, scene.counts);
  const before = await call('sandbox_get_vehicles');
  const car = before.vehicles?.[0];
  check('a vehicle to drive', !!car, car && { id: car.id, position: car.position, yaw: car.yaw });
  if (!car || !report.adapter) return;

  // Build the World and let everything settle: the first step compiles the kernels.
  await caption('WebMCP: sandbox_step { steps: 60 } — the World is built from the scene');
  const t0 = Date.now();
  const settled = await call('sandbox_step', { steps: 60 });
  check('60 steps came back', settled.ok && settled.stats?.steps >= 60, settled.ok ? { ...settled.stats, wallMs: Date.now() - t0 } : settled.error);
  if (!settled.ok) return;
  const atRest = await call('sandbox_get_vehicles', { ids: [car.id] });
  const rest = atRest.vehicles?.[0]?.state;
  check('the vehicle is live and on the ground', rest?.live && rest.position[1] > 0 && rest.position[1] < 2, rest && { position: rest.position, speed: rest.speed });

  // Closed-loop driving, as an agent does it: set the input, advance, read the state.
  await caption('WebMCP: sandbox_drive_vehicle { throttle: 1, steps: 120 }');
  const driven = await call('sandbox_drive_vehicle', { id: car.id, throttle: 1, steps: 120 });
  const s = driven.state;
  const moved = rest && s ? Math.hypot(s.position[0] - rest.position[0], s.position[2] - rest.position[2]) : 0;
  check('full throttle for 2 s moves the vehicle forward', driven.ok && moved > 1 && s.forwardSpeed > 0.5,
    driven.ok ? { movedMetres: +moved.toFixed(2), forwardSpeed: s.forwardSpeed, position: s.position } : driven.error);

  // Real time for the recording: play, hold the throttle, then brake.
  await caption('Playing in real time: throttle held, into the wall');
  const play = await call('sandbox_play');
  check('play', play.ok, play.ok ? undefined : play.error);
  await page.waitForTimeout(8000);
  await caption('WebMCP: sandbox_drive_vehicle { throttle: 0, handbrake: true }');
  await call('sandbox_drive_vehicle', { id: car.id, throttle: 0, handbrake: true });
  await page.waitForTimeout(3000);
  await call('sandbox_pause');
  const end = await call('sandbox_get_state');
  check('the simulation kept stepping while playing', end.ok && end.stats?.steps > 240, end.stats);
  report.stats = end.stats;

  // Nothing lost: every object the scene has is still a body above the ground.
  const page0 = await call('sandbox_get_scene', { include: 'objects', limit: 500 });
  const ids = (page0.objects ?? []).map((o) => o.id);
  const bodies = await call('sandbox_read_bodies', { ids });
  const list = bodies.bodies ?? bodies.states ?? [];
  const low = list.filter((b) => !(b.position?.[1] > -0.5));
  check('no object fell through the ground', bodies.ok && list.length === ids.length && low.length === 0, { read: list.length, expected: ids.length, below: low.length });
}

run().then(() => {
  console.log(failed ? 'sandbox drive check: FAILED' : 'sandbox drive check: ok');
  process.exit(failed ? 1 : 0);
}, (e) => {
  console.error(e);
  writeFileSync(join(OUT, 'report.json'), JSON.stringify({ ...report, crash: String(e?.stack ?? e) }, null, 2));
  process.exit(1);
});
