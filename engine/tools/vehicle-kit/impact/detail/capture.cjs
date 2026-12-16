// Run under the GPU lock after prepare.py, from engine/.
// node tools/vehicle-kit/impact/detail/capture.cjs RIG ORDINARY_DIR CONTINUOUS_DIR WORK corner50 [other scenes...]
'use strict';
const assert = require('node:assert/strict');
const { createHash } = require('node:crypto');
const fs = require('node:fs');
const http = require('node:http');
const path = require('node:path');

const engine = path.resolve(__dirname, '../../../..');
const viewport = { width: 1440, height: 810 };
const alternate = { corner50: 16, corner90: 16, corner130: 8, half108: 32, frontal56: null };
const read = file => JSON.parse(fs.readFileSync(file, 'utf8'));
const hash = bytes => createHash('sha256').update(bytes).digest('hex');
const point = p => Array.isArray(p) && p.length === 3 && p.every(Number.isFinite);

function inputs(scene, dirs, work, anchors, tracks) {
  assert(Object.hasOwn(alternate, scene), 'Unknown scene ' + scene);
  const faces = read(path.join(work, scene + '.all-faces.json'));
  assert.equal(faces.samples, 49, 'Expected 49 live collision samples for ' + scene);
  const hits = Array.from({ length: 49 }, () => []);
  for (const comparison of faces.comparisons) {
    for (const { sample, hits: crossings } of comparison.events) {
      assert(Number.isInteger(sample) && hits[sample], 'Invalid crossing index');
      for (const h of crossings) {
        assert(point(h.point_m), 'Missing crossing position');
        hits[sample].push(h.point_m);
      }
    }
  }
  assert(tracks[scene]?.length && anchors[scene], 'Missing prepared data for ' + scene);
  return Object.entries(dirs).map(([folder, dir]) => {
    const file = path.join(dir, scene + '.nodes.json');
    const { data, query, rigDigest } = read(file);
    const qs = new URLSearchParams(query);
    assert(rigDigest && rigDigest === faces.rig_digest, 'Rig mismatch in ' + file);
    assert.equal(qs.get('car'), 'kit_midsize', file);
    const allowed = folder === 'collectcc' ? ['1', 'true'] : ['0', 'false'];
    assert(allowed.includes(qs.get('continuous') ?? '0'), 'Unexpected contact mode in ' + file);
    if (folder === 'livefaces') assert.equal(query, faces.query, file);
    assert(data?.length === 49, 'Need the initial state and 48 frames in ' + file);
    const count = (data[0].n.length - 4) / 12; // firstCarTrace appends the four origin words.
    assert(Number.isInteger(count) && count > 0, 'Invalid node stride in ' + file);
    const extra = [];
    for (let i = 0; i <= 48; i++) {
      const { n, t, collisionFaces } = data[i];
      assert(Number.isFinite(t) && n.length === count * 12 + 4 && n.every(Number.isFinite)
        && collisionFaces?.length && collisionFaces.length % 3 === 0, file + ' sample ' + i);
      if (!i) continue;
      const a = anchors[scene][folder][i];
      assert([a.origin, a.x, a.y, a.z].every(point), 'Invalid camera anchor ' + i);
      extra[i] = tracks[scene].map(track => track[folder][i]);
      assert(extra[i].every(point), 'Missing paint track at sample ' + i);
      if (folder === 'livefaces') extra[i].push(...hits[i]);
    }
    return { scene, folder, data, query, rigDigest, extra, anchors: anchors[scene][folder] };
  });
}

// Camera position, aim and up follow the same fitted roof basis on both recordings.
function camera(scene, angle, a) {
  const aim = scene === 'half108' ? [.85, .70, .30] : scene === 'corner130' ? [.80, .63, .68]
    : scene === 'frontal56' ? [.83, .70, .73] : [.81, .62, 1.06];
  const [eye, at, lens] = angle === 'cover' ? [[2.30, 1.49, 2.42], [.55, .48, 1.13], 2.68]
    : angle === 'high' ? [[2.54, 1.68, 1.96], aim, 2.32] : [[3.95, .99, aim[2] - .44], aim, 3.65];
  const world = p => a.origin.map((x, i) => x + p[0] * a.x[i] + p[1] * a.y[i] + p[2] * a.z[i]);
  return { eye: world(eye), at: world(at), lens, up: a.y };
}

// Runs in the lab page. Only sample the four MSAA depths at the projected pixels.
async function readDepth(w, coords) {
  const d = w.device;
  if (w.depthTex.sampleCount !== 4) throw Error('Expected 4x MSAA');
  if (!window.depthProbe) {
    const module = d.createShaderModule({ code: `
      @group(0) @binding(0) var depths: texture_depth_multisampled_2d;
      @group(0) @binding(1) var<storage,read_write> vals: array<vec4f>;
      @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
        let i = id.x;
        if (i >= arrayLength(&vals)) { return; }
        let q = vec2i(vals[i].xy);
        vals[i] = vec4f(textureLoad(depths, q, 0), textureLoad(depths, q, 1),
                        textureLoad(depths, q, 2), textureLoad(depths, q, 3));
      }` });
    window.depthProbe = await d.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'main' } });
  }
  const data = new Float32Array(coords.length * 4);
  coords.forEach(([x, y], i) => { data[4 * i] = x; data[4 * i + 1] = y; });
  const size = data.byteLength;
  const buf = d.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
  const readback = d.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  try {
    d.queue.writeBuffer(buf, 0, data);
    const pipeline = window.depthProbe;
    const group = d.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [
      { binding: 0, resource: w.depthTex.createView() }, { binding: 1, resource: { buffer: buf } },
    ] });
    const enc = d.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(Math.ceil(coords.length / 64));
    pass.end();
    enc.copyBufferToBuffer(buf, 0, readback, 0, size);
    d.queue.submit([enc.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    return Array.from(new Float32Array(readback.getMappedRange()));
  } finally {
    readback.destroy();
    buf.destroy();
  }
}

// Modify the loopback response only. Leave stepping, interpolation and recorder readbacks intact.
function cameraPage(html) {
  function replace(before, after) {
    assert.equal(html.split(before).length, 2, 'Vehicle Lab capture hook changed at ' + before);
    html = html.replace(before, () => after);
  }
  replace('const f = 1 / Math.tan(FOV / 2), nf', 'const f = window.film?.lens || 1 / Math.tan(FOV / 2), nf');
  replace('x = norm3(cross3([0, 1, 0], z))', 'x = norm3(cross3(window.film?.up || [0, 1, 0], z))');
  const cameraCall = 'const vp = viewProj(cam.eye, cam.at, canvas.width / canvas.height, 0.1, 2500);';
  replace(cameraCall, 'if (window.film) { cam.eye = window.film.eye; cam.at = window.film.at; }' + cameraCall
    + 'window.filmVP = Array.from(vp);');
  const usage = 'format: DEPTH, sampleCount: SAMPLES, usage: GPUTextureUsage.RENDER_ATTACHMENT';
  replace(usage, usage + ' | GPUTextureUsage.TEXTURE_BINDING');
  replace("depthStoreOp: 'discard'", "depthStoreOp: 'store'");
  replace('window.__rec = {', readDepth.toString() + `
    window.measureDepth = coords => readDepth(W, coords);
    window.reframe = async film => {
      window.film = film;
      await draw(0, 0, 0, false);
      await W.device.queue.onSubmittedWorkDone();
    };
    window.__rec = {`);
  return html;
}

async function project({ opts, extra }) {
  await window.reframe(opts);
  const vp = window.filmVP, n = window.__nodeSample.n;
  const { width, height } = document.querySelector('canvas');
  const origin = n.length - 4;
  const nodes = Array.from({ length: origin / 12 }, (_, i) => [0, 1, 2].map(k => n[i * 12 + k] + n[origin + k]));
  const pixels = nodes.concat(extra).map(([x, y, z]) => {
    const m = [0, 1, 2, 3].map(k => vp[k] * x + vp[4 + k] * y + vp[8 + k] * z + vp[12 + k]);
    return [width * .5 * (1 + m[0] / m[3]), height * .5 * (1 - m[1] / m[3]), m[3]];
  });
  const clamp = (v, size) => Math.max(0, Math.min(size - 1, Math.floor(v)));
  const depth = await window.measureDepth(pixels.map(([x, y]) => [clamp(x, width), clamp(y, height)]));
  const proj = pixels.map(([x, y, d], i) => {
    const samples = depth.slice(i * 4, i * 4 + 4).map(q => .1 * 2500 / (2500 - q * (2500 - .1)));
    return [x, y, d, Math.min(...samples), Math.max(...samples)];
  });
  return { vp, size: [width, height], proj };
}

function localServer(rig, served) {
  const web = fs.realpathSync(path.join(engine, 'crates/engine-webgpu'));
  const html = cameraPage(fs.readFileSync(path.join(web, 'vehicle-lab.html'), 'utf8'));
  for (const file of ['engine_world_wasm.js', 'engine_world_wasm_bg.wasm']) {
    fs.accessSync(path.join(web, 'generated/world-wasm', file));
  }
  const types = { '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript',
    '.wasm': 'application/wasm', '.json': 'application/json', '.jpg': 'image/jpeg', '.png': 'image/png' };
  return http.createServer((req, res) => {
    if (!['GET', 'HEAD'].includes(req.method)) return res.writeHead(405).end();
    try {
      const url = decodeURIComponent(req.url.split('?')[0]);
      const prefix = /^\/__mods\/kit_midsize(?:_new)?\//;
      const isRig = prefix.test(url);
      if (!isRig && url.startsWith('/__mods/') && !['/__mods/designs.json', '/__mods/index.json'].includes(url)) {
        return res.writeHead(404).end();
      }
      const root = isRig ? rig : web;
      const name = isRig ? url.replace(prefix, '') : url.slice(1);
      if (!url.startsWith('/') || name.includes('\\') || name.split('/').some(p => !p || p.startsWith('.'))) {
        return res.writeHead(400).end();
      }
      const file = fs.realpathSync(path.join(root, name));
      if (!file.startsWith(root + path.sep) || !fs.statSync(file).isFile()) return res.writeHead(404).end();
      const bytes = url === '/vehicle-lab.html' ? Buffer.from(html) : null;
      res.setHeader('Content-Type', types[path.extname(file)] || 'application/octet-stream');
      res.setHeader('Cache-Control', 'no-store');
      res.setHeader('Content-Length', bytes?.length ?? fs.statSync(file).size);
      if (req.method === 'HEAD') return res.end();
      const body = bytes ?? fs.readFileSync(file);
      if (isRig) served.set(name, hash(body));
      res.end(body);
    } catch {
      res.writeHead(404).end();
    }
  });
}

async function record(page, chrome, base, work, served, job, errors) {
  const { scene, folder, query, data, anchors, extra, rigDigest } = job;
  const out = path.join(work, scene, folder);
  for (const dir of [path.dirname(out), out]) {
    fs.mkdirSync(dir, { recursive: true });
    assert.equal(fs.realpathSync(dir), dir, 'Unexpected output directory symlink');
  }
  served.clear();
  await page.goto(base + '/vehicle-lab.html?record=1&' + query, { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(() => !!window.__rec || !!window.__failed, null, { timeout: 280000 });
  const failed = await page.evaluate(() => window.__failed);
  if (failed) throw Error(failed);
  // The recorder fingerprints the rig files actually fetched, excluding HEAD requests.
  const digest = hash(JSON.stringify([...served].sort(([a], [b]) => a.localeCompare(b))));
  assert.equal(digest, rigDigest, 'Served rig differs from the recording');
  for (let i = 0; i <= 48; i++) {
    const state = await page.evaluate(async advance => {
      const frame = advance ? await window.__rec.frame(window.__rec.rate) : { t: 0 };
      if (frame.failed || window.__failed) throw Error(frame.failed || window.__failed);
      return { sample: window.__nodeSample, time: frame.t };
    }, i > 0);
    const s = state.sample, ref = data[i], label = scene + '/' + folder + ' frame ' + i;
    assert.equal(state.time, ref.t, label + ' recorder time');
    assert.equal(s.t, ref.t, label + ' readback time');
    for (const key of ['n', 'collisionFaces']) {
      assert.equal(s[key].length, ref[key].length, label + ' ' + key + ' length');
      const j = s[key].findIndex((value, k) => value !== ref[key][k]);
      if (j !== -1) assert.equal(s[key][j], ref[key][j], label + ' ' + key + '[' + j + ']');
    }
    assert.deepEqual(s.sheet, ref.sheet, label + ' sheet damage');
    if (!i) continue;
    const cameras = ['side'];
    if (alternate[scene] === i) cameras.push(scene === 'half108' ? 'cover' : 'high');
    for (const angle of cameras) {
      const opts = camera(scene, angle, anchors[i]);
      const info = await page.evaluate(project, { opts, extra: extra[i] });
      assert.deepEqual(info.size, [viewport.width, viewport.height], label + ' canvas');
      assert(info.proj.every(p => p.every(Number.isFinite)), label + ' invalid depth projection');
      const tag = path.join(out, angle + String(i).padStart(2, '0'));
      const jpg = await page.screenshot({ type: 'jpeg', quality: 94 });
      if (errors.length) throw Error(errors.join('\n'));
      for (const [ext, bytes] of [['.jpg', jpg], ['.json', JSON.stringify({ ...info, opts, chrome })]]) {
        assert(!fs.lstatSync(tag + ext, { throwIfNoEntry: false })?.isSymbolicLink(), 'Unexpected symlink ' + tag + ext);
        fs.writeFileSync(tag + ext, bytes);
      }
    }
    if (i % 8 === 0) console.log('Matched', label);
  }
}

async function main() {
  const [rigPath, livefaces, collectcc, workPath, ...scenes] = process.argv.slice(2);
  assert(scenes.length, 'Usage: capture.cjs RIG ORDINARY_DIR CONTINUOUS_DIR WORK corner50 [other scenes...]');
  const rig = fs.realpathSync(rigPath), work = fs.realpathSync(workPath);
  fs.accessSync(path.join(rig, 'files.json'));
  const anchors = read(path.join(work, 'anchors.json')), tracks = read(path.join(work, 'tracks.json'));
  const jobs = scenes.flatMap(scene => inputs(scene, { livefaces, collectcc }, work, anchors, tracks));
  const modules = path.resolve(process.env.WEB_MODULES || path.join(engine, '../web/node_modules'));
  const { chromium } = require(path.join(modules, 'playwright'));
  const served = new Map();
  const server = localServer(rig, served);
  await new Promise((resolve, reject) => server.once('error', reject).listen(0, '127.0.0.1', resolve));
  let browser;
  try {
    const base = 'http://127.0.0.1:' + server.address().port;
    browser = await chromium.launch({ channel: 'chrome', headless: true,
      args: ['--no-first-run', '--disable-background-timer-throttling', '--disable-renderer-backgrounding'] });
    const page = await browser.newPage({ viewport });
    const errors = [];
    page.on('pageerror', err => errors.push(err.message));
    page.on('console', m => { if (m.type() === 'error' && !m.text().includes('404')) errors.push(m.text()); });
    for (const job of jobs) {
      await record(page, browser.version(), base, work, served, job, errors);
    }
  } finally {
    server.closeAllConnections();
    server.close();
    await browser?.close();
  }
}

main().catch(error => { console.error(error); process.exitCode = 1; });
