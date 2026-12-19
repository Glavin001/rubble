// The labs cast and receive the same orthographic map, including on a
// paused frame when the camera orbits without rebuilding the depth map.
import assert from 'node:assert/strict';
import test from 'node:test';
import { lightViewProj, norm3 } from '../view-math.mjs';
import { createShowcaseCarRenderer } from '../showcase-car-render.mjs';

const light = norm3([0.45, 0.8, 0.35]);
const at = [3, 1, -4];
test('a closer shadow focus changes texel density without changing the depth scale', () => {
  const wide = lightViewProj(at, light);
  const close = lightViewProj(at, light, 6);
  const project = (a, p) => [0, 1, 2].map(j => p.reduce((v, x, i) => v + a[4 * i + j] * x, a[12 + j]));
  const p = project(close, at);
  assert.ok(Math.hypot(p[0], p[1]) < 1e-6);
  assert.ok(p[2] > 0 && p[2] < 1);
  const nearer = project(close, at.map((v, i) => v + light[i]));
  assert.ok(Math.abs((p[2] - nearer[2]) * 159 - 1) < 1e-6);
  for (let i = 0; i < 16; i++) {
    assert.ok(Math.abs(close[i] - (i % 4 < 2 ? 3 : 1) * wide[i]) < 1e-6);
  }
});

test('a camera-only draw keeps the depth pass matrix, comparison sampler and texture together', () => {
  Object.assign(globalThis, { GPUBufferUsage: {}, GPUTextureUsage: {}, GPUShaderStage: {} });
  const any = () => new Proxy(() => {}, { get: () => any(), apply: () => any() });
  const bindings = new Map(), writes = new Map();
  const device = new Proxy({
    createBuffer: desc => desc,
    createRenderPipeline: desc => ({ getBindGroupLayout: () => desc.label }),
    createBindGroup: ({ layout, entries }) => bindings.set(layout, entries.map(e => e.resource)),
    queue: { writeBuffer: (buf, _, data) => writes.set(buf, data), writeTexture() {} },
  }, { get: (o, key) => o[key] ?? any() });
  const shadow = { view: {}, sampler: {} };
  const car = createShowcaseCarRenderer(device, { format: 'bgra8unorm', shadow });
  const vp = lightViewProj(at, light, 6);
  car.drawDepth(any(), { viewProj: vp });
  car.draw(any(), { viewProj: lightViewProj([1, 2, 3], light), eye: [1, 2, 3], light });
  const [depth, ...other] = bindings.get('showcase-depth');
  assert.equal(other.length, 0, 'the caster cannot sample the target it writes');
  assert.deepEqual(writes.get(depth.buffer), vp);
  for (const pass of ['showcase-draw', 'showcase-glass']) {
    const group = bindings.get(pass);
    assert.ok(group.some(entry => entry.buffer === depth.buffer));
    assert.ok(group.includes(shadow.view));
    assert.ok(group.includes(shadow.sampler));
  }
});
