// node --test tests/crash_facility.test.mjs. Capture uniforms and depth
// state on the real browser drawing path without compiling any kernels.
import assert from 'node:assert/strict';
import test from 'node:test';
import { createSceneRenderer } from '../one-world-render.mjs';
import { createShowcaseCarRenderer } from '../showcase-car-render.mjs';

Object.assign(globalThis, {
  GPUBufferUsage: {}, GPUTextureUsage: {}, GPUShaderStage: {}, GPUMapMode: {},
});

function capture() {
  const any = () => new Proxy(() => {}, { get: () => any(), apply: () => any() });
  const draws = new Map();
  const writes = new Map();
  const device = new Proxy({
    createBuffer: ({ label }) => ({ label }),
    createRenderPipeline(p) { draws.set(p.label, p); return { label: p.label, getBindGroupLayout: any }; },
    queue: {
      writeBuffer(buffer, offset, data) {
        if (offset === 0) writes.set(buffer.label, data.slice());
      },
      writeTexture() {},
    },
  }, { get: (t, k) => t[k] ?? any() });
  return { device, pass: any(), draws, writes };
}

test('switching to drive and back resets the background and car reflection together', () => {
  const { device, pass, draws, writes } = capture();
  const format = 'bgra8unorm';
  const scene = createSceneRenderer(device, { format });
  const cars = createShowcaseCarRenderer(device, {
    format, outdoor: true, facility: true, contactDepth: true, shadow: scene.shadow,
  });
  const viewProj = new Float32Array(16);
  const eye = [0, 1, 5];
  for (const [facility, asphalt, expected] of [[true, true, 1], [false, false, 0], [false, true, -1], [true, true, 1]]) {
    scene.frame({ viewProj, invViewProj: viewProj, eye, focus: [0, 0, 0], ground: 0, facility, asphalt });
    assert.equal(writes.get('one-world-frame')[75], expected);
    cars.draw(pass, { viewProj, eye, facility });
    assert.equal(writes.get('showcase-frame')[23], facility ? -1 : 0);
  }
  // Even if a wheel is at floor level, the barrier in front must occlude its stamp.
  const contact = draws.get('showcase-contact').depthStencil;
  assert.equal(contact.depthCompare, 'less-equal');
  assert.equal(contact.depthWriteEnabled, false);
});

test('a matte slab gets tyre contact without the optional mirror passes', () => {
  const { device } = capture();
  const cars = createShowcaseCarRenderer(device, { format: 'bgra8unorm', facility: true });
  const floorPasses = (strength) => {
    const labels = [];
    const pass = { setPipeline(p) { labels.push(p.label); }, setBindGroup() {} };
    cars.drawReflection(pass, { viewProj: new Float32Array(16), eye: [0, 1, 5], strength });
    return labels;
  };
  assert.deepEqual(floorPasses(0), ['showcase-contact']);
  assert.deepEqual(floorPasses(0.16), ['showcase-mirror-depth', 'showcase-mirror', 'showcase-contact']);
});
