import test from 'node:test';
import assert from 'node:assert/strict';

globalThis.self = {};
const { workerImports } = await import('../visual-worker.mjs');
delete globalThis.self;

test('the blob worker resolves wasm-bindgen snippets beside the glue and the GPU wait shim beside the page', () => {
  const glue = 'https://example.org/lab/generated/world-wasm/engine_world_wasm.js';
  const gpuWait = 'https://example.org/lab/fracture/gpu-wait.mjs';
  const src = `import { kernel } from './snippets/hash/inline0.js';
import * as wait from "rubble-gpu-wait"
import { other } from "./snippets/hash/inline1.js";
const fallback = new URL('world.wasm', import.meta.url);`;
  assert.equal(workerImports(src, { glue, gpuWait }),
    `import { kernel } from "https://example.org/lab/generated/world-wasm/snippets/hash/inline0.js";
import * as wait from "https://example.org/lab/fracture/gpu-wait.mjs"
import { other } from "https://example.org/lab/generated/world-wasm/snippets/hash/inline1.js";
const fallback = new URL('world.wasm', import.meta.url);`);
});
