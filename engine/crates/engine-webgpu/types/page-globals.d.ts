// What the demo pages add to `window` (test hooks the check scripts read) and the WebGPU
// globals the DOM lib of this TypeScript version lacks. Typed loosely on purpose: the
// check is the wasm API (rubble-world.mjs, the generated declarations), not these hooks.
interface Window {
  [hook: `__${string}`]: any;
}
interface Navigator {
  gpu: any;
}
declare const GPUTextureUsage: any;
declare const GPUBufferUsage: any;
