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
// Elements the pages look up by id are the page's own markup: typed as `any` so a lookup
// needs no cast per element kind (the check is the wasm API, not the DOM).
interface Document {
  getElementById(id: string): any;
}
interface Navigator {
  deviceMemory?: number;
}
declare const GPUMapMode: any;
// Functions the pages' plain (non-module) scripts put on `window`.
declare function togglePanel(...args: any[]): any;
