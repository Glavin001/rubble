// Measurement only, preloaded by the browser harness (profile-webgpu.mjs --preload, which
// the peak gate always passes) before any page script: every pipeline and shader module
// the page creates, with when and how long. `window.__pipeLog` holds rows
//   [kind, label, t (performance.now() at the call, ms), ms (the call; for an async
//    creation the time until its promise settled), bytes (a module's WGSL length), ok]
// kind: 'compute' / 'render' (synchronous createComputePipeline / createRenderPipeline),
// 'computeAsync' / 'renderAsync', 'module' (createShaderModule).
// A synchronous creation in Chrome compiles on the GPU process's main thread (a cold
// Tint and Metal compile: tens of ms to minutes), so one made after the simulation's
// first step is a first-load hitch; an async one compiles on a worker thread.
// It changes nothing the page does: each call is forwarded unchanged.
(() => {
  if (typeof GPUDevice === 'undefined' || window.__pipeLog) return;
  const log = (window.__pipeLog = []);
  const CAP = 20000;
  const label = (d) => d?.label || d?.compute?.entryPoint || d?.vertex?.entryPoint || '?';
  const wrapSync = (name, kind) => {
    const f = GPUDevice.prototype[name];
    if (!f) return;
    GPUDevice.prototype[name] = function (desc) {
      const t = performance.now();
      try { return f.call(this, desc); } finally {
        if (log.length < CAP) log.push([kind, label(desc), t, performance.now() - t, kind === 'module' ? (desc?.code?.length ?? 0) : 0, 1]);
      }
    };
  };
  const wrapAsync = (name, kind) => {
    const f = GPUDevice.prototype[name];
    if (!f) return;
    GPUDevice.prototype[name] = function (desc) {
      const t = performance.now();
      const row = [kind, label(desc), t, -1, 0, 0];
      if (log.length < CAP) log.push(row);
      const p = f.call(this, desc);
      p.then(() => { row[3] = performance.now() - t; row[5] = 1; }, () => { row[3] = performance.now() - t; row[5] = 0; });
      return p;
    };
  };
  wrapSync('createComputePipeline', 'compute');
  wrapSync('createRenderPipeline', 'render');
  wrapSync('createShaderModule', 'module');
  wrapAsync('createComputePipelineAsync', 'computeAsync');
  wrapAsync('createRenderPipelineAsync', 'renderAsync');
})();
