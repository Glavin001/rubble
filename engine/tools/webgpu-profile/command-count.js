// Measurement only, preloaded by the browser harness (profile-webgpu.mjs --preload): counts
// the WebGPU calls a page makes, so the host's per-frame command stream (what Chrome's GPU
// process decodes) can be sized: `window.__cmdCount()` returns the totals since the last
// call and the wall ms they span. Each call is forwarded unchanged (the wrapper adds a few
// hundred ns per call: use it for counts, not for timing the page).
(() => {
  if (typeof GPUDevice === 'undefined' || window.__cmdCount) return;
  const n = Object.create(null);
  let t0 = performance.now();
  const wrap = (proto, name) => {
    const f = proto?.[name];
    if (!f) return;
    proto[name] = function (...a) { n[name] = (n[name] || 0) + 1; return f.apply(this, a); };
  };
  for (const k of ['createBindGroup', 'createCommandEncoder', 'createBuffer']) wrap(GPUDevice.prototype, k);
  for (const k of ['beginComputePass', 'beginRenderPass', 'copyBufferToBuffer', 'clearBuffer', 'resolveQuerySet', 'finish']) wrap(GPUCommandEncoder.prototype, k);
  for (const k of ['setPipeline', 'setBindGroup', 'dispatchWorkgroups', 'dispatchWorkgroupsIndirect', 'pushDebugGroup', 'end']) wrap(GPUComputePassEncoder.prototype, k);
  for (const k of ['submit', 'writeBuffer']) wrap(GPUQueue.prototype, k);
  window.__cmdCount = () => {
    const now = performance.now();
    const out = { ms: now - t0, ...n };
    for (const k of Object.keys(n)) delete n[k];
    t0 = now;
    return out;
  };
})();
