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
  for (const k of ['dispatchWorkgroups', 'dispatchWorkgroupsIndirect', 'pushDebugGroup', 'end']) wrap(GPUComputePassEncoder.prototype, k);
  // setPipeline / setBindGroup, and how many repeat what the pass already has set (the
  // same pipeline; the same bind group at the same index with no dynamic offsets): calls a
  // host could leave out without changing the work.
  const last = new WeakMap();
  const sp = GPUComputePassEncoder.prototype.setPipeline;
  GPUComputePassEncoder.prototype.setPipeline = function (p) {
    let st = last.get(this); if (!st) last.set(this, (st = { p: null, g: [] }));
    n.setPipeline = (n.setPipeline || 0) + 1;
    if (st.p === p) n.setPipelineSame = (n.setPipelineSame || 0) + 1;
    st.p = p;
    return sp.call(this, p);
  };
  const sb = GPUComputePassEncoder.prototype.setBindGroup;
  GPUComputePassEncoder.prototype.setBindGroup = function (i, g, ...rest) {
    let st = last.get(this); if (!st) last.set(this, (st = { p: null, g: [] }));
    n.setBindGroup = (n.setBindGroup || 0) + 1;
    const dyn = rest.length && rest[0] && rest[0].length;
    if (!dyn && st.g[i] === g) n.setBindGroupSame = (n.setBindGroupSame || 0) + 1;
    st.g[i] = dyn ? null : g;
    return sb.call(this, i, g, ...rest);
  };
  for (const k of ['submit', 'writeBuffer']) wrap(GPUQueue.prototype, k);
  window.__cmdCount = () => {
    const now = performance.now();
    const out = { ms: now - t0, ...n };
    for (const k of Object.keys(n)) delete n[k];
    t0 = now;
    return out;
  };
})();
