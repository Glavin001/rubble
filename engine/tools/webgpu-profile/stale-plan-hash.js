// Evaluated in a frame-locked page (profile-webgpu.mjs --locked … --eval THIS): the World's
// first two steps taken back to back, so the second is planned before the first's counters
// have come back (as the browser's real-time loop does), then the state hashed after
// step 1 and, stepping on frame-locked, after step 60 (the World's body records and the
// car's nodes). A plan that only changes how the step
// is dispatched leaves both hashes the same (first-load-peaks.md, "The ring's 0.55 s step").
(async () => {
  const w = window.__world, device = w.device();
  const hash = async () => `bodies ${await hashOf(w.bodyBuffer())} car ${await hashOf(w.explicitNodesBuffer())}`;
  const hashOf = async (src) => {
    await device.queue.onSubmittedWorkDone();
    const buf = device.createBuffer({ size: src.size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = device.createCommandEncoder();
    enc.copyBufferToBuffer(src, 0, buf, 0, src.size);
    device.queue.submit([enc.finish()]);
    await buf.mapAsync(GPUMapMode.READ);
    const b = new Uint8Array(buf.getMappedRange());
    // FNV-1a 32 over the bytes, and a running sum of its states as a second word (an
    // equality check, not a cryptographic hash).
    let lo = 0x811c9dc5 >>> 0, hi = 0;
    for (let i = 0; i < b.length; i++) { lo ^= b[i]; lo = Math.imul(lo, 0x01000193) >>> 0; hi = (hi + lo) >>> 0; }
    const n = b.length;
    buf.unmap(); buf.destroy();
    return `${hi.toString(16).padStart(8, '0')}${lo.toString(16).padStart(8, '0')}:${n}`;
  };
  const t0 = performance.now();
  const before = w.stepCount();
  w.step(); w.step();
  const twoMs = performance.now() - t0;
  const h1 = await hash();
  const wall1 = performance.now() - t0;
  // Drain the frames the two steps left, then on frame-locked to step 60.
  const gpu = [];
  for (let k = 0; k < 200 && (w.lastPolledStep ?? -1) < w.stepCount() - 1; k++) {
    const f = w.poll();
    if (!f.empty) w.lastPolledStep = f.lastStep;
    for (const t of f.gpuTimes() || []) gpu.push([t.step, +t.totalMs.toFixed(2), (t.segments || []).slice(0, 3)]);
    f.free();
    await new Promise((r) => setTimeout(r, 5));
  }
  while (w.stepCount() < 60) { const r = await window.__rec.frame(60); if (r?.failed) break; }
  const h60 = await hash();
  return { gpuFirstSteps: gpu, stepsBefore: before, steps: w.stepCount(), hash1: h1, hash60: h60, firstTwoMs: twoMs, toHash1Ms: wall1 };
})()
