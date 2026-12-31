// Recorder-only instrumentation. Injected in a loopback copy, never in the live lab.
import { createHash } from 'node:crypto';

export const digest = bytes => createHash('sha256').update(bytes).digest('hex');

export function lockedQuery(query, times, views) {
  const q = new URLSearchParams(query);
  for (const key of q.keys()) {
    if (q.getAll(key).length !== 1) throw Error('Duplicate query option: ' + key);
  }
  if (!times.length || times.some((t, i) => !Number.isFinite(t) || t < 0 || (i && t <= times[i - 1]))) {
    throw Error('Choose increasing, non-negative simulation times');
  }
  if (!views.length || views.some(v => v.length !== 3 || !v.every(Number.isFinite) || v[2] <= 0)) {
    throw Error('Provide yaw,pitch,positive distance for each camera');
  }
  // The wide shot follows the post regardless of orbit. Use the free orbit.
  for (const [key, value] of Object.entries({ record: 1, review: 1, nodeTrace: 1, clean: 1, view: 'live', cam: 'orbit' })) {
    q.set(key, value);
  }
  return q.toString();
}

export function instrumentLab(html) {
  const clock = 'time: performance.now() / 1000,';
  const record = 'window.__rec = {';
  for (const anchor of [clock, record]) {
    if (html.split(anchor).length !== 2) throw Error('Update paint lock for changed lab: ' + anchor);
  }
  // No calls to frame() inside this block. Zero elapsed time also holds the
  // camera smoother, and resetting camFree removes the previous view's ray cap.
  return html.replace(clock, 'time: W.lab.time(),').replace(record, `
    window.__paintView = async ([yaw, pitch, dist]) => {
      const t = W.lab.time();
      camFree = Infinity;
      Object.assign(orbit, { yaw, pitch, dist, auto: 0 });
      window.__paintDraws = 0;
      await draw(0, 0, 0, false);
      await W.device.queue.onSubmittedWorkDone();
      if (window.__failed || t !== W.lab.time() || !window.__paintDraws) {
        throw Error(window.__failed || 'Clock moved or no matching draw pipeline ran');
      }
      return { t, sample: window.__nodeSample, eye: cam.eye, at: cam.at, size: [canvas.width, canvas.height] };
    };
    ${record}`);
}

export function proof({ t, sample, eye, at, size }) {
  if (!Number.isFinite(t) || !sample?.n?.length || !sample.n.every(Number.isFinite)
      || !Number.isFinite(sample.t) || Math.abs(sample.t - t) > 1e-6
      || ![eye, at].every(v => v?.length === 3 && v.every(Number.isFinite))
      || size?.length !== 2 || !size.every(n => Number.isInteger(n) && n > 0)) {
    throw Error('Missing, stale or invalid first-car trace or camera');
  }
  return { t, eye, at, size, sampleHash: digest(JSON.stringify(sample)) };
}
