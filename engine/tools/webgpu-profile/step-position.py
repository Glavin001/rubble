"""A peak gate recording's steps by their position in the page frame that took them.

    python3 tools/webgpu-profile/step-position.py [WARM_S] RUN/peaklog.json ...

Per step: first or later among the steps one page frame took (joined through `calls`, the
time each step call was made), and per segment the p50/p90/p99/max for first and for
later steps, with the count of rigid steps over 2 ms. Steps before WARM_S (default 0.3 s)
are left out. Written for the vehicle lab's rigid spikes (2026-12-02): every one of them
was a frame's first step, the drawing's overlap (peak-report's draw-overlap table)."""
import json, sys, statistics as st
from collections import defaultdict


def q(a, p):
    a = sorted(a)
    return a[min(len(a) - 1, round((len(a) - 1) * p))] if a else 0.0


WARM = float(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].replace('.', '').isdigit() else 0.3
files = [f for f in sys.argv[1:] if f.endswith('.json')]
for f in files:
    d = json.load(open(f))
    calls = d['calls']  # [stepIndex, t ms since t0, host ms]
    # group calls into page frames: calls in one rAF callback are within a few ms of each
    # other; frames are >= ~4 ms apart. Use the frames list to split.
    ft = [fr['t'] * 1000 for fr in d['frames']]
    import bisect
    pos = {}  # step index -> (position in frame, steps in frame, frame idx)
    by_frame = defaultdict(list)
    for i, t, _ in calls:
        k = bisect.bisect_right(ft, t + 0.001) - 1
        by_frame[k].append(i)
    for k, idx in by_frame.items():
        for p, i in enumerate(sorted(idx)):
            pos[i] = (p, len(idx), k)
    segs = defaultdict(lambda: defaultdict(list))
    tot = defaultdict(list)
    spikes = defaultdict(lambda: [0, 0])
    unmatched = 0
    for s in d['steps']:
        if s['t'] < WARM:
            continue
        if s['step'] not in pos:
            unmatched += 1
            continue
        p = min(pos[s['step']][0], 1)
        sg = dict(s['seg'])
        tot[p].append(s['ms'])
        for n, ms in sg.items():
            segs[n][p].append(ms)
        rig = sum(ms for n, ms in sg.items() if not (n.startswith('explicit') or n.startswith('cpl_')))
        segs['=rigid'][p].append(rig)
        spikes[p][0] += rig > 2.0
        spikes[p][1] += 1
    print(f"== {f.split('/')[-2]}  (unmatched steps {unmatched})")
    for p in (0, 1):
        n = spikes[p][1]
        if not n:
            continue
        print(f"  {'first' if p == 0 else 'later'} steps of a frame: {n}; rigid > 2 ms: {spikes[p][0]} ({100 * spikes[p][0] / n:.1f} %); total p50 {q(tot[p], .5):.2f} p99 {q(tot[p], .99):.2f} max {max(tot[p]):.2f}")
    names = sorted(segs, key=lambda n: -max(segs[n][0] + segs[n][1] or [0]))[:6]
    for n in names:
        row = []
        for p in (0, 1):
            a = segs[n][p]
            row.append(f"{'first' if p == 0 else 'later'} p50 {q(a, .5):6.2f} p90 {q(a, .9):6.2f} p99 {q(a, .99):6.2f} max {max(a) if a else 0:6.2f} (n {len(a)})")
        print(f"    {n:22s} " + " | ".join(row))
