#!/usr/bin/env python3
import csv, sys, os
D = sys.argv[1]
for name in sys.argv[2:]:
    p = os.path.join(D, name + ".csv")
    if not os.path.exists(p):
        print(name, "no data"); continue
    rows = list(csv.DictReader(open(p)))
    rows = rows[1:]  # the first closed pass has no previous hashes
    n = len(rows)
    if n == 0:
        print(name, "0 passes"); continue
    m = lambda k: sum(int(r[k]) for r in rows) / n
    print(f"== {name}: {n} passes (mean a pass)")
    print(f"  plan pairs {m('plan_pairs'):.0f}, overlapping {m('overlap_pairs'):.1f}; owners offered {m('owners'):.1f}, offered pts {m('offered'):.0f}")
    print(f"  elements: threads {m('el_threads'):.0f} (tris {m('tris'):.0f}, points {m('points'):.0f}) -> listed tris {m('listed'):.0f}, gathered cands {m('cands'):.0f}")
    print(f"  grids: workgroups {m('grid_wg'):.1f}, owners with cands {m('own_cands'):.1f}")
    print(f"  walk: threads {m('walk_threads'):.0f}, threads listing a pair {m('walk_work'):.0f}, big tris {m('big'):.1f}")
    print(f"  pairs: threads {m('pair_threads'):.0f}, listed pairs {m('pairs'):.0f}, hits {m('hits'):.1f}; mode {m('mode'):.2f}")
    for k, lab in (("tris", "listed triangles"), ("cands", "candidate set"), ("pairs", "pair set")):
        ch, nz = m("ch_" + k), m("nz_" + k)
        frac = sum(1 for r in rows if int(r["ch_" + k]) == 0) / n
        print(f"  {lab}: owners nonempty {nz:.1f}, owners changed {ch:.2f}/pass; passes with no change {100*frac:.0f}%")
