"""plane_beams.py COARSE.json Z [Z..]: the beams crossing each z plane: count, sum yield*cos, by node-name prefix pair, the strongest."""
import json, sys, math, collections, re
c = json.load(open(sys.argv[1]))
N = {n['name']: n for n in c['nodes']}
for z in map(float, sys.argv[2:]):
    tot = 0; by = collections.Counter(); cnt = collections.Counter(); rows = []
    for b in c['beams']:
        if b['a'] not in N or b['b'] not in N or not b.get('yield_n'): continue
        a, d = N[b['a']]['pos'], N[b['b']]['pos']
        if (a[2] - z) * (d[2] - z) >= 0: continue
        L = math.dist(a, d); cos = abs(a[2] - d[2]) / L
        f = b['yield_n'] * cos * 1e-3
        key = (b['part'], b.get('role'))
        tot += f; by[key] += f; cnt[key] += 1; rows.append((f, b['a'], b['b'], round(L, 2), b['part']))
    print(f'z {z}: {sum(cnt.values())} beams, {tot:.0f} kN;', ', '.join(f'{k[0]}/{k[1]} {cnt[k]}: {v:.0f}' for k, v in by.most_common(8)))
    print('   strongest:', [(round(r[0]), r[1], r[2], r[3]) for r in sorted(rows, reverse=True)[:10]])
