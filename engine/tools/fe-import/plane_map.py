"""plane_map.py COARSE.json OFFSET.. : body beams crossing the plane OFFSET m behind the front axle, by |x| and y bin (kN, count)."""
import json, sys, math, collections
c = json.load(open(sys.argv[1]))
N = {n['name']: n for n in c['nodes']}
zs = [w['pos'][2] if 'pos' in w else None for w in c.get('wheels', [])]
ax = max(z for z in zs if z is not None) if zs and zs[0] is not None else None
if ax is None:
    hubs=[n['pos'][2] for n in c['nodes'] if n['part'].startswith('hub_f')]; ax=sum(hubs)/len(hubs)
ys=[n['pos'][1] for n in c['nodes']]; y0=min(ys)
print('front axle z', round(ax,2), 'ground', round(y0,2))
for off in map(float, sys.argv[2:]):
    z = ax - off; g = collections.defaultdict(lambda:[0,0.0]); tot=0
    for b in c['beams']:
        if b['part']!='body' or b['a'] not in N or b['b'] not in N or not b.get('yield_n'): continue
        a, d = N[b['a']]['pos'], N[b['b']]['pos']
        if (a[2]-z)*(d[2]-z) >= 0: continue
        L = math.dist(a,d); f = b['yield_n']*abs(a[2]-d[2])/L*1e-3
        t=(z-a[2])/(d[2]-a[2]); x=abs(a[0]+t*(d[0]-a[0])); y=a[1]+t*(d[1]-a[1])-y0
        k=(min(int(y/0.2),6), min(int(x/0.2),4)); g[k][0]+=1; g[k][1]+=f; tot+=f
    print(f'plane {off} m behind axle (z {z:.2f}): {tot:.0f} kN')
    print('   y\\|x|  ' + ''.join(f'{0.2*i:>5.1f}-{0.2*i+0.2:<5.1f}' for i in range(5)))
    for yb in range(6,-1,-1):
        if any((yb,xb) in g for xb in range(5)):
            print(f'  {0.2*yb:.1f}-{0.2*yb+0.2:.1f} ' + ''.join(f'{g[(yb,xb)][1]:>6.0f}({g[(yb,xb)][0]:>2}) ' if (yb,xb) in g else '     .     ' for xb in range(5)))
