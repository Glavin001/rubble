"""Which heights of a reduced car's left side its collision skin covers (local diagnosis).

side_rays.py CAR/coarse.json Z_REAR Z_FRONT Y_LOW Y_HIGH: horizontal rays every 4 cm along the car
and 3 cm up, from outside toward the middle; # where a skin triangle stops one before |x| < 0.4 m,
. where the side is open. Prints the map (top row highest, front on the left) and the share covered.
Needs numpy (Blender's Python). An open band under a door is a gap in the skin: nothing stops a
node of another car there."""
import json,sys,numpy as np
c=json.load(open(sys.argv[1])); z0,z1,y0,y1=[float(v) for v in sys.argv[2:6]]
P={n['name']:np.array(n['pos']) for n in c['nodes']}
T=[[P[a] for a in t['nodes']] for t in c['triangles']]
def hit(o,d):
    for a,b,cc in T:
        e1,e2=b-a,cc-a; h=np.cross(d,e2); det=e1@h
        if abs(det)<1e-12: continue
        f=1/det; s=o-a; u=f*(s@h)
        if u<0 or u>1: continue
        q=np.cross(s,e1); v=f*(d@q)
        if v<0 or u+v>1: continue
        t=f*(e2@q)
        if t>0 and (o+t*d)[0]>0.4: return True
    return False
rows=[]
for y in np.arange(y0,y1+1e-9,0.03):
    r=''.join('#' if hit(np.array([2.0,y,z]),np.array([-1.0,0,0])) else '.' for z in np.arange(z1,z0-1e-9,-0.04))
    rows.append((y,r))
tot=sum(r.count('#') for _,r in rows); n=sum(len(r) for _,r in rows)
for y,r in reversed(rows): print('%.2f %s'%(y,r))
print('covered %.2f'%(tot/n))
