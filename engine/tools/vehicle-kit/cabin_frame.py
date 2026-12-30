#!/usr/bin/env python3
"""The roof's movement in the cabin's own frame, by station: a measure that does not depend on
which one node a car's layout puts nearest a gauge point.

    python3 -I tools/vehicle-kit/cabin_frame.py OUTLINES_DIR COARSE_JSON

OUTLINES_DIR is `crash_outlines ID --no-render --positions --out DIR` of one crash; COARSE_JSON
the same car's reduced `coarse.json` (rest positions by node name, car frame: x across, y up,
z along, negative behind the front axle). At each moment the rear cabin floor's body frame
nodes (below 0.45 m, z from -2.5 to -1.4, no collision-skin nodes) are fitted rigidly to their
rest places (Horn's quaternion fit); every roof node (body, above 1.25 m) is taken back into
that frame, and its vertical movement averaged in three stations (front header -1.4..-0.9,
middle -1.9..-1.4, rear -2.4..-1.9). A negative drop is a rise (the header pushed up as the
A-pillars bend). The floor fit's median residual says how rigid the floor stayed.

Why: the reduction's `roof_height` gauge is two nodes nearest two points, and a twin with no
node near the reference's floor point measured a floor node 200 mm away: 42 mm of "roof" in a
crash where, measured this way, both cars' roofs move alike (within 5 mm at rest). Across one
reference's meshes this measure agrees within 4 mm at rest. `roofdrop.py` is the cabin
middle's roof against its floor's mean, without the fitted frame. Standard library only.
"""
import json
import math
import os
import re
import sys


def kabsch(P, Q):
    # rigid fit Q ~ R P + t (3x3 via SVD-free Horn quaternion method)
    n=len(P); cp=[sum(p[k] for p in P)/n for k in range(3)]; cq=[sum(q[k] for q in Q)/n for k in range(3)]
    S=[[sum((P[i][a]-cp[a])*(Q[i][b]-cq[b]) for i in range(n)) for b in range(3)] for a in range(3)]
    Sxx,Sxy,Sxz=S[0];Syx,Syy,Syz=S[1];Szx,Szy,Szz=S[2]
    N=[[Sxx+Syy+Szz,Syz-Szy,Szx-Sxz,Sxy-Syx],[Syz-Szy,Sxx-Syy-Szz,Sxy+Syx,Szx+Sxz],
       [Szx-Sxz,Sxy+Syx,-Sxx+Syy-Szz,Syz+Szy],[Sxy-Syx,Szx+Sxz,Syz+Szy,-Sxx-Syy+Szz]]
    v=[1,0,0,0]
    for _ in range(200):  # power iteration on N + cI
        w=[sum((N[i][j]+(10*abs(Sxx)+10*abs(Syy)+10*abs(Szz)+1)*(i==j))*v[j] for j in range(4)) for i in range(4)]
        s=math.sqrt(sum(x*x for x in w)); v=[x/s for x in w]
    q0,qx,qy,qz=v
    R=[[q0*q0+qx*qx-qy*qy-qz*qz,2*(qx*qy-q0*qz),2*(qx*qz+q0*qy)],
       [2*(qy*qx+q0*qz),q0*q0-qx*qx+qy*qy-qz*qz,2*(qy*qz-q0*qx)],
       [2*(qz*qx-q0*qy),2*(qz*qy+q0*qx),q0*q0-qx*qx-qy*qy+qz*qz]]
    return R,cp,cq
def back(R,cp,cq,x):  # moment -> rest frame
    d=[x[k]-cq[k] for k in range(3)]
    return [sum(R[j][i]*d[j] for j in range(3))+cp[i] for i in range(3)]
run, coarse = sys.argv[1], sys.argv[2]
C={n['name']:n for n in json.load(open(coarse))['nodes']}
d=json.load(open(run+"/outlines.json")); names=d['node_names'][0]
skin=re.compile(r'^[a-z]+s\d')
idx=lambda f:[i for i,nm in enumerate(names) if nm in C and C[nm]['part']=='body' and f(C[nm]['pos'],nm)]
floor=idx(lambda p,nm: p[1]<0.45 and -2.5<p[2]<-1.4 and not skin.match(nm))
ROOF_Y=float(os.environ.get('CABIN_ROOF_Y','1.25'))  # a lower car's roof (a coupe's stands near 1.15 m)
roof=idx(lambda p,nm: p[1]>ROOF_Y and -2.4<p[2]<-0.9)
rest=d['moments'][0]['positions'][0]
out=[]
for m in d['moments'][1:]:
    pos=m['positions'][0]
    R,cp,cq=kabsch([rest[i] for i in floor],[pos[i] for i in floor])
    fe=[math.dist(back(R,cp,cq,pos[i]),rest[i]) for i in floor]
    st=[]
    for lo,hi in ((-1.4,-0.9),(-1.9,-1.4),(-2.4,-1.9)):
        dy=[back(R,cp,cq,pos[i])[1]-rest[i][1] for i in roof if lo<=C[names[i]]['pos'][2]<hi]
        st.append("%5.1f" % (-1000*sum(dy)/len(dy)) if dy else "  -  ")
    out.append("%-12s %3dms: roof drop front/mid/rear %s mm; floor residual median %4.1f mm (%d nodes)"%(
        m['name'],m['after_impact_ms']," / ".join(st),1000*sorted(fe)[len(fe)//2],len(floor)))
print("\n".join(out))
