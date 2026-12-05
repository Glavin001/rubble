#!/usr/bin/env python3
"""Each part's shape as the reduction judges it (`fe_import::strength_wire::part_shapes`), read
straight from a summary in seconds, without a reduction.

    python3 -I tools/vehicle-kit/part_shape.py SUMMARY_DIR REGEX [--merge]

For each part whose name matches REGEX: the area-weighted covariance of its triangles; a member
when the largest variance is at least 4 times the next (its axis printed, counted at a cut
across the car when within 60 degrees of the cut's normal: |a_z| >= 0.5), else a panel (its
normal, counted when not along the car: |n_z| <= 0.707). With --merge, a part's `_sK` pieces
(the wall runs of one member) are judged as one, as `shape_of` makes the reduction do. Read: a
wall run judged alone can be a panel that the cut counts whole (it inflated the dash's cut by
43 %), or a member that is not counted; check here before changing how strength is summed.
Standard library (a Jacobi eigen-solve).
"""
import json,sys,struct,re,math
if len(sys.argv)<3: sys.exit(__doc__)
d,pat=sys.argv[1],sys.argv[2]
m=json.load(open(d+'/model.json'))
raw=open(d+'/nodes.f32','rb').read(); V=struct.unpack(f'<{len(raw)//4}f',raw)
traw=open(d+'/tris.u32','rb').read(); T=struct.unpack(f'<{len(traw)//4}I',traw)
P=lambda i:(V[4*i],V[4*i+1],V[4*i+2])
def jacobi(a):
    a=[r[:] for r in a]; v=[[1.0 if i==j else 0.0 for j in range(3)] for i in range(3)]
    for _ in range(50):
        p,q=max(((0,1),(0,2),(1,2)),key=lambda ij:abs(a[ij[0]][ij[1]]))
        if abs(a[p][q])<1e-18: break
        th=0.5*math.atan2(2*a[p][q],a[q][q]-a[p][p]); c,s=math.cos(th),math.sin(th)
        for k in range(3):
            akp,akq=a[k][p],a[k][q]; a[k][p]=c*akp-s*akq; a[k][q]=s*akp+c*akq
        for k in range(3):
            apk,aqk=a[p][k],a[q][k]; a[p][k]=c*apk-s*aqk; a[q][k]=s*apk+c*aqk
        for k in range(3):
            vkp,vkq=v[k][p],v[k][q]; v[k][p]=c*vkp-s*vkq; v[k][q]=s*vkp+c*vkq
    return [a[i][i] for i in range(3)],[[v[k][i] for k in range(3)] for i in range(3)]
MERGE='--merge' in sys.argv[3:]
groups={}
for p in m['parts']:
    if re.search(pat,p['name']) and p.get('tri_count'): groups.setdefault(re.sub(r'_s\d+$','',p['name']) if MERGE else p['name'],[]).append(p)
for g,ps in groups.items():
    p={'name':g+('*' if MERGE else ''),'box_lo_m':[0,0,min(x['box_lo_m'][2] for x in ps)],'box_hi_m':[0,0,max(x['box_hi_m'][2] for x in ps)]}
    W=0; s1=[0]*3; s2=[[0]*3 for _ in range(3)]
    for t in [t for x in ps for t in range(x['tri_start'],x['tri_start']+x['tri_count'])]:
        v=[P(T[3*t+i]) for i in range(3)]
        e1=[v[1][i]-v[0][i] for i in range(3)]; e2=[v[2][i]-v[0][i] for i in range(3)]
        cr=(e1[1]*e2[2]-e1[2]*e2[1],e1[2]*e2[0]-e1[0]*e2[2],e1[0]*e2[1]-e1[1]*e2[0]); aw=math.hypot(*cr)/6
        for q in v:
            W+=aw
            for i in range(3):
                s1[i]+=q[i]*aw
                for j in range(3): s2[i][j]+=aw*q[i]*q[j]
    c=[x/W for x in s1]; cov=[[s2[i][j]/W-c[i]*c[j] for j in range(3)] for i in range(3)]
    val,vec=jacobi(cov); k=sorted(range(3),key=lambda i:-val[i])
    if val[k[0]]>=4*max(val[k[1]],1e-12): a=vec[k[0]]; kind='member'; thr=abs(a[2])>=0.5
    else: a=vec[k[2]]; kind='panel'; thr=abs(a[2])<=0.7071
    print(f"  {p['name']:32} {kind:6} {[round(x,2) for x in a]} ratio {val[k[0]]/max(val[k[1]],1e-12):5.1f} through_z {thr}  z {p['box_lo_m'][2]:.2f}..{p['box_hi_m'][2]:.2f}")
