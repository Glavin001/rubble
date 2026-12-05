"""cut_parts.py SUMMARY [REPORT=car/reduce_report.json] OFFSET.. (offsets ahead of the firewall when FW=z) : sheet steel crossing the plane OFFSET m behind the front axle, by part (cm2, area*flow kN, t mm, yield MPa, |x|, y)."""
import collections
import json,struct,sys,os,math
def load(d):
    m=json.load(open(os.path.join(d,"model.json")))
    nb=open(os.path.join(d,"nodes.f32"),"rb").read(); tb=open(os.path.join(d,"tris.u32"),"rb").read()
    n=struct.unpack("<%df"%(len(nb)//4),nb); t=struct.unpack("<%dI"%(len(tb)//4),tb)
    return m,n,t
def metal(p):
    mt=p.get("material") or {}
    return p["kind"]=="shell" and not p.get("excluded") and (mt.get("density") or 0)>2600 and (mt.get("e_pa") or 0)>5e10 and (p.get("thickness_m") or 0)>0 and (mt.get("yield_pa") or 0)>0
def cut(m,n,t,z):
    """steel crossing plane z: list of (x,y,area m2, force N=area*flow, part)"""
    out=[]
    for p in m["parts"]:
        if not metal(p): continue
        lo,hi=p.get("box_lo_m"),p.get("box_hi_m")
        if lo and (z<lo[2] or z>hi[2]): continue
        th=p["thickness_m"]; mt=p["material"]; flow=mt.get("flow_pa") or mt["yield_pa"]
        for k in range(p["tri_start"],p["tri_start"]+p["tri_count"]):
            ids=t[3*k:3*k+3]; P=[n[4*i:4*i+3] for i in ids]
            s=[q[2]-z for q in P]
            if min(s)>=0 or max(s)<=0: continue
            pts=[]
            for a,b in ((0,1),(1,2),(2,0)):
                if (s[a]<0)!=(s[b]<0):
                    u=s[a]/(s[a]-s[b]); pts.append((P[a][0]+u*(P[b][0]-P[a][0]),P[a][1]+u*(P[b][1]-P[a][1])))
            if len(pts)==2:
                L=math.dist(pts[0],pts[1]); out.append(((pts[0][0]+pts[1][0])/2,(pts[0][1]+pts[1][1])/2,L*th,L*th*flow,p["name"]))
    return out
d=sys.argv[1]; m,n,t=load(d); zf=max(a["z_m"] for a in m["axles"])
P={p["name"]:p for p in m["parts"]}
y0=min(p["box_lo_m"][1] for p in m["parts"] if p.get("box_lo_m"))
import json
args=sys.argv[2:]; body=None
if args and args[0].endswith('.json'):
    body={x['id'] for x in json.load(open(args[0]))['decisions'] if x['class'] in ('body','bumper')}; args=args[1:]
ID={p_['name']:p_['id'] for p_ in m['parts']}
fw=os.environ.get('FW')
print('front axle z',round(zf,2))
for off in map(float,args):
    c=cut(m,n,t,(float(fw)+off) if fw else zf-off)
    if body is not None: c=[r for r in c if ID[r[4]] in body]
    by=collections.defaultdict(lambda:[0,0,0,0])
    for x,y,a,f,name in c:
        b=by[name]; b[0]+=a; b[1]+=f; b[2]+=abs(x)*a; b[3]+=y*a
    print(f"{off} m behind axle: {sum(b[0] for b in by.values())*1e4:.0f} cm2, {sum(b[1] for b in by.values())/1e3:.0f} kN raw")
    for name,b in sorted(by.items(),key=lambda kv:-kv[1][1])[:int(os.environ.get('TOP','16'))]:
        p=P[name]
        print(f"   {name[:44]:44} {b[0]*1e4:5.1f} cm2 {b[1]/1e3:5.0f} kN  t {p['thickness_m']*1e3:.2f} y {p['material']['yield_pa']/1e6:4.0f}  |x| {b[2]/b[0]:.2f} y {b[3]/b[0]-y0:.2f}")
