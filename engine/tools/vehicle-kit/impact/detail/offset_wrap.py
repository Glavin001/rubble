"""Inspect both cover returns, including point contacts that own no faces.

python -I offset_wrap.py BASE TRIAL index.html
"""
import argparse
import json
from pathlib import Path
import runpy

import numpy as np

HERE = Path(__file__).parent
ARCH = runpy.run_path(str(HERE/'arch_review.py'))
CAP = runpy.run_path(str(HERE/'offset_capabilities.py'))


def distance(points, triangles):
    """Euclidean distance to the union of finite triangles, metres."""
    if not len(triangles) or not len(points):
        raise ValueError('Need paint and contact faces')
    best = np.full(len(points), np.inf)
    for tri in triangles:
        a,b,c = tri
        basis = np.array([b-a,c-a])
        normal = np.cross(*basis)
        if np.linalg.norm(normal)<1e-10:
            raise ValueError('Collapsed collision face')
        u,v = ((points-a) @ np.linalg.pinv(basis)).T
        inside = (u>=0)&(v>=0)&(u+v<=1)
        height = abs((points-a) @ normal)/np.linalg.norm(normal)
        best[inside] = np.minimum(best[inside],height[inside])
        for p,q in zip(tri, np.roll(tri,-1,axis=0)):
            edge = q-p
            t = np.clip((points-p) @ edge / (edge@edge),0,1)
            best = np.minimum(best,np.linalg.norm(points-p-t[:,None]*edge,axis=1))
    return best


def read(rig):
    car = CAP['audit']['rig_files'](rig)
    panels = CAP['inspect'](car,True)
    cover = panels['bumper_F']
    base = rig/'kit_midsize/kit_midsize.glb'
    paint, = [np.asarray(v) for mat,v,_ in ARCH['prep']['view']['primitives'](
        base,'bumper_cover_front_c') if mat=='paint']
    def geometry(part):
        doc = car['kit_midsize_'+part]
        pos = {n:[x,y,-z] for n,x,z,y,*_ in doc['nodes'][1:]}
        tris = np.array([[pos[n] for n in t] for t in doc['triangles'][1:] if isinstance(t,list)])
        return pos,tris
    nodes,faces = geometry('bumper_F')
    gap = distance(paint,faces)*1000
    result = []
    for side,sign in [('R',-1),('L',1)]:
        _,lamp = geometry('headlamp_'+side.lower())
        grips = cover['fender_grip_faces']['fender_'+side]
        if len(grips)!=1:
            raise ValueError('Expected one outer grip per side')
        name,count = next(iter(grips.items()))
        x = np.asarray(nodes[name])[0]*sign
        keep = paint[:,0]*sign>=x*.75
        if not keep.any():
            raise ValueError('Missing painted return')
        def mm(arr):
            return (np.asarray(arr)*[sign*1000,1000,1000]).round(2).tolist()
        result.append(dict(name=name, count=count, lamp=mm(lamp), grip=mm(nodes[name]),
                           faces=mm(faces), paint=mm(paint[keep]),
                           p95=round(float(np.percentile(gap[keep],95)),1)))
    return result,paint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base',type=Path)
    parser.add_argument('trial',type=Path,nargs='?')
    parser.add_argument('output',type=Path)
    a = parser.parse_args()
    base,original = read(a.base)
    trial,candidate = read(a.trial) if a.trial else (base,original)
    if not np.array_equal(original,candidate) or any(
            (x['grip'],x['name'])!=(y['grip'],y['name']) for x,y in zip(base,trial)):
        raise ValueError('Matching cover geometry and grip stations required')
    data = json.dumps([base,trial] if a.trial else [base],allow_nan=False)
    page = Path(__file__).with_suffix('.html').read_text()
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(page.replace('/*SURVEYS*/',data))
    for rows in ([base,trial] if a.trial else [base]):
        print([(r['name'],r['count'],len(r['lamp']),r['p95']) for r in rows])


if __name__=='__main__':
    main()
