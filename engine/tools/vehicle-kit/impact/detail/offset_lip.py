"""Compare the compact hood shoulder, its supports and packed paint at engagement.

From engine/ with NumPy and Pillow:
out/cine/venv/bin/python -I tools/vehicle-kit/impact/detail/offset_lip.py \
  out/rail/compact/wing3 out/p0/compactRoadHalf115

Omit the recording to inspect only the mirrored GLB and JBeam at rest.
A is the striker. B is the target. World coordinates X lateral, Y up, Z track.
"""
import argparse
import json
from pathlib import Path
import runpy

import numpy as np

HERE = Path(__file__).parent
ATT = runpy.run_path(str(HERE/'offset_attitude.py'))
ARCH = runpy.run_path(str(HERE/'arch_review.py'))
LIP = runpy.run_path(str(HERE/'offset_corner.py'))['lip']
EDGES = [('hd3l','hd6l'), ('hd3l','hd7l')]


def closest(a,b):
    """Nearest points on finite edges. Consider all four boundaries."""
    u,v = a[1]-a[0], b[1]-b[0]
    d = b[0]-a[0]
    if min(u@u,v@v) < 1e-12:
        raise ValueError('Collapsed edge')
    matrix = np.column_stack([u,-v])
    st = np.linalg.lstsq(matrix,d,rcond=None)[0]
    candidates = [(s,np.clip(v@(s*u-d)/(v@v),0,1)) for s in (0,1)]
    candidates.extend((np.clip(u@(d+t*v)/(u@u),0,1),t) for t in (0,1))
    if np.all((0<=st)&(st<=1)):
        candidates.append(st)
    s,t = min(candidates,key=lambda x: np.linalg.norm(matrix@x-d))
    return np.array([a[0]+s*u,b[0]+t*v]), np.array([s,t])


def height(tri,point):
    """World Y of a unique painted sheet on the vertical through point."""
    xz = tri[:,:,[0,2]]
    q = point[[0,2]]
    inside = tri[((xz.min(1)<=q)&(q<=xz.max(1))).all(1)]
    matrix = (inside[:,1:]-inside[:,:1])[:,:,[0,2]].transpose(0,2,1)
    valid = abs(np.linalg.det(matrix))>1e-12
    uv = np.linalg.solve(matrix[valid],(q-inside[valid,0][:,[0,2]])[:,:,None])[:,:,0]
    y = inside[valid,0,1]+(uv*(inside[valid,1:,1]-inside[valid,:1,1])).sum(1)
    hits = y[(uv>=-1e-9).all(1)&(uv.sum(1)<=1+1e-9)]
    return float(hits.mean()) if len(hits) and np.ptp(hits)<1e-6 else None


def rim(triangles,edge):
    # A corner node can be well fitted while its straight chord cuts
    # behind the stamped radius. Compare the entire span at fixed X.
    values = []
    for f in np.linspace(0,1,51):
        p = edge[0]+f*(edge[1]-edge[0])
        delta = (p-LIP(triangles,p[0]))*1000
        values.append(dict(fraction=round(float(f),2), xMm=round(p[0]*1000,2),
                           forwardMm=round(delta[2],2), upMm=round(delta[1],2),
                           missMm=round(np.linalg.norm(delta),2)))
    return dict(start=values[0],end=values[-1],worstMiss=max(values,key=lambda r:r['missMm']))


def static(rig):
    path = rig/'kit_midsize'
    hood = json.loads((path/'kit_midsize_hood.jbeam').read_bytes())['kit_midsize_hood']
    rest = {k:np.array([x,z,-y]) for k,x,y,z,*_ in hood['nodes'][1:]}
    pos, faces = ARCH['prep']['view']['geometry'](path/'kit_midsize.glb')
    triangles = np.array(pos)[faces]
    result = {}
    for side in 'lr':
        for pair in EDGES:
            edge = [k[:-1]+side for k in pair]
            if sum(set(edge)<=set(t[:3]) for t in hood['triangles'][1:] if isinstance(t,list))!=1:
                raise ValueError('Expected one incident face on each lip edge')
            result['–'.join(edge)] = rim(triangles,[rest[k] for k in edge])
    return dict(rig=str(rig),restGlb=result)


def normal(triangle):
    d = np.cross(triangle[1]-triangle[0],triangle[2]-triangle[0])
    if np.linalg.norm(d)<1e-10:
        raise ValueError('Degenerate shoulder triangle')
    return (d/np.linalg.norm(d)*(1 if d[1]>=0 else -1)).round(4).tolist()


def contact(edges,paint,faces):
    points, fractions = closest(*edges)
    delta = points[1]-points[0]
    gap = np.linalg.norm(delta)
    q = points.mean(0)
    ys = [height(v[faces],q) for v in paint]
    # Keep all triangles touching a local box. Only count witnesses inside it.
    local = []
    for v in paint:
        tri = v[faces]
        local.append(faces[((tri.max(1)>=q-.03)&(tri.min(1)<=q+.03)).all(1)])
    if all(map(len,local)):
        _, hits, _ = ARCH['measure'](paint,local,paint)
        hits = hits[(abs(hits-q)<=.03).all(1)]
    else:
        hits = []
    return dict(fractions=fractions.round(4).tolist(), pointsMm=(1000*points).round(2).tolist(),
                gapMm=round(gap*1000,3), directionAtoB=(delta/gap).round(4).tolist() if gap>1e-9 else None,
                paintHeightAtMidpointMm=[round(y*1000,2) if y is not None else None for y in ys],
                nearestPaintPierceMm=(1000*hits[np.linalg.norm(hits-q,axis=1).argmin()]).round(2).tolist()
                if len(hits) else None)


def audit(rig,folder):
    if folder is None:
        return static(rig)
    _, budget, frames, doc, ids, report = ATT['WORK']['load'](rig,folder)
    if budget['assembly']!='subcompact' or budget['launchKmh']!=115:
        raise ValueError('Expected compact 115 launch')
    hood = doc['kit_midsize_hood']
    rows = [r for _,part,*_ in doc['kit_midsize']['slots'][1:] for r in doc[part]['nodes'][1:]]
    rest = np.array([[x,z,-y] for _,x,y,z,*_ in rows])
    edge_ids = np.array([[ids.index(k) for k in edge] for edge in EDGES])
    adjacent = []
    for edge in EDGES:
        tri, = [t[:3] for t in hood['triangles'][1:] if isinstance(t,list) and set(edge)<=set(t[:3])]
        adjacent.append([ids.index(k) for k in tri])
    selected = [ids.index(k) for k in ATT['SITES']]
    pair, cc = [np.stack(v,axis=1) for v in zip(*(ATT['impulses'](
        [f['cars'][k] for f in frames[:145]],ids,selected) for k in (0,1)))]
    events = ATT['events'](60,pair,cc)
    times = {0,12,16,18,18.5,19,20}
    for event in events.values():
        times.update([event['ms']-.5,event['ms']])
    times = sorted(times)
    samples = [frames[60+int(t*2)]['cars'] for t in times]
    p = np.array([[c['after'] for c in s] for s in samples]).reshape(-1,2,len(ids),3)
    base = rig/'kit_midsize/kit_midsize'
    paint, faces, _ = ARCH['arch']['mesh'](base,'hood_outer_c','paint',ARCH['build']['scene_nodes'](rig),
                                           np.concatenate([rest[None],p.reshape(-1,len(ids),3)]))
    fit = [rim(paint[0][faces],rest[edge]) for edge in edge_ids]
    stops = []
    for a,b,spec in hood['beams'][1:]:
        if a not in {'hd3l','hd6l','hd7l'} or spec['beamType']!='|SUPPORT':
            continue
        if spec.get('beamPrecompression',1)!=1 or spec['breakGroup'] or spec['beamDeform']!='FLT_MAX':
            raise ValueError('Expected unpreloaded permanent stops')
        i,j = ids.index(a),ids.index(b)
        arm = rest[i]-rest[j]
        d = p[:,:,i]-p[:,:,j]
        length = np.linalg.norm(d,axis=2)
        force = spec['beamSpring']*np.maximum(0,np.linalg.norm(arm)-length)*d[:,:,1]/length
        stops.append(dict(nodes=[a,b],restVerticalCos=round(arm[1]/np.linalg.norm(arm),4),
                          springVerticalN=force.round(1).tolist()))
    measurements = []
    for ms,cars,xyz,v in zip(times,samples,p,paint[1:].reshape(len(times),2,-1,3)):
        for c in cars:
            if any(set(link)<=set(tri) for tri in adjacent for link in c['budget']['broken']):
                raise ValueError(f'Broken lip face at {ms} ms')
        measurements.append(dict(ms=ms,**contact([x[e] for x,e in zip(xyz,edge_ids)],v,faces),
                                 adjacentNormals=[normal(x[t]) for x,t in zip(xyz,adjacent)],
                                 innerEdges=contact([x[edge_ids[1]] for x in xyz],v,faces)))
    return dict(rig=report['rig'],nodesHash=report['nodesHash'],signedWorkKj=budget['signedWorkKj'],
                edges=EDGES,rest=fit,timesMs=times,stops=stops,events=events,samples=measurements,notes=[
                    'A hd3l–hd6l and B hd3l–hd7l. Nearest finite segments are a geometric candidate, not a solver pair ID.',
                    'Inner edges compare hd3l–hd7l on both cars for the earlier ordinary impulse. Normals face up.',
                    'Rest offsets are collision minus packed paint. Dynamic paint heights use identical X,Z midway between the nearest points. Null if absent or ambiguous.',
                    'Strict paint pierce in a 60 mm box before GPU detail, clipping or tears. No inference of live collision crossings.',
                    'Stops show vertical spring terms by time then A,B. Excludes damping. CC vertical changes list hd7l, hd3l, hd6l in m/s and include self contact.'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('rig',type=Path)
    parser.add_argument('folder',type=Path,nargs='?')
    print(json.dumps(audit(**vars(parser.parse_args())),indent=2,allow_nan=False))
