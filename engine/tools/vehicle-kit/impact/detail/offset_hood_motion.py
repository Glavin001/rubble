"""Explain the projected target disk movement in a sparse midsize 7371 trial.

    python3 -I offset_hood_motion.py RIG TRIAL markers.json "Generated mounts" result.json

Split the rear disk proxy's physical travel into receiver, pin relative
to receiver, and panel relative to pins. Separately project the proxy and
the same point frozen in the fitted roof frame through C009. Compare with
the actual disk detected on paint. All terms start at the opposed kick.
"""
import argparse
import gzip
import json
from pathlib import Path
import runpy

import numpy as np

HERE = Path(__file__).parent
REC = runpy.run_path(str(HERE/'offset_recovery.py'))
PROJECT = runpy.run_path(str(HERE/'offset_peel.py'))['project']
DISK = runpy.run_path(str(HERE/'offset_disk.py'))
LOADS = REC['LOADS']
NAMES = ['b6l','b6r','hd0l','hd0r','hd3c','hd9c','hd1c']
SIZE = np.array(DISK['SIZE'])


def station(rest):
    # The two centre supports bracket surveyPaint's -85 mm disk. A linear
    # proxy on that chord is independent of the renderer and its bindings.
    seat, pin = rest[:2], rest[2:4]
    a,b = rest[4:6]
    if (rest.shape!=(7,3) or not np.isfinite(rest).all() or
            not (a[2] < -.085 < b[2]) or max(abs(a[0]),abs(b[0]))>.001 or
            np.max(np.linalg.norm(seat-pin,axis=1))>.020 or
            min(pin[:,0]*[1,-1])<.65):
        raise ValueError('Review hood station identity or hinge mount')
    return (-.085-a[2])/(b[2]-a[2])


def split(local, fraction):
    if not np.isfinite(local).all() or not 0 < fraction < 1:
        raise ValueError('Invalid proxy')
    travel = (local[0]-local)*1000
    seat = travel[:,:2,2].mean(1)
    pin = travel[:,2:4,2].mean(1)
    disk = travel[:,4]*(1-fraction)+travel[:,5]*fraction
    return dict(receiverMm=seat, pinRelativeMm=pin-seat, panelRelativeMm=disk[:,2]-pin,
                proxyMm=disk[:,2], proxyRiseMm=-disk[:,1], latchMm=travel[:,6,2],
                leftPinMm=travel[:,2,2], rightPinMm=travel[:,3,2])


def project_motion(rows, world, rigid, camera):
    if len(rows)!=len(world) or world.shape!=rigid.shape:
        raise ValueError('Mismatched motion')
    uv = PROJECT(world,camera)[0]
    fixed = PROJECT(rigid,camera)[0]
    axis = np.array([DISK['unit'](r['angleDeg']) for r in rows])
    roof = np.array([r['roof'] for r in rows])
    paint = np.array([r['rear'] for r in rows])
    if not np.isfinite([uv,fixed,paint,roof,axis]).all():
        raise ValueError('Invalid camera track')
    length = ((roof[0]-paint[0])@axis[0])
    if length<=3:
        raise ValueError('Invalid roof spacing')

    def change(p):
        d = ((roof-p)*axis).sum(1)
        return (d[0]-d)*100/length

    observed, proxy, frozen = map(change, (paint,uv,fixed))
    return dict(proxyPx=uv, fixedPx=fixed, diskErrorPx=np.linalg.norm(uv-paint,axis=1),
                observedPct=observed, rigidPct=frozen, deformationPct=proxy-frozen,
                residualPct=observed-proxy)


def audit(rig, folder, markers):
    report = REC['audit'](rig,folder,0,94)
    read = REC['TRIALS']['read']
    trial = read(folder/'film/trial.json')
    rows = markers['rows']
    if (any(markers[k]!=report[k] for k in ('nodesHash','rigDigest'))
            or tuple(r['ms'] for r in rows)!=DISK['KEYS']):
        raise ValueError('Wrong trial or camera keys')
    doc = {k:v for path in read(rig/'files.json') if path.endswith('.jbeam')
           for k,v in read(rig/path).items()}
    parts = [doc[k] for _,k,*_ in doc['kit_midsize']['slots'][1:]]
    nodes = [r for p in parts for r in p['nodes'][1:]]
    ids = [r[0] for r in nodes]
    rest = np.asarray([(x,z,-y) for _,x,y,z,*_ in nodes])
    roof = [ids.index(n) for n in report['roof']]
    idx = [ids.index(n) for n in NAMES]
    f = station(rest[idx])
    with gzip.open(folder/'film/loads.json.gz') as stream:
        rec = json.load(stream)
    if rec['nodesHash']!=report['nodesHash'] or rec['rigDigest']!=report['rigDigest']:
        raise ValueError('Mismatched load history')
    frames = {r['step']:r['cars'][1] for r in rec['frames']}
    shots = {s['ms']:s for s in trial['shots']}
    order = [ids.index(n) for n,*_ in doc['kit_midsize_hood']['nodes'][1:]]
    camera = trial['cameras']['009']
    xyz = []
    for row in rows:
        shot = shots[row['ms']]
        step = report['kickStep']+2*row['ms']
        track = shot['tracks'][1]
        p = np.array(frames[step]['after']).reshape(len(ids),3)
        projected = PROJECT(p[order],camera)[0]
        if (track['step']!=step or
                not np.allclose(projected, np.asarray(track['views']['009']['nodes'])*SIZE,
                                atol=.02,rtol=0)):
            raise ValueError('Camera, hood order or impulse clock mismatch')
        xyz.append(p)
    xyz = np.asarray(xyz)
    centre, rotation, base = LOADS['cabin_fit'](rest,xyz,roof)
    local = (xyz[:,idx]-centre)@rotation+base
    values = split(local,f)
    proxy = xyz[:,idx[4]]*(1-f)+xyz[:,idx[5]]*f
    rigid = centre[:,0]+rotation@((proxy[0]-centre[0,0])@rotation[0])
    values.update(project_motion([row['sim'] for row in rows],proxy,rigid,camera))
    result = {k:report[k] for k in ('nodesHash','rigDigest','signedPairWorkKj','kickStep')}
    result.update(stations=NAMES,rows=[dict(ms=r['ms'],**{k:a[i].round(3).tolist()
                  for k,a in values.items()}) for i,r in enumerate(rows)])
    return result


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ('rig','trial','markers','label','output'):
        parser.add_argument(k,type=str if k=='label' else Path)
    opt = parser.parse_args()
    result = audit(opt.rig,opt.trial,json.loads(opt.markers.read_bytes())['trials'][opt.label])
    opt.output.write_text(json.dumps(result,indent=2,allow_nan=False))
    print(result['rows'][-1])
