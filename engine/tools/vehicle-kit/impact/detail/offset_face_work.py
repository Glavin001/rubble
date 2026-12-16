"""Audit a fender face and its ties in matched rolling offset surveys.

From engine/ use python -I offset_face_work.py RIG SURVEY > work.json.
The fixed frame travels at the initial two-car mass-weighted velocity.
Signed node work includes transfers. Faces share nodes, so never add their
scores. A nearby node receiving an impulse is a candidate, not a pair ID.
"""
import argparse
import hashlib
import json
from pathlib import Path
import runpy

import numpy as np

HERE = Path(__file__).parent
EX = runpy.run_path(str(HERE/'offset_exchange.py'))
WORK = EX['WORK']
DISTANCE = runpy.run_path(str(HERE/'offset_wrap.py'))['distance']
PEEL = runpy.run_path(str(HERE/'offset_peel.py'))
BASE = EX['BASE']
WINDOWS = [(-.5,42), (42,94), (94,170), (170,300)]


def interval(lo, hi):
    """The kick ends at time zero. Windows are open left, closed right."""
    if not -.5 <= lo < hi <= 300 or lo % .5 or hi % .5:
        raise ValueError('Expected a 2 kHz window')
    return slice(int(2*lo+1), int(2*hi+1))


def ties(doc, nodes, breaks):
    """Track normal links to each other owner separately, in either direction."""
    owners = {n[0]:part.removeprefix('kit_midsize_')
              for part,d in doc.items() for n in d.get('nodes',[])[1:]}
    links = {}
    for d in doc.values():
        for a,b,spec in d.get('beams',[])[1:]:
            if spec['beamType'] != '|NORMAL' or (a in nodes)==(b in nodes):
                continue
            key = tuple(sorted((a,b)))
            if key in links:
                raise ValueError('Ambiguous mount endpoints')
            links[key] = dict(peer=owners[b if a in nodes else a],
                              group=spec.get('breakGroup',''), ends=key, lostMs=None)
    for a,b,t in breaks:
        item = links.get(tuple(sorted((a,b))))
        if item is not None:
            if item['lostMs'] is not None or not 0 <= t <= 300 or t % .5:
                raise ValueError('Bad release record')
            item['lostMs'] = t
    return list(links.values())


def geometry(points, rest, face, span):
    def area(x):
        a,b,c = np.moveaxis(x[...,face,:],-2,0)
        return np.linalg.norm(np.cross(b-a,c-a),axis=-1)/2
    def length(x):
        a,b = span
        return np.linalg.norm(x[...,a,:]-x[...,b,:],axis=-1)
    if not np.isfinite(points).all() or not np.isfinite(rest).all() or min(area(rest),length(rest)) <= 1e-9:
        raise ValueError('Bad reference or motion')
    return area(points)/area(rest), length(points)/length(rest)-1


def rank(faces, ids, work):
    if len({frozenset(f) for f in faces}) != len(faces) or any(len(set(f))!=3 for f in faces):
        raise ValueError('Need unique triangles')
    totals = work.sum(axis=0)
    return sorted([dict(nodes=f, ordinaryJ=float(sum(totals[ids.index(n)] for n in f)))
                   for f in faces],key=lambda row:row['ordinaryJ'])


def nearest(triangle, points, impulses, ids):
    active = np.flatnonzero(np.linalg.norm(impulses,axis=1) > .001)
    if not len(active):
        return []
    gap = DISTANCE(points[active],triangle[None])
    return [dict(node=ids[active[i]], gapMm=round(float(gap[i])*1000,2))
            for i in np.argsort(gap)[:3]]


def frame_velocity(cars):
    return np.average(np.concatenate([c['v'][0] for c in cars]),axis=0,
                      weights=np.concatenate([c['mass'] for c in cars]))


def summarize(car, other, doc, ids, breaks, drift, side):
    name = 'kit_midsize_fender_'+side
    part = doc[name]
    nodes = {n[0] for n in part['nodes'][1:]}
    faces = part['triangles'][1:]
    face = [f'fender_{side}_{k}' for k in (0,6,8)]
    span = [face[0],f'fender_{side}_4']
    idx = [ids.index(n) for n in face]
    internal = [s for a,b,s in part['beams'][1:] if {a,b}<=nodes]
    if (not any(set(f)==set(face) for f in faces) or
            not any({a,b}==set(span) for a,b,_ in part['beams'][1:]) or
            any({a,b}<=nodes for a,b,_ in breaks)):
        raise ValueError('Expected intact reference links on this generated fender')
    p = car['points']
    area, stretch = geometry(p,car['rest'],idx,[ids.index(n) for n in span])
    work,_ = WORK['split'](car['budgets'],car['mass'],car['v']-drift)
    mounts = ties(doc,nodes,breaks)
    windows = []
    for lo,hi in WINDOWS:
        w = interval(lo,hi)
        terms = {k:round(float(a[w][:,idx].sum()),4) for k,a in work.items()}
        tick = int(np.argmin(work['ordinary'][w][:,idx].sum(1))) + w.start
        # Positions immediately before the kick, queued ordinary impulses.
        peer = nearest(p[tick,idx],other['points'][tick],other['pair'][tick],ids)
        alive = [s['peer'] for s in mounts if s['lostMs'] is None or s['lostMs']>tick/2]
        windows.append(dict(endMs=hi,signedJ=terms,peakNegativeMs=tick/2,
                            survivingLinks={k:alive.count(k) for k in sorted(set(alive))},
                            nearestActive=peer,faceRanking=rank(faces,ids,work['ordinary'][w])))
    a,b = [ids.index(n) for n in span]
    length = np.linalg.norm(car['rest'][a]-car['rest'][b])
    return dict(initialMm=round(float(length*1000),3),face=face,span=span,massKg=float(car['mass'][idx].sum()),mounts=mounts,
                internalLinks=len(internal),unbreakable=sum(s['beamStrength']=='FLT_MAX' for s in internal),
                minAreaRatio=float(area.min()),peakExtension=float(stretch.max()),
                peakMs=(int(stretch.argmax())-1)/2,windows=windows,
                extension=stretch[1:].round(6).tolist(),
                ordinaryJ=work['ordinary'][:,idx].sum(1).round(6).tolist())


def audit(rig, folder, side='L'):
    tr,b,frames,doc,ids,report = WORK['load'](rig,folder)
    cars = []
    track = np.zeros(601)
    for i,s in enumerate(b['cars']):
        rows = [r['cars'][i] for r in frames]
        ref,m = WORK['loads']['snapshot'](tr['data'][0]['cars'][i])
        if len(ids)!=len(set(ids)) or len(ids)!=len(m) or abs(m.sum()-b['kg'])>1e-6:
            raise ValueError('Mismatched mass or node order')
        verified = EX['car'](rows,m,s['series'])
        track += verified['ordinary']['signedJ'] + verified['continuous']['signedJ']
        budgets = [r['budget'] for r in rows[BASE:]]
        v = np.array([r['velocity'] for r in budgets]).reshape(len(budgets),len(m),3)
        points = np.array([r['after'] for r in rows[BASE:]]).reshape(v.shape)
        cars.append(dict(v=v,points=points,rest=ref,mass=m,budgets=budgets,
                         pair=WORK['sparse']('nextPairNs',budgets[:-1],len(m))))
    drift = frame_velocity(cars)
    report.update(approachKmh=b['approachKmh'],massKg=b['kg'],driftMps=drift.tolist(),trackContactKj={hi:float(track[interval(-.5,hi)].sum()/1000)
                                                        for _,hi in WINDOWS})
    for k in range(2):
        report['cars'].append(summarize(cars[k],cars[1-k],doc,ids,b['cars'][k]['breaks'],drift,side))
    film = json.loads((folder/'film/trial.json').read_bytes())
    if any(film[key]!=b[key] for key in ['nodesHash','rigDigest','zero']):
        raise ValueError('Stale film')
    report['shots'] = []
    # Normalized to the comparison viewport. Original JPEGs share its aspect ratio.
    report['size'] = [PEEL['W'],PEEL['H']]
    report['cameras'] = film['cameras']
    for shot in film['shots']:
        t = shot['ms']
        if shot['step']!=film['zero']+2*t or not 0<=t<=300:
            raise ValueError('Wrong photo time')
        photo = dict(ms=t,views={})
        for cam,digest in shot['views'].items():
            if hashlib.sha256((folder/f'film/{cam}-{t}.jpg').read_bytes()).hexdigest()!=digest:
                raise ValueError('Photo digest mismatch')
            uv = []
            for k,c in enumerate(cars):
                names = report['cars'][k]['face']+report['cars'][k]['span'][1:]
                xyz = c['points'][1+2*t,[ids.index(n) for n in names]]
                xy,_ = PEEL['project'](xyz,film['cameras'][cam])
                uv.append(xy.round(2).tolist())
            photo['views'][cam] = dict(hash=digest,xy=uv)
        report['shots'].append(photo)
    return report


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('rig',type=Path)
    parser.add_argument('survey',type=Path)
    parser.add_argument('--side',choices=['L','R'],default='L')
    args = parser.parse_args()
    print(json.dumps(audit(args.rig,args.survey,args.side),allow_nan=False))
