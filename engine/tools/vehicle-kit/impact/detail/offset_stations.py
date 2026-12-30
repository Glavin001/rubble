"""Compare 7371 rear-datum measurements with physical points after withdrawal.

Use in offset_trials.py with --stations RIG API. The cover and reinforcement
are distinct material points. Neither necessarily stays on a CMM survey line.
"""
import hashlib
import json
from pathlib import Path
import runpy

import numpy as np

HERE = Path(__file__).resolve().parent
LOADS = runpy.run_path(str(HERE/'offset_loads.py'))
CABIN = [f'{n}{s}' for n in ('bs10','b63','bs19','bs20') for s in 'lr']
REAR = 'bprs5c'
SITES = {
    'bumper_left': ['bpfs3l','bpbeam_f0l'],
    'bumper_right': ['bpfs3r','bpbeam_f0r'],
    'centerline': ['bpfs0c','bpbeam_f1c'],
    'engine': ['eng10'],
    'apost_left': ['b48l'],
    'apost_right': ['b48r'],
}


def measure(ids, template, samples, roof=CABIN):
    """Return signed length changes along the starting vehicle's longitudinal axis."""
    if len(set(ids)) != len(ids) or samples.shape != (2,len(ids),3) or not np.isfinite(samples).all():
        raise ValueError('Need two finite poses with unique station names')
    cabin = [ids.index(n) for n in roof]
    if np.linalg.matrix_rank(template[cabin]-template[cabin].mean(0)) < 2:
        raise ValueError('Cabin cannot define a rotation')
    aligned = LOADS['register'](template, samples, cabin, slice(None))
    if np.max(np.linalg.norm(aligned[0]-template,axis=1)) > .002:
        raise ValueError('Different vehicle geometry at launch')
    # Remove small launch yaw. +X is vehicle left even on the opposing car.
    left = (template[cabin[::2]]-template[cabin[1::2]]).mean(0)
    front = np.cross(left, [0.,1.,0.])
    if front[2] <= 0:
        raise ValueError('Need striker facing +Z with +X on its left')
    front /= np.linalg.norm(front)
    distance = (aligned-aligned[:,ids.index(REAR),None]) @ front * 1000
    rows = {}
    for key, names in SITES.items():
        points = []
        for name in names:
            pre, post = distance[:,ids.index(name)]
            points.append(dict(node=name,pre_mm=round(float(pre)),post_mm=round(float(post)),
                               setback_mm=round(float(pre-post))))
        rows[key] = points
    return rows


def mark_fragments(points, ids, mass, retention, roof=CABIN):
    """A separated point is evidence of release. Never chart its flight as crush."""
    membership = {}
    fragments = []
    for group in retention.get('fragments', []):
        indices = group['nodeIds']
        if (not indices or len(set(indices)) != len(indices) or
                any(i in membership or i < 0 or i >= len(ids) for i in indices)
                or abs(sum(mass[i] for i in indices)-group['kg']) > .001):
            raise ValueError('Invalid fragment membership')
        fragments.append(dict(nodes=[ids[i] for i in indices], kg=round(group['kg'],4)))
        membership.update((i, fragments[-1]) for i in indices)
    if abs(sum(mass[i] for i in membership)-retention['outsideMainKg']) > .001:
        raise ValueError('Incomplete fragment data')
    if any(ids.index(n) in membership for n in [REAR,*roof]):
        raise ValueError('Lost registration datum')
    for row in points.values():
        for p in row:
            group = membership.get(ids.index(p['node']))
            if group:
                p['detached_kg'] = group['kg']
                p['travel_mm'] = p['setback_mm']
                p['setback_mm'] = None
    return fragments


def reinforcement(ids, template, final, roof, fragments, row):
    """Signed extrema over sampled material points. No assumed correspondence."""
    if row['vehicleCommentary'].strip() != 'DPD1-6=CMM OF BUMPER REINFORCEMENT':
        raise ValueError('Unverified reinforcement survey')
    survey = [float(row['damageProfileDistances'+key])
              for key in ('One','Two','Three','Four','Five','Six')]
    if not np.isfinite(survey).all() or max(survey) != float(row['maximumCrushDistance']):
        raise ValueError('Bad reinforcement survey')
    released = {name for group in fragments for name in group['nodes']}
    indices = [i for i,n in enumerate(ids) if n.startswith('bpbeam_f') and 'rg' not in n]
    if not indices:
        raise ValueError('Missing reinforcement nodes')
    shifts = LOADS['setback'](template, final[None], [ids.index(n) for n in roof], indices)[0]
    points = [dict(node=ids[i], setback_mm=round(float(delta)) if ids[i] not in released else None)
              for i,delta in zip(indices,shifts)]
    attached = [p['setback_mm'] for p in points if p['setback_mm'] is not None]
    return dict(survey_mm=survey, nodes=points, survey_range_mm=max(survey)-min(survey),
                attached_range_mm=max(attached)-min(attached) if len(attached)>1 else None)


def build(folder, rig, api):
    raw = (folder/'offset.nodes.json').read_bytes()
    trace = json.loads(raw)
    drive = json.loads((folder/'drive.json').read_bytes())
    files = json.loads((rig/'files.json').read_bytes())
    digest = runpy.run_path(str(HERE/'prepare.py'))['rig_digest'](rig,files)
    first, last = trace['data'][0], trace['data'][-1]
    if (trace['rigDigest'] != digest or drive['rigDigest'] != digest
            or drive['scene'] != 'offset' or abs(last['t']-5.5) > .001
            or drive['samples'] != len(trace['data']) or not drive['powered_pass']
            or not drive['crossings_pass']):
        raise ValueError('Need matching 5.5 s inspected offset run after successful withdrawal')
    doc = {k:v for path in files if path.endswith('.jbeam')
           for k,v in json.loads((rig/path).read_bytes()).items()}
    ids = [r[0] for _,n,*_ in doc['kit_midsize']['slots'][1:] for r in doc[n]['nodes'][1:]]
    roof = LOADS['roof']['from_rows'](doc['kit_midsize_body']['nodes'][1:])
    template, mass = LOADS['snapshot'](first['cars'][0])
    reference = runpy.run_path(str(HERE/'offset_profile.py'))['reference']
    results = {}
    for i, role in enumerate(('A','B')):
        snaps = [LOADS['snapshot'](row['cars'][i]) for row in (first,last)]
        if any(not np.array_equal(mass,m) for _,m in snaps):
            raise ValueError('Mass or node order changed')
        points = measure(ids,template,np.stack([p for p,_ in snaps]),roof)
        fragments = mark_fragments(points, ids, mass, last['cars'][i]['retention'],roof)
        row, = json.loads((api/f'vehicle-detail-info-{i+1}.json').read_bytes())['results']
        steel = reinforcement(ids,template,snaps[1][0],roof,fragments,row)
        results[role] = dict(points=points,fragments=fragments,steel=steel,
                             test=reference(api,i+1))
    return dict(cars=results,rig=digest,rear=REAR,cabin=roof,
                nodesHash=hashlib.sha256(raw).hexdigest(),time=last['t'])
