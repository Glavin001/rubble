"""Compare packed hood edge lengths on identical saved Chrome motion.

Use offset_lip.py's verified recording as the baseline. Includes material
that might be clipped or torn later. This does not measure metal strain.
"""
import argparse
import json
import runpy
from pathlib import Path

import numpy as np

LIP = runpy.run_path(str(Path(__file__).with_name('offset_lip.py')))
ARCH = LIP['ARCH']
TIMES = [0,10,15,20,25,30,35,42,64,94,134,145,170,250,300]


def edges(positions,faces):
    ends = np.unique(np.sort(np.concatenate([faces[:,[i,i-1]] for i in range(3)]),axis=1),axis=0)
    a,b = ends.T
    lengths = np.linalg.norm(positions[:,a]-positions[:,b],axis=-1)
    if not np.isfinite(lengths).all() or np.any(lengths[0]<=0):
        raise ValueError('Expected nonzero rest edges and finite lengths')
    return lengths[1:]/lengths[0]


def compare(rig,folder,skin):
    proof = LIP['binding_control'](rig,skin)
    _,budget,frames,doc,ids,report = LIP['ATT']['WORK']['load'](rig,folder)
    if len(frames)!=661 or budget['assembly']!='subcompact' or budget['launchKmh']!=115:
        raise ValueError('Expected fitted 115 rolling survey')
    rows = [r for _,part,*_ in doc['kit_midsize']['slots'][1:] for r in doc[part]['nodes'][1:]]
    if ids!=[r[0] for r in rows]:
        raise ValueError('Changed node order')
    rest = np.array([[x,z,-y] for _,x,y,z,*_ in rows])
    after = np.asarray([c['after'] for t in TIMES for c in frames[60+2*t]['cars']])
    motion = np.concatenate([rest[None],after.reshape(-1,len(ids),3)])
    result = dict(binding=proof,nodesHash=report['nodesHash'],signedWorkKj=budget['signedWorkKj'])
    for key,source in [('control',rig),('candidate',skin)]:
        xyz,faces,_ = ARCH['arch']['mesh'](source/'kit_midsize/kit_midsize','hood_outer_c','paint',
                                          ARCH['build']['scene_nodes'](rig),motion)
        if key=='control':
            original = xyz[0]
        elif np.max(np.linalg.norm(xyz[0]-original,axis=-1))>1e-5:
            raise ValueError('Rest shape changed by over 10 micrometres')
        stretch = edges(xyz,faces).reshape(len(TIMES),2,-1)
        result[key] = [dict(ms=t, cars=[dict(p99=round(float(np.percentile(v,99)),3),
            maximum=round(float(v.max()),3),overTwo=int((v>2).sum()),edges=len(v)) for v in pair])
            for t,pair in zip(TIMES,stretch)]
    return result


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--strict',action='store_true',help='Reject an increase in edges over twice rest length at any checkpoint')
    for key in ('rig','folder','skin'):
        parser.add_argument(key,type=Path)
    args = parser.parse_args()
    trial = compare(args.rig,args.folder,args.skin)
    print(json.dumps(trial,indent=2,allow_nan=False))
    if args.strict and any(v['overTwo']>u['overTwo']
                           for a,b in zip(trial['control'],trial['candidate'])
                           for u,v in zip(a['cars'],b['cars'])):
        raise SystemExit('Review required · new packed edges beyond twice rest length')
