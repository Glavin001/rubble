"""Project the actual floor supports under both cars in aligned sparse C009 captures.

python3 -I offset_floor_view.py MOVIE/fast DEST 'Label=RIG=RUN' ['Label=RIG=RUN' ...]
"""
import argparse
import gzip
import json
from pathlib import Path
import runpy
import shutil

import numpy as np

HERE = Path(__file__).parent
FLOOR = runpy.run_path(str(HERE/'offset_floor.py'))
PEEL = runpy.run_path(str(HERE/'offset_peel.py'))
TRIAL = PEEL['TRIALS']
MS = FLOOR['MS']
ROWS = ['sillForward', 'floorMemberMid', 'bPillarFoot']


def validate(trial, film, data):
    if trial['cameras'] != film['cameras']:
        raise ValueError('Different cameras')
    if (data['kickStep'] != trial['zero'] or data['nodesHash'] != trial['nodesHash']
            or data['rigDigest'] != trial['rigDigest'] or data['sinceKickMs'] != MS):
        raise ValueError('Different floor clock or capture')
    if not 110 <= data['approachKmh'] <= 115 or not .48 <= data['coverOverlap'] <= .56:
        raise ValueError('Review approach speed or overlap against the film')


def project(run, rig, film, dest, index):
    trial, _ = TRIAL['verify'](run)
    data = FLOOR['audit'](rig, run, True)
    validate(trial, film, data)
    files = TRIAL['read'](rig/'files.json')
    doc = {k:v for path in files if path.endswith('.jbeam') for k,v in TRIAL['read'](rig/path).items()}
    names = [n for _,p,*_ in doc['kit_midsize']['slots'][1:] for n,*_ in doc[p]['nodes'][1:]]
    if len(names) != len(set(names)):
        raise ValueError('Duplicate names')
    with gzip.open(run/'film/loads.json.gz') as f:
        frames = {r['step']: r for r in json.load(f)['frames']}
    cameras = []
    for i,ms in enumerate(MS):
        photo = f'{index}-{ms}.jpg'
        shutil.copyfile(run/'film'/f'009-{ms}.jpg',dest/photo)
        points = []
        for j,role in enumerate('AB'):
            xyz = np.asarray(frames[trial['zero']+2*ms]['cars'][j]['after']).reshape(len(names),3)
            uv, _ = PEEL['project'](xyz,trial['cameras']['009'])
            rows = []
            for key in ROWS:
                a,b = (names.index(n) for n in data['gauges'][key]['nodes'])
                w = data['cars'][role]['widths'][key]
                measured = np.linalg.norm(xyz[a]-xyz[b])*1000
                if abs(measured - w['startMm'] - w['changeMm'][i]) > .011:
                    raise ValueError('Inconsistent 3D distance')
                rows.append(dict(ends=uv[[a,b]].round(2).tolist(),delta=w['changeMm'][i]))
            points.append(rows)
        cameras.append(dict(ms=ms,photo=photo,cars=points))
    return dict(frames=cameras,work=data['signedPairWorkKj'],rig=data['rigDigest'],
                speed=data['approachKmh'],overlap=data['coverOverlap'])


def build(folder,dest,trials):
    dest.mkdir(parents=True,exist_ok=True)
    film = TRIAL['read'](folder/'film.json')
    TRIAL['reference_frames'](folder/'film-009.mp4',film['movies']['009']['hash'],dest,'009',MS)
    runs = []
    for i,spec in enumerate(trials):
        name,rig,run = spec.split('=')
        item = project(Path(run),Path(rig),film,dest,i)
        runs.append(dict(item,name=name))
    text = json.dumps(runs,allow_nan=False).replace('<',r'\u003c')
    page = (HERE/'offset_floor_view.html').read_text().replace('/*SURVEYS*/',text)
    (dest/'index.html').write_text(page)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('dest',type=Path)
    parser.add_argument('trials',nargs='+')
    build(**vars(parser.parse_args()))
