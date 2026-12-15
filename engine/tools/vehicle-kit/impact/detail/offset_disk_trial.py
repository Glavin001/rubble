"""Check the same physical target hood disks in verified sparse Chrome trials.

The paired film supplies only the camera and initial search windows.
Missing markers are a failed reading, never a zero or a substituted point.
"""
import argparse
import json
from pathlib import Path
import runpy
import subprocess

import numpy as np
from PIL import Image

HERE = Path(__file__).parent
DISK = runpy.run_path(str(HERE/'offset_disk.py'))
TRIAL = runpy.run_path(str(HERE/'offset_trials.py'))
ROOF = runpy.run_path(str(HERE/'offset_disk_edges.py'))
LOCATE = runpy.run_path(str(HERE/'offset_motion.py'))['locate']


def validate(trial, budget, film, reference):
    if reference["speed"] != 115 or reference["movie"] != film["movies"]["009"]["hash"]:
        raise ValueError("Expected the paired 115 km/h survey")
    if tuple(r["ms"] for r in reference["rows"]) != DISK["KEYS"]:
        raise ValueError("Missing or reordered marker keys")
    if trial['cameras'] != film['cameras'] or budget['launchKmh'] != 115:
        raise ValueError('Expected matching cameras and 115 km/h launch')
    if budget.get('assembly') == 'subcompact':
        raise ValueError('These tape stations are for the midsize body')


def review(real, sim):
    """Classify projected motion only. Touching ranges are inconclusive."""
    a, b = real['rearRangePct']
    c, d = sim['rearRangePct']
    if not np.isfinite([a,b,c,d]).all() or a > b or c > d:
        raise ValueError('Invalid disk sensitivity range')
    if d < a:
        return 'too little retreat'
    if c > b:
        return 'too much retreat'
    return None


def sample(folder, trial, reference):
    ms = reference['ms']
    shot = next(s for s in trial['shots'] if s['ms'] == ms)
    path = folder/'film'/f'009-{ms}.jpg'
    rgb = subprocess.check_output(['ffmpeg','-v','error','-i',str(path),
        '-vf','scale=1152:768','-pix_fmt','rgb24','-f','rawvideo','pipe:1'])
    sim = reference['sim']
    seed = dict(x=sim['roof'][0], y=sim['roof'][1], angle=sim['roofDiskDeg'])
    disk = TRIAL['marker'](rgb, seed, LOCATE)
    if not disk:
        raise ValueError(f'Missing target roof at +{ms} ms')
    img = np.frombuffer(rgb, np.uint8).reshape(768,1152,3)
    frame = dict(shot['tracks'][1],ms=ms)
    # Keep the original ambiguity checks, with room for a larger
    # displacement relative to the fitted centre tape on sparse trials.
    return img, DISK['read'](img,frame,dict(disk,ms=ms),False,search=18)


def score(folder, film, reference, images=None):
    trial, budget = TRIAL['verify'](folder)
    validate(trial, budget, film, reference)
    rows = []
    for ref in reference['rows']:
        img,row = sample(folder,trial,ref)
        if images is not None:
            images.append(Image.fromarray(img))
        edge = ROOF['observe'](img,row,False)
        if not rows:
            start = row
            initial = edge
        row.update(DISK['metrics'](row,start))
        row['roofCheck'] = ROOF['summarize'](edge,initial)
        rows.append(dict(ms=ref['ms'],real=ref['real'],sim=row,occlusion=ref['occlusion'],
                         review=review(ref['real'],row)))
    work = {k:round(sum(car['series'][k][-1] for car in budget['cars']),4)
            for k in ('pairWorkKj','workKj')}
    if not np.isfinite(list(work.values())).all():
        raise ValueError('Missing contact work')
    return dict(signedWork=work,rigDigest=trial['rigDigest'],nodesHash=trial['nodesHash'],
                approachKmh=budget['approachKmh'],coverOverlap=budget['coverOverlap'],
                source=reference['movie'],rows=rows,zero=trial['zero'],
                views=[s['views']['009'] for s in trial['shots'] if s['ms'] in DISK['KEYS']])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paired',type=Path)
    parser.add_argument('trials',type=Path,nargs='+')
    args = parser.parse_args()
    ref = DISK['compare'](args.paired)
    film = json.loads((args.paired/'film.json').read_bytes())
    print(json.dumps({str(f):score(f,film,ref) for f in args.trials},allow_nan=False))
