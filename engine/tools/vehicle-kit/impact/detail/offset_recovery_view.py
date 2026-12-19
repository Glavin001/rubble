"""Project both steel paths onto verified Chrome frames of a midsize trial.

    python3 -I tools/vehicle-kit/impact/detail/offset_recovery_view.py RIG SHORT DEST

At +300 ms the target has left C004. Keep C009 overhead for all four shots
and show only the two left paths, which are fully in frame throughout.
"""
import argparse
import gzip
import json
from pathlib import Path
import runpy
import shutil

import numpy as np

HERE = Path(__file__).parent
RECOVERY = runpy.run_path(str(HERE / 'offset_recovery.py'))
VIEW = runpy.run_path(str(HERE / 'offset_cabin_view.py'))
SIZE = VIEW['SIZE']
TIMES = (64, 94, 134, 300)


def project(camera, xyz, path, expected, hood, marks):
    """Check independent hood tracks and exact endpoints in the same shot."""
    if not np.allclose(xyz[path], expected, rtol=0, atol=.00000051):
        raise ValueError('Wrong recovery role, nodes or sample')
    uv, _ = VIEW['PEEL']['project'](xyz, camera)
    error = VIEW['registration'](uv[hood], marks)
    if not np.all((uv[path] >= 0) & (uv[path] < SIZE)):
        raise ValueError('Steel path outside shot')
    return dict(points=uv[path].round(3).tolist(), registrationPx=error)


def frames(rig, short, report):
    trial, _ = RECOVERY['TRIALS']['verify'](short)
    with gzip.open(short / 'film/loads.json.gz') as f:
        rec = json.load(f)
    if (any(trial[k] != rec[k] for k in ('rigDigest', 'nodesHash', 'query', 'zero', 'poses'))
            or any(report[k] != trial[k] for k in ('rigDigest', 'nodesHash'))
            or report['kickStep'] != trial['zero']):
        raise ValueError('Trial, survey and recovery clocks or identities differ')
    read = RECOVERY['TRIALS']['read']
    doc = {k: v for path in read(rig / 'files.json') if path.endswith('.jbeam')
           for k, v in read(rig / path).items()}
    ids = [r[0] for _, part, *_ in doc['kit_midsize']['slots'][1:] for r in doc[part]['nodes'][1:]]
    hood = [ids.index(r[0]) for r in doc['kit_midsize_hood']['nodes'][1:]]
    result = []
    for ms in TIMES:
        index = report['sinceKickMs'].index(ms)
        shot, = (s for s in trial['shots'] if s['ms'] == ms)
        row = rec['frames'][index]
        if row['step'] != shot['step']:
            raise ValueError('Off-clock recovery shot')
        views = {}
        for cam in (('009', '004') if ms < 300 else ('009',)):
            view = dict(image=f'{cam}-{ms}.jpg')
            for j, key in enumerate('AB'):
                xyz = np.array(row['cars'][j]['after']).reshape(len(ids), 3)
                side = report['cars'][key]['left']
                path = [ids.index(n) for n in side['nodes']]
                marks = shot['tracks'][j]['views'][cam]['nodes']
                view[key] = project(trial['cameras'][cam], xyz, path, side['worldM'][index], hood, marks)
            views[cam] = view
        result.append(dict(ms=ms, index=index, views=views))
    return result


def build(rig, short, dest):
    report = RECOVERY['audit'](rig, short)
    shots = frames(rig, short, report)
    dest.mkdir(parents=True, exist_ok=True)
    for shot in shots:
        for view in shot['views'].values():
            shutil.copyfile(short / 'film' / view['image'], dest / view['image'])
    data = dict(size=SIZE.tolist(), frames=shots, report=report)
    template = (HERE / 'offset_recovery_view.html').read_text()
    payload = json.dumps(data, allow_nan=False, separators=(',', ':')).replace('<', r'\u003c')
    (dest / 'index.html').write_text(template.replace('__RECOVERY__', payload))
    (dest / 'measurements.json').write_text(json.dumps(report, allow_nan=False))
    print(dest / 'index.html', report['signedPairWorkKj'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('rig', 'short', 'dest'):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    build(args.rig, args.short, args.dest)
