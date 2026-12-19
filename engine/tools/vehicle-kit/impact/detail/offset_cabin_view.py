"""Project the recorded target onto its own C004 image, using the trial camera.

    python3 -I tools/vehicle-kit/impact/detail/offset_cabin_view.py RIG SHORT DEST

Midsize trial only. Stop at +94 ms before the target leaves frame. The
viewer keeps real prediction offsets in the image without enlarging them.
"""
import argparse
import gzip
import json
from pathlib import Path
import runpy
import shutil

import numpy as np

HERE = Path(__file__).parent
CABIN = runpy.run_path(str(HERE / 'offset_cabin.py'))
PEEL = runpy.run_path(str(HERE / 'offset_peel.py'))
SIZE = np.array([PEEL['W'], PEEL['H']])
TIMES = (0, 20, 42, 64, 94)


def registration(uv, recorded):
    """Require the original projected hood-node pixels in the survey pose."""
    marks = np.asarray(recorded) * SIZE
    if marks.ndim != 2 or marks.shape[1] != 2 or len(marks) < 3:
        raise ValueError('Missing hood markers')
    error = np.linalg.norm(uv[:, None] - marks, axis=2).min(0).max()
    # Normalized coordinates have five decimals. Allow subpixel rounding.
    if not np.isfinite(error) or error > .1:
        raise ValueError('Camera or survey pose differs from recorded hood')
    return round(float(error), 3)


def project_frame(camera, xyz, rigid, roof, gauges, hood, marks):
    uv, depth = PEEL['project'](xyz, camera)
    predicted, _ = PEEL['project'](rigid, camera)
    error = registration(uv[hood], marks)
    # Track the right/passenger side of B throughout this shot sequence.
    pairs = np.array([*np.asarray(roof).reshape(-1, 2), *gauges.values()])
    if not (depth[pairs[:, 1]] < depth[pairs[:, 0]]).all():
        raise ValueError('Expected passenger side nearer C004')
    if not all(((q[pairs] >= 0) & (q[pairs] < SIZE)).all() for q in (uv, predicted)):
        raise ValueError('Target gauge outside image')
    return dict(roof=uv[roof].round(3).tolist(), registrationPx=error,
                gauges={name: dict(seen=uv[pair].round(3).tolist(),
                                   rigid=predicted[pair].round(3).tolist())
                        for name, pair in gauges.items()})


def build(rig, short, dest):
    trial, _ = PEEL['TRIALS']['verify'](short)
    report = CABIN['audit'](rig, short, trial=True)
    if report['kickStep'] != trial['zero'] or report['nodesHash'] != trial['nodesHash']:
        raise ValueError('Trial and roof clock differ')
    files = json.loads((rig / 'files.json').read_bytes())
    doc = {k: v for path in files if path.endswith('.jbeam')
           for k, v in json.loads((rig / path).read_bytes()).items()}
    slots = [part for _, part, *_ in doc['kit_midsize']['slots'][1:]]
    rows = [row for part in slots for row in doc[part]['nodes'][1:]]
    ids = [row[0] for row in rows]
    rest = np.array([[x, z, -y] for _, x, y, z, *_ in rows])
    roof = [ids.index(n) for n in report['roof']]
    gauges = {g: [ids.index(n) for n in report['gauges'][g]['nodes']] for g in ('sillForward', 'hingeFoot')}
    hood = [ids.index(n) for n, *_ in doc['kit_midsize_hood']['nodes'][1:]]
    with gzip.open(short / 'film/loads.json.gz') as f:
        rec = json.load(f)
    frames = []
    for ms in TIMES:
        i = report['sinceKickMs'].index(ms)
        shot, = (s for s in trial['shots'] if s['ms'] == ms)
        if rec['frames'][i]['step'] != shot['step']:
            raise ValueError('Off-clock survey')
        xyz = np.array(rec['frames'][i]['cars'][1]['after']).reshape(rest.shape)
        centre, inv, base = CABIN['LOADS']['cabin_fit'](rest, xyz[None], roof)
        rigid = (rest - base) @ inv[0].T + centre[0]
        marks = shot['tracks'][1]['views']['004']['nodes']
        frame = project_frame(trial['cameras']['004'], xyz, rigid, roof, gauges, hood, marks)
        # World +Z displacement and projected point separation differ. Verify
        # both use the same physical points and the same zero sample.
        gap = (xyz[:, 2] - rigid[:, 2]) * 1000
        if ms == 0:
            start = gap
        for name, pair in gauges.items():
            stats = report['cars']['B']['gauges'][name]
            for side, n in zip(('left', 'right'), pair):
                if abs(stats[side]['residualMm'][i] - (gap[n] - start[n])) > .01:
                    raise ValueError('Survey and projection gauges differ')
        frames.append(dict(ms=ms, index=i, image=f'004-{ms}.jpg', **frame))
    dest.mkdir(parents=True, exist_ok=True)
    for frame in frames:
        shutil.copyfile(short / 'film' / frame['image'], dest / frame['image'])
    data = dict(size=SIZE.tolist(), frames=frames, target=report['cars']['B'],
                time=report['sinceKickMs'], gauges=report['gauges'])
    template = (HERE / 'offset_cabin_view.html').read_text()
    (dest / 'index.html').write_text(template.replace('__CABIN__', json.dumps(data, allow_nan=False)))
    (dest / 'measurements.json').write_text(json.dumps(report, allow_nan=False))
    print(dest / 'index.html', report['signedPairWorkKj'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('rig', 'short', 'dest'):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    build(args.rig, args.short, args.dest)
