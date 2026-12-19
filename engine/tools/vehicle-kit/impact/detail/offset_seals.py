"""Compare push-only hood bearings on registered 7371 C004 trial frames.

    python3 -I offset_seals.py BASE_RIG BASE_SHORT RIG SHORT DEST

The vertical spring component is k * compression * direction cosine.
It excludes damping and other forces. No inference of total hood force.
"""
from pathlib import Path
import argparse
import gzip
import json
import runpy
import shutil

import numpy as np

HERE = Path(__file__).parent
CAM = runpy.run_path(str(HERE / 'offset_cabin_view.py'))
PEEL = CAM['PEEL']
TIMES = (0, 20, 42, 64, 94, 134, 145)


def reaction(arm, delta, spring):
    """Signed vertical spring force at the hood end, in N. World Y is up."""
    length = np.linalg.norm(delta, axis=-1)
    rest = np.linalg.norm(arm, axis=-1)
    if (not np.all(np.isfinite(length) & (length > 0))
            or not np.all(np.isfinite(rest) & (rest > 0))
            or not np.all(np.isfinite(spring) & (spring > 0))):
        raise ValueError('Invalid seal geometry or spring')
    return np.maximum(0., rest - length) * spring * delta[..., 1] / length


def report(rig, short):
    trial, saved = PEEL['TRIALS']['verify'](short)
    budget = PEEL['LOADS']['audit'](rig, short, trial=True)
    if (saved['nodesHash'] != budget['nodesHash'] or trial['zero'] != budget['kickStep']
            or trial['clock'] != 'opposed-5Ns' or budget['launchKmh'] != 115):
        raise ValueError('Need paired 115 launch on the opposed kick clock')
    doc = {k: v for f in json.loads((rig / 'files.json').read_bytes()) if f.endswith('.jbeam')
           for k, v in json.loads((rig / f).read_bytes()).items()}
    rows = [node for _, part, *_ in doc['kit_midsize']['slots'][1:] for node in doc[part]['nodes'][1:]]
    ids = [r[0] for r in rows]
    rest = np.array([[x, z, -y] for _, x, y, z, *_ in rows])
    panel = doc['kit_midsize_hood']
    hood = [ids.index(n[0]) for n in panel['nodes'][1:]]
    body = {n[0] for n in doc['kit_midsize_body']['nodes'][1:]}
    seals = [(a, b, s) for a, b, s in panel['beams'][1:] if s['beamType'] == '|SUPPORT']
    if not seals or any(ids.index(a) not in hood or b not in body or s.get('beamPrecompression', 1) != 1
                        or s['beamDeform'] != 'FLT_MAX' or s['breakGroup'] for a, b, s in seals):
        raise ValueError('Expected independent unpreloaded hood stops')
    x, y = np.array([(ids.index(a), ids.index(b)) for a, b, _ in seals]).T
    k = np.array([s['beamSpring'] for _, _, s in seals])
    arm = rest[x] - rest[y]
    with gzip.open(short / 'film/loads.json.gz') as f:
        rec = json.load(f)
    ms = (np.array([r['step'] for r in rec['frames']]) - trial['zero']) * .5
    if not np.array_equal(ms, np.arange(-30, 300.5, .5)):
        raise ValueError('Missing 2 kHz survey samples')
    result = dict(links=[a+' / '+b for a, b, _ in seals],
                  restUp=(arm[:, 1] / np.linalg.norm(arm, axis=1)).round(4).tolist(),
                  work=PEEL['LOADS']['signed_work'](budget['cars']), ms=ms.tolist(),
                  nodesHash=budget['nodesHash'], rigDigest=budget['rigDigest'], cars={})
    for j, key in enumerate('AB'):
        xyz = np.array([r['cars'][j]['after'] for r in rec['frames']]).reshape(len(ms), -1, 3)
        vertical = reaction(arm, xyz[:, x] - xyz[:, y], k)
        poses = []
        for i, row in enumerate(rec['frames']):
            broken = {tuple(sorted(pair)) for pair in row['cars'][j]['budget']['broken']}
            if any(tuple(sorted(pair)) in broken for pair in zip(x, y)):
                raise ValueError('A broken seal needs an explicit release interval')
        for t in TIMES:
            shot, = (s for s in trial['shots'] if s['ms'] == t and s['step'] == trial['zero'] + t*2)
            i = np.flatnonzero(ms == t)[0]
            uv, _ = PEEL['project'](xyz[i], trial['cameras']['004'])
            CAM['registration'](uv[hood], shot['tracks'][j]['views']['004']['nodes'])
            poses.append(dict(ms=t, bearing=np.stack([uv[y], uv[x]], 1).round(2).tolist()))
        result['cars'][key] = dict(poses=poses, verticalN=vertical.round(2).tolist())
    return trial, result


def matched_controls(first, last):
    trials = PEEL['TRIALS']
    trials['check_render']([trials['render_settings'](t) for t in (first, last)], False)
    if first['cameras'] != last['cameras'] or first['query'] != last['query']:
        raise ValueError('Camera or launch settings changed')


def build(base, before, rig, after, dest):
    first, a = report(base, before)
    last, b = report(rig, after)
    matched_controls(first, last)
    data = dict(times=TIMES, size=CAM['SIZE'].tolist(), runs=[a, b])
    dest.mkdir(exist_ok=True, parents=True)
    for i, src in enumerate((before, after)):
        for ms in TIMES:
            shutil.copyfile(src / 'film' / f'004-{ms}.jpg', dest / f'{i}-{ms}.jpg')
    encoded = json.dumps(data, allow_nan=False)
    (dest / 'seals.json').write_text(encoded)
    (dest / 'index.html').write_text((HERE / 'offset_seals.html').read_text().replace('__DATA__', encoded))
    print(dest, [d['work'] for d in (a, b)])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('base', 'before', 'rig', 'after', 'dest'):
        parser.add_argument(name, type=Path)
    build(**vars(parser.parse_args()))
