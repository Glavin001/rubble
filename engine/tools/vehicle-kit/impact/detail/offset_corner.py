"""Did the struck hood corner engage? Compare the physical lip and its impulses.

From engine/ with NumPy, run this file with RIG RECORDING [--require-fit].
The rig-only check sections the drawn hood at each original lateral station.
For a paired 2 kHz survey, also report when each point first received 1 Ns
of net ordinary pair impulse, the separate continuous correction, and travel
in cabin coordinates. A nodal impulse can be shared by a contacted triangle.
This identifies loaded regions, not the exact opposing part or a tear cause.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import runpy

import numpy as np

HERE = Path(__file__).parent
CORNERS = ('hd5l', 'hds1l', 'hd2l')
TIMES = (20, 40, 60, 94)


def lip(triangles, x):
    """Furthest-forward point on the outer sheet at exactly this X."""
    a = triangles.reshape(-1, 3)
    b = np.roll(triangles, 1, axis=1).reshape(-1, 3)
    mask = ((a[:, 0] - x) * (b[:, 0] - x) < 0)
    u, v = a[mask], b[mask]
    t = (x - u[:, 0]) / (v[:, 0] - u[:, 0])
    points = np.vstack((a[a[:, 0] == x], u + t[:, None] * (v-u)))
    if not len(points):
        raise ValueError(f'Hood does not reach x={x}')
    return points[np.lexsort((points[:, 1], points[:, 2]))[-1]]


def path(ms, local, pair, continuous, rearward):
    """Sign is positive into each car along its initial longitudinal axis."""
    if not np.array_equal(ms, np.arange(ms[0], ms[-1]+.5, .5)) or 0 not in ms or ms[-1] < max(TIMES):
        raise ValueError('Need a continuous 2 kHz trace through +94 ms')
    start = np.searchsorted(ms, 0)
    samples = np.searchsorted(ms, TIMES) - start
    ordinary = pair[start:].cumsum(0)
    correction = continuous[start:].cumsum(0)
    onset = np.flatnonzero(np.linalg.norm(ordinary, axis=1) >= 1.)
    shift = (local[start+samples] - local[start]) * 1000
    return dict(pair1NsMs=float(ms[start+onset[0]]) if len(onset) else None,
                pairRearwardNs=(ordinary[samples] @ rearward).round(1).tolist(),
                continuousRearwardNs=(correction[samples] @ rearward).round(1).tolist(),
                setbackMm=(-shift[:, 2]).round(1).tolist(), riseMm=shift[:, 1].round(1).tolist())


def witness(point, start, end):
    """Distance to one candidate rim segment, not a contact-pair identity."""
    edge = end - start
    if not edge @ edge > 0:
        raise ValueError('Collapsed hood edge')
    fraction = np.clip((point - start) @ edge / (edge @ edge), 0, 1)
    gap = np.linalg.norm(point - start - fraction * edge)
    return dict(gapMm=round(float(gap)*1000, 2), fraction=round(float(fraction), 3))


def survey(folder, digest, ids, rest, cabin):
    loads = runpy.run_path(str(HERE/'offset_loads.py'))
    raw = (folder/'offset.nodes.json').read_bytes()
    trace = json.loads(raw)
    with gzip.open(folder/'film/loads.json.gz') as stream:
        rec = json.load(stream)
    if (digest != rec['rigDigest'] or digest != trace['rigDigest']
            or rec['nodesHash'] != hashlib.sha256(raw).hexdigest()):
        raise ValueError('Rig and 2 kHz survey differ')
    rows = rec['frames']
    ms = (np.array([r['step'] for r in rows])-rec['zero'])/2
    stop = np.searchsorted(ms, max(TIMES), side='right')
    ms, rows = ms[:stop], rows[:stop]
    cars = [r['cars'] for r in rows]
    shape = (len(ms), 2, len(ids), 3)
    xyz = np.array([[c['after'] for c in row] for row in cars]).reshape(shape)
    vel = np.array([[c['budget']['velocity'] for c in row] for row in cars]).reshape(shape)
    _, pair = loads['pair_work'](cars, vel, by_node=True)
    out = {}
    selected = {k: ids.index(k) for k in ('hd1c', 'hds0l', *CORNERS, 'hd0l')}
    for k, role in enumerate('AB'):
        _, mass = loads['snapshot'](trace['data'][0]['cars'][k])
        continuous = np.zeros_like(xyz[:, k])
        for i, row in enumerate(cars):
            for n, dv in row[k]['budget']['ccDv']:
                continuous[i, n] = mass[n]*np.asarray(dv)
            if not np.allclose(continuous[i].sum(0), row[k]['impulseNs'], atol=1e-5):
                raise ValueError('Incomplete continuous impulse ledger')
        centre, rotation, origin = loads['cabin_fit'](rest, xyz[:, k], cabin)
        rearward = -rotation[np.searchsorted(ms, 0), :, 2]
        local = (xyz[:, k]-centre) @ rotation + origin
        out[role] = {name: path(ms, local[:, n], pair[:, k, n], continuous[:, n], rearward)
                     for name, n in selected.items()}
        # Ordinary impulses are queued one integration before they are applied.
        # Report proximity only while the opposing edge tie remains intact.
        t = out[role]['hd5l']['pair1NsMs']
        if t is not None:
            i = np.searchsorted(ms, t) - 1
            a, b = selected['hd5l'], selected['hds1l']
            if i >= 0 and not any({u, v} == {a, b} for u, v in cars[i][1-k]['budget']['broken']):
                sample = witness(xyz[i, k, a], xyz[i, 1-k, a], xyz[i, 1-k, b])
                out[role]['opposingEdge'] = dict(atMs=float(ms[i]), nodes=['hd5l', 'hds1l'], **sample)
    return dict(timesMs=TIMES, cars=out)


def audit(rig, folder):
    prep = runpy.run_path(str(HERE/'prepare.py'))
    files = json.loads((rig/'files.json').read_bytes())
    doc = {k: v for f in files if f.endswith('.jbeam')
           for k, v in json.loads((rig/f).read_bytes()).items()}
    parts = [doc[n] for _, n, *_ in doc['kit_midsize']['slots'][1:]]
    nodes = [p for part in parts for p in part['nodes'][1:]]
    ids = [row[0] for row in nodes]
    rest = np.array([[x, z, -y] for _, x, y, z, *_ in nodes])
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate node names')
    hood = doc['kit_midsize_hood']
    edge = {'hd5l', 'hds1l'}
    if (not any({a, b} == edge for a, b, _ in hood['beams'][1:])
            or sum(edge <= set(t[:3]) for t in hood['triangles'][1:] if isinstance(t, list)) != 1):
        raise ValueError('Expected a supported, single-face shoulder edge')
    pos, faces = prep['view']['geometry'](rig/'kit_midsize/kit_midsize.glb')
    triangles = np.array(pos)[faces]
    offsets = {}
    for key in CORNERS:
        for side in 'lr':
            name = key[:-1] + side
            p = rest[ids.index(name)]
            gap = (p-lip(triangles, p[0]))*1000
            offsets[name] = dict(forwardMm=round(float(gap[2]), 2), upMm=round(float(gap[1]), 2))
    result = dict(restGap=offsets)
    if folder:
        roof = runpy.run_path(str(HERE/'offset_roof.py'))
        cabin = [ids.index(k) for k in roof['from_rows'](doc['kit_midsize_body']['nodes'][1:])]
        result.update(survey(folder, prep['rig_digest'](rig, files), ids, rest, cabin))
    return result


def require_fit(gaps):
    for name, gap in gaps.items():
        if not np.hypot(gap['forwardMm'], gap['upMm']) <= 30:
            raise ValueError(f'{name} outside 30 mm of the drawn lip')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('rig', type=Path)
    parser.add_argument('recording', type=Path, nargs='?')
    parser.add_argument('--require-fit', action='store_true',
                        help='Fail if either corner is >30 mm from the hood at rest')
    args = parser.parse_args()
    result = audit(args.rig, args.recording)
    print(json.dumps(result, indent=2, allow_nan=False))
    if args.require_fit:
        require_fit(result['restGap'])
