"""Compare the isolated nose cameras with the same physical trace.

Supply a pair of --offsetTrial --noseViews directories, recorded with
--noRimTear then --rimTear. Reuse only the launch, never substitute poses.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import runpy
import shutil

HERE = Path(__file__).parent
trials = runpy.run_path(str(HERE / "offset_trials.py"))
TIMES = (0, 42, 94, 134, 170)


def compare(a, b):
    if a['rimTear'] is not False or b['rimTear'] is not True:
        raise ValueError('Expected plain and torn views')
    if not a['poses'] or any(a[k] != b[k] for k in (
            'zero', 'clock', 'rigDigest', 'nodesHash', 'poses', 'cameras', 'query')):
        raise ValueError('Physical recording changed')
    def views(rec):
        return [(s['ms'], s['step'], v) for s in rec['shots'] for v in s['isolated']]
    left, right = views(a), views(b)
    expected = [(ms, a['zero']+2*ms, car) for ms in TIMES for car in (0, 1)]
    for side in (left, right):
        if [(ms, step, v['isolate']) for ms, step, v in side] != expected:
            raise ValueError('Missing, shifted or mislabeled view')
    pairs = []
    for (ms, _, x), (_, _, y) in zip(left, right):
        if any(x[k] != y[k] for k in ('eye','at','up','fov','image')):
            raise ValueError('Different cameras')
        name = f"nose-{x['isolate']}-{ms}.jpg"
        if x['image'] != name or (not ms and x['hash'] != y['hash']):
            raise ValueError('Wrong image or pristine difference')
        pairs.append((name, (x['hash'], y['hash'])))
    if all(x == y for _, (x,y) in pairs):
        raise ValueError('No visual difference in any isolated view')
    return pairs


def digest(folder):
    h = hashlib.sha256()
    with gzip.open(folder/'film/loads.json.gz') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def build(left, right, dest):
    runs = [trials['verify'](folder)[0] for folder in (left, right)]
    pairs = compare(*runs)
    h = digest(left)
    if digest(right) != h:
        raise ValueError('Recorded half-millisecond states differ')
    assets = []
    for name, hashes in pairs:
        for index, folder in enumerate((left, right)):
            src = folder/'film'/name
            if hashlib.sha256(src.read_bytes()).hexdigest() != hashes[index]:
                raise ValueError(f'Stale view {src}')
            assets.append((src, f'{index}-{name}'))
    dest.mkdir(exist_ok=True, parents=True)
    for src, filename in assets:
        shutil.copyfile(src, dest/filename)
    proof = dict(loads=h, rig=runs[0]['rigDigest'], poses=len(runs[0]['poses']), pairs=pairs)
    (dest/'proof.json').write_text(json.dumps(proof,indent=2))
    shutil.copyfile(HERE/'offset_noses.html',dest/'index.html')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('left','right','dest'):
        parser.add_argument(arg,type=Path)
    args = parser.parse_args()
    build(args.left, args.right, args.dest)
