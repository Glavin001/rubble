"""Publish locked CPU poses next to the real half of the aligned NHTSA 7371 film.

    python3 -I offset_pose_review.py STUDY DRAW_BASE DRAW_JOINT STUDY/road-poses

Optionally add --rig RIG --base-poses BASE.json --joint-poses JOINT.json
with NumPy and Pillow installed to offer X-ray measurements in the viewer.
Only CPU runs must share a rig. The simulated half of the older film is discarded.
"""
import argparse
import hashlib
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from urllib.parse import parse_qs

HERE = Path(__file__).parent
trials = runpy.run_path(str(HERE / 'offset_trials.py'))
ZERO = runpy.run_path(str(HERE / 'offset_film.py'))['ZERO']
TIMES = [0, 20, 42, 64, 94, 134, 145, 170, 250, 300]


def verify(film, base, joint):
    if (film['count'] < TIMES[-1]+21 or set(film['cameras']) != set(ZERO)
            or any(film['movies'][cam]['zero'] != zero for cam, zero in ZERO.items())):
        raise ValueError('Unexpected film cameras or clock')
    if not base['rigDigest'] or any(base[k] != joint[k] for k in ('rigDigest', 'query')):
        raise ValueError('Different CPU rig or launch')
    flags = parse_qs(base['query'], keep_blank_values=True)
    required = dict(startKmh='115', cars='2', pairTest='offset', car='kit_midsize',
                    continuous='1', surface='1', sheetFracture='1')
    if any(flags.get(k) != [v] for k, v in required.items()):
        raise ValueError('Expected the 115 km/h offset launch')
    for run, on in [(base, False), (joint, True)]:
        if (run['backend'] != 'cpu' or run['groundGuard'] is not on or run['rimGuard'] is not on
                or run['renderer'] != 'Chrome WebGPU' or run['cameras'] != film['cameras']):
            raise ValueError('Unexpected solver, guard settings or camera')
        frames = run['frames']
        if ([f['ms'] for f in frames] != TIMES or any(set(f['views']) != set(ZERO) for f in frames)
                or len({h for f in frames for h in f['views'].values()}) != len(TIMES)*len(ZERO)):
            raise ValueError('Missing, repeated or out-of-order CPU views')


def build(study, base, joint, out, rig=None, base_poses=None, joint_poses=None):
    film = trials['read'](study / 'fast/film.json')
    runs = [trials['read'](folder / 'manifest.json') for folder in (base, joint)]
    verify(film, *runs)
    points = None
    if any((rig, base_poses, joint_poses)):
        if not all((rig, base_poses, joint_poses)):
            raise ValueError('Require a rig and both CPU pose files')
        measure = runpy.run_path(str(HERE/'offset_pose_points.py'))['measurements']
        points = measure(rig, [base_poses, joint_poses], runs)
    out.mkdir(parents=True, exist_ok=True)
    photos = {}
    # Keep old links intact until the entire set has verified and decoded.
    with TemporaryDirectory(dir=out) as tmp:
        for cam in ZERO:
            trials['reference_frames'](study/'fast'/f'film-{cam}.mp4',
                                        film['movies'][cam]['hash'], Path(tmp), cam, TIMES)
            photos[cam] = []
            for i, ms in enumerate(TIMES):
                ref = Path(tmp)/f'real-{cam}-{i}.jpg'
                row = [trials['publish_photo'](out, ref, hashlib.sha256(ref.read_bytes()).hexdigest())]
                for folder, run in zip((base, joint), runs, strict=True):
                    digest = run['frames'][i]['views'][cam]
                    row.append(trials['publish_photo'](out, folder/f'{cam}-{ms}.jpg', digest,
                                                       square=cam == '010'))
                photos[cam].append(row)
    # Only known camera names, numbers and computed content hashes enter the page.
    page = (HERE/'offset_pose_review.html').read_text()
    payload = json.dumps(dict(times=TIMES, photos=photos, points=points), allow_nan=False)
    trials['atomic_write'](out/'index.html', page.replace('__POSES__', payload).encode())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('study', 'base', 'joint', 'out'):
        parser.add_argument(name, type=Path)
    for name in ('--rig', '--base-poses', '--joint-poses'):
        parser.add_argument(name, type=Path)
    build(**vars(parser.parse_args()))
