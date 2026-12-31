"""Publish the sparse NHTSA 7371 hood comparison. Reference film and renders stay local.

    out/cine/venv/bin/python -I tools/vehicle-kit/impact/detail/offset_pose_compare.py \
        out/ccfix/release/offset-study out/rail/compact/wing3 out/upper base joint round16 round32

Each tag uses pose-TAG.json and, if available, draw-TAG/manifest.json.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import runpy
from tempfile import TemporaryDirectory

HERE = Path(__file__).parent
hood = runpy.run_path(str(HERE/'offset_pose_hood.py'))
tracks = hood['tracks']
review = hood['review']
trials = review['trials']
TIMES = review['TIMES']


def section(points, polygons, y):
    cuts = [tracks['span']([points[k] for k in face], y) for face in polygons]
    xs = [x for cut in cuts if cut for x in cut]
    return tracks['segment']([min(xs),max(xs)], y) if xs else None


def comparison_marks(cam, pts, faces=None, model=None, car=None):
    """Line or point actually used by each offset_pose_hood metric."""
    used = sorted({k for f in faces for k in f}) if model else list(range(len(pts)))
    if not used:
        return {}
    if cam == '009':
        a,b = (0,model['cowl']) if model else (6,8)
        return dict(topSpanPct=section(pts, faces if model else [used], (pts[a][1]+pts[b][1])/2))
    if cam == '010':
        start = model['nose'] if model else 0
        return dict(closeLipTravelPx=[pts[start]] if start in used else None)
    near = [k for k in used if not model or model['lateral'][k]*(1-2*car)>=0]
    def ruler(indices):
        if len(indices)<2:
            return None
        xs = [pts[k][0] for k in indices]
        y = min(pts[k][1] for k in indices)-.02
        return [[min(xs), y], [max(xs), y]]
    return dict(sideCrestRisePx=[min((pts[k] for k in used), key=lambda p:p[1])],
                sideSpanPct=ruler(used), sideNearSpanPct=ruler(near))


def projection(car, model, camera, cam, index, start):
    xyz, faces = hood['live'](model, car, start)
    size = [960,960] if cam=='010' else [1152,768]
    pts = [(hood['project'](camera,size,p)/size).round(6).tolist() for p in xyz]
    edges = Counter(tuple(sorted((a,b))) for f in faces for a,b in zip(f,f[1:]+f[:1]))
    return dict(points=pts, edges=[e for e in edges if edges[e]==1],
                interior=[e for e in edges if edges[e]>1],
                marks=comparison_marks(cam, pts, faces, model, index))


def reference(key, cam, ms):
    ref = tracks['reference'](key,ms)
    if not ref:
        return None
    pts = ref['pts']
    return dict(points=pts, key=ref['key'], marks=comparison_marks(cam,pts))


def check_marks(views, run, source):
    """Refuse a ruler or dot whose geometry cannot reproduce the displayed score."""
    for j, role in enumerate(hood['ROLES']):
        for cam, frames in views.items():
            start = {}
            rows = run['cars'][role]['rows']
            for row, frame in zip(rows, frames, strict=True):
                for metric in CHANGE[cam]:
                    expected = row[metric][source]
                    if expected is None:
                        continue
                    trace = frame['cars'][j]
                    mark = trace and trace['marks'].get(metric)
                    if not mark:
                        raise ValueError(f'Missing {source} {role} {metric} guide')
                    span = metric.endswith('Pct')
                    value = (mark[-1][0]-mark[0][0] if span else
                             -768*mark[0][1] if cam=='004' else 960*mark[0][0])
                    if row['ms']==0:
                        start[metric] = value
                    result = 100*value/start[metric] if span else value-start[metric]
                    # One decimal in the screen, six places in projected UV.
                    if not abs(result-expected) < .06:
                        raise ValueError(f'Off-scale {source} {role} {metric} at {row["ms"]} ms')


CHANGE = {'009': ['topSpanPct'], '004': ['sideNearSpanPct', 'sideSpanPct', 'sideCrestRisePx'],
          '010': ['closeLipTravelPx']}


def check_draw(draw, run, film):
    if (draw['backend']!='cpu' or draw['renderer']!='Chrome WebGPU' or draw['cameras']!=film['cameras']
            or any(draw[k]!=run[k] for k in ('source','query','groundGuard','rimGuard','rigDigest'))
            or [f['ms'] for f in draw['frames']]!=TIMES
            or any(set(f['views'])!=set(tracks['CAMS']) for f in draw['frames'])
            or len({v for f in draw['frames'] for v in f['views'].values()})!=3*len(TIMES)):
        raise ValueError('Stale or incomplete CPU draw')


def film_frames(study, film, out):
    keys = [trials['read'](HERE/f'7371-{role}.json') for role in hood['ROLES']]
    result = {}
    with TemporaryDirectory(dir=out) as tmp:
        for cam in tracks['CAMS']:
            source = study/'fast'/f'film-{cam}.mp4'
            trials['reference_frames'](source,film['movies'][cam]['hash'],Path(tmp),cam,TIMES)
            result[cam] = []
            for i,ms in enumerate(TIMES):
                path = Path(tmp)/f'real-{cam}-{i}.jpg'
                photo = trials['publish_photo'](out,path,hashlib.sha256(path.read_bytes()).hexdigest())
                result[cam].append(dict(photo=photo, cars=[reference(k[cam],cam,ms) for k in keys]))
    return result


def build(study, rig, folder, tags):
    if len(set(tags))!=len(tags) or len(tags)<2 or any(not re.fullmatch(r'[a-zA-Z0-9_-]+', t) for t in tags):
        raise ValueError('Expected at least two distinct trial tags')
    out = study/'pose-compare'
    files = [folder/f'pose-{tag}.json' for tag in tags]
    report = hood['audit'](rig,study,files)
    film = trials['read'](study/'fast/film.json')
    model = hood['model'](rig)
    out.mkdir(parents=True, exist_ok=True)
    report.update(times=TIMES, film=film_frames(study,film,out))
    for tag, path, run in zip(tags,files,report['runs'],strict=True):
        raw = path.read_bytes()
        if run['source']!=hashlib.sha256(raw).hexdigest():
            raise ValueError('CPU pose changed during publication')
        frames = json.loads(raw)['frames']
        renders = folder/f'draw-{tag}'
        draw = None
        if (renders/'manifest.json').exists():
            draw = trials['read'](renders/'manifest.json')
            check_draw(draw, dict(**run, rigDigest=model['digest']), film)
        run.update(tag=tag, views={})
        for cam in tracks['CAMS']:
            run['views'][cam] = []
            for i,frame in enumerate(frames):
                photo = None
                if draw:
                    digest = draw['frames'][i]['views'][cam]
                    photo = trials['publish_photo'](out,renders/f"{cam}-{frame['ms']}.jpg",digest,square=cam=='010')
                cars = [projection(c,model,film['cameras'][cam],cam,j,i==0)
                        for j,c in enumerate(frame['cars'])]
                run['views'][cam].append(dict(photo=photo,cars=cars))
        check_marks(report['film'],run,'film')
        check_marks(run['views'],run,'cpu')
        print(tag,'rendered' if draw else 'geometry only')
    payload = json.dumps(report, allow_nan=False, separators=(',',':')).replace('<','\\u003c')
    page = (HERE/'offset_pose_compare.html').read_text().replace('__REPORT__',payload)
    trials['atomic_write'](out/'index.html',page.encode())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('study','rig','folder'):
        parser.add_argument(name,type=Path)
    parser.add_argument('tags',nargs='+')
    build(**vars(parser.parse_args()))
