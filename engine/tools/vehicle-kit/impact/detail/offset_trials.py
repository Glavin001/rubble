"""Compare sparse WebGPU recordings to the real half of the aligned 7371 films."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy
import shutil
import subprocess

HERE = Path(__file__).parent
tracks = runpy.run_path(str(HERE/'offset_tracks.py'))
ROLES = ('striker', 'target')
CAMS = tracks['CAMS']


def read(path):
    return json.loads(path.read_bytes())


def verify(folder):
    trial = read(folder/'film/trial.json')
    b = read(folder/'film/budget.json')
    if not b.get('trial') or trial.get('clock') != 'opposed-5Ns' or b['kickStep'] != trial['zero']:
        raise ValueError('Trial must use the opposed impulse clock')
    if (any(trial[key] != b[key] for key in ['rigDigest', 'nodesHash', 'zero']) or
            hashlib.sha256((folder/'offset.nodes.json').read_bytes()).hexdigest() != b['nodesHash']):
        raise ValueError('Stale recording')
    if [s['ms'] for s in trial['shots']] != [0,20,42,64,94,134,145,170,250,300]:
        raise ValueError('Missing or reordered trial checkpoints')
    for shot in trial['shots']:
        if (shot['step'] != trial['zero']+2*shot['ms'] or len(shot['tracks']) != 2 or
                any(t['step'] != shot['step'] for t in shot['tracks'])):
            raise ValueError('Off-clock hood')
        for cam in CAMS:
            src = folder/'film'/f"{cam}-{shot['ms']}.jpg"
            if hashlib.sha256(src.read_bytes()).hexdigest() != shot['views'][cam]:
                raise ValueError('Stale camera image')
    return trial, b


def score(folder, shots, compare):
    result = []
    for k, role in enumerate(ROLES):
        trace = read(HERE/f'7371-{role}.json')
        samples = []
        for shot in shots:
            ms = shot['ms']
            sample = shot['tracks'][k]
            refs = {cam: tracks['reference'](trace[cam], ms) for cam in CAMS}
            image = folder/'film'/f'009-{ms}.jpg'
            rgb = subprocess.check_output(['ffmpeg','-v','error','-i',str(image),
                '-vf','scale=1152:768','-pix_fmt','rgb24','-f','rawvideo','pipe:1'])
            lines = tracks['sections'](sample, refs['009'], rgb, k)
            samples.append(dict(ms=ms, section=lines, views={cam:dict(ref=refs[cam],
                outline=sample['views'][cam]['outline']) for cam in CAMS}))
        tracks['measure'](samples, compare, 170)
        result.append(samples)
    return result


def stats(b, times):
    result = []
    for t in times:
        j = 60+2*t
        series = [c['series'] for c in b['cars']]
        if len(series) != 2 or any(s['sinceKickMs'][j] != t for s in series):
            raise ValueError('Missing or off-clock 2 kHz samples')
        summed = {key: round(sum(s[key][j] for s in series), 2) for key in (
            'contactKj','pairWorkKj','workKj','restReleaseKj','breakReleaseKj',
            'totalChangeKj','residualKj','pairNs')}
        error = summed['totalChangeKj']-summed['contactKj']+summed['restReleaseKj']+summed['breakReleaseKj']-summed['residualKj']
        if abs(error) > .03 or abs(summed["contactKj"]-summed["pairWorkKj"]-summed["workKj"]) > .02 or abs(summed['pairNs']) > .1:
            raise ValueError('Check energy ledger or unmatched pair momentum')
        if any('positionKj' in s for s in series):
            for key in ('positionKj','otherKj'):
                summed[key] = round(sum(s[key][j] for s in series), 2)
            if abs(summed['positionKj'] + summed['otherKj'] - summed['residualKj']) > .02:
                raise ValueError('Displacement does not reconcile')
        cars = []
        for c in b['cars']:
            def released(prefix):
                return [n for n,v in c['sites'].items() if n.startswith(prefix)
                        and v['released'] is not None and v['released'] <= t]
            cars.append(dict(bar=round(c['series']['barMm'][j]), vz=round(c['series']['vz'][j],2),
                clips=released('bumper_F_'), hood=released('hood_'),
                strips=sum(a.startswith('bpf') and z.startswith('bpf') and when <= t
                           for a,z,when in c['breaks'])))
        result.append(dict(cars=cars,**summed))
    return result


def build(study, dest, runs):
    if len(runs) < 2 or len(set(label for label, _ in runs)) != len(runs):
        raise ValueError('Need a baseline and distinctly labelled trials')
    dest.mkdir(parents=True, exist_ok=True)
    data = {}
    for index, (label, folder) in enumerate(runs):
        trial, b = verify(folder)
        times = [s['ms'] for s in trial['shots']]
        if index == 0:
            query = trial['query']
            if b['launchKmh'] != 115 or times[0] != 0 or times[-1] != 300:
                raise ValueError('Expected 115 km/h and the full review interval')
            data.update(times=times, cameras=trial['cameras'], runs=[])
            for cam in CAMS:
                path = study/'damage'/f'{cam}.mp4'
                select = '+'.join(f'eq(n\\,{n})' for n in times)
                subprocess.run(['ffmpeg','-v','error','-y','-i',str(path),'-vf',
                    'select='+select+',crop=iw/2:ih:0:0','-fps_mode','passthrough','-q:v','2',
                    '-start_number','0',str(dest/f'real-{cam}-%d.jpg')],check=True)
        if trial['query'] != query or trial['cameras'] != data['cameras'] or times != data['times']:
            raise ValueError('Mismatched launch, cameras or sampling')
        for i,t in enumerate(times):
            for cam in CAMS:
                src, out = folder/'film'/f'{cam}-{t}.jpg',dest/f'{index}-{cam}-{i}.jpg'
                if cam == '010':
                    # The projected outlines use the centre square, like offset_film.
                    subprocess.run(['ffmpeg','-v','error','-y','-i',str(src),'-vf',
                                    'crop=ih:ih','-q:v','2',str(out)],check=True)
                else:
                    shutil.copyfile(src, out)
        data['runs'].append(dict(label=label, rig=b['rigDigest'], approach=round(b['approachKmh'],2),
            kg=round(b['kg'],1), overlap=round(100*b['coverOverlap'],1), stats=stats(b,times),
            tracks=score(folder, trial['shots'], True)))
    (dest/'results.json').write_text(json.dumps(data,allow_nan=False))
    shutil.copyfile(HERE/'offset_trials.html',dest/'index.html')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('study', type=Path)
    ap.add_argument('dest', type=Path)
    ap.add_argument('runs', nargs='+', help='label=directory with baseline first')
    args = ap.parse_args()
    build(args.study, args.dest, [(k,Path(v)) for k,v in (r.split('=',1) for r in args.runs)])
