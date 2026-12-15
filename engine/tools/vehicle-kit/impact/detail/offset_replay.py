"""Build a self-contained local player for a single verified 7371 rolling trial.

Run after offset_film.py RUN REFERENCE OUTPUT/fast, offset_motion.py and
offset_loads.py, with both --hoodTrack and --loadTrack present in RUN/film.
"""
import argparse
import hashlib
import json
from pathlib import Path
import runpy

HERE = Path(__file__).parent


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(run, folder):
    raw = read(run/'film/film.json')
    budget = read(run/'film/budget.json')
    film = read(folder/'film.json')
    motion = read(folder/'motion.json')
    if (raw.get('clock') != 'opposed-5Ns' or raw['zero'] != budget['kickStep']
            or raw['zero'] != motion['zero'] or budget['launchKmh'] != 115
            or raw['nodesHash'] != digest(run/'offset.nodes.json')
            or raw['nodesHash'] != motion['nodesHash']
            or any(raw[k] != rec[k] for k in ('zero','rigDigest','nodesHash') for rec in (film,budget))
            or film['cameras'] != raw['cameras'] or film['count'] != 321
            or motion['movie'] != film['movies']['009']['hash']
            or any(film['movies'][cam]['hash'] != digest(folder/f'film-{cam}.mp4')
                   for cam in ('004','009','010'))):
        raise ValueError('Mismatched 7371 movie, load trace or roof tracks')
    if len(budget['cars']) != 2 or any(len(c['spawnRims']) != 4 or
            any(not (r['firstTreadMm'] >= 0) for r in c['spawnRims'].values()) for c in budget['cars']):
        raise ValueError('Unverified wheel height')
    film.update(clock=raw['clock'],approachKmh=budget['approachKmh'])
    return dict(film=film,motion=motion)


def build(run, out, *, side=False, trials='trials', peel_rig=None):
    if trials not in ('trials','supports'):
        raise ValueError('Unknown trial page')
    folder = out/'fast'
    data = verify(run, folder)
    tracks = runpy.run_path(str(HERE/'offset_tracks.py'))
    (folder/'motion-review.md').write_text(tracks['motion_review'](data['motion']))
    for car, stem in enumerate(('striker','hood')):
        target = folder/(stem+'.json')
        tracks['build'](run/'film'/target.name, data['film'], folder/'film-009.mp4', 115, target, car)
        data[stem] = read(target)
    landmarks = runpy.run_path(str(HERE/'hood_landmarks.py'))
    data['corners'] = landmarks['rows'](data['hood'],data['motion'])['009']
    section = runpy.run_path(str(HERE/'offset_section.py'))
    # Only traceable manual keys. Never carry a measurement into a neighbouring frame.
    data['sections'] = {str(row['ms']): section['measure'](data['hood'], data['motion'], row['ms'])
                        for row in data['corners'] if 0 <= row['ms'] <= 170}
    if '94' not in data['sections']:
        raise ValueError('Missing 94 ms target measurement')
    (folder/'section.json').write_text(json.dumps(dict(nodesHash=data['film']['nodesHash'],
        movie=data['motion']['movie'], zero=data['film']['zero'], sections=data['sections']),
        allow_nan=False,indent=2))
    if side:
        tracker = runpy.run_path(str(HERE/'offset_side.py'))
        data['side'] = tracker['build'](folder)
        (out/'side.html').write_text(tracker['sheet'](folder, data['side']))
        (folder/'side.json').write_text(json.dumps(data['side'], allow_nan=False))
    template = (HERE/'offset_reference.html').read_text()
    page = template.split('</style>',1)[0] + """</style>
<main><header><strong class="meta">Rubble &nbsp; / &nbsp; NHTSA 7371</strong>
<a href="../trials/">Measurements and aftermath ↗</a></header>
<h1>Two cars at 15°</h1>
<p>Red strikes blue. Both test cars are red. The side view reverses their order.
Choose Hood points overhead to follow the same two positions from impact in white.
The coloured bars sample a changing section. All spans are projected image widths.</p>
"""
    page = page.replace('../trials/', '../'+trials+'/')
    if side:
        page = page.replace('</header>', '<a href="side.html">Side markers ↗</a></header>')
    if peel_rig is not None:
        peel = runpy.run_path(str(HERE/'offset_peel.py'))
        result, frames = peel['build'](peel_rig, run, folder)
        report = json.dumps(result, allow_nan=False)
        (out/'peel.html').write_text(peel['sheet'](result, frames))
        (out/'peel.json').write_text(report)
        page = page.replace('</header>', '<a href="peel.html">Bumper close-up ↗</a></header>')
    player = (HERE/'offset_player.html').read_text()
    page += player.replace('/* OVERLAY */',(HERE/'offset_overlay.js').read_text())
    payload = json.dumps(dict(fast=data,new={}),separators=(',',':'),allow_nan=False)
    page += '<script>mountFilm('+payload.replace('<',r'\u003c')+')</script></main></html>'
    (out/'index.html').write_text(page)
    (out/'match.json').write_text(json.dumps({
        key: data['film'][key] for key in ('nodesHash','zero','rigDigest','clock')
    }, allow_nan=False))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--side', action='store_true', help='Verify and display both C004 target disks')
    p.add_argument('--peel-rig', type=Path, help='Verify the matched rig and trace the right bumper in C004')
    p.add_argument('--trials', choices=['trials','supports'],default='trials')
    args = p.parse_args()
    build(args.run,args.out,side=args.side,trials=args.trials,peel_rig=args.peel_rig)
