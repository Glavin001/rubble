"""Compare sparse WebGPU recordings to the real half of the aligned 7371 films."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy
import subprocess
from tempfile import TemporaryDirectory
from urllib.parse import parse_qs

HERE = Path(__file__).parent
tracks = runpy.run_path(str(HERE/'offset_tracks.py'))
ROLES = ('striker', 'target')
CAMS = tracks['CAMS']


def read(path):
    return json.loads(path.read_bytes())


def atomic_write(path, content):
    with TemporaryDirectory(dir=path.parent) as tmp:
        stage = Path(tmp)/path.name
        stage.write_bytes(content)
        stage.replace(path)


def publish_photo(dest, source, expected, *, square=False):
    """A run index can change while another tab is still viewing its old manifest."""
    image = source.read_bytes()
    if hashlib.sha256(image).hexdigest() != expected:
        raise ValueError(f'Stale camera image {source}')
    if square:
        # The projected C010 outlines use the centre square, like offset_film.
        image = subprocess.check_output(['ffmpeg','-v','error','-i','pipe:0','-vf',
            'crop=ih:ih','-frames:v','1','-q:v','2','-c:v','mjpeg','-f','image2pipe','pipe:1'], input=image)
        if not image:
            raise ValueError(f'Empty crop for {source}')
    name = hashlib.sha256(image).hexdigest()+'.jpg' if square else expected+'.jpg'
    out = dest/name
    if not out.is_file() or out.read_bytes() != image:
        atomic_write(out, image)
    return name


def publish_review(dest, data):
    manifest = json.dumps(data, allow_nan=False).encode()
    # Upgrade the reader first. It also understands the previous indexed files.
    atomic_write(dest/'index.html', (HERE/'offset_trials.html').read_bytes())
    atomic_write(dest/'results.json', manifest)


def reference_frames(path, digest, dest, cam, times):
    """Use the original film half with its 20 ms lead-in, before re-encoding."""
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f'Stale paired film {cam}')
    select = '+'.join(f'eq(n\\,{n+20})' for n in times)
    # Never let an earlier run's JPEG fill a hole left by a truncated decode.
    with TemporaryDirectory(dir=dest) as tmp:
        subprocess.run(['ffmpeg','-v','error','-i',str(path),'-vf',
                        'select='+select+',crop=iw/2:ih:0:0','-fps_mode','passthrough','-q:v','2',
                        '-start_number','0',str(Path(tmp)/'%d.jpg')],check=True)
        frames = [Path(tmp)/f'{i}.jpg' for i in range(len(times))]
        if not all(f.is_file() and f.stat().st_size for f in frames):
            raise ValueError(f'Incomplete reference frames for {cam}')
        for i, frame in enumerate(frames):
            frame.replace(dest/f'real-{cam}-{i}.jpg')


def matched_movie(study,expected):
    for name in ('rim','brace','road'):
        folder = study/name
        match = folder/'match.json'
        if (folder/'index.html').is_file() and match.is_file() and read(match)==expected:
            return name
    return None


def render_settings(trial):
    """Legacy trials stored a bool, or nothing at all. Unknown never means off."""
    flags = parse_qs(trial['query'], keep_blank_values=True)
    sheets = flags.get('sheetFracture')
    if sheets not in (None, ['0'], ['1']) or {'rimTear','hoodRim'}.intersection(flags):
        raise ValueError('Ambiguous trial render controls')
    rim = trial.get('rimTear')
    if 'rimTear' in trial and (type(rim) is not bool or (rim and sheets != ['1'])):
        raise ValueError('Invalid rimTear or missing sheetFracture')
    legacy = 'renderQuery' not in trial
    # Older recordings predate the optional hood path. Unlike the legacy
    # bumper flag, the hood path can only be enabled by an explicit record.
    hood = trial.get('hoodRim', False)
    suffix = ''
    if 'hoodRim' in trial:
        if legacy or type(hood) is not bool or (hood and sheets != ['1']):
            raise ValueError('Invalid hoodRim or missing render controls')
        suffix = '&hoodRim=' + str(int(hood))
    if not legacy and (rim is None or sheets is None or
                       trial['renderQuery'] != trial['query'] + '&rimTear=' + str(int(rim)) + suffix):
        raise ValueError('Inconsistent trial render query')
    return dict(sheetFracture=None if sheets is None else sheets == ['1'], rimTear=rim,
                hoodRim=hood, legacy=legacy)


def check_render(settings, diagnostic):
    pairs = {(s['sheetFracture'], s['rimTear'], s.get('hoodRim',False)) for s in settings}
    mismatch = len(pairs) != 1 or any(None in p for p in pairs)
    if mismatch and not diagnostic:
        raise ValueError('Different or unknown sheetFracture / rimTear / hoodRim settings. Use --diagnostic-render only for diagnosis')
    return mismatch


def verify(folder):
    trial = read(folder/'film/trial.json')
    b = read(folder/'film/budget.json')
    if not b.get('trial') or trial.get('clock') != 'opposed-5Ns' or b['kickStep'] != trial['zero']:
        raise ValueError('Trial must use the opposed impulse clock')
    raw = (folder/'offset.nodes.json').read_bytes()
    if (any(trial[key] != b[key] for key in ['rigDigest', 'nodesHash', 'zero']) or
            hashlib.sha256(raw).hexdigest() != b['nodesHash']):
        raise ValueError('Stale recording')
    if trial['query'] != json.loads(raw)['query'] + '&record=1&clean=1&survey=1':
        raise ValueError('Stale trial launch')
    render_settings(trial)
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


def marker(rgb, seed, locate):
    """Fit the rendered disk independently in each image. The matched
    full film supplies only a search neighbourhood and camera scale."""
    import numpy as np
    if not seed:
        return None
    gray = np.frombuffer(rgb, dtype=np.uint8).reshape(768,1152,3) @ [.299,.587,.114]
    best = None
    for radius in (0,1,2,3):
        for dy in range(-radius,radius+1):
            for dx in range(-radius,radius+1):
                if max(abs(dx),abs(dy)) != radius:
                    continue
                hit = locate(gray, (seed['x']+12*dx,seed['y']+12*dy),seed['angle'],-1)
                if hit and (not best or hit[2] > best[2]):
                    best = hit
        if best and best[2]>=45:
            pt,angle,contrast = best
            return dict(x=round(float(pt[0]),2),y=round(float(pt[1]),2),
                        angle=angle,contrast=contrast)
    return None


def section_disagreement(frame):
    """Screen for projection sensitivity independently of the film score.

    A horizontal slice can migrate from one piece to another. A missing
    permanent point pair means that test is unavailable after separation.
    """
    pct = frame['percent']
    live = pct.get('live')
    if live is None:
        return {}
    result = {}
    for name, value in [('paint', pct.get('visible')), ('points', (frame.get('fixed') or {}).get('pct'))]:
        if value is not None and abs(value-live) >= 20:
            result[name] = round(value-live, 2)
    return result


def review(samples, compare):
    """Apply the same manual-key uncertainty guard as the full-speed film."""
    flagged = tracks['measure'](samples, compare, 170)
    for frame in samples:
        frame['review'] = frame['ms'] in flagged
        frame['sectionReview'] = section_disagreement(frame)


def occupied(sample):
    """Union of surviving face intervals at the hood row. Projection only."""
    view = sample['views']['009']
    y = (view['tape'][0][1] + view['nodes'][0][1]) / 2
    intervals = []
    for face in sample['triangles']:
        if len(set(face)) != 3 or len(face) != 3 or not all(
                type(j) is int and 0 <= j < len(view['nodes']) for j in face):
            raise ValueError('Invalid hood triangle')
        bounds = tracks['span']([view['nodes'][j] for j in face], y)
        if bounds and bounds[1] > bounds[0]:
            intervals.append(bounds)
    merged = []
    for left, right in sorted(intervals):
        # Opposite traversal of a shared edge can differ by an ulp.
        if merged and left <= merged[-1][1] + 1e-12:
            merged[-1][1] = max(right, merged[-1][1])
        else:
            merged.append([left, right])
    return [[[left,y],[right,y]] for left,right in merged]


def score(folder, shots, compare, marks, shift, photos=None):
    locate = runpy.run_path(str(HERE/'offset_motion.py'))['locate']
    trace_points = runpy.run_path(str(HERE/'offset_hood.py'))['image_trace']
    result = []
    for k, role in enumerate(ROLES):
        trace = read(HERE/f'7371-{role}.json')
        samples = []
        for shot, fixed in zip(shots,trace_points(shots,k),strict=True):
            ms = shot['ms']
            sample = shot['tracks'][k]
            refs = {cam: tracks['reference'](trace[cam], ms) for cam in CAMS}
            image = folder/photos[len(samples)]['009'] if photos else folder/'film'/f'009-{ms}.jpg'
            rgb = subprocess.check_output(['ffmpeg','-v','error','-i',str(image),
                '-vf','scale=1152:768','-pix_fmt','rgb24','-f','rawvideo','pipe:1'])
            lines = tracks['sections'](sample, refs['009'], rgb, k)
            # A shorter nose reaches the target later. The old track is
            # only a search seed. Never copy its position into the result.
            seeds = marks['sim']['cars'][k]
            seed = seeds[max(0,min(len(seeds)-1,20+ms+shift))]
            disk = marker(rgb,seed,locate)
            if ms==0 and not disk:
                raise ValueError('Could not locate roof disk at impact')
            if disk:
                start = samples[0]['disk'] if samples else disk
                disk['m'] = round((disk['x']-start['x'])/marks['sim']['pxPerM'],4)
            samples.append(dict(ms=ms, section=lines, occupied=occupied(sample),
                                triangles=sample['triangles'], fixed=fixed, disk=disk, filmDisk=marks['real']['cars'][k][20+ms],
                                views={cam:dict(ref=refs[cam], nodes=sample['views'][cam]['nodes'],
                pivot=sample['views'][cam]['nodes'][0],outline=sample['views'][cam]['outline']) for cam in CAMS}))
        review(samples, compare)
        result.append(samples)
    return result


def cover_report(car):
    rear = car.get('rearCover')
    if not rear:
        return None
    t = car['series']['sinceKickMs']
    gaps = rear['gapChangeMm']
    if t != [(i-60)/2 for i in range(661)] or len(gaps)!=len(t) or gaps[60] != [0,0]:
        raise ValueError('Misaligned rear cover measurement')
    loads = rear['proofBoundN']
    sites = {k:v for k,v in car['sites'].items() if k.startswith('bumper_R_bolt_')}
    if not sites or set(loads)!=set(sites) or min(loads.values())<=0:
        raise ValueError('Rear cover ratings and connections disagree')
    return dict(low=min(loads.values()), high=max(loads.values()),
                peaks=[max(row) for row in zip(*gaps[60:],strict=True)],
                gaps=gaps[60::2], sites=len(sites))


def fasteners(car):
    """Collapse only parallel members of the same physical attachment."""
    rows = []
    for site, values in car['sites'].items():
        first, release = values['first'], values['released']
        count, lost = values['links'], values['lost']
        if (not 0 <= lost <= count or count < 1 or
            (lost > 0) != (first is not None) or
            (count == lost) != (release is not None) or
            any(t is not None and (t*2 != round(t*2) or not -30 <= t <= 300)
                for t in (first,release)) or
            (release is not None and release < first)):
            raise ValueError('Check physical attachment timing for '+site)
        rows.append(dict(site=site,first=first,release=release))
        if site in car.get('coverCarriers', {}):
            rows[-1]['carrier'] = car['coverCarriers'][site]
    return rows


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
            def state(prefix):
                matches = [v for n,v in c['sites'].items() if n.startswith(prefix)]
                if not matches:
                    return None
                return dict(total=len(matches), released=len(released(prefix)),
                            started=sum(v.get('first', v['released']) is not None and
                                        v.get('first', v['released']) <= t for v in matches))
            def lost(prefix):
                # Count endpoint pairs, including braces that follow another
                # link. A fracture line can take out several in a single step.
                return sum(a.startswith(prefix) and z.startswith(prefix) and when <= t
                           for a,z,when in c['breaks'])
            path = c.get('frontPath')
            profile = None if path is None else dict(names=path['names'], rest=path['rest'],
                points=path['points'][j], gauge=path['gauge'][j], fitRms=path['fitRms'][j],
                restGauge=path['restGauge'])
            impulses = {part:{stage:xyz[j] for stage,xyz in terms.items()}
                        for part,terms in (c.get('impulses') or {}).items()}
            wing = c.get('wingTrack')
            marker = None if not wing else dict(points=wing['points'][j], change=wing['changeMm'][j],
                start=wing['startMm'], names=wing['names'], release=wing['release'])
            cars.append(dict(wing=marker, impulses=impulses, profile=profile, bar=round(c['series']['barMm'][j]), vz=round(c['series']['vz'][j],2),
                clips=released('bumper_F_'), hood=released('hood_'),
                bolts=released('headlamp_l_bolt_'), seams=released('headlamp_l_bond_'),
                lampBolts=sum(n.startswith('headlamp_l_bolt_') for n in c['sites']),
                lampSeams=sum(n.startswith('headlamp_l_bond_') for n in c['sites']),
                mounts={label:state(prefix) for label,prefix in (
                    ('cover','bumper_F_'), ('bar','bumper_beam_F_'), ('latch','hood_latch'),
                    ('hinges','hood_hinge_'), ('fender','fender_L_'), ('lamp','headlamp_l_bolt_'),
                    ('ties','headlamp_l_bond_'))},
                strips=lost('bpf'), hoodLinks=lost('hd')))
        result.append(dict(cars=cars,**summed))
    return result


def paired_poses(short, long):
    # The full drive also records optical lamp state on A. Compare every
    # physical state and driver input, independent of that extra readout.
    def physical(row):
        return [{k:v for k,v in c.items() if k!='lamps'} for c in row['cars']]
    if not short or len(short)>len(long) or any(
            a['t'] != b['t'] or len(a['cars']) != 2 or physical(a) != physical(b)
            for a,b in zip(short,long)):
        raise ValueError('Withdrawal changed crash poses')


def inspect_after(dest, short, folder):
    """Only use the isolated follow-up if both cars match through the zoomed trial."""
    evidence = read(folder/'inspect/after.json')
    raw = (folder/'offset.nodes.json').read_bytes()
    trace = json.loads(raw)
    drive = read(folder/'drive.json')
    trial = read(short/'offset.nodes.json')
    if (evidence['nodesHash'] != hashlib.sha256(raw).hexdigest()
            or not evidence['isolated'] or evidence['t'] != trace['data'][-1]['t'] or abs(evidence['t']-5.5)>.001
            or drive['samples'] != len(trace['data'])
            or trace['rigDigest'] != trial['rigDigest'] or drive['rigDigest'] != trace['rigDigest']):
        raise ValueError('Stale withdrawal or inspection')
    paired_poses(trial['data'],trace['data'])
    measurements = read(short/'film/budget.json')
    if measurements['nodesHash'] != hashlib.sha256((short/'offset.nodes.json').read_bytes()).hexdigest():
        raise ValueError('Missing matching bar trace')
    loads = runpy.run_path(str(HERE/'offset_loads.py'))
    groups = measurements['indices']
    reference = loads['snapshot'](trace['data'][0]['cars'][0])[0]
    bars = []
    for k,c in enumerate(measurements['cars']):
        poses = loads['np'].stack([loads['snapshot'](row['cars'][k])[0] for row in trace['data']])
        values = loads['setback'](reference,poses,groups['cabin'],groups['bar']).max(axis=1)
        if abs(values[len(trial['data'])-1]-max(c['finalBarMm'])) > .01:
            raise ValueError('Reinforcement registration disagrees at end of trial')
        bars.append(dict(peak=round(max(c['series']['barMm'])),final=round(float(values[-1]))))
    images = {view['image']:view['hash'] for view in evidence['views']}
    photos = {}
    for role in ROLES:
        for angle in ('front','left','right','side'):
            name = f'{role}-{angle}.jpg'
            src = folder/'inspect'/name
            photos[name] = publish_photo(dest, src, images[name])
    return dict(photos=photos,power=drive['powered_pass'],clear=drive['crossings_pass'], bars=bars,
                start=drive['gap_before_power_m'],end=drive['gap_after_power_m'],
                t=evidence['t'])


def cabin_motion(b):
    """Use one common time base and distinguish mounted sensors from all-mass motion."""
    keys = ('mountedM','cabinM','massM','sillM')
    series = [c['series'] for c in b['cars']]
    if not any(k in s for s in series for k in keys):
        return None
    has_foot = any('hingeFootM' in s for s in series)
    compact = b.get('assembly') == 'subcompact'
    anchors = b.get('groups', {})
    if has_foot != ('hingeFoot' in anchors) or (has_foot and compact):
        raise ValueError('Inconsistent hinge pillar track')
    if has_foot:
        keys += ('hingeFootM',)
        if (len(anchors.get('sill', [])) != 2 or len(anchors['hingeFoot']) != 2
                or len(set(anchors['sill'] + anchors['hingeFoot'])) != 4):
            raise ValueError('Need separate sill and hinge stations')
    elif not compact and 'sill' in anchors:
        raise ValueError('Missing paired hinge pillar track')
    expected = list(range(-20,301))
    if len(series)!=2 or any(s['sinceKickMs'][20::2]!=expected for s in series):
        raise ValueError('Misaligned motion samples')
    for s in series:
        if any(k not in s or len(s[k])!=661 or s[k][60]!=0 for k in keys):
            raise ValueError('Incomplete or shifted motion track')
    # Old midsize exports called the lower hinge pillar a sill. Keep the
    # measurement available without ever putting it on the actual sill line.
    tracks = [{k:s[k][20::2] for k in keys} for s in series]
    if not compact and not has_foot:
        for car in tracks:
            car['hingeFootM'] = car.pop('sillM')
    return tracks


def comparison_query(query, assembly):
    """Undo only the explicit non-rupturing hood survey for launch matching."""
    flags = query.split('&')
    if assembly == 'subcompact':
        # New fitted rigs can carry real sheet failure. Never relabel a
        # disabled or ambiguous launch as a fracturing trial.
        settings = [f for f in flags if f.partition('=')[0] in ('sheetFracture','intactSurvey')]
        if settings == ['sheetFracture=1']:
            return query
        if (settings != ['sheetFracture=0','intactSurvey=1']
                or 'sheetFracture=0&intactSurvey=1' not in query):
            raise ValueError('Identify the intact fitted control explicitly')
        return query.replace('sheetFracture=0&intactSurvey=1','sheetFracture=1')
    if any(f.startswith('intactSurvey=') for f in flags):
        raise ValueError('Unexpected intact survey on midsize run')
    return query


def placement(query, allowed):
    """An explicit lateral control may vary only the named X coordinate."""
    import re
    flags = query.split('&')
    values = [f[6:] for f in flags if f.startswith('pairX=')]
    if not values:
        return query, None
    if not allowed or len(values)!=1 or not re.fullmatch(r'[+-]?\d+(?:\.\d+)?', values[0]):
        raise ValueError('Expected one explicitly permitted lateral control')
    flags.remove('pairX='+values[0])
    return '&'.join(flags), float(values[0])


def height_control(query, allowed, cars):
    flags = query.split('&')
    values = [f for f in flags if f.startswith('rideHeight=')]
    if not values:
        return query, False
    if not allowed or values != ['rideHeight=tyres']:
        raise ValueError('Expected one explicitly permitted rolling launch')
    if len(cars) != 2 or any(len(c.get('spawnRims', {})) != 4 or
            any(not (r['firstTreadMm'] >= 0) for r in c['spawnRims'].values()) for c in cars):
        raise ValueError('Unverified rolling launch')
    flags.remove(values[0])
    return '&'.join(flags), True


def pull_reports(paths):
    """A fixture result belongs to an export, independent of speed and overlap."""
    cases = runpy.run_path(str(HERE.parents[1]/'pull_check.py'))['cases']
    required = [(name, stroke, expected) for name, group in cases(True, True, True)
                for stroke, expected in group]
    reports = {}
    solver = None
    for path in paths:
        doc = read(path)
        if doc.get('complete') is not True:
            raise ValueError('Incomplete pull run')
        rig = doc['rigDigest']
        if rig in reports or (solver is not None and solver != doc['binaryHash']):
            raise ValueError('Duplicate rig or different pull solver')
        solver = doc['binaryHash']
        checks = doc['checks']
        if [(c['node'], c['stroke'], c['expected']) for c in checks] != required:
            raise ValueError('Missing or reordered pull checks')
        reports[rig] = dict(total=len(checks), failed=[c for c in checks if c['error']],
                            progressive=doc['progressive'], binaryHash=solver)
    return reports


def build(study, dest, runs, withdrawal=None, instruments=None, stations=None, lateral=False, rolling=False, pulls=(),
          diagnostic_render=False):
    if len(runs) < 2 or len(set(label for label, _ in runs)) != len(runs):
        raise ValueError('Need a baseline and distinctly labelled trials')
    verified = [verify(folder) for _, folder in runs]
    settings = [render_settings(trial) for trial, _ in verified]
    mismatch = check_render(settings, diagnostic_render)
    dest.mkdir(parents=True, exist_ok=True)
    marks = read(study/'fast/motion.json')
    film = read(study/'fast/film.json')
    if (marks['movie'] != film['movies']['009']['hash'] or marks['zero'] != film['zero']
            or marks['nodesHash'] != film['nodesHash']):
        raise ValueError('Mismatched roof calibration')
    data = dict(renderMismatch=mismatch,
                grille=all((study/'grille'/name).is_file() for name in ('proof.json','index.html')),
                wheels=(study/'wheels.html').is_file())
    controls = pull_reports(pulls)
    loading = runpy.run_path(str(HERE/'offset_loading.py')) if stations else None
    for index, (label, folder) in enumerate(runs):
        trial, b = verified[index]
        times = [s['ms'] for s in trial['shots']]
        if index == 0:
            query = trial['query']
            if b['launchKmh'] != 115 or trial['cameras'] != film['cameras'] or b['rigDigest'] != film['rigDigest']:
                raise ValueError('Expected 115 km/h and the full review interval')
            data.update(times=times, cameras=trial['cameras'], runs=[])
            for cam in CAMS:
                reference_frames(study/'fast'/f'film-{cam}.mp4', film['movies'][cam]['hash'],
                                 dest, cam, times)
        compact = b.get('assembly') == 'subcompact'
        launch, x = placement(trial['query'], lateral and index>0)
        launch, tyres = height_control(launch, rolling and index>0, b['cars'])
        if comparison_query(launch,b.get('assembly')) != query or trial['cameras'] != data['cameras'] or times != data['times']:
            raise ValueError('Mismatched launch, cameras or sampling')
        photos = [{cam: publish_photo(dest, folder/'film'/f"{cam}-{shot['ms']}.jpg",
                                      shot['views'][cam], square=cam=='010') for cam in CAMS}
                  for shot in trial['shots']]
        data['runs'].append(dict(label=label, photos=photos, render=settings[index], compact=compact, targetX=x, rolling=tyres,
            rims=[dict(spawn=min(v['firstTreadMm'] for v in car['spawnRims'].values()),
                       low=min(v['minimumMm'] for v in car['rims'].values()))
                  if car.get('spawnRims') and car.get('rims') else None for car in b['cars']],
            rig=b['rigDigest'], pulls=controls.get(b['rigDigest']), approach=round(b['approachKmh'],2),
            pivots=[c.get('pivots',{}).get('l') for c in b['cars']],
            hoodRim=[c.get('hoodRim') for c in b['cars']],
            farPivots=[c.get('pivots',{}).get('r') for c in b['cars']],
            rear=[cover_report(c) for c in b['cars']], fasteners=[fasteners(c) for c in b['cars']],
            motion=cabin_motion(b), kg=round(b['kg'],1), overlap=round(100*b['coverOverlap'],1), stats=stats(b,times),
            tracks=score(dest, trial['shots'], True, marks, round((trial['zero']-film['zero'])/2), photos)))
        if loading and all(c.get('launchLoads') and 'aftLever' in c['series'] for c in b['cars']):
            data['runs'][-1]['loading'] = loading['check'](b, stations[1])
    if controls.keys() - {run['rig'] for run in data['runs']}:
        raise ValueError('Unmatched pull export')
    if instruments:
        pulse = runpy.run_path(str(HERE/'offset_instruments.py'))['build'](instruments)
        if (pulse['test']!=7371 or pulse['ms']!=list(range(-20,301)) or
                len(pulse['cars'])!=2 or not data['runs'][-1]['motion']):
            raise ValueError('Need 7371 sensors and matching candidate motion')
        data['pulse'] = pulse
        (dest/'instruments.json').write_text(json.dumps(pulse,allow_nan=False))
    if stations and not withdrawal:
        raise ValueError('Stations require the full withdrawal run')
    if withdrawal:
        data['after'] = inspect_after(dest,runs[-1][1],withdrawal)
        expected = dict(nodesHash=read(withdrawal/'inspect/after.json')['nodesHash'],
                        zero=trial['zero'], rigDigest=b['rigDigest'], clock=trial['clock'])
        data['replay'] = matched_movie(study,expected)
        if stations:
            result = runpy.run_path(str(HERE/'offset_stations.py'))['build'](withdrawal,*stations)
            data['after']['stations'] = result
            (dest/'stations.json').write_text(json.dumps(result,allow_nan=False,indent=2))
        audit = read(study/'damage/audit.json')
        data['after']['original'] = [round(max(c['finalBarMm'])) for c in audit['fast']['cars']]
        data['after']['measured'] = [t['maximumCrushDistance'] for t in audit['tests']]
    publish_review(dest, data)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('study', type=Path)
    ap.add_argument('dest', type=Path)
    ap.add_argument('--instruments', type=Path, help='Directory of original 7371 UDS and metadata files')
    ap.add_argument('--withdrawal', type=Path, help='Full inspected run for the last trial')
    ap.add_argument('--rolling', action='store_true', help='Allow verified rolling starts as labelled controls')
    ap.add_argument('--diagnostic-render', action='store_true', help='Label and allow unknown or different fracture drawing settings')
    ap.add_argument('--lateral', action='store_true', help='Allow and label changed target X controls')
    ap.add_argument('--stations', nargs=2, type=Path, metavar=('RIG','API'),
                    help='Compare physical points to the two 7371 vehicle-detail-info files')
    ap.add_argument('--pulls', action='append', type=Path, default=[], help='Repeat per export with pull_check.py --paired pulls.json')
    ap.add_argument('runs', nargs='+', help='label=directory with baseline first')
    args = ap.parse_args()
    build(args.study, args.dest, [(k,Path(v)) for k,v in (r.split('=',1) for r in args.runs)],
          args.withdrawal,args.instruments,args.stations,args.lateral,args.rolling,args.pulls,args.diagnostic_render)
