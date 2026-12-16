"""Check the original offset film against both cars' recorded 2 kHz states."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import runpy
from urllib.parse import parse_qs

import numpy as np


roof = runpy.run_path(str(Path(__file__).with_name("offset_roof.py")))


def onset(v, mass):
    """First opposed longitudinal kick over 5 Ns in both cars (diagnostic only)."""
    kick = np.diff(v, axis=0) * mass
    candidates = np.flatnonzero((kick[:, 0] < -5) & (kick[:, 1] > 5))
    if not candidates.size or candidates[0] < 2:
        raise ValueError("Need an approach and a paired momentum change")
    return int(candidates[0]+1)


def cabin_fit(reference, xyz, cabin):
    """Co-rotating coordinates, removing the best rigid motion of the cabin."""
    base = reference[cabin].mean(0)
    centre = xyz[:, cabin].mean(1, keepdims=True)
    u, _, vt = np.linalg.svd((xyz[:, cabin]-centre).transpose(0, 2, 1) @ (reference[cabin]-base))
    u[:, :, -1] *= np.sign(np.linalg.det(u @ vt))[:, None]
    return centre, u @ vt, base


def register(reference, xyz, cabin, indices):
    centre, rotation, base = cabin_fit(reference, xyz, cabin)
    return (xyz[:, indices]-centre) @ rotation + base


def motion(reference, mass, xyz, cabin, zero):
    """Compare a cabin-mounted point at the initial CG with the moving CG.
    For the target the fit rotates the initial striker coordinate frame
    into the actual target orientation. Include all detached mass in CG.
    """
    centre, inverse, base = cabin_fit(reference, xyz, cabin)
    point = np.average(reference, weights=mass, axis=0)
    mounted = centre[:,0] + (inverse @ (point-base))
    cg = np.average(xyz, axis=1, weights=mass)
    def travel(points):
        return points[:,2] - points[zero,2]
    # Local +Z faces forward on the reference striker. The fit carries
    # its aft and up unit vectors into both cars' changing orientations.
    return dict(mountedM=travel(mounted), massM=travel(cg), cabinM=travel(centre[:,0]),
                aftLever=-travel(inverse[:,:,2]), upLever=travel(inverse[:,:,1]))


def setback(reference, xyz, cabin, bar):
    """Rearward travel in each car's initial forward axis after cabin registration."""
    return 1000*(reference[bar, 2] - register(reference, xyz, cabin, bar)[:, :, 2])


def rear_cover(reference, xyz, cabin, ids, part, zero):
    """Compare both wheel-arch tips and the middle of the rear cover in cabin axes.

    The local shift includes body flex. A large shift does not prove release.
    Check the independent break events and each site's projected proof bound.
    """
    tips = ['bpr1l','bpr1r','bprs5c']
    own = {row[0] for row in part['nodes'][1:]}
    if not own.issuperset(tips):
        raise ValueError('Review rear cover tip selection for this export')
    points = register(reference, xyz, cabin, [ids.index(t) for t in tips])
    shift = np.linalg.norm(points - points[zero],axis=2)*1000
    # Simultaneous local spacing removes most of the motion from body flex.
    # These are nearby body points, not a measurement of the painted seam.
    body = ['b17l','b17r']
    gap = np.linalg.norm(xyz[:,[ids.index(n) for n in tips[:2]]] -
                         xyz[:,[ids.index(n) for n in body]],axis=2)*1000
    fans = {}
    for a,b,spec in part['beams'][1:]:
        if spec['beamType'] != '|NORMAL' or (a in own) == (b in own):
            continue
        site = spec.get('breakGroup')
        vec = reference[ids.index(a)]-reference[ids.index(b)]
        norm = np.linalg.norm(vec)
        rating = float(spec['beamDeform'])
        if not (isinstance(site,str) and site and norm>0 and np.isfinite(rating) and rating>0):
            raise ValueError('Missing rear attachment group, direction or proof load')
        fans.setdefault(site,[]).append((vec/norm,rating))
    if not fans:
        raise ValueError('No rear cover attachment sites')
    bounds = {}
    for site, fan in fans.items():
        directions, ratings = zip(*fan)
        # Same directional upper bound as the authoring allocator. This
        # is a design limit, never the force reached during the impact.
        bounds[site] = round(float(np.linalg.norm(directions,ord=2)*np.linalg.norm(ratings)))
    return dict(points=tips,travelMm=shift.round(2).tolist(), proofBoundN=bounds,
                body=body, startMm=gap[zero].round(2).tolist(),
                gapChangeMm=(gap-gap[zero]).round(2).tolist())


def cover_clips(reference, xyz, cabin, ids, cover, sites, broken, dt):
    """From kick to the last intact 2 kHz sample. No post-release motion.

    The group may fail through a sibling. These are geometric measurements,
    not individual yield, plastic rest change or load at failure.
    """
    out = {}
    _, rotation, _ = cabin_fit(reference, xyz, cabin)
    for site, edges in sites.items():
        if not site.startswith('bumper_F_bolt_'):
            continue
        for edge in edges:
            a, b = edge
            if (ids[a] in cover) == (ids[b] in cover):
                raise ValueError('Expected a direct cover attachment')
            if ids[b] in cover:
                a, b = b, a
            key = f'{ids[a]}-{ids[b]}'
            baseline = reference[a] - reference[b]
            length = np.linalg.norm(baseline)
            if key in out or not length > 0:
                raise ValueError(f'Ambiguous clip {key}')
            axis = baseline / length
            release = broken.get(edge)
            live = (dt >= 0) & (dt < (np.inf if release is None else release))
            row = dict(site=site, releaseMs=release, samples=int(live.sum()),
                       spawnAxis=axis.round(5).tolist(), restMm=round(1000*length, 2))
            out[key] = row
            if not live.any():
                continue
            spans = xyz[live, a] - xyz[live, b]
            local = np.einsum('ki,kij->kj', spans, rotation[live])
            lengths = np.linalg.norm(local, axis=1)
            if not (lengths > 0).all():
                raise ValueError(f'Collapsed clip axis {key}')
            swing = np.rad2deg(np.arccos(np.clip(local @ axis / lengths, -1., 1.)))
            delta = 1000 * (lengths - length)
            row.update(maxSwingDeg=round(float(swing.max()), 2),
                       maxAbsRelativeXyzMm=(1000*np.abs(local-baseline).max(0)).round(2).tolist(),
                       extensionMm=[round(float(v), 2) for v in (delta.min(), delta.max())])
    return out


def front_path(reference, xyz, cabin, ids):
    """Coordinates in mm relative to the initial latch, independent of global yaw and pitch."""
    names = "hd3c hd8c hd1c hd0l hd4l hd5l b7c b11l b22l b10l bpbeam_f0l".split()
    indices = [ids.index(n) for n in names]
    at = reference[ids.index("hd1c")]
    local = register(reference, xyz, cabin, indices + cabin)
    residual = np.linalg.norm(local[:, len(indices):]-reference[cabin], axis=-1)
    pts = local[:, :len(indices)]
    span = lambda a: np.linalg.norm(a[..., names.index("hd1c"), :]-a[..., names.index("b7c"), :], axis=-1)
    rest = reference[indices]
    mm = lambda a: np.rint(1000*a).astype(int).tolist()
    return dict(names=names, rest=mm(rest-at), points=mm(pts-at),
                fitRms=mm(np.sqrt(np.mean(residual**2, axis=1))),
                gauge=mm(span(pts)), restGauge=mm(span(rest)))


def contact_regions(parts, *, compact=False):
    """Disjoint, complete partition in the loaded slot/node order."""
    regions = {}
    i = 0
    for part, spec in parts.items():
        for name, *_ in spec['nodes'][1:]:
            region = part
            if part == 'hood' and not compact:
                region = {'hd1c':'latch','hd5l':'shoulder'}.get(name,'hood')
            regions.setdefault(region, []).append(i)
            i += 1
    return regions


def regional_impulses(ordinary, continuous, regions, base):
    """Separate contact stages, in world axes. Opposing impulses can cancel."""
    if (ordinary.shape != continuous.shape or ordinary.shape[-1] != 3
            or sorted(i for region in regions.values() for i in region) != list(range(ordinary.shape[1]))):
        raise ValueError('Incomplete or overlapping impulse regions')
    pair = ordinary.cumsum(0)
    pair -= pair[base].copy()
    # The continuous ledger is already accumulated from the same base.
    return {key: dict(pair=np.round(pair[:,g].sum(1), 4).tolist(),
                      continuous=np.round(continuous[:,g].sum(1), 4).tolist())
            for key,g in regions.items() if key in (
                'latch','shoulder','hood','bumper_F','bumper_beam_F','headlamp_l',
                'engine','fender_L','body','lump_subframe')}


def pair_work(cars, v, *, by_node=False):
    """Ordinary inter-car forces are queued one substep before integration."""
    work = np.zeros(v.shape[:2])
    impulse = np.zeros_like(v, dtype=float)
    for i, row in enumerate(cars[:-1]):
        for k, c in enumerate(row):
            seen = set()
            for n, dp in c["budget"]["nextPairNs"]:
                if n in seen or not 0 <= n < v.shape[2] or len(dp) != 3 or not np.isfinite(dp).all():
                    raise ValueError("Bad ordinary contact contribution")
                seen.add(n)
                impulse[i+1,k,n] = dp
                work[i+1,k] += .5*np.dot(dp, v[i,k,n]+v[i+1,k,n])
    return work, impulse if by_node else impulse.sum(2)


def snapshot(c):
    n = np.array(c["n"])
    nodes = n[:-4].reshape(-1, 12)
    return nodes[:, :3]+n[-4:-1], nodes[:, 3]


# Rest positions in metres from the front axle. The reduction can reuse a
# body node name at a different location. The former midsize sillM gauge
# was the lower hinge pillar. Keep its own track for historical comparisons.
MIDSIZE_LOWER = dict(sill=(.8135, .2538, -1.1228), hingeFoot=(.7969, .365, -.6026))


def position_pair(body, station, label):
    x, y, z = station
    pair = []
    for sign, side in [(1., 'l'), (-1., 'r')]:
        matches = [name for name, point in body.items()
                   if np.linalg.norm(np.subtract(point, (sign*x, y, z))) < .0002]
        if len(matches) != 1 or not matches[0].endswith(side):
            raise ValueError(f'Absent, ambiguous or reversed {label} body station on {side}')
        pair.append(matches[0])
    return pair


def lower_tracks(xyz, groups, zero):
    return {name + 'M': (xyz[:, pair, 2] - xyz[zero, pair, 2]).mean(1)
            for name, pair in groups.items() if name in MIDSIZE_LOWER}


# Exported rest positions in metres on the 2539 mm assembly. Both
# sides are mirrored. Match the cabin to roof panel/rail samples, the
# web to the front longitudinal and the sill to its forward sample.
# The same generated IDs on another assembly can mean different things.
COMPACT_ANCHORS = {
    'cabin': {'bs19': (.4326, 1.4063, -1.0844), 'bs16': (.5034, 1.4264, -1.4406),
              'bs6': (.4979, 1.4262, -1.9494), 'bs15': (.3761, 1.4296, -2.0691)},
    # b21 sits on different sections left and right. Use b39 at this station.
    'web': {'b11': (.463, .4909, .4289),
            'b39': (.4455, .4122, .2585), 'b20': (.4365, .4967, .1338), 'b17': (.4191, .4656, .0065)},
    'sill': {'b46': (.6742, .3251, -.774)},
}


def cover_carriers(parts, ids, sites):
    """Find ties declared on either panel. A site must have one actual carrier."""
    owners = {n[0]: name for name, part in parts.items() for n in part['nodes'][1:]}
    result = {}
    for site, edges in sites.items():
        carriers = set()
        for a, b in edges:
            if min(a, b) < 0 or max(a, b) >= len(ids):
                raise ValueError(f'Invalid endpoint for {site}')
            x, y = owners[ids[a]], owners[ids[b]]
            if x == y:
                raise ValueError(f'Internal link in attachment {site}')
            carriers.add(y if x == 'bumper_F' else x if y == 'bumper_F' else None)
        if len(carriers) > 1:
            raise ValueError(f'Mixed front cover carriers at {site}')
        if carriers and None not in carriers:
            result[site] = carriers.pop()
    return result


def wing_track(owners, sites, events, ids, cover, xyz, zero, camera):
    """C004 sees B's right side. Follow one cover tab through release.

    Pick its nearest physical receiver once, at first kick. Project both
    even behind other parts. The change in 3D distance includes flex.
    """
    names = [k for k, owner in owners.items() if owner == 'fender_R']
    if not names:
        return None
    links = [(a,b) if ids[a] in cover else (b,a) for k in names for a,b in sites[k]]
    if len(names) != 1 or len({a for a,b in links}) != 1:
        raise ValueError("Ambiguous right tab, review the tracked endpoints")
    def distance(pair):
        a, b = pair
        return np.linalg.norm(xyz[zero,a]-xyz[zero,b])
    a, b = min(links, key=distance)
    if ids[a] not in cover or ids[b] in cover or not distance((a,b)) > 0:
        raise ValueError("Expected distinct cover and fender grip endpoints")
    gap = np.linalg.norm(xyz[:,a]-xyz[:,b], axis=1)
    project = runpy.run_path(str(Path(__file__).with_name('offset_peel.py')))['project']
    uv, _ = project(xyz[:,[a,b]],camera)
    return dict(site=names[0], names=[ids[a],ids[b]], release=events[names[0]]['released'],
                startMm=round(float(gap[zero])*1000,1), points=uv.round(2).tolist(),
                changeMm=((gap-gap[zero])*1000).round(1).tolist())


def tracked_parts(parts, compact):
    """Include the paired fitted parts only when they have their own physics."""
    tracked = ['bumper_F', 'bumper_beam_F', 'hood']
    for pair in [('fender_L', 'fender_R'), ('headlamp_l', 'headlamp_r')]:
        active = [name for name in pair if name in parts and len(parts[name]['nodes']) > 1]
        if len(active) != 2 and (active or not compact):
            raise ValueError(f'Expected paired physical owners for {pair}')
        tracked.extend(active)
    if not compact:
        tracked.append('bumper_R')
    return tracked


def compact_groups(parts, cars, check_rest):
    """Only issue measurements on a verified compact rig in its actual slot order."""
    rest = {name: (x, z, -y) for part in parts.values() for name, x, y, z, *_ in part['nodes'][1:]}
    def names(part):
        return [row[0] for row in parts[part]['nodes'][1:]]
    for side in 'lr':
        hubs = [f'hub_{end}{side}_ai' for end in 'fr']
        if not all(h in rest for h in hubs) or not np.isclose(
                rest[hubs[0]][2]-rest[hubs[1]][2], 2.539, rtol=0, atol=.001):
            raise ValueError('Expected a 2539 mm subcompact wheelbase')
    groups = dict(cover=names('bumper_F'), bar=[n for n in names('bumper_beam_F') if 'rg' not in n])
    # Removing lamp samples from the frame renumbers unrelated roof
    # samples. Match unique mirrored coordinates before using either pose.
    body = {n: rest[n] for n in names('body')}
    for group, points in COMPACT_ANCHORS.items():
        groups[group] = [n for station in points.values()
                         for n in position_pair(body, station, f'subcompact {group} proxy')]
    for car in cars:
        check_rest(list(rest.values()), snapshot(car)[0])
    return groups


def signed_work(cars):
    """System work, not striker loss. Include work transferred to the target."""
    totals = {stage: sum(car['series'][key][-1] for car in cars)
              for stage, key in [('ordinary', 'pairWorkKj'), ('continuous', 'workKj'), ('total', 'contactKj')]}
    # Each stage, total and car series is independently rounded to 1e-5 kJ.
    if not np.isclose(totals['ordinary']+totals['continuous'], totals['total'], rtol=0, atol=.000031):
        raise ValueError('Signed pair work does not close')
    return {k: round(v, 5) for k,v in totals.items()}


def link_limits(links):
    # A force sentinel leaves the independent plastic stroke rule active.
    force = [spec['beamStrength'] != 'FLT_MAX' for spec in links]
    stroke = [spec.get('rubbleBreakAtExpansion') is True for spec in links]
    for spec, enabled in zip(links, stroke):
        if enabled:
            limit = spec.get('deformLimitExpansion')
            if type(limit) not in (int,float) or not np.isfinite(limit) or limit <= 0:
                raise ValueError('Missing or invalid sheet rupture strain')
    return dict(total=len(links), finite=sum(force), expansion=sum(stroke),
                breakable=sum(a or b for a,b in zip(force,stroke)))


def hood_rim(part, ids, xyz, dt, broken):
    """Single-face boundary of the physical hood, including unsupported segments."""
    from collections import Counter
    own = {n[0] for n in part['nodes'][1:]}
    edges = Counter()
    for a,b,c,*_ in part['triangles'][1:]:
        if not {a,b,c} <= own:
            continue
        for u,v in ((a,b),(b,c),(c,a)):
            edges[tuple(sorted((u,v)))] += 1
    beams = {tuple(sorted((a,b))) for a,b,s in part['beams'][1:] if s['beamType']=='|NORMAL'}
    rim = sorted(e for e,n in edges.items() if n==1)
    if not rim:
        return None
    # Keep the same material stations across reductions. Do not silently
    # substitute another nearby point when the sampling order changes.
    pair = ('hd5l','hds1l')
    by_name = {r[0]: r[1:4] for r in part['nodes'][1:]}
    # The fitted corner follows the finished outer skin. Require the
    # matching neighbour too, so mixed or resampled rigs stay unscored.
    outer = [.6294,-.6082,.7933]
    matched = 'hd2l' in by_name and np.allclose(by_name['hd2l'], [.733,-.47,.8294], atol=.0002, rtol=0)
    if 'hd2l' in by_name and np.allclose(by_name['hd2l'], [.733,-.4276,.8426], atol=.0002, rtol=0):
        outer = [.6294,-.5411,.8194]
        matched = True
    ref = [[.4133,-.7252,.7728],outer]
    shoulder = None
    if matched and pair in rim and np.allclose([by_name[k] for k in pair], ref, atol=.0002, rtol=0):
        a,b = (ids.index(k) for k in pair)
        lost = broken.get(tuple(sorted((a,b))))
        gap = np.linalg.norm(xyz[:,a]-xyz[:,b],axis=1)*1000
        # Separation remains measurable after fracture, but is no longer
        # extension of a continuous material edge.
        shoulder = dict(nodes=pair, supported=pair in beams, lostMs=lost,
                        chordMm=[round(float(v),1) for v in gap[dt>=0]])
    return dict(count=len(rim), unsupported=[e for e in rim if e not in beams], shoulder=shoulder)


def audit(rig, folder, trial=False, *, compact=False):
    raw = (folder/'offset.nodes.json').read_bytes()
    trace = json.loads(raw)
    film = json.loads((folder/'film'/('trial.json' if trial else 'film.json')).read_bytes())
    with gzip.open(folder/'film/loads.json.gz') as f:
        rec = json.load(f)
    prep = runpy.run_path(str(Path(__file__).with_name('prepare.py')))
    files = json.loads((rig/'files.json').read_bytes())
    if (prep["rig_digest"](rig, files) != trace['rigDigest'] or rec['rigDigest'] != trace['rigDigest']
            or rec['nodesHash'] != hashlib.sha256(raw).hexdigest()
            or rec['query'] != trace['query']+'&record=1&clean=1&survey=1'
            or any(rec[k] != film[k] for k in ('nodesHash', 'rigDigest', 'poses', 'query', 'zero'))):
        raise ValueError('Mismatched rig, pose or movie')
    doc = {k: v for path in files if path.endswith('.jbeam')
           for k, v in json.loads((rig/path).read_bytes()).items()}
    parts = {n.removeprefix('kit_midsize_'): doc[n] for _, n, *_ in doc['kit_midsize']['slots'][1:]}
    ids = [row[0] for part in parts.values() for row in part['nodes'][1:]]
    reference, mass = snapshot(trace['data'][0]['cars'][0])
    if (len(set(ids)) != len(ids) or len(ids) != len(mass) or
            not np.array_equal(mass, snapshot(trace['data'][0]['cars'][1])[1])):
        raise ValueError("Need identical paired masses")
    ms = (np.array([row['step'] for row in rec['frames']])-rec['zero'])/2
    if not np.array_equal(ms, np.arange(-30, 300.5, .5)):
        raise ValueError("Need continuous 300 ms survey")
    cars = [row['cars'] for row in rec['frames']]
    shape = len(ms), 2, len(ids), 3
    p = np.array([[c['after'] for c in row] for row in cars]).reshape(shape)
    v = np.array([[c['budget']['velocity'] for c in row] for row in cars]).reshape(shape)
    com = (v * mass[:, None]).sum(2)/mass.sum()
    j = onset(com[:, :, 2], mass.sum())
    dt = ms-ms[j]
    base = j-1
    cc = np.zeros_like(v)
    for i, row in enumerate(cars):
        for k, c in enumerate(row):
            for idx, dv in c['budget']['ccDv']:
                cc[i, k, idx] = mass[idx]*np.array(dv)
    impulse = np.array([[c['impulseNs'] for c in row] for row in cars])
    if not np.allclose(cc.sum(2), impulse, atol=1e-5):
        raise ValueError("Node impulse sum differs from contact ledger")
    cc = cc.cumsum(0)
    cc -= cc[base].copy()
    if compact:
        groups = compact_groups(parts, trace['data'][0]['cars'], prep['skin']['check_rest'])
    else:
        groups = dict(cover=[i for i in ids if i.startswith('bpf')],
                      bar=[i for i in ids if i.startswith('bpbeam_f') and 'rg' not in i],
                      web=[f'b{i}{s}' for i in (10, 50, 20, 22) for s in 'lr'],
                      cabin=roof['from_rows'](parts['body']['nodes'][1:]))
        body = {n: (x, z, -y) for n, x, y, z, *_ in parts['body']['nodes'][1:]}
        groups.update({key: position_pair(body, xyz, key) for key, xyz in MIDSIZE_LOWER.items()})
    group = {k: [ids.index(i) for i in ns] for k, ns in groups.items()}
    cover = p[base][:, group['cover'], 0]
    lo, hi = cover.min(1), cover.max(1)
    if not np.all(np.isfinite(p)) or not np.all(np.isfinite(v)):
        raise ValueError('Non-finite node data')
    # Confirm the first opposed kick is at the front cover in both cars.
    hot = np.abs(v[j, :, :, 2]-v[base, :, :, 2]).argmax(1)
    if not all(h in group['cover'] for h in hot):
        raise ValueError("First kick away from bumper. Inspect the timing manually")
    extended = ["nextPairNs" in c["budget"] for row in cars for c in row]
    if (compact or any(extended)) and not all(extended):
        raise ValueError("Partial material or ordinary pair trace")
    if all(extended):
        ordinary, pair_nodes = pair_work(cars, v, by_node=True)
        pair = pair_nodes.sum(2)
        regions = contact_regions(parts, compact=compact)
    position = ["positionJ" in c["budget"] for row in cars for c in row]
    if any(position) and (not all(position) or not all(extended)):
        raise ValueError("Incomplete displacement trace")
    result = dict(firstNodes=[ids[h] for h in hot], nodesHash=rec['nodesHash'], rigDigest=rec['rigDigest'], zero=rec['zero'],
                  kickStep=rec['frames'][j]['step'], kickMs=ms[j], groups=groups, indices=group,
                  launchKmh=float(parse_qs(trace['query'])['startKmh'][0]),
                  kg=mass.sum(), approachKmh=3.6*com[base, 0, 2],
                  coverOverlap=(hi.min()-lo.max())/(hi[0]-lo[0]), cars=[])
    wheel_check = runpy.run_path(str(Path(__file__).with_name('offset_rims.py')))
    loading = runpy.run_path(str(Path(__file__).with_name('offset_loading.py')))
    rims = list(wheel_check['rims'](parts,ids))
    if len(rims) != 4:
        raise ValueError('Missing axle geometry in paired trial')
    for k in (0, 1):
        # All original mass stays in the budget even after a part detaches.
        kinetic = .5*((v[:, k]**2).sum(2) @ mass)
        elastic = np.array([row[k]['budget']['elasticJ'] for row in cars])
        gravity = float(np.float32(9.807))*(p[:, k, :, 1] @ mass)
        work = np.cumsum([row[k]['workJ'] for row in cars])
        end = trace['data'][-1]['cars'][k]
        registered = setback(reference, np.concatenate((p[:, k], snapshot(end)[0][None])),
                             group['cabin'], group['bar'])
        # Leave one cabin landmark out at a time to check fit sensitivity.
        anchors = group['cabin']
        final = snapshot(end)[0][None]
        checks = [setback(reference, final, anchors[:i]+anchors[i+1:], group['bar']).max()
                  for i in range(len(anchors))]
        signals = {}
        for name, g in group.items():
            dv = np.average(v[:, k, g, 2], axis=1, weights=mass[g])
            signals[name] = (dv-dv[base]) * (1 if k else -1)
        def change(x):
            return (x-x[base])/1000
        def rounded(x):
            return np.round(x, 5).tolist()
        series = dict(clockMs=ms, sinceKickMs=dt, vz=com[:, k, 2], ccNs=cc[:, k, :, 2].sum(1),
                      cabinCcNs=cc[:, k, group['cabin'], 2].sum(1), workKj=change(work),
                      kineticKj=change(kinetic), elasticKj=change(elastic), gravityKj=change(gravity),
                      **lower_tracks(p[:, k], group, j),
                      barMm=registered[:-1].max(1), **signals,
                      **motion(reference, mass, p[:, k], anchors, j))
        if all(extended):
            # Absolute stored energy is measured BEFORE the material update.
            # Use post-update energy to close each interval at the same phase.
            rest, fracture = (np.array([row[k]["budget"][key] for row in cars])
                              for key in ("restReleaseJ", "breakReleaseJ"))
            post = elastic - rest - fracture
            contact = change(work + np.cumsum(ordinary[:, k]))
            release = change(np.cumsum(rest + fracture))
            energy = change(kinetic + gravity + post)
            dp = pair[:,k,2].cumsum()
            series.update(pairWorkKj=change(ordinary[:,k].cumsum()), pairNs=dp-dp[base],
                          restReleaseKj=change(rest.cumsum()), breakReleaseKj=change(fracture.cumsum()),
                          postElasticKj=change(post), totalChangeKj=energy,
                          contactKj=contact, residualKj=energy-contact+release)
            if all(position):
                offsets = np.array([row[k]['budget']['maxOffsetM'] for row in cars])
                displacement = change(np.cumsum([row[k]['budget']['positionJ'] for row in cars]))
                series.update(positionKj=displacement, maxOffsetMm=1000*offsets,
                              otherKj=energy-contact+release-displacement)
        def edge(a, b):
            return tuple(sorted((ids.index(a), ids.index(b))))
        sites = {}
        internal = {}
        for key in tracked_parts(parts, compact):
            own = {n[0] for n in parts[key]['nodes'][1:]}
            links = []
            for a, b, spec in parts[key]['beams'][1:]:
                if spec['beamType'] != '|NORMAL':
                    continue
                if a in own and b in own:
                    links.append(spec)
                elif isinstance(spec.get('breakGroup'), str) and spec['breakGroup']:
                    sites.setdefault(spec['breakGroup'], []).append(edge(a,b))
            internal[key] = link_limits(links)
        broken = {}
        for i, row in enumerate(cars):
            for a, b in row[k]['budget']['broken']:
                broken.setdefault(tuple(sorted((a,b))), dt[i])
        events = {}
        for site, edges in sites.items():
            times = [broken[e] for e in edges if e in broken]
            lengths = [np.linalg.norm(reference[a]-reference[b]) for a,b in edges]
            # Extension relative to the approach geometry. It includes elastic
            # and plastic travel and is not a force estimate.
            travel = []
            for a, b in edges:
                stop = np.searchsorted(dt, broken.get((a,b), np.inf))
                if stop <= base:
                    raise ValueError("Link already broken on approach")
                travel.append(np.linalg.norm(p[:stop, k, a]-p[:stop, k, b], axis=1))
            events[site] = dict(maxExtensionMm=round(1000*max(x.max()-x[base] for x in travel)),
                                links=len(edges), lost=len(times), first=min(times, default=None),
                                released=max(times) if len(times)==len(edges) else None,
                                maxSpanMm=round(1000*max(lengths)))
        # Endpoint lookup is ambiguous for coincident support and tensile
        # records. Cross-check each site with the independent group monitor.
        observed = {d['name']: d['broken'] for d in end['retention']['damaged']}
        if any(v['lost'] > observed.get(n, 0) for n,v in events.items()):
            raise ValueError('Ambiguous site break, inspect beam indices')
        clips = cover_clips(reference, p[:, k], anchors, ids,
                            {r[0] for r in parts['bumper_F']['nodes'][1:]}, sites, broken, dt)
        start = snapshot(trace['data'][0]['cars'][k])[0]
        result['cars'].append(dict(series={name: rounded(x) for name,x in series.items()},
                                   launchLoads=loading['launch'](start, mass, rims),
                                   spawnRims=wheel_check['launch'](start,
                                       rims, parse_qs(trace['query']).get('rideHeight') == ['tyres']),
                                   coverClips=clips, rims=wheel_check['survey'](p[:,k],ms,rims),
                                   impulses=regional_impulses(pair_nodes[:,k], cc[:,k], regions, base) if all(extended) else None,
                                   finalBarMm=rounded(registered[-1]),
                                   leaveOneOutMm=rounded(checks), finalS=trace['data'][-1]['t'],
                                   sites=events, internal=internal, retention=end['retention'],
                                   breaks=[[ids[a],ids[b],time] for (a,b),time in broken.items()]))
        if compact:
            result['cars'][-1]['coverCarriers'] = cover_carriers(parts, ids, sites)
            if k == 1 and trial and "bumper_beam_F" in result['cars'][-1]["coverCarriers"].values():
                car = result['cars'][-1]
                car['wingTrack'] = wing_track(car['coverCarriers'], sites, events, ids,
                    {r[0] for r in parts['bumper_F']['nodes'][1:]}, p[:,k], j, film['cameras']['004'])
        if not compact:
            if rec['frames'][j]['step']==rec['zero']:
                result['cars'][-1]['rearCover'] = rear_cover(reference,p[:,k],anchors,ids,parts['bumper_R'],j)
            result['cars'][-1]['hoodRim'] = hood_rim(parts['hood'], ids, p[:,k], dt, broken)
            pivots = runpy.run_path(str(Path(__file__).with_name('offset_pivots.py')))
            result['cars'][-1]['pivots'] = pivots['audit'](
                ids, sites, events, p[:, k], dt, reference, parts['hood']['beams'][1:])
            result['cars'][-1]['frontPath'] = front_path(reference, p[:, k], anchors, ids)
    result['proxies'] = dict(cabin='roof panel and rails',
                             sill=f"Forward sill pair ({', '.join(groups['sill'])}). "
                                  "Exact NHTSA sensor positions unknown.")
    if compact:
        result.update(assembly='subcompact', signedWorkKj=signed_work(result['cars']))
        result['proxies']['web'] = 'front longitudinal'
    else:
        result['proxies']['hingeFoot'] = f"Lower hinge pillars ({', '.join(groups['hingeFoot'])}), formerly sillM."
    return result


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('rig', type=Path)
    cli.add_argument('folder', type=Path)
    cli.add_argument('--trial', action='store_true', help='Sparse trial, endpoint is still moving')
    cli.add_argument('--compact', action='store_true', help='Use the independent 2539 mm subcompact assembly')
    cli.add_argument('--require-pivots', action='store_true', help='Reject absent or inverted midsize hinge witnesses')
    cli.add_argument('--require-rim', action='store_true', help='Require direct material paths around the midsize hood')
    args = cli.parse_args()
    data = audit(args.rig, args.folder, args.trial, compact=args.compact)
    data["trial"] = args.trial
    (args.folder/'film/budget.json').write_text(json.dumps(data, allow_nan=False))
    print({k:v for k,v in data.items() if k not in ('cars','groups')})

    if args.require_rim:
        for role, car in zip('AB',data['cars'], strict=True):
            rim = car.get('hoodRim')
            if not rim or not rim['shoulder'] or rim['unsupported']:
                raise SystemExit(f"{role}: missing shoulder or unsupported hood boundary {rim and rim['unsupported']}")
    if args.require_pivots:
        for role, car in zip('AB',data['cars'], strict=True):
            pivots = car.get('pivots', {})
            if set(pivots) != {'l','r'}:
                raise SystemExit(f'{role}: cannot verify both hood hinge receivers')
            for side, witness in pivots.items():
                if witness['count']:
                    raise SystemExit(f"{role} {side}: attached hood pivot crossed at {witness['firstMs']} ms")
