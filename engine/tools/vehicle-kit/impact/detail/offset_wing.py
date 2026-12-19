"""Isolate the two outer cover load paths on both sides in matched 7371 trials.

Each control omits links before launch. These are diagnostic exports only.
Recompute the C004 measurements from recordings, never cached screenshots.
"""
import argparse
from html import escape
import json
from pathlib import Path
import runpy

HERE = Path(__file__).parent
peel = runpy.run_path(str(HERE/'offset_peel.py'))
trials = peel['TRIALS']
LABELS = dict(base='All mounts', body='No arch bolts', lamp='No outer lamp ties', both='Both removed')


def expected_links(case):
    """Exact ordered endpoints, owner and group. A bolt site spans three links."""
    if case not in LABELS:
        raise ValueError('Unknown mount control')
    links = []
    for side, bolt in [('l',2),('r',3)]:
        if case in ('body','both'):
            for cover, receiver in [(3,12),(2,12),(2,13)]:
                links.append(('bumper_F', f'bpf{cover}{side}', f'b{receiver}{side}', f'bumper_F_bolt_{bolt}'))
        if case in ('lamp','both'):
            lamp = 'headlamp_'+side
            for node, cover, bond in [(0,'bpf3',3),(2,'bpfs4',5)]:
                links.append((lamp, f'{lamp}_{node}', cover+side, f'{lamp}_bond_{bond}'))
    return links


def verify_rig(base, candidate, case):
    """Require the whole exported vehicle to match after exactly the stated deletions."""
    links = expected_links(case)
    missing = set(links)
    files = trials['read'](base/'files.json')
    if files != trials['read'](candidate/'files.json'):
        raise ValueError('Different file list')
    for file in files:
        raw, actual = (p/file for p in (base,candidate))
        if not file.endswith('.jbeam'):
            if raw.read_bytes() != actual.read_bytes():
                raise ValueError('Changed asset '+file)
            continue
        model = trials['read'](raw)
        for owner, part in model.items():
            if 'beams' not in part:
                continue
            retained = part['beams'][:1]
            for a,b,spec in part['beams'][1:]:
                key = (owner.removeprefix('kit_midsize_'),a,b,spec.get('breakGroup'))
                if key in links:
                    if key not in missing or spec['beamType'] != '|NORMAL':
                        raise ValueError(f'Ambiguous original link {key}')
                    missing.remove(key)
                else:
                    retained.append([a,b,spec])
            part['beams'] = retained
        if json.dumps(model,sort_keys=True) != json.dumps(trials['read'](actual),sort_keys=True):
            raise ValueError('Unexpected change in '+file)
    if missing:
        raise ValueError(f'Missing original links {sorted(missing)}')
    return links


def matching(manifests):
    settings = [trials['render_settings'](m) for m in manifests]
    trials['check_render'](settings, False)
    if any(m['query'] != manifests[0]['query'] or m['cameras'] != manifests[0]['cameras'] for m in manifests):
        raise ValueError('Different launch or cameras')
    return settings


def pivot_flags(cars):
    flags = []
    for role,car in zip('AB',cars,strict=True):
        if set(car.get('pivots',{})) != {'l','r'}:
            raise ValueError('Missing hood pivot checks')
        for side,w in car['pivots'].items():
            if w['count']:
                flags.append(dict(role=role,side=side,firstMs=w['firstMs'],samples=w['count']))
    return flags


def safety_row(case, record):
    pull = record['pull']
    checks = 'Not measured' if pull is None else f"{len(pull['failed'])} / {pull['total']} failed"
    if pull and pull['failed']:
        checks = '<strong>'+checks+'</strong>'
    flags = [f"{f['role']} {'left' if f['side']=='l' else 'right'} +{f['firstMs']:g} ms"
             for f in record['pivotFlags']]
    return f"""<tr><th>{LABELS[case]}</th><td>{len(record['removed'])//2}</td><td>{checks}</td>
<td>{'<strong>'+', '.join(flags)+'</strong>' if flags else 'None'}</td>
<td>{record['contactKj']:+.1f} kJ</td><td>{record['rigDigest'][:10]}</td></tr>"""


def build(folder, dest, controls, pulls):
    paths = [controls[k] for k in LABELS]
    manifests = [trials['read'](run/'film/trial.json') for rig,run in paths]
    settings = matching(manifests)
    reports = trials['pull_reports'](pulls)
    digests = {m['rigDigest'] for m in manifests}
    if len(digests) != 4 or not {manifests[i]['rigDigest'] for i in (0,3)} <= reports.keys() <= digests:
        raise ValueError('Provide matched pulls for at least the original and both-removed rigs')
    removed = [verify_rig(paths[0][0],rig,case) for case,(rig,run) in zip(LABELS,paths)]
    cards = {m:[] for m in peel['SEEDS']}
    results = {}
    for i,(case,(rig,run)) in enumerate(zip(LABELS,paths)):
        result, images, budget = peel['analyse'](rig,run,folder,trial=True)
        if result['nodesHash'] != manifests[i]['nodesHash'] or result['rigDigest'] != manifests[i]['rigDigest']:
            raise ValueError('Trial changed during analysis')
        result.update(removed=removed[i], render=settings[i], pull=reports.get(result['rigDigest']),
                      pivotFlags=pivot_flags(budget['cars']), approachKmh=budget['approachKmh'],
                      contactKj=trials['stats'](budget,[300])[0]['contactKj'])
        results[case] = result
        for row,image in zip(result['rows'],images,strict=True):
            ms = row['ms']
            if not i:
                cards[ms].append(peel['article'](row,image,0,'NHTSA 7371'))
            cards[ms].append(peel['article'](row,image,1,LABELS[case]))
        del images, image
    page = (HERE/'offset_wing.html').read_text()
    page = page.replace('<!--times-->',''.join(
        f'<button data-ms="{ms}" aria-pressed="{str(ms==134).lower()}">+{ms} ms</button>' for ms in cards))
    page = page.replace('<!--views-->',''.join(
        f'<section id="t{ms}"{"" if ms==134 else " hidden"}>{"".join(items)}</section>'
        for ms,items in cards.items()))
    page = page.replace('<!--checks-->',''.join(safety_row(k,r) for k,r in results.items()))
    failures = [f"{LABELS[k]} · {c['node']} · {c['error']}" for k,r in results.items()
                if r['pull'] for c in r['pull']['failed']]
    page = page.replace('<!--failures-->',''.join(f'<li>{escape(line)}</li>' for line in failures))
    label = ' · '.join(k+(' on' if settings[0][k] else ' off') for k in ('sheetFracture','rimTear'))
    page = page.replace('<!--render-->',label)
    dest.mkdir(parents=True,exist_ok=True)
    (dest/'results.json').write_text(json.dumps(dict(diagnostic=True,query=manifests[0]['query'],
        cameras=manifests[0]['cameras'],controls=results),allow_nan=False,indent=2))
    (dest/'index.html').write_text(page)


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('folder',type=Path,help='Matched fast film directory')
    ap.add_argument('dest',type=Path)
    for key,label in LABELS.items():
        ap.add_argument('--'+key,nargs=2,metavar=('RIG','RUN'),type=Path,required=True,help=label)
    ap.add_argument('--pulls',action='append',type=Path,required=True,help='Paired pulls.json per tested rig')
    args = ap.parse_args()
    build(args.folder,args.dest,{k:getattr(args,k) for k in LABELS},args.pulls)
