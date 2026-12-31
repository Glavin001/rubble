"""Compare CPU metal rim / floor experiments on matched compact launches.

From engine/, python3 -I tools/vehicle-kit/impact/detail/offset_rim_guard.py \
  out/upper out/p0 out/ccfix/release/offset-study/rim-review \
  compactHalfWheels115 compactWheels115

Requires ground-NAME-{0,1}.log from kit_pair_contact compact_hood with
KIT_PAIR_HISTORY=1, RUBBLE_RIM_GROUND=0 and 1, and NAME/offset.nodes.json
with its film/budget.json. The logs attest the launch query and baseline
digest but not the candidate rig or executable. Use the same build and
unmodified rig for both runs. No GPU results are inferred from CPU motion.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
from urllib.parse import parse_qs

RIM = re.compile(r'rim ([01]) mm (\[.+?\]) ground (None|Some\(TyreWall \{ contacts: (\d+), '
                 r'impulse_ns: DVec3\((.+?)\), removed_j: (.+?) \}\))')
NODES = ('hd1c', 'hd2c', 'hd3l', 'hd0l')
ROLES = ['A · Striker', 'B · Target']
METRICS = ['Centre shortening', 'Outer shortening', 'Centre front rise', 'Outer front rise']


def numbers(values, count):
    if len(values) != count or not all(type(x) in (float, int) and math.isfinite(x) for x in values):
        raise ValueError('Invalid measurement')
    return values


def rim(match, enabled):
    if (match[3] != 'None') != enabled:
        raise ValueError('Unexpected RUBBLE_RIM_GROUND setting')
    gaps = numbers(json.loads(match[2]), 4)
    removed = numbers([float(match[6])], 1)[0] if enabled else 0.
    impulse = numbers(json.loads('['+match[5]+']'), 3) if enabled else [0.]*3
    contacts = int(match[4]) if enabled else 0
    if enabled and (min(gaps)<-.01 or removed<0 or (not contacts and (removed or any(impulse)))):
        raise ValueError('Guard failed or inconsistent ground reaction')
    return dict(clearanceMm=gaps, depthMm=max(0., -min(gaps)), removedJ=removed,
                contacts=contacts, impulseNs=impulse)


def motion(row, initial):
    """Positive fore-aft contraction and rise relative to the first opposed kick."""
    def delta(node, axis):
        return row[node][axis] - initial[node][axis]
    return [delta('hd1c',0)-delta('hd2c',0), delta('hd3l',0)-delta('hd0l',0),
            delta('hd1c',1), delta('hd3l',1)]


def parse(path, enabled):
    raw = path.read_bytes()
    header = summary = energy = None
    rims, rows, start = [], [[], []], []
    passed = False
    for line in raw.decode().splitlines():
        if match := re.fullmatch(r'"([a-f0-9]{64})"  "([^"]+)"',line):
            if header:
                raise ValueError('Multiple launches')
            header = match.groups()
        elif line.startswith('rim '):
            match = RIM.fullmatch(line)
            if not match or int(match[1]) != len(rims):
                raise ValueError('Missing or duplicate rim')
            rims.append(rim(match, enabled))
        elif line == 'test setback::compact::compact_hood ... ok':
            passed = True
        elif line.startswith('{'):
            obj = json.loads(line)
            if 'motion_mm' in obj:
                i = obj['car']
                index = len(rows[0])+len(rows[1])
                if (i != index%2 or obj['half_steps'] != index//2 or obj['ms'] != (index//2)/2):
                    raise ValueError('Missing or reordered sample')
                at = obj['motion_mm']
                for key in NODES:
                    numbers(at[key],2)
                if not rows[i]:
                    start.append(obj)
                rows[i].append(motion(at,start[i]['motion_mm']))
            elif 'initial_ke_j' in obj and summary is None:
                summary = obj
            elif 'beam_dissipation_j' in obj and energy is None:
                energy = obj
            else:
                raise ValueError('Ambiguous summary')
    if not (header and passed and summary and energy and len(rims)==2 and
            len(rows[0])==len(rows[1]) and len(rows[0])>=301):
        raise ValueError('Incomplete compact run or history')
    initial = summary['initial_ke_j']
    numbers([initial,summary['impulse_work_j'],energy['beam_dissipation_j'],
             energy['peak_mechanical_gain_j']],4)
    if (initial<=0 or summary['unresolved'] or summary['peak_sampled_crossings']
            or energy['peak_mechanical_gain_j'] > .001*initial or len(summary['drive'])!=2):
        raise ValueError('Failed CPU control')
    return dict(log=path.name, sha256=hashlib.sha256(raw).hexdigest(), enabled=enabled,
                header=header, rims=rims, samples=rows, start=start, summary=summary, energy=energy)


def match_runs(off, on, recording, budget):
    digest, query = off['header']
    if off['enabled'] or not on['enabled'] or on['header']!=off['header'] or off['start']!=on['start']:
        raise ValueError('Different launch, settings or initial motion')
    flags = parse_qs(query)
    if (recording['query']!=query or recording['rigDigest']!=digest or budget['rigDigest']!=digest
            or budget['assembly']!='subcompact' or flags.get('pairTest')!=['offset']
            or flags.get('startKmh')!=[format(budget["launchKmh"], "g")] or not 0 < budget['coverOverlap'] <= 1):
        raise ValueError('Wrong compact launch')
    a,b = off['summary'], on['summary']
    if (any(a[k]!=b[k] for k in ['steps','initial_ke_j','velocity_mode','end_phase'])
            or [d['hub_axles'] for d in a['drive']] != [d['hub_axles'] for d in b['drive']]
            or a['end_phase']!=recording['data'][-1]['phase']
            or a['steps']!=round(2000*recording['data'][-1]['t'])):
        raise ValueError('Different controls or duration')
    kick = a['steps']-len(off['samples'][0])+1
    if kick<=0 or len(off['samples'][0])!=len(on['samples'][0]):
        raise ValueError('Different kick clocks')
    return dict(control=off, guard=on, cpuKick=kick, launchKmh=budget['launchKmh'],
                sampleColumnsMm=METRICS, sampleMs=.5, roles=ROLES, setting='RUBBLE_RIM_GROUND',
                coverPct=round(budget['coverOverlap']*100,2), nodesHash=budget['nodesHash'])


def compare(logs, trials, name):
    folder = trials/name
    raw = (folder/'offset.nodes.json').read_bytes()
    b = json.loads((folder/'film/budget.json').read_bytes())
    if hashlib.sha256(raw).hexdigest()!=b['nodesHash']:
        raise ValueError('Stale launch')
    off,on = [parse(logs/f'ground-{name}-{v}.log',bool(v)) for v in range(2)]
    return match_runs(off,on,json.loads(raw),b)


def plot(a,b):
    # Draw every half-step. The vertical line marks the +94 ms comparison.
    low,high = min(0,*a,*b), max(1,*a,*b)
    y = lambda v: 95 - 88*(v-low)/(high-low)
    x = lambda i: 320*i/(len(a)-1)
    paths = []
    for seq,color,dash in [(a,'#ffb567','6 3'),(b,'#7de4d6','none')]:
        pts = ' '.join(f'{x(i):.2f},{y(v):.2f}' for i,v in enumerate(seq))
        paths.append(f'<polyline points="{pts}" fill="none" stroke="{color}" '
                     f'stroke-width="2" stroke-dasharray="{dash}"/>')
    return (f'<svg viewBox="0 0 320 100"><path d="M0 {y(0)}h320 M{x(188)} 0v100" stroke="#6b8096"/>'
            + ''.join(paths) + '</svg>')


def pair(before,after,digits=0):
    def fmt(n):
        return f'{n:.{digits}f}' if round(n,digits) else '0'
    return f'<b>{fmt(before)}</b> → <strong>{fmt(after)}</strong>'


def card(item):
    runs = item['control'],item['guard']
    summary = runs[0]['summary']
    get = lambda f,d=0:pair(*(f(r) for r in runs),digits=d)
    result = [f'<article><h2>{item["coverPct"]:g}% bumper overlap</h2>'
              f'<p>{item["launchKmh"]} km/h launch · First impulse at step {item["cpuKick"]}</p>']
    result.append('<table><tr><th>Lowest rim gap</th><th>Min mm</th><th>Stops</th><th>Rim loss J</th></tr>')
    for i,role in enumerate(ROLES):
        a,b = [r['rims'][i] for r in runs]
        result.append(f'<tr><td>{role}</td><td>{pair(min(a["clearanceMm"]),min(b["clearanceMm"]),2)}</td>'
                      f'<td>{b["contacts"]}</td><td>{b["removedJ"]:.1f}</td></tr>')
    result.append('</table><h3>Hood motion at +94 ms · mm</h3><table><tr><th>Landmark</th>'
                  '<th>A · Striker</th><th>B · Target</th></tr>')
    for k,name in enumerate(METRICS):
        values = ''.join(f'<td>{get(lambda r:r["samples"][i][188][k])}</td>' for i in range(2))
        result.append(f'<tr><td>{name}</td>{values}</tr>')
    result.append('</table><h3>Target hood over time · mm</h3><div class="charts">')
    for k in (0,3):
        a,b = [[v[k] for v in r['samples'][1]] for r in runs]
        result.append(f'<div>{METRICS[k]}<small>{max(1,*a,*b):g}</small>{plot(a,b)}'
                      f'<small>{min(0,*a,*b):g}</small><footer>0　│ +94　　{(len(a)-1)/2:g} ms</footer></div>')
    result.append('</div><h3>Whole run · kJ</h3><table>')
    for label,fn in [('Signed contact work',lambda r:r['summary']['impulse_work_j']),
                     ('Rim loss',lambda r:sum(v['removedJ'] for v in r['rims'])),
                     ('Beam dissipation',lambda r:r['energy']['beam_dissipation_j']),
                     ('Peak mechanical gain',lambda r:r['energy']['peak_mechanical_gain_j'])]:
        result.append(f'<tr><td>{label}</td><td>{get(lambda r:fn(r)/1000,3)}</td></tr>')
    result.append(f'</table><p>Initial kinetic energy {summary["initial_ke_j"]/1000:.2f} kJ · '
                  f'{summary["steps"]} steps · No unresolved contacts or sampled mesh crossings</p></article>')
    return ''.join(result)


def build(logs, trials, dest, cases):
    data = {name:compare(logs,trials,name) for name in cases}
    if len(data)!=len(cases) or len({d['control']['header'][0] for d in data.values()})!=1:
        raise ValueError('Duplicate case or changed vehicle')
    dest.mkdir(parents=True,exist_ok=True)
    (dest/'rim-review.json').write_text(json.dumps(data,allow_nan=False,separators=(',',':')))
    template = Path(__file__).with_suffix('.html').read_text()
    cards = ''.join(card(case) for case in data.values())
    (dest/'index.html').write_text(template.replace('<!--CASES-->',cards))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('logs','trials','dest'):
        p.add_argument(key,type=Path)
    p.add_argument('cases',nargs='+')
    args = p.parse_args()
    build(args.logs,args.trials,args.dest,args.cases)
