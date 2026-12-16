"""Compare offset_lip.py surveys without double-counting nearby probes.

python -I offset_lip_review.py index.html Control=road.json Shoulder=shoulder.json
Add --strict to fail for any detected intersection or incomplete coverage.
"""
import argparse
import html
import json
import math
from pathlib import Path

PAIRS = {'outerInner':'Outer × inner', 'innerInner':'Inner × inner', 'innerOuter':'Inner × outer'}


def summarize(data):
    times = [i / 2 for i in range(20, 41)]
    rows = [r for r in data['samples'] if 10 <= r['ms'] <= 20]
    if [r['ms'] for r in rows] != times:
        raise ValueError('Need all half-millisecond samples from +10 through +20')
    def check(row, pair):
        probe = row[pair]
        if probe is None:
            return None
        hit = probe['nearestPaintPierceMm']
        if hit is None:
            return False
        if len(hit) != 3 or not all(map(math.isfinite, hit)):
            raise ValueError('Invalid paint coordinates')
        return True
    values = {k:[check(row,k) for row in rows] for k in PAIRS}
    any_hit = [True if any(x) else None if None in x else False for x in zip(*values.values())]
    if any('wholePaintPierced' in r for r in rows):
        whole = [r.get('wholePaintPierced') for r in rows]
        if any(type(v) is not bool for v in whole):
            raise ValueError('Incomplete whole-hood survey')
        if any(local and not surface for local,surface in zip(any_hit,whole)):
            raise ValueError('Whole-hood survey missed a local witness')
        values['whole'] = whole
    return dict(values=values, hits=values.get('whole',any_hit).count(True), missing=sum(
        any(v[i] is None for v in values.values()) for i in range(len(times))))


def render(label, data):
    summary = summarize(data)
    parts = []
    for key, cells in summary['values'].items():
        dots = []
        for i, cell in enumerate(cells):
            value = {None:'unavailable', True:'pierce', False:'clear'}[cell]
            dots.append(f'<i class="{value}" title="+{10+i/2:g} ms · {value}"></i>')
        label_text = PAIRS.get(key, 'Whole hood')
        parts.append(f'<div><span>{label_text}</span>{"".join(dots)}<b>{cells.count(True)} / {21-cells.count(None)}</b></div>')
    work = data['signedWorkKj']
    scope = 'whole hood' if 'whole' in summary['values'] else 'local probes'
    if data.get('bindingControl'):
        scope += ' · skin replay'
    return f"""<article><header><strong>{html.escape(label)}</strong>
    <b>{summary['hits']} of 21 samples with a crossing · {scope}</b></header>
    {''.join(parts)}
    <footer>{summary['missing']} samples with incomplete coverage · signed contact work through +300 ms
    {work['ordinary']:+.2f} kJ ordinary / {work['continuous']:+.2f} kJ continuous · {html.escape(data['rig'][:12])}</footer></article>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('entries', nargs='+')
    parser.add_argument('--strict', action='store_true')
    args = parser.parse_args()
    records = [(key, json.loads(Path(path).read_bytes())) for key,path in
               (v.split('=',1) for v in args.entries)]
    for label,data in records:
        if data.get('bindingControl') and not any(
            not control.get('bindingControl') and control.get('rig')==data['rig']
            and control.get('nodesHash')==data['nodesHash'] for _,control in records):
            raise ValueError('Missing matching motion for skin replay '+label)
    body = ''.join(render(*r) for r in records)
    page = Path(__file__).with_suffix('.html').read_text().replace('<!--TABLE-->',body)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(page)
    if args.strict and any(s['hits'] or s['missing'] for s in map(summarize, (r[1] for r in records))):
        raise SystemExit('Review required · painted intersection or unavailable probe')


if __name__ == '__main__':
    main()
