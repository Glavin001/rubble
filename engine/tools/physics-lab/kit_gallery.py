"""Index recorded kit films in place. Do not copy hundreds of MB of skin data."""
import argparse
from html import escape
import json
import os
from pathlib import Path
from urllib.parse import quote


def build(output, pair, pile, bay):
    output.parent.mkdir(parents=True, exist_ok=True)

    def link(path, label):
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f'missing replay asset {path}')
        url = quote(os.path.relpath(path, output.parent))
        return f'<a href="{url}">{escape(label)}</a>'

    cards = []
    reference = None
    for folder, count, title in [(pile, 8, 'Eight-car pileup'), (pair, 2, 'Head-on pair'),
                                 (bay/'weak', 1, 'Canopy · weak'), (bay/'strong', 1, 'Canopy · strong')]:
        with (folder/'chain.jsonl').open() as source:
            head = json.loads(next(source))
            rows = [json.loads(line) for line in source]
        topology = head['edges'], head['faces']
        reference = reference or topology
        if head.get('design') != 'kit_midsize' or reference != topology or head['hz'] != 2000:
            raise ValueError('expected matching stock kit recordings')
        if len(rows) != head['end']+1 or any(r['step'] != k or len(r['cars']) != count
                                             for k, r in enumerate(rows)):
            raise ValueError('wrong scene or missing steps')
        if count == 1:
            limit = head['strength']/1000
            peak = max(b[0] for r in rows for b in r['bracketLoads'] if b)/1000
            released = sum(rows[-1]['bracketBroken'])
            detail = f'{head["speed"]} km/h · {released} of 2 brackets released. Peak load {peak:.2f} kN against {limit:.2f} kN.'
        else:
            detail = '50 km/h per car · ' + str(sum(c['broken'] for c in rows[-1]['cars'])) + ' beams broken by 300 ms.'
        gain = max(rows, key=lambda r: r['delta'])
        loss = -100*rows[-1]['work']/head['incident']
        work = f'Peak step {gain["delta"]:+.4f} J at {gain["step"]/2:g} ms · net loss {loss:.2f}%'
        paint = folder/'impact'
        movie = folder/'combined.mp4' if count == 8 else paint/'replay.mp4'
        poster = folder/'combined.png' if count == 8 else paint/'middle.png'
        links = [link(paint/'index.html', 'Orbit and inspect'), link(movie,'Film'),link(paint/'end.png','Final frame')]
        if count != 2:
            links.append(link((bay if count==1 else folder)/'index.html', 'Engineering view'))
        if count == 8:
            links.append(link(folder/'audit.json','Work ledger'))
        cards.append(f'''<article><small>Vehicle Kit midsize sedan · {head["end"]/2:g} ms</small>
<h2>{title}</h2><video controls playsinline preload="none" style="object-fit:contain"
poster="{quote(os.path.relpath(poster,output.parent))}" src="{quote(os.path.relpath(movie,output.parent))}"></video>
<b>{work}</b><p>{detail}</p><nav>{' '.join(links)}</nav></article>''')
    page = Path(__file__).with_name('baselines.html').read_text()
    page = page.replace('Destruction baselines','Vehicle Kit midsize sedan').replace(
        'Each clock shows simulated time. These experiments measure different parts of the release goals.',
        'All films play at 1/20 speed. Red marks flag contact gains over 0.0001 J per step. '
        'Contact loss is diagnostic. Impact work remains unverified. Orbit uses hardware WebGPU for drawing.')
    output.write_text(page.replace('<!--cards-->', '\n'.join(cards)))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ('output', 'pair', 'pile', 'bay'):
        cli.add_argument(key, type=Path)
    args = cli.parse_args()
    build(args.output, args.pair, args.pile, args.bay)
