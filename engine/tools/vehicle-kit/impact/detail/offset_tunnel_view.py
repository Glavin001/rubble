"""Build a self-contained tunnel comparison from the original recordings.

    python3 -I offset_tunnel_view.py RIG DEST RECORDING [RECORDING ...]
"""
import argparse
import json
from pathlib import Path
import runpy

HERE = Path(__file__).parent
TUNNEL = runpy.run_path(str(HERE/'offset_tunnel.py'))


def render(reports, *, strip=None):
    if not reports or len({r['nodesHash'] for r in reports}) != len(reports):
        raise ValueError('Provide distinct recordings')
    if strip is None:
        if any(r['rigDigest'] != reports[0]['rigDigest'] for r in reports):
            raise ValueError('Mismatched rigDigest')
    else:
        if (len(reports) != 2 or [r['rigDigest'] for r in reports] !=
                [strip['baseDigest'], strip['trialDigest']] or
                strip['modelHash'] != reports[0]['modelHash'] or
                abs(reports[0]['coverOverlap'] - reports[1]['coverOverlap']) > .001 or
                abs(reports[0]['approachKmh'] - reports[1]['approachKmh']) > .1):
            raise ValueError('Mismatched strip controls')
        reports = [dict(r, variant=tag) for r, tag in zip(reports, ['Welds', 'Welds + strip'])]
    for key in ('modelHash', 'gauge', 'section', 'sinceKickMs'):
        if any(r[key] != reports[0][key] for r in reports):
            raise ValueError(f'Mismatched {key}')
    for report in reports:
        for role in 'AB':
            car = report['cars'][role]
            for key, samples in car['samples'].items():
                values = car['series'][key]
                if (len(values) != 601 or [values[2*t] for t in report['sinceKickMs']] != samples
                        or values[int(2*car['peak']['ms'])] != car['peak'][key]):
                    raise ValueError(f'Incomplete or shifted {role} {key}')
    template = (HERE/'offset_tunnel_view.html').read_text()
    data = json.dumps(reports, allow_nan=False, separators=(',', ':')).replace('<', r'\u003c')
    return template.replace('__TUNNEL__', data)


def build(rig, dest, recordings, strip=None):
    reports = [TUNNEL['audit'](rig, r, trial=True, series=True) for r in recordings]
    meta = None
    if strip:
        if len(recordings) != 1:
            raise ValueError('Use one matched control with --strip')
        root, run = map(Path, strip)
        meta = json.loads((root/'manifest.json').read_bytes())
        info = runpy.run_path(str(HERE/'tunnel_strip.py'))
        expected = info['design'](rig, info['read'](rig/'files.json'))
        if any(meta.get(key) != value for key, value in expected.items()):
            raise ValueError('Strip manifest disagrees with control geometry')
        files = info['read'](rig/'files.json')
        if info['read'](root/'rig/files.json') != files or any(
                (rig/f).read_bytes() != (root/'rig'/f).read_bytes()
                for f in files if f != info['BODY'] and not f.endswith('/crash.json')):
            raise ValueError('Strip comparison changed another part')
        actual = info['read'](root/'rig'/info['BODY'])
        control = info['read'](rig/info['BODY'])
        control['kit_midsize_body']['beams'].append(expected['row'])
        if actual != control:
            raise ValueError('Unexpected strip body')
        a, b = [info['read'](r/'film/trial.json') for r in [recordings[0], run]]
        if a['query'] != b['query']:
            raise ValueError('Different launch settings')
        reports.append(TUNNEL['audit'](root/'rig', run, trial=True, series=True))
    page = render(reports, strip=meta)
    dest.mkdir(parents=True, exist_ok=True)
    (dest/'index.html').write_text(page)
    for r in reports:
        print(r['nodesHash'][:12], r['signedPairWorkKj'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('rig', type=Path)
    parser.add_argument('dest', type=Path)
    parser.add_argument('recordings', type=Path, nargs='+')
    parser.add_argument('--strip', nargs=2, metavar=('STRIP_EXPORT', 'STRIP_RECORDING'))
    args = parser.parse_args()
    build(args.rig, args.dest, args.recordings, args.strip)
