"""Build a self-contained tunnel comparison from the original recordings.

    python3 -I offset_tunnel_view.py RIG DEST RECORDING [RECORDING ...]
"""
import argparse
import json
from pathlib import Path
import runpy

HERE = Path(__file__).parent
TUNNEL = runpy.run_path(str(HERE/'offset_tunnel.py'))


def render(reports):
    if not reports or len({r['nodesHash'] for r in reports}) != len(reports):
        raise ValueError('Provide distinct recordings')
    for key in ('rigDigest', 'modelHash', 'gauge', 'section', 'sinceKickMs'):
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


def build(rig, dest, recordings):
    reports = [TUNNEL['audit'](rig, r, trial=True, series=True) for r in recordings]
    page = render(reports)
    dest.mkdir(parents=True, exist_ok=True)
    (dest/'index.html').write_text(page)
    for r in reports:
        print(r['nodesHash'][:12], r['signedPairWorkKj'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('rig', type=Path)
    parser.add_argument('dest', type=Path)
    parser.add_argument('recordings', type=Path, nargs='+')
    args = parser.parse_args()
    build(args.rig, args.dest, args.recordings)
