"""Build a diagnostic midsize export from FRONT_TRIAL=floor, without running a crash.

    python3 -I tunnel_strip.py FLOOR_RIG NEW_FOLDER

The trial adds one yielding load path through existing metal. There is no
measured rupture strain or weld release envelope for this joint. Keep it
out of production and test against a fresh 2 kHz recording.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import runpy
import shutil
import tempfile

import numpy as np

HERE = Path(__file__).parent
T = runpy.run_path(str(HERE/'offset_tunnel.py'))
F = T['FLOOR']
CUT = T['CUT']
digest = runpy.run_path(str(HERE/'prepare.py'))['rig_digest']
BODY = 'kit_midsize/kit_midsize_body.jbeam'


def read(path):
    return json.loads(path.read_bytes())


def pitch(cross, pan, node):
    """Half the distance between the neighbours of the closest pan weld."""
    def nearest(row, origin):
        if not len(row):
            raise ValueError('Missing adjacent spot')
        return row[np.linalg.norm(row-origin, axis=1).argmin()]

    row = pan[pan[:, 0]*cross[0] > 0]
    middle = nearest(row, cross)
    aft, fore = [nearest(row[d*(row[:, 2]-middle[2]) > 0], middle) for d in (-1, 1)]
    if (not cross[0]*node[0] > 0 or
            not all(math.dist(a, b) < CUT['NEAR'] for a, b in
                    [(cross, node), (cross, middle), (middle, aft), (middle, fore)])):
        raise ValueError('Nonlocal tunnel weld')
    return dict(memberSpot=cross.tolist(), panSpots=[v.tolist() for v in (aft, middle, fore)],
                tributaryWidthM=float(fore[2]-aft[2])/2)


def strip(pair, chord, developed, reach, area, modulus, stress):
    if (not all(math.isfinite(x) for x in (chord, developed, reach, area, modulus, stress))
            or not 0 < chord < developed <= reach or not 0 < stress < modulus or area <= 0):
        raise ValueError('Invalid tunnel strip dimensions or material')
    # Offsets extend the force-free reach. Only the steel stretches.
    return [*pair, dict(beamType='|NORMAL', rubbleTensionOnly=True, beamDamp=0.,
                        beamSpring=area*modulus/developed, beamDeform=area*stress,
                        beamStrength='FLT_MAX', breakGroup='', precompressionRange=reach-chord)]


def stability(links, node, mass, added_k):
    local = [spec for a, b, spec in links if node in (a, b)]
    spring = sum(b['beamSpring'] for b in local) + added_k
    damp = sum(b['beamDamp'] for b in local)
    dt = 1/2000
    if not (0 < mass and 0 < spring and damp >= 0 and math.isfinite(mass)):
        raise ValueError('Invalid support')
    bound = math.sqrt(2*dt**2*spring/mass)
    damped = math.sqrt(2*(dt**2*spring+2*dt*damp)/mass)
    if not (spring/mass < 8.5e6 and bound < 1.85 and damped < 2.):
        raise ValueError(f'Local timestep bound exceeded at {node}')
    return dict(massKg=mass, springSum=spring, dampSum=damp, omegaH=bound, withDamp=damped)


def design(base, files):
    model = read(base/'audit/model.json')
    doc = {k: part for path in files if path.endswith('.jbeam')
           for k, part in read(base/path).items()}
    body = doc['kit_midsize_body']
    nodes = {n: (x, z, -y) for n, x, y, z, *_ in body['nodes'][1:]}
    report = read(base/'audit/reduce_report.json')
    gauges = F['floor_gauges'](nodes, model['hard_points'], F['source_members'](model, nodes),
                               report['node_use'])
    if 'weldFront' not in gauges:
        raise ValueError('Expected front tunnel welds from the floor trial')
    pair = gauges['weldFront']['nodes']
    parts = [doc[n] for _, n, *_ in doc['kit_midsize']['slots'][1:]]
    links = [r for part in parts for r in part['beams'][1:]]
    if any(set(r[:2]) == set(pair) for r in links):
        raise ValueError('A transverse tie already exists')
    sheet, = [r for r in model['parts'] if r['name'] == T['SHEET']]
    triangles = CUT['sheets'](base/'kit_midsize/kit_midsize.glb', {T['SHEET']})[T['SHEET']]
    section = T['section'](sheet, triangles, np.array([nodes[n] for n in pair]))
    welds = []
    pan = CUT['welds'](model, sheet['id'], 'floor_pan_c')
    for side, n in zip('lr', pair, strict=True):
        cross, = CUT['welds'](model, sheet['id'], 'floor_cross_member_'+side+'_2')
        welds.append(pitch(cross, pan, nodes[n]))
    width = min(w['tributaryWidthM'] for w in welds)
    chord = math.dist(*(nodes[n] for n in pair))
    mat = sheet['material']
    row = strip(pair, chord, section['developedMm']/1000, section['reachMm']/1000,
                width*sheet['thickness_m'], mat['e_pa'], mat['yield_pa'])
    weights = {r[0]: r[4]['nodeWeight'] for r in body['nodes'][1:]}
    bounds = {n: stability(links, n, weights[n], row[2]['beamSpring']) for n in pair}
    return dict(row=row, localBounds=bounds, section=section, witnesses=welds,
                widthM=width, chordM=chord, thicknessM=sheet['thickness_m'], material=mat,
                modelHash=hashlib.sha256((base/'audit/model.json').read_bytes()).hexdigest(),
                scope='Intact strip trial. Reduction report describes the source before the tie.')


def build(base, dest):
    if dest.exists() or base.resolve() in dest.resolve().parents:
        raise ValueError('Expected a fresh trial folder outside the source')
    files = read(base/'files.json')
    original = digest(base, files)
    change = design(base, files)
    # Keep every other byte identical, including the drawing and skin.
    source = (base/BODY).read_text()
    end = json.JSONDecoder().raw_decode(source, source.index('[', source.index('"beams":')))[1]-1
    updated = (source[:end].rstrip()+',\n      '+json.dumps(change['row'], separators=(',', ':'))
               +'\n    '+source[end:])
    expected = json.loads(source)
    expected['kit_midsize_body']['beams'].append(change['row'])
    if json.loads(updated) != expected:
        raise ValueError('Unexpected change outside the tie')
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        root = Path(tmp)/'trial'
        rig = root/'rig'
        for name in ['files.json', 'audit/model.json', 'audit/reduce_report.json', *files]:
            # crash.json is offline output for the old assembly. The web lab skips it.
            if name.endswith('/crash.json'):
                continue
            (rig/name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(base/name, rig/name)
        if digest(rig, files) != original:
            raise ValueError('Control changed while copying')
        (rig/BODY).write_text(updated)
        change.update(baseDigest=original, trialDigest=digest(rig, files))
        (root/'manifest.json').write_text(json.dumps(change, indent=2, allow_nan=False)+'\n')
        root.rename(dest)
    return change


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('rig', type=Path)
    parser.add_argument('dest', type=Path)
    args = parser.parse_args()
    print(build(args.rig, args.dest)['trialDigest'])
