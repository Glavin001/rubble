"""Check both front wheel planes through a straight 7371 withdrawal.

Usage: python3 offset_wheels.py RIG DRIVE OUTPUT.json [--survey SHORT]
DRIVE is the offset115 (or offset50) folder with offset.nodes.json and
drive.json. SHORT adds a verified, pose-matched 2 kHz contact survey.

The telemetry contains hubs, not wheel matrices. Reconstruct the two
zero-steer axle choices of drvAxle from each pose. The solver uses that
axis at the beginning of a tick. A displayed frame may differ by a tick.
Do not infer 3D camber from an oblique test photograph.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import runpy
from urllib.parse import parse_qs

import numpy as np

HERE = Path(__file__).parent
LOADS = runpy.run_path(str(HERE / "offset_loads.py"))


def unit(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    if not np.isfinite(n).all() or np.any(n < 1e-6):
        raise ValueError("Collapsed direction. Inspect the hub or chassis references.")
    return v / n


def measure(local, refs, pair, sign):
    """First sample is undeformed, in the rig's own axes. X left, Y up, Z forward."""
    c, b, l = local[:, refs].transpose(1, 0, 2)
    forward = unit(c - b)
    up = unit(np.cross(forward, l - c))
    left = np.cross(up, forward)
    frame = np.stack((forward, up, left), axis=1)
    inner, outer = local[:, pair].transpose(1, 0, 2)
    raw = unit(outer - inner)
    a = np.where((raw * left).sum(-1, keepdims=True) < 0, -raw, raw)
    projected = (frame @ a[:, :, None]).squeeze(-1)
    corrected = unit(((projected - projected[0] + [0., 0., 1.])[:, None] @ frame).squeeze(1))
    centre = (inner + outer) / 2
    delta = (centre - centre[0]) * 1000

    def camber(axis):
        return -np.degrees(np.arcsin(axis[:, 1].clip(-1, 1)))

    def gap(axis):
        return np.degrees(np.arccos(abs((raw * axis).sum(1)).clip(0, 1)))

    return dict(setbackMm=-delta[:, 2], outwardMm=sign * delta[:, 0], liftMm=delta[:, 1],
                measuredCamberDeg=camber(raw), chassisCamberDeg=camber(left * sign),
                alignedCamberDeg=camber(corrected * sign), chassisErrorDeg=gap(left),
                alignedErrorDeg=gap(corrected))


def read_rig(rig, digest):
    files = json.loads((rig / 'files.json').read_bytes())
    if runpy.run_path(str(HERE / 'prepare.py'))['rig_digest'](rig, files) != digest:
        raise ValueError("Rig differs from recording")
    doc = {k: v for path in files if path.endswith('.jbeam')
           for k, v in json.loads((rig / path).read_bytes()).items()}
    model = doc['kit_midsize']
    parts = [doc[n] for _, n, *_ in model['slots'][1:]]
    nodes = [r for p in parts for r in p['nodes'][1:]]
    ids = [r[0] for r in nodes]
    rest = np.array([[x, z, -y] for _, x, y, z, *_ in nodes])
    pairs = {row[0]: row[3:5] for p in parts for row in p.get('pressureWheels', [])[1:]
             if isinstance(row, list) and row[0] in ('FL', 'FR')}
    if len(set(ids)) != len(ids) or len(pairs) != 2:
        raise ValueError("Expected independent front wheel samples")
    refs = [ids.index(i) for i in model['refNodes'][1][:3]]
    hubs = {}
    for name, pair in pairs.items():
        i, j = [ids.index(k) for k in pair]
        hubs[name] = sorted((i, j), key=lambda n: abs(rest[n, 0]))
    cabin = [ids.index(base + side) for base in ('bs10', 'b63', 'bs19', 'bs20') for side in 'lr']
    return rest, refs, hubs, cabin


def contact_survey(short, trace, count):
    with gzip.open(short / 'film/loads.json.gz') as f:
        rec = json.load(f)
    raw = (short / 'offset.nodes.json').read_bytes()
    trial = json.loads(raw)
    if (hashlib.sha256(raw).hexdigest() != rec['nodesHash'] or
            rec['rigDigest'] != trial['rigDigest'] or trial['rigDigest'] != trace['rigDigest']):
        raise ValueError("Survey trace or rig mismatch")
    runpy.run_path(str(HERE / 'offset_trials.py'))['paired_poses'](trial['data'], trace['data'])
    ms = [(row['step'] - rec['zero']) / 2 for row in rec['frames']]
    if not np.array_equal(ms, np.arange(-30, 300.5, .5)):
        raise ValueError("Expected continuous 2 kHz survey")
    xyz = np.array([[c['after'] for c in row['cars']] for row in rec['frames']])
    return ms, xyz.reshape(len(ms), 2, count, 3), rec['nodesHash']


def audit(rig, folder, short=None):
    raw = (folder / 'offset.nodes.json').read_bytes()
    trace = json.loads(raw)
    drive = json.loads((folder / 'drive.json').read_bytes())
    params = parse_qs(trace['query'])
    times = [r['t'] for r in trace['data']]
    if (trace['rigDigest'] != drive['rigDigest'] or drive['samples'] != len(times)
            or params.get('pairTest') != ['offset'] or params.get('withdraw') != ['pose']
            or params.get('hubAxles', ['0']) not in (['0'], ['1'])
            or not times or times[0] != 0 or abs(times[-1] - 5.5) > .001
            or not np.all(np.diff(times) > 0)):
        raise ValueError("Need a complete straight paired withdrawal")
    rest, refs, hubs, cabin = read_rig(rig, trace['rigDigest'])
    xyz = np.array([[LOADS['snapshot'](c)[0] for c in row['cars']] for row in trace['data']])
    if xyz.shape != (len(times), 2, len(rest), 3):
        raise ValueError("Incomplete paired node samples")
    report = dict(nodesHash=hashlib.sha256(raw).hexdigest(), rigDigest=trace['rigDigest'],
                  hubAxlesRequested=params.get('hubAxles') == ['1'], driveSeconds=times,
                  note="Zero-steer reconstruction from hub nodes in the cabin frame. "
                       "Positive setback is aft, negative camber means top in. "
                       "Errors are 3D wheel-plane angles to the measured hub axis. "
                       "No wheel records or camera-derived angles.", cars={})
    if short:
        ms, poses, digest = contact_survey(short, trace, len(rest))
        report.update(surveyMs=ms, surveyNodesHash=digest)
        xyz = np.concatenate([xyz, poses])
    for k, role in enumerate(('striker', 'target')):
        local = LOADS['register'](rest, xyz[:, k], cabin, list(range(len(rest))))
        car = report['cars'][role] = {}
        for name, pair in hubs.items():
            samples = measure(np.concatenate([rest[None], local]), refs, pair, 1 if name == 'FL' else -1)
            fields = {field: values[1:].round(3) for field, values in samples.items()}
            car[name] = dict(drive={key: x[:len(times)].tolist() for key, x in fields.items()})
            if short:
                car[name]['survey'] = {key: x[len(times):].tolist() for key, x in fields.items()}
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('rig', type=Path)
    parser.add_argument('drive', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--survey', type=Path)
    args = parser.parse_args()
    result = audit(args.rig, args.drive, args.survey)
    args.output.write_text(json.dumps(result, allow_nan=False) + '\n')
    for vehicle, wheels in result['cars'].items():
        for wheel, data in wheels.items():
            print(vehicle, wheel, {key: vals[-1] for key, vals in data['drive'].items()})
