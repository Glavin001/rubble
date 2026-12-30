"""Replay a nominal kit recording at every solver step for the energy diagnostic.

    python3 tools/vehicle-kit/impact/probe.py out/cine/rig out/cine/pole

Use the same vehicle directory that record.sh used. The probe preserves the
recording's frame boundaries. Reject mismatched scenarios and contact work.
"""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess


def checked_probe(scene, report, probe):
    state = scene['provenance']
    if state['executor'] != 'cpu-reference':
        raise ValueError("A CPU energy probe cannot certify a GPU recording")
    settings = dict(kv.split('=', 1) for kv in probe['settings'])
    if (not probe['match_recorder'] or probe['scenario'] != scene['scenario']
            or state['run'] != probe['run'] or probe['contact'] != state['contact']
            or settings['car'] != scene['parameters']['car']
            or float(settings['speed']) != scene['speed_kmh']):
        raise ValueError('The probe settings differ from the film')
    m = report['metrics']
    for key, measured in [('metric_4ms_j', 'all.energy_gain_j'),
                          ('contact_removed_j', 'all.contact_removed_j')]:
        if not math.isclose(probe[key], m[measured], rel_tol=0, abs_tol=1e-6):
            raise ValueError(f'Energy probe disagrees with the recording on {key}')
    if not math.isfinite(probe['sync_step_j']):
        raise ValueError('Non-finite synchronised energy rise')
    return {
        'gain_j': probe['sync_step_j'],
        'fraction': probe['sync_step_j'] / m['all.ke_start_j'],
        'contact_j': probe['contact_removed_j'],
        'gain_at_4ms_j': probe['metric_4ms_j'],
    }


def measure(rig, run):
    scene = json.loads((run / 'film/scene.json').read_text())
    scenario = scene['scenario']
    report = json.loads((run / 'report.json').read_text())[scenario.lower()]
    state = scene['provenance']
    if state['executor'] != 'cpu-reference':
        raise ValueError("The energy probe replays CPU captures only")
    mods = rig.resolve().parent
    if scene['parameters']['car'] != f'local:{rig.resolve().name}/kit_midsize/kit_midsize.pc':
        raise ValueError('Provide the same kit_midsize mod folder used for the film')
    env = dict(os.environ, RUBBLE_SERIES_BAR=str(int(state['series_bar'])), RUBBLE_LOCAL_MODS=str(mods))
    for switch in ('static_guard', 'weighted_split', 'budgeted_shift'):
        env['RUBBLE_' + switch.upper()] = str(int(state.get(switch, False)))
    exe = Path(env.get('CARGO_TARGET_DIR', 'target')) / 'release/examples/energy_probe'
    target = run / 'energy.json'
    tmp = run / 'energy.pending'
    cmd = [str(exe), scenario, '--set', 'car=' + scene['parameters']['car'],
           '--set', 'speed=' + str(scene['speed_kmh']), '--contact', state['contact'],
           '--run', str(state['run']), '--match-recorder', '--ledger', '--loads', '--top', '1', '--json', str(tmp)]
    if 'overlap' in scene['parameters']:
        cmd.extend(['--set', 'overlap=' + str(scene['parameters']['overlap'])])
    with (run / 'energy.log').open('w') as log:
        subprocess.run(cmd, env=env, check=True, timeout=180, stdout=log, stderr=subprocess.STDOUT)
    result = checked_probe(scene, report, json.loads(tmp.read_text()))
    tmp.replace(target)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('rig', type=Path)
    p.add_argument('runs', nargs='+', type=Path)
    args = p.parse_args()
    for run in args.runs:
        print(run, measure(args.rig, run), flush=True)
