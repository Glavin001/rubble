#!/usr/bin/env python3
"""Make a standalone offline replay from one or more rendered impact runs."""
import argparse
import base64
import json
from pathlib import Path
import subprocess

from probe import checked_probe

HERE = Path(__file__).resolve().parent


def binary(path):
    return base64.b64encode(path.read_bytes()).decode('ascii')


def case(run):
    film = run/'film'
    scene = json.loads((film/'scene.json').read_text())
    audit = json.loads((run/'audit.json').read_text())
    report = json.loads((run/'report.json').read_text())[scene['scenario'].lower()]
    metrics = report['metrics']
    series = report['series']
    if scene['scenario'] not in ('S11', 'S13'):
        raise ValueError("This layout expects a full wall or oblique side post")
    times = scene['times_ms']
    if not all(abs(t-(times[0]+4*k)) < .01 for k,t in enumerate(times)):
        raise ValueError('Use 4 ms recording intervals')
    # Look up samples by time, since the recording may be a selection from a longer report.
    by_time = {round(t,2):k for k,t in enumerate(series['t_ms'])}
    ids = [by_time[round(t,2)] for t in times]
    audit_times = [f['ms'] for f in audit['frames']]
    if audit_times != times:
        raise ValueError('Audit timestamps differ from the recording')
    out = {k:scene[k] for k in ['scenario','design','speed_kmh','provenance','units','node_count',
                                'beams','beam_is_length','skin','times_ms','obstacles']}
    energy_file = run/'energy.json'
    if energy_file.exists():
        probe = json.loads(energy_file.read_text())
        out['energy'] = checked_probe(scene, report, probe)
        out['trial'] = {row['index']: row for row in probe.get('live_trial_loads', [])}
    if (film/'members.json').exists():
        members = json.loads((film/'members.json').read_text())
        if (len(members['nodes']) != scene['node_count']
                or [b['ends'] for b in members['beams']] != scene['beams']
                or (film/'beam_rest.bin').stat().st_size != len(scene['beams']) * len(times) * 4):
            raise ValueError('Recorded beam properties do not match the film')
        out['members'] = members
        out['rest'] = binary(film/'beam_rest.bin')
    out['positions'] = binary(film/'nodes.bin')
    out['flags'] = binary(film/'beam_flags.bin')
    out['force'] = [round(series['box_force_n'][i]*.001, 3) for i in ids]
    out['audit'] = audit
    out['metrics'] = metrics
    out['failures'] = report['failures']
    out['views'] = {}
    for view in ('track', 'detail', 'inside', 'high'):
        mp4 = run / (view+'.mp4')
        if mp4.is_file():
            meta = json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
                    '-show_entries','stream=nb_frames,r_frame_rate','-of','json',str(mp4)]))['streams'][0]
            if int(meta['nb_frames']) != len(times) or meta['r_frame_rate'] != '25/1':
                raise ValueError(f'{mp4} timestamps do not match the recording')
            out['views'][view] = dict(camera=json.loads((run/view/'camera.json').read_text()),
                                      mp4=binary(mp4))
    if 'track' not in out['views']:
        raise ValueError(f'{run} is missing track.mp4')
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('runs',nargs='+',type=Path)
    args = parser.parse_args()
    doc = (HERE/'review.html').read_text()
    data = json.dumps([case(run) for run in args.runs],separators=(',',':'),allow_nan=False)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    script = (HERE/'members.js').read_text() + '\n' + (HERE/'review.js').read_text()
    args.out.write_text(doc.replace('/*SCRIPT*/',script)
                           .replace('/*DATA*/',data.replace('<',r'\u003c')))
    print(args.out)


if __name__ == '__main__':
    main()
