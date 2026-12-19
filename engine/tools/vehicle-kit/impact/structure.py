"""Audit structural coverage of a generated kit film. Needs numpy.

Each length beam is counted exactly once, either within a named node group
or between a pair of groups. The actor-wide contact surface and visual mesh
are independent. Zero triangles wholly inside a group does not imply zero
collision, since single nodes and shared triangles can also contact.
"""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from probe import checked_probe


def analyze(run):
    film = run/'film'
    scene = json.loads((film/'scene.json').read_text())
    members = json.loads((film/'members.json').read_text())
    report = json.loads((run/'report.json').read_text())[scene['scenario'].lower()]
    audit = json.loads((run/'audit.json').read_text())
    nodes, beams = members['nodes'], members['beams']
    groups = [n['group'] or 'unknown' for n in nodes]
    if len(groups) != scene['node_count'] or [b['ends'] for b in beams] != scene['beams']:
        raise ValueError('Members and recorded topology differ')
    times = scene['times_ms']
    is_length = np.array(scene['beam_is_length'], dtype=bool)
    rest = np.fromfile(film/'beam_rest.bin','<f4').reshape(len(times),len(beams))
    flags = np.fromfile(film/'beam_flags.bin','u1').reshape(rest.shape)
    initial = np.array([b['rest_m'] for b in beams],dtype=np.float32)
    if np.any(initial[is_length] <= 0) or not np.isfinite(rest[:,is_length]).all():
        raise ValueError('Invalid rest length in solver record')
    # Same f32 comparison and strict threshold as the recorder.
    bent = (np.abs(rest-initial) > np.float32(.001)*initial) & is_length & ((flags & 1)==0)
    if not np.array_equal(bent, (flags & 2)!=0):
        raise ValueError('Recorded rest lengths disagree with bent flags')
    if not np.array_equal(bent.sum(axis=1), [f['bent'] for f in audit['frames']]):
        raise ValueError('Beam counts do not match the geometry audit')
    ids = defaultdict(list)
    for i, b in enumerate(beams):
        if is_length[i]:
            ids[tuple(sorted({groups[j] for j in b['ends']}))].append(i)
    faces = Counter(tuple(sorted({groups[i] for i in tri})) for tri in scene['skin'])
    rows = []
    for assembly, index in sorted(ids.items()):
        names = '+'.join(assembly)
        delta = rest[:,index]/initial[index]-1
        k, which = np.unravel_index(np.abs(delta).argmax(),delta.shape)
        a, b = beams[index[which]]['ends']
        finite = [beams[i]['strength_n'] for i in index if beams[i]['strength_n'] is not None]
        rows.append(dict(
            connection='internal' if len(assembly)==1 else 'joint', groups=names,
            nodes=groups.count(names) if len(assembly)==1 else '',
            mass_kg=round(sum(n['kg'] for n,g in zip(nodes,groups) if g==names),3) if len(assembly)==1 else '',
            skin_faces=faces[assembly], length_beams=len(index), finite_break_force=len(finite),
            minimum_break_n=min(finite,default=''), maximum_break_n=max(finite,default=''),
            peak_bent=int(bent[:,index].sum(axis=1).max()), final_bent=int(bent[-1,index].sum()),
            broken=int(np.count_nonzero(flags[-1,index]&1)), peak_set_percent=round(100*float(delta[k,which]),4),
            peak_set_ms=times[k], peak_set_link=nodes[a]['name']+' / '+nodes[b]['name']))
    with (run/'structure.csv').open('w', newline='') as out:
        writer = csv.DictWriter(out,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    for kind in ('internal','joint'):
        batch = [row for row in rows if row['connection']==kind]
        summary[kind] = {k:sum(row[k] for row in batch)
                         for k in ('length_beams','finite_break_force','final_bent','broken')}
    energy = checked_probe(scene,report,json.loads((run/'energy.json').read_text()))
    problems = list(report['failures'])
    if energy['fraction']>.001:
        problems.append('synchronised energy rise exceeds 0.1% of initial kinetic energy')
    if audit['peak_visual']['visual_mm']>70:
        problems.append('vertex depth exceeds 70 mm')
    if audit['ms_over_10mm']>200:
        problems.append('vertex depth exceeds 10 mm for more than 200 ms')
    if (audit['max_from_300ms_mm'] or 0)>30:
        problems.append('vertex depth exceeds 30 mm at or after 300 ms')
    result = dict(scenario=scene['scenario'],frames=len(times),groups=len(set(groups)),
                  energy=energy,beams=summary,peak_visual=audit['peak_visual'],issues=problems)
    (run/'checks.json').write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('runs',nargs='+',type=Path)
    p.add_argument('--strict',action='store_true',help='Exit nonzero if any limit fails')
    args = p.parse_args()
    results = [analyze(run) for run in args.runs]
    for data in results:
        print(data['scenario'],data['beams'],data['issues'])
    if args.strict and any(data['issues'] for data in results):
        raise SystemExit(1)
