"""Compare the actual kit CPU and native wgpu runs. All times relative to impact."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text())


LABELS = {"cpu":"CPU · edge", "gpu":"GPU · edge", "strict":"GPU · edge · strict", "ccd":"CPU · continuous"}
TIMES = list(range(-40,297,8))


class Run:
    def __init__(self, root, mode, name):
        self.path = root
        self.mode = mode
        film = root/"film"
        self.scene = s = read(film/"scene.json")
        self.name = name
        self.half = name.startswith("half")
        self.side = name.startswith("post")
        self.speed = int(name[4:])
        meta = s['provenance']
        report = read(root/"report.json")[s['scenario'].lower()]
        gpu = mode in ('gpu', 'strict')
        if (s['scenario'] != ('S13' if self.side else 'S11') or meta != report['provenance']
                or meta['executor'] != ('wgpu' if gpu else 'cpu-reference')
                or (gpu and meta['bit_exact'] != (mode=='strict'))
                or meta['run'] or meta['contact'] != ('continuous' if mode=='ccd' else 'edge')
                or meta['dt_s'] != .0005 or not meta['series_bar'] or not meta['self_collision_nodes']
                or not meta['surface_contact'] or not meta['edge_contact'] or self.speed != s['speed_kmh']
                or (not self.side and s["parameters"]["overlap"] != (.5 if self.half else 1))):
            raise ValueError(f"Unexpected capture settings for {root}")
        self.metrics = m = report['metrics']
        key = ('car.side_crush_left_peak' if self.side else
               'car.gauge.length_left.change_peak' if self.half else 'car.crush_peak')
        self.peak = m[key]*1000
        self.yaw = m['car.yaw_deg']
        self.removed = m.get('all.contact_removed_j')
        self.depth = m['all.box_depth_m']*1000
        self.times = s['times_ms']
        self.ids = [self.times.index(t) for t in TIMES]
        self.xyz = np.fromfile(film/'nodes.bin','<f4').reshape(len(self.times),s['node_count'],3)
        self.flags = np.fromfile(film/'beam_flags.bin','u1').reshape(len(self.times),len(s['beams']))
        self.rest = np.fromfile(film/'beam_rest.bin','<f4').reshape(self.flags.shape)
        if not np.isfinite(self.xyz).all() or not np.isfinite(self.rest).all():
            raise ValueError(f"Non-finite state for {root}")
        self.broken = {i:t for i,t in enumerate(s['beam_broken_ms']) if t is not None}
        self.members = read(film/'members.json')
        self.control = []
        if gpu:
            self.control = [json.loads(line[8:]) for line in (root/'capture.log').read_text().splitlines()
                            if line.startswith("CONTROL ")]
            steps = [r['step'] for r in self.control]
            expected = 800 if self.side else 1000
            if steps != list(range(0,expected+1,8)):
                raise ValueError(f"Incomplete GPU readback at {root}")

    def verify(self, other):
        for k in ('skin','wheel_axles','beams','parameters','obstacles','times_ms','beam_is_length'):
            if self.scene[k]!=other.scene[k]:
                raise ValueError(f'{self.name}: inconsistent {k}')
        if self.members!=other.members:
            raise ValueError(f'{self.name}: material or topology mismatch')

    def results(self, base):
        diff = np.linalg.norm((self.xyz-base.xyz).astype(float), axis=-1)*1000
        broken = set(self.broken)
        trace = self.control
        return {
            "case": self.name,"solver": self.mode,"kmh":self.speed,
            "peak_mm":round(self.peak,3),"yaw_deg":round(self.yaw,3),
            "broken":len(broken),"different_break_ids":len(broken^set(base.broken)),
            "contact_removed_j":round(self.removed,6) if self.removed is not None else "unavailable",
            "max_node_in_barrier_mm":round(self.depth,3),
            "max_mesh_in_barrier_mm":read(self.path/'audit.json')['peak_visual']['visual_mm'] if (self.path/'audit.json').exists() else "",
            "max_node_delta_vs_cpu_edge_mm":round(max((x['peak_mm'] for x in trace),default=float(diff.max())),6),
            "max_rms_vs_cpu_edge_mm":round(max((x['rms_mm'] for x in trace),default=float(np.sqrt((diff**2).mean(axis=1)).max())),6),
            "different_break_times":sum(self.broken[k]!=base.broken[k] for k in broken & base.broken.keys()),
            **{f"max_{k}_mismatch":max((x[k] for x in trace),default="") for k in ("positions","velocities","wheel_spin","rest","break_flags")}
        }


def cases(root, previous=None):
    for kind, speeds in (('half',[72,108,144]),('wall',[72,108,144]),('post',[32,48,64])):
        if previous is None and kind != "half":
            continue
        for i,v in enumerate(speeds):
            name = kind+str(v)
            p = root/name
            half = kind=='half'
            paths = dict(cpu=p/('cpu' if half else 'edge'), gpu=p/'gpu' if half else p,
                         strict=p/'strict',ccd=p/'ccd' if half else previous/('speeds/'+name if i else 'finish/'+kind))
            runs = {k:Run(path,k,name) for k,path in paths.items()}
            for r in runs.values():
                runs["cpu"].verify(r)
            yield name,runs


def summarize(studies,out):
    rows = [r.results(batch["cpu"]) for batch in studies.values() for r in batch.values()]
    with (out/'Solvers.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    with (out/'Breaks.csv').open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(('case','solver','beam','part_a','node_a','part_b','node_b','first_sample_ms'))
        for name,batch in studies.items():
            for r in batch.values():
                nodes=r.members['nodes']
                for i,ms in r.broken.items():
                    a,b=(nodes[j] for j in r.scene['beams'][i])
                    writer.writerow((name,r.mode,i,a['group'],a['name'],b['group'],b['name'],ms))


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('previous',type=Path,nargs='?',help='also include earlier full wall and side post captures')
    args=p.parse_args()
    studies=dict(cases(args.root,args.previous))
    summarize(studies,args.root)
