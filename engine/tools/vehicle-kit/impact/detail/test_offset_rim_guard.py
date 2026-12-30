"""Synthetic log and pairing checks. No vehicle, GPU or movies required."""
import hashlib
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest

G = runpy.run_path(str(Path(__file__).with_name('offset_rim_guard.py')))
QUERY = 'pairTest=offset&startKmh=115'
DIGEST = 'a'*64


def fixture(on):
    rows = [f'"{DIGEST}"  "{QUERY}"']
    for t in range(301):
        for i in (0,1):
            data = dict(hd1c=[t+5,t+9], hd2c=[t*.5,0], hd3l=[1+t,7-t], hd0l=[1,4])
            rows.append(json.dumps(dict(motion_mm=data,car=i,half_steps=t,ms=t/2)))
    rows.append(json.dumps(dict(steps=560,initial_ke_j=1e5,impulse_work_j=-999.,
        unresolved=0,peak_sampled_crossings=0,end_phase='brake',velocity_mode=False,
        drive=[dict(hub_axles=False)]*2)))
    wall = 'Some(TyreWall { contacts: 2, impulse_ns: DVec3(0.0, -4.0, 0.0), removed_j: 42.0 })'
    for i in (0,1):
        rows.append(f'rim {i} mm [{"-1.49e-5" if on else -99}, 0.3, 4.5, 99] ground '
                    + (wall if on else 'None'))
    rows.append(json.dumps(dict(peak_mechanical_gain_j=0, beam_dissipation_j=4400.)))
    rows.append('test setback::compact::compact_hood ... ok')
    return '\n'.join(rows)


class RimReview(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        trial = self.root/'example'
        (trial/'film').mkdir(parents=True)
        raw = json.dumps(dict(rigDigest=DIGEST,query=QUERY,data=[dict(t=.28,phase='brake')])).encode()
        self.nodes = trial/'offset.nodes.json'
        self.nodes.write_bytes(raw)
        b = dict(rigDigest=DIGEST,nodesHash=hashlib.sha256(raw).hexdigest(),
                 assembly='subcompact',launchKmh=115.,coverOverlap=.5)
        (trial/'film/budget.json').write_text(json.dumps(b))
        self.off, self.on = [self.root/f'ground-example-{i}.log' for i in range(2)]
        self.off.write_text(fixture(False))
        self.on.write_text(fixture(True))

    def compare(self):
        return G['compare'](self.root,self.root,'example')

    def test_preserve_signed_gap_work_motion_and_clock(self):
        G['build'](self.root,self.root,self.root,['example'])
        pair = json.loads((self.root/'rim-review.json').read_text())['example']
        self.assertEqual(pair['cpuKick'],260)
        self.assertEqual(pair['control']['rims'][1]['depthMm'],99)
        self.assertEqual(pair['guard']['rims'][0]['depthMm'],1.49e-5)
        self.assertEqual(pair['guard']['rims'][0]['removedJ'],42)
        self.assertEqual(pair['guard']['samples'][1][188],[94,188,188,-188])
        self.assertEqual(pair['guard']['summary']['impulse_work_j'],-999)
        html = (self.root/'index.html').read_text()
        self.assertIn('50% bumper overlap',html)
        self.assertEqual(html.count('<polyline'),4)

    def test_settings_and_rim_assertion(self):
        for replacement in ['None','-1.1e-2','NaN']:
            with self.subTest(replacement=replacement):
                if replacement=='None':
                    self.on.write_text(fixture(False))
                else:
                    self.on.write_text(fixture(True).replace('-1.49e-5',replacement))
                with self.assertRaises(ValueError):
                    self.compare()

    def test_dropped_sample_or_failed_test(self):
        data = fixture(True).splitlines()
        for rows in (data[:-1], data[:35]+data[36:], data[:-5]+data[-4:]):
            self.on.write_text('\n'.join(rows))
            with self.assertRaises(ValueError):
                self.compare()

    def test_no_mixing_or_stale_launch(self):
        for a,b in ((QUERY,QUERY+'&pairX=.1'), ('"steps": 560','"steps": 561'),
                    ('"hub_axles": false','"hub_axles": true'), ('[5, 9]','[6, 9]')):
            with self.subTest(field=a):
                self.on.write_text(fixture(True).replace(a,b))
                with self.assertRaises(ValueError):
                    self.compare()
        self.nodes.write_bytes(b'{}')
        with self.assertRaisesRegex(ValueError,'Stale'):
            self.compare()


if __name__=='__main__':
    unittest.main()
