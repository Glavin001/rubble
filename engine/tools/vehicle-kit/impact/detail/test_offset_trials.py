import hashlib
import json
from pathlib import Path
import runpy
import tempfile
import unittest

trials = runpy.run_path(str(Path(__file__).with_name("offset_trials.py")))


class TrialTests(unittest.TestCase):
    def test_both_cars_and_time_cut(self):
        series = {k: [v]*61 for k,v in dict(sinceKickMs=0, contactKj=-3, pairWorkKj=-2,
            workKj=-1, restReleaseKj=1, breakReleaseKj=.5, totalChangeKj=-5,
            positionKj=1,otherKj=-1.5,residualKj=-.5, pairNs=0, barMm=12, vz=2).items()}
        car = dict(series=series, sites={"bumper_F_bolt_1":dict(released=0),
            "hood_latch":dict(released=.5)}, breaks=[["bpf1","bpf2",0],["bpf2","bpf3",1]])
        budget = dict(cars=[car,car])
        row, = trials['stats'](budget,[0])
        self.assertEqual(row['contactKj'], -6)
        for c in row['cars']:
            self.assertEqual(c['clips'], ["bumper_F_bolt_1"])
            self.assertEqual((c['hood'], c['strips']), ([],1))
        for k in ['sinceKickMs','residualKj','pairNs','pairWorkKj','positionKj']:
            series[k][60] += 1
            with self.assertRaises(ValueError):
                trials['stats'](budget,[0])
            series[k][60] -= 1

    def test_stale_camera_or_wrong_impact_clock(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            film=root/'film'
            film.mkdir()
            (root/'offset.nodes.json').write_bytes(b'{}')
            digest=hashlib.sha256(b'{}').hexdigest()
            info=dict(trial=True, clock='opposed-5Ns', zero=81, kickStep=81,
                      rigDigest='test',nodesHash=digest)
            (film/'budget.json').write_text(json.dumps(info))
            shots=[]
            for ms in (0,20,42,64,94,134,145,170,250,300):
                step=81+2*ms
                views={cam:digest for cam in trials['CAMS']}
                for cam in views:
                    (film/f'{cam}-{ms}.jpg').write_bytes(b'{}')
                shots.append(dict(ms=ms,step=step,tracks=[dict(step=step)]*2,views=views))
            (film/'trial.json').write_text(json.dumps(dict(info,shots=shots)))
            trials['verify'](root)
            (film/'010-145.jpg').write_bytes(b'wrong')
            with self.assertRaisesRegex(ValueError,'Stale camera'):
                trials['verify'](root)
            (film/'budget.json').write_text(json.dumps(dict(info,kickStep=82)))
            with self.assertRaisesRegex(ValueError,'clock'):
                trials['verify'](root)
