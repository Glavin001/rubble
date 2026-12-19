import runpy
import unittest
from pathlib import Path

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest('Station registration requires NumPy')

stations = runpy.run_path(str(Path(__file__).with_name('offset_stations.py')))
measure = stations['measure']


class StationTests(unittest.TestCase):
    def setUp(self):
        self.ids = stations['CABIN'] + [stations['REAR']] + sum(stations['SITES'].values(), [])
        self.ref = np.zeros((len(self.ids), 3))
        self.ref[:8] = [(x, y, z) for y in (0, 1) for z in (1, 2) for x in (1, -1)]
        self.ref[9:, 2] = 4

    def test_opposing_target_turns_and_bumper_peels(self):
        post = self.ref.copy()
        post[self.ids.index('bpfs3l'), 2] -= .54
        post[self.ids.index('bpfs3r'), 2] += .095
        post[self.ids.index('bpbeam_f0r'), 2] -= .032
        rotation = np.array([[0.,0,1],[0,1,0],[-1,0,0]])
        samples = np.stack([self.ref @ rotation @ rotation, post @ rotation + [5,2,1]])
        result = measure(self.ids,self.ref,samples)
        self.assertEqual(result['bumper_left'][0]['setback_mm'],540)
        self.assertEqual([p['setback_mm'] for p in result['bumper_right']],[-95,32])
        self.assertEqual(result['engine'][0]['setback_mm'],0)

    def test_rear_datum_and_reject_incompatible_template(self):
        samples = np.stack([self.ref, self.ref])
        samples[1,8,2] += .01
        self.assertEqual(measure(self.ids,self.ref,samples)['engine'][0]['setback_mm'],10)
        samples[0,-1,2] += .02
        with self.assertRaisesRegex(ValueError, 'launch'):
            measure(self.ids,self.ref,samples)

    def test_detached_cover_does_not_report_twenty_metres_of_crush(self):
        samples = np.stack([self.ref,self.ref])
        index = self.ids.index('bpfs3l')
        samples[1,index,2] += 20
        points = measure(self.ids,self.ref,samples)
        retention = dict(fragments=[dict(nodeIds=[index], kg=1.)],outsideMainKg=1.)
        mass = np.ones(len(self.ids))
        stations['mark_fragments'](points,self.ids,mass,retention)
        cover, steel = points['bumper_left']
        self.assertIsNone(cover['setback_mm'])
        self.assertEqual(cover['travel_mm'],-20000)
        self.assertEqual(steel['setback_mm'],0)
        retention['outsideMainKg'] = 2.
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            stations['mark_fragments'](points,self.ids,mass,retention)
        retention['fragments'].append(dict(nodeIds=[0],kg=1.))
        with self.assertRaisesRegex(ValueError, 'datum'):
            stations['mark_fragments'](points,self.ids,mass,retention)

    def test_signed_steel_range_ignores_flying_steel_and_rejects_other_surveys(self):
        row = dict(vehicleCommentary='DPD1-6=CMM OF BUMPER REINFORCEMENT', maximumCrushDistance='500')
        for k,v in zip('One Two Three Four Five Six'.split(), [-30,90,110,380,500,460]):
            row['damageProfileDistances'+k] = str(v)
        post = self.ref.copy()
        post[self.ids.index('bpbeam_f0l'),2] -= 12
        post[self.ids.index('bpbeam_f0r'),2] += .07
        post[self.ids.index('bpbeam_f1c'),2] -= .25
        fragments = [dict(nodes=['bpbeam_f0l'])]
        def run():
            return stations['reinforcement'](self.ids,self.ref,post,stations['CABIN'],fragments,row)
        self.assertEqual(run()['survey_range_mm'],530)
        self.assertEqual(run()['attached_range_mm'],320)
        self.assertEqual([r['setback_mm'] for r in run()['nodes']],[None,-70,250])
        fragments[0]['nodes'].append('bpbeam_f0r')
        self.assertIsNone(run()['attached_range_mm'])
        row['maximumCrushDistance'] = '600'
        with self.assertRaisesRegex(ValueError,'Bad reinforcement'):
            run()
        row['vehicleCommentary'] = 'cover'
        with self.assertRaisesRegex(ValueError,'Unverified'):
            run()
