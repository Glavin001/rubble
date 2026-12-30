import json
from pathlib import Path
import runpy
import tempfile
import unittest

import numpy as np

report = runpy.run_path(str(Path(__file__).with_name('offset_stack.py')))
stack = report['stack']


class StackingTests(unittest.TestCase):
    def setUp(self):
        self.flat = np.array([[0.,0.,0.],[100.,0.,0.],[0.,0.,100.]])
        self.faces = [[[0,1,2]],[[2,1,0]]]

    def test_shared_area_only_compares_matching_xz(self):
        raised = self.flat+[20,40,30]
        r = stack([self.flat,raised],self.faces)
        self.assertEqual(r['areaCm2'],12.5)
        self.assertEqual(r['localXZmm'],[[20,30],[70,80]])
        self.assertEqual(r['depthMm'],50)
        self.assertEqual(r['bAbovePct'],100)
        self.assertEqual(r['meanBminusAMm'],40)
        self.assertEqual(stack([raised,self.flat],self.faces)['meanBminusAMm'],-40)
        self.assertEqual(stack([self.flat,raised+[0,0,50]],self.faces)['pairs'],0)

    def test_crossing_has_exact_split_area_and_signed_moment(self):
        tilted = self.flat.copy()
        tilted[:,1]=[-50,50,-50]
        r = stack([self.flat,tilted],self.faces)
        self.assertEqual(r['bAbovePct'],25)
        self.assertEqual(r['aAbovePct'],75)
        self.assertEqual(r['crossingPairs'],1)
        self.assertAlmostEqual(r['meanBminusAMm'],-50/3,places=3)

    def test_two_layers_are_not_a_crossing(self):
        sheets = np.vstack([self.flat+[0,1,0],self.flat-[0,1,0]])
        r = stack([self.flat,sheets],[self.faces[0],[[0,1,2],[3,4,5]]])
        self.assertEqual(r['areaCm2'],100)
        self.assertEqual(r['crossingPairs'],0)
        self.assertEqual(r['bAbovePct'],50)
        self.assertEqual(r['meanBminusAMm'],0)

    def test_vertical_dead_and_coplanar(self):
        vertical = self.flat[:,[0,2,1]]
        self.assertEqual(stack([self.flat,vertical],self.faces)['pairs'],0)
        self.assertEqual(stack([self.flat,self.flat],[[],self.faces[1]])['pairs'],0)
        r = stack([self.flat,self.flat],self.faces)
        self.assertEqual(r['bAbovePct']+r['aAbovePct'],0)

    def test_rejects_unknown_rig_or_repeated_time(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'pose.json'
            for digest, times in [('stale',[0,20,42]),('rig',[0,20,20,42])]:
                path.write_text(json.dumps(dict(rigDigest=digest,frames=[dict(ms=t) for t in times])))
                with self.assertRaisesRegex(ValueError,'rig or sparse'):
                    report['cpu'](dict(digest='rig'),path,None)
