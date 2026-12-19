"""Post-export guard for the three independent front hub seats."""
from pathlib import Path
import runpy
import unittest

inspect = runpy.run_path(str(Path(__file__).with_name('front_pickups.py')))['inspect']


class TestPickups(unittest.TestCase):
    def setUp(self):
        self.body = dict(tower=(.5,0,.8), fore=(.4,-.23,.25), aft=(.4,.25,.25))
        nodes = [['hub_fl_'+k, x, y, z] for k,x,y,z in [
            ('ai',.68,0,.34),('ao',.91,0,.34),('lo',.68,-.14,.26),('up',.68,0,.49)]]
        self.part = dict(nodes=[[]]+nodes,beams=[[]]+[
            [p[0],n,dict(beamSpring=3e6)] for p in nodes for n in self.body])

    def check(self):
        return inspect(self.body,self.part,'hub_fl',1)

    def test_distinct_mounts(self):
        self.assertEqual(self.check()['links'],12)

    def test_missing_or_repeated_grip(self):
        self.part['beams'].pop()
        with self.assertRaisesRegex(ValueError,'same three'):
            self.check()
        self.part['beams'].append(self.part['beams'][-1])
        with self.assertRaisesRegex(ValueError,'same three'):
            self.check()

    def test_no_axle_bracket(self):
        self.body['aft'] = (.40,-.1,.25)
        with self.assertRaisesRegex(ValueError,'bracketing'):
            self.check()

    def test_outboard_mount(self):
        self.body['fore'] = (.72,-.22,.25)
        with self.assertRaisesRegex(ValueError,'inboard'):
            self.check()

    def test_collapsed_directions(self):
        # At each x, z is fixed. The inner spindle shares that plane.
        self.body = dict(tower=(.32,0,.7),fore=(.55,-.3,.47),aft=(.55,.3,.47))
        with self.assertRaisesRegex(ValueError,'independent'):
            self.check()
