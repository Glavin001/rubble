import runpy
import unittest
from pathlib import Path

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest('Reinforcement profiles require NumPy')

residual = runpy.run_path(str(Path(__file__).with_name('offset_residual.py')))


class ResidualTests(unittest.TestCase):
    def profile(self, released):
        return residual['profile'](
            ['outer', 'inner', 'free', 'far'], [.5, .2, .1, -.5], released, [0, 70, 120, 300],
            np.array([[0, 0, 0, 0], [700, 500, 400, 42], [500, 620, 1300, 60], [250, 350, 2900, -22]]),
            np.array([231, 340, 4000, -35]), np.array([230, 342, 7000, -36]))

    def test_outboard_peak_and_inboard_final_are_distinct(self):
        p = self.profile({'free'})
        self.assertEqual(p['excluded'], ['free'])
        self.assertEqual(p['all']['peak_mm'], dict(node='outer', value=700))
        self.assertEqual(p['left']['final_mm'], dict(node='inner', value=342))
        self.assertEqual(p['right']['final_mm']['value'], -36)
        self.assertEqual(p['retained'][0]['return_mm'], 470)
        self.assertEqual(p['retained'][1]['peak_ms'], 120)
        self.assertEqual(p['retained'][1]['at300_mm'], 350)
        self.assertEqual(p['retained'][1]['pre_power_mm'], 340)

    def test_steel_entirely_lost_is_unmeasured(self):
        p = self.profile({'outer', 'inner', 'free', 'far'})
        self.assertIsNone(p['all'])
        self.assertIsNone(p['right'])

    def test_launch_yaw_rotates_lateral_motion_into_world_z(self):
        rest = np.array([[1., 1., 1.], [1., 1., -1.], [-1., 1., 1.], [-1., 1., -1.], [.5, 0, 2.]])
        a = np.radians(.27)
        rotation = np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]])
        spawn = rest @ rotation + [4., 2., 10.]
        final = spawn.copy()
        final[-1] += np.array([.2, 0, -.6]) @ rotation
        roof = [0, 1, 2, 3]
        self.assertAlmostEqual(residual['launch_yaw'](rest, spawn, roof), .27)
        setback = residual['LOADS']['setback']
        self.assertAlmostEqual(setback(rest, final[None], roof, [4])[0, 0], 600)
        self.assertGreater(setback(spawn, final[None], roof, [4])[0, 0], 600.9)

    def test_missing_end_of_survey(self):
        with self.assertRaisesRegex(ValueError, 'samples'):
            residual['profile'](['left'], [.5], set(), [0, 50], np.ones((2, 1)), np.ones(1), np.ones(1))

    def test_disconnected_roof_missing_fragment_mass_and_reconnection(self):
        ids = ['roof', 'bar']
        def frame(node):
            pieces = [] if node is None else [dict(firstNode=node, nodeIds=[node], nodes=1, kg=1.)]
            record = dict(fragments=pieces, sampledAtS=0., bridgingTriangles=0, outsideMainKg=len(pieces))
            return dict(t=0., cars=[dict(retention=record)])

        def check(frames, masses=(1., 1.)):
            return residual['exclusions'](ids, ['roof'], np.array(masses), frames, 0)

        self.assertEqual(check([frame(None), frame(1)]), {'bar'})
        with self.assertRaisesRegex(ValueError, 'datum'):
            check([frame(0)])
        with self.assertRaisesRegex(ValueError, 'reattached'):
            check([frame(1), frame(None)])
        with self.assertRaisesRegex(ValueError, 'mass'):
            check([frame(1)], (1., 2.))
