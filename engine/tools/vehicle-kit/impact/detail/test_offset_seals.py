"""The diagnostic measures only the elastic contribution in the world vertical."""
from pathlib import Path
import runpy
import unittest

import numpy as np

tool = runpy.run_path(str(Path(__file__).with_name('offset_seals.py')))
reaction = tool['reaction']


class SealTests(unittest.TestCase):
    def test_push_only_and_sign_after_rotation(self):
        # Full length 0.5 m, then compressed by 50 mm or extended by 50 mm.
        arm = np.array([[.3, .4, 0], [.3, -.4, 0], [.4, .3, 0]])
        delta = np.array([arm * .9, arm * 1.1, arm[:, [0, 2, 1]] * .9, -arm * .9])
        force = reaction(arm, delta, np.array([1e5, 1e5, 2e5]))
        np.testing.assert_allclose(force, [[4000, -4000, 6000], [0]*3, [0]*3, [-4000, 4000, -6000]])

    def test_corrupt_survey(self):
        unit = np.array([[0., 1., 0.]])
        for invalid in (0., float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                reaction(unit, np.array([[0., invalid, 0.]]), 1e5)
            with self.assertRaises(ValueError):
                reaction(unit, unit, invalid)

    def test_same_exposure_policy_and_overlap(self):
        base = dict(cameras={'004':1}, query='sheetFracture=1', rimTear=False)
        trial = dict(base, renderQuery='sheetFracture=1&rimTear=0')
        tool['matched_controls'](base, trial)
        for different in (dict(base, rimTear=True), dict(base, cameras={'004':2}),
                          dict(base, query='sheetFracture=1&overlap=0.5'),
                          dict(cameras=base['cameras'], query=base['query'])):
            with self.assertRaises(ValueError):
                tool['matched_controls'](different, trial)
