import runpy
import unittest
from pathlib import Path

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest("Offset measurements require NumPy")

loads = runpy.run_path(str(Path(__file__).with_name("offset_loads.py")))
damage = runpy.run_path(str(Path(__file__).with_name("offset_damage.py")))


class OffsetTests(unittest.TestCase):
    def test_paired_onset_rejects_one_car_braking(self):
        v = np.array([[10, 0], [9, 0], [9, .01], [8.98, .03]])
        self.assertEqual(loads["onset"](v, 1000), 3)
        with self.assertRaises(ValueError):
            loads["onset"](v[:3], 1000)

    def test_rotating_target_with_only_one_bar_end_crushed(self):
        ref = np.array([[0.,0,0], [1,0,0], [0,1,0], [0,0,1], [1,0,2], [-1,0,2]])
        p = ref.copy()
        p[4,2] -= .45
        turn = np.array([[0.,0,1],[0,1,0],[-1,0,0]])
        samples = np.stack([ref, p@turn + [8., 2., -10.]])
        result = loads["setback"](ref, samples, [0,1,2,3], [4,5])
        np.testing.assert_allclose(result, [[0,0],[450,0]], atol=1e-8)

    def test_shift_origin_before_testing_travel(self):
        track = [dict(ms=i, m=i*.04) for i in range(-2,5)] + [None]
        values = damage['travel'](track, -1.5)
        self.assertEqual(values, [1.5, 2.5, None, None, None])
        with self.assertRaises(ValueError):
            damage['travel'](track, -3)
