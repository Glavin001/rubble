import runpy
import unittest
from pathlib import Path

import numpy as np

measure = runpy.run_path(str(Path(__file__).with_name("offset_wheels.py")))["measure"]


def sample(sign, degrees, aft=0):
    theta = np.radians(degrees)
    axle = np.array([np.cos(theta) * sign, np.sin(theta), 0.])
    centre = np.array([sign, 0, -aft])
    return np.array([[0, 0, 0], [0, 0, -1], [1, 0, 0],
                     centre - axle / 8, centre + axle / 8])


class HubTests(unittest.TestCase):
    def test_either_side_uses_outward_sign(self):
        for side in (-1, 1):
            local = np.stack([sample(side, 0), sample(side, 10, .15)])
            result = measure(local, [0, 1, 2], [3, 4], side)
            for key, value in dict(setbackMm=150, measuredCamberDeg=-10, alignedCamberDeg=-10,
                                   chassisCamberDeg=0, chassisErrorDeg=10, alignedErrorDeg=0).items():
                np.testing.assert_allclose(result[key], [0, value], atol=1e-5)

    def test_remove_spawn_alignment_in_rotating_frame(self):
        rot = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
        first = sample(1, 10)
        local = np.stack([first, first @ rot])
        result = measure(local, [0, 1, 2], [3, 4], 1)
        np.testing.assert_allclose(result['alignedErrorDeg'], [10, 10])
        np.testing.assert_allclose(result['alignedCamberDeg'], [0, -90])

    def test_no_direction_is_not_zero_error(self):
        local = np.stack([sample(1, 0)])
        local[0, 4] = local[0, 3]
        with self.assertRaisesRegex(ValueError, "Collapsed"):
            measure(local, [0, 1, 2], [3, 4], 1)


if __name__ == '__main__':
    unittest.main()
