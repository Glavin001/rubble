"""Projection controls independent of the recorded vehicle."""
from pathlib import Path
import runpy
import unittest

import numpy as np


project = runpy.run_path(str(Path(__file__).with_name("bumper_stack.py")))["project"]


class BumperProjection(unittest.TestCase):
    def test_world_camera_and_vertical_fov(self):
        # From +X, screen right is -Z. The top edge is half the FOV.
        camera = dict(eye=[5, 2, 0], at=[0, 2, 0])
        edge = np.tan(np.deg2rad(27.5))
        hull = project(np.array([[4, 2, 0], [4, 2+edge, 0], [4, 2, -edge]]), camera)
        self.assertEqual(set(hull), {(640, 360), (640, 0), (1000, 360)})

    def test_skip_part_behind_camera(self):
        self.assertEqual(project(np.array([[0, 1, -1], [0, 1, 1]]),
                                 dict(eye=[0, 0, 0], at=[0, 0, 2])), [])
