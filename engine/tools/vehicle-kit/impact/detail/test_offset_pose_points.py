import hashlib
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest

import numpy as np

points = runpy.run_path(str(Path(__file__).with_name('offset_pose_points.py')))


class PosePointTests(unittest.TestCase):
    def test_lowest_rim_and_axle_direction(self):
        axle = np.array([[0., .1, 0.], [.8, .7, 0.]])
        # Horizontal radius vector projected onto the road normal is .8*r.
        # Axial contribution is .6*half_width. Flipping the axle is immaterial.
        for ends in [axle, axle[::-1]]:
            low = points['bottom'](ends, .2, .2)
            np.testing.assert_allclose(low, [.4-.08+.12, .4-.06-.16, 0])
        upright = np.array([[0., .1, 0.], [0., .7, 0.]])
        np.testing.assert_allclose(points['bottom'](upright, .2, .2), [0., .3, 0.])
        with self.assertRaisesRegex(ValueError, 'Collapsed'):
            points['bottom'](upright*0, .2, .2)

    def test_road_is_world_vertical_and_close_camera_is_square(self):
        camera = dict(eye=[0., 0., 2.], at=[0., 0., 0.], up=[0, 1, 0], fov=np.pi/2)
        point = np.array([1., -.125, 0.])
        for cam, x in [('004', 1024), ('010', 768)]:
            result = points['overlay'](point, cam, camera)
            np.testing.assert_allclose(result['floor'], [x, 512])
            np.testing.assert_allclose(result['uv'], [x, 544])
            self.assertEqual(result['mm'], -125)

    def test_source_hash_and_clock_bind_points_to_photos(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'cpu.json'
            shared = dict(rigDigest='rig', query='launch', groundGuard=False, rimGuard=False)
            car = dict(after=[0, .11, 0, .4, .11, 0, .2, -.02, 0])
            path.write_text(json.dumps(dict(**shared, frames=[dict(ms=0, cars=[car, car])])))
            run = dict(**shared, source=hashlib.sha256(path.read_bytes()).hexdigest(), frames=[dict(ms=0)])
            wheel = ('FL', [0, 1], .2, .2, .3)

            def read(**updates):
                return points['landmarks'](path, run | updates, 3, 2, wheel)

            np.testing.assert_allclose(read()[0, :, :, 1], [[-.02, -.09], [-.02, -.09]])
            for diff in (dict(source='bad'), dict(groundGuard=True), dict(frames=[dict(ms=1)])):
                with self.assertRaises(ValueError):
                    read(**diff)
            (path.parent/'files.json').write_text('[]')
            with self.assertRaisesRegex(ValueError, 'Wrong rig'):
                points['measurements'](path.parent, [path], [run])
