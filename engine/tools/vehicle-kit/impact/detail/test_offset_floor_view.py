from pathlib import Path
import runpy
import unittest

view = runpy.run_path(str(Path(__file__).with_name('offset_floor_view.py')))


class FloorView(unittest.TestCase):
    def test_reject_mixed_capture_or_camera(self):
        film = dict(cameras={'009': 'overhead'})
        trial = dict(film, zero=718, nodesHash='x', rigDigest='y')
        data = dict(nodesHash='x', rigDigest='y', kickStep=718, sinceKickMs=view['MS'],
                    approachKmh=112.2, coverOverlap=.535)
        check = view['validate']
        check(trial,film,data)
        for k in data:
            with self.subTest(field=k), self.assertRaises(ValueError):
                check(trial,film,dict(data,**{k:0}))
        with self.assertRaisesRegex(ValueError,'cameras'):
            check(trial,dict(cameras={}),data)
