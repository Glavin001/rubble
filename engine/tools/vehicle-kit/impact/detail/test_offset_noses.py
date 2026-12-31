import copy
from pathlib import Path
import runpy
import unittest

noses = runpy.run_path(str(Path(__file__).with_name('offset_noses.py')))


class NoseTests(unittest.TestCase):
    def setUp(self):
        self.a = dict(rimTear=False, zero=12, clock='kick', rigDigest='rig', nodesHash='trace',
                      poses=['hash'], cameras={}, query='same', shots=[])
        for ms in noses['TIMES']:
            views = [dict(eye=[0,0,i], at=[0,0,0], fov=.5, up=[0,1,0], isolate=i,
                          image=f'nose-{i}-{ms}.jpg', hash='a') for i in (0,1)]
            self.a['shots'].append(dict(ms=ms, step=12+2*ms, isolated=views))
        self.b = copy.deepcopy(self.a)
        self.b['rimTear'] = True
        self.b['shots'][1]['isolated'][0]['hash'] = 'b'

    def test_render_change_only(self):
        self.assertEqual(len(noses['compare'](self.a,self.b)),10)
        for key in ('zero','poses','nodesHash','query','rigDigest','rimTear'):
            with self.subTest(key=key), self.assertRaises(ValueError):
                noses['compare'](self.a,dict(self.b,**{key:None}))

    def test_bad_images(self):
        for key in ('eye','isolate','image','hash'):
            other=copy.deepcopy(self.b)
            other['shots'][0]['isolated'][1][key]=None
            with self.subTest(key=key), self.assertRaises(ValueError):
                noses['compare'](self.a,other)
