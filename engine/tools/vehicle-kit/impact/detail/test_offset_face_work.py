"""Guards for the paired fender audit. No recordings or GPU needed."""
from pathlib import Path
import runpy
import unittest

try:
    import numpy as np
    from PIL import Image
except ImportError:
    raise unittest.SkipTest('Fender audit needs NumPy and Pillow')

audit = runpy.run_path(str(Path(__file__).with_name('offset_face_work.py')))


class TestFaceWork(unittest.TestCase):
    def test_windows_include_zero_and_do_not_reuse_ticks(self):
        ticks = np.arange(601)/2
        parts = [ticks[audit['interval'](lo,hi)] for lo,hi in audit['WINDOWS']]
        np.testing.assert_array_equal(ticks,np.concatenate(parts))
        self.assertEqual([p[0] for p in parts],[0,42.5,94.5,170.5])
        with self.assertRaises(ValueError):
            audit['interval'](0,94.1)

    def test_previous_queue_and_current_cc_are_combined_once(self):
        rows = [dict(restartNs=[0]*3,beamNs=[0]*3,nextPairNs=[],nextNonPairNs=[0]*3,
                     centredDamping=False,ccDv=[]) for _ in range(3)]
        rows[0]['nextPairNs'] = [[0,[10,0,0]]]
        rows[1]['ccDv'] = [[0,[-1,0,0]]]
        v = np.zeros((3,1,3))
        v[1:,:,0] = 4
        for speed in [0.,17.]:
            cars = [dict(v=v+speed,mass=np.array([2.])),
                    dict(v=v+speed+3.,mass=np.array([1.]))]
            drift = audit['frame_velocity'](cars)
            np.testing.assert_allclose(drift,speed+1)
            work,rem = audit['WORK']['split'](rows,cars[0]['mass'],cars[0]['v']-drift)
            np.testing.assert_array_equal(work['ordinary'][:,0],[10,0])
            np.testing.assert_array_equal(work['continuous'][:,0],[-2,0])
            np.testing.assert_array_equal(rem,0)
            self.assertEqual(sum(work.values()).sum(),8)

    def test_peer_and_ends_are_independent_of_authored_order(self):
        normal = dict(beamType='|NORMAL',breakGroup='bolt')
        doc = {'skin':dict(nodes=[[],['a']],beams=[[],['a','b',normal],
                                                          ['c','a',normal],['a','s',dict(beamType='|SUPPORT')]]),
               'body':dict(nodes=[[],['b'],['s']]), 'cover':dict(nodes=[[],['c']])}
        rows = audit['ties'](doc,{'a'},[['a','c',10.5]])
        self.assertEqual([(x['peer'],x['lostMs']) for x in rows],[('body',None),('cover',10.5)])
        with self.assertRaises(ValueError):
            audit['ties'](doc,{'a'},[['a','c',10.5],['c','a',11]])

    def test_extension_is_3d_and_independent_of_area(self):
        p = np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1.]])
        x = np.stack([p,p])
        x[1,3,2] = 1.7
        x[1] += [10,5,6]
        area,extension = audit['geometry'](x,p,[0,1,2],[0,3])
        np.testing.assert_allclose(area,[1,1])
        np.testing.assert_allclose(extension,[0,.7])
        with self.assertRaises(ValueError):
            audit['geometry'](x,p,[0,0,2],[0,3])

    def test_only_active_nodes_and_finite_face(self):
        p = np.array([[0,0,0],[1,0,0],[0,1,0]])
        q = np.array([[0,0,0],[2,0,0],[.1,.1,.02]])
        rows = audit['nearest'](p,q,np.array([[0,0,0],[1,1,1],[1,1,1]]),list('abc'))
        self.assertEqual(rows,[dict(node='c',gapMm=20),dict(node='b',gapMm=1000)])

    def test_ranking_does_not_split_or_sum_shared_nodes(self):
        f = [list('abc'),list('bcd')]
        work = np.array([[2,-5,0,1]])
        rows = audit['rank'](f,list('abcd'),work)
        self.assertEqual([r['ordinaryJ'] for r in rows],[-4,-3])
        with self.assertRaises(ValueError):
            audit['rank'](f+[list('cba')],list('abcd'),work)
