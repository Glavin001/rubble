import copy
from pathlib import Path
import runpy
import unittest

import numpy as np

screen = runpy.run_path(str(Path(__file__).with_name('offset_pose_compare.py')))


class PoseOverlayTests(unittest.TestCase):
    def test_projection_draws_only_live_boundary_and_measured_width(self):
        camera = dict(eye=[0.,0.,2.], at=[0.,0.,0.], up=[0,1,0], fov=np.pi/2)
        m = dict(count=4, hood=[0,1,2,3], lengths={0:1.,1:2.}, nose=1, cowl=3,
                 lateral=np.array([1.,0.,-1.,0.]), tris=[([0,1,2],[0]),([0,2,3],[1])])
        car = dict(after=[-1,1,0, 1,1,0, 1,-1,0, -1,-1,0], beams=[1.,2.])
        draw = screen['projection']
        top = draw(car,m,camera,'009',0,True)
        self.assertEqual(top['interior'],[(0,2)])
        self.assertEqual(len(top['edges']),4)
        section = top['marks']['topSpanPct']
        self.assertAlmostEqual(section[1][0]-section[0][0],1/3,places=5)
        car['beams'][0]=-1.
        torn = draw(car,m,camera,'009',0,False)
        self.assertFalse(torn['interior'])
        self.assertTrue(all(1 not in e for e in torn['edges']))
        section = torn['marks']['topSpanPct']
        self.assertAlmostEqual(section[1][0]-section[0][0],1/6,places=5)
        close = draw(car,m,camera,'010',0,False)
        self.assertIsNone(close['marks']['closeLipTravelPx'])
        self.assertEqual(close['points'][0],[.25,.25])

    def test_no_extrapolation_and_key_identity(self):
        view = dict(size=[100,100],origin=[0,0],keys={'0':[[40,30],[50,20]],'20':[[30,10],[40,25]]})
        ref = screen['reference']
        self.assertTrue(ref(view,'004',0)['key'])
        self.assertFalse(ref(view,'004',10)['key'])
        self.assertEqual(ref(view,'004',20)['marks']['sideCrestRisePx'],[[.3,.1]])
        self.assertIsNone(ref(view,'004',21))

    def test_ruler_must_reproduce_the_score(self):
        rows = [dict(ms=0,topSpanPct=dict(cpu=100)),dict(ms=94,topSpanPct=dict(cpu=50))]
        run = dict(cars=dict.fromkeys(['striker','target'],dict(rows=rows)))
        def frame(x):
            return dict(cars=[dict(marks=dict(topSpanPct=[[.1,.2],[x,.2]]))]*2)
        views = {'009': [frame(.5),frame(.3)]}
        screen['check_marks'](views,run,'cpu')
        views['009'][1] = frame(.35)
        with self.assertRaisesRegex(ValueError,'Off-scale'):
            screen['check_marks'](views,run,'cpu')

    def test_reject_stale_draw_even_when_times_and_rig_still_match(self):
        run = dict(source='pose-hash', query='offset', groundGuard=True, rimGuard=True, rigDigest='rig')
        frames = [dict(ms=t,views={c:f'{c}-{t}' for c in screen['tracks']['CAMS']}) for t in screen['TIMES']]
        draw = dict(**run,renderer='Chrome WebGPU',backend='cpu',cameras={'004':1},frames=frames)
        film = dict(cameras=draw['cameras'])
        check = screen['check_draw']
        check(draw,run,film)
        stale = copy.deepcopy(frames)
        stale[-1]['views']['009'] = stale[-2]['views']['009']
        for diff in (dict(source='old'),dict(query='other'),dict(cameras={}),
                     dict(rimGuard=False),dict(frames=frames[::-1]),dict(frames=stale)):
            with self.assertRaisesRegex(ValueError,'Stale'):
                check(draw|diff,run,film)
