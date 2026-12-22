"""Control the width, yaw, scale and live topology independently of a movie."""
import math
from pathlib import Path
import runpy
import unittest

mod = runpy.run_path(str(Path(__file__).with_name('offset_section.py')))
measure = mod['measure']


def fixture(taper=0):
    source = dict(size=[200, 100], origin=[100, 50], source='camera', zero=22, keys={})
    movie = dict(hash='paired', source='camera', zero=22)
    hood = dict(car=1, role='target', movies={'009': movie}, source={'009': source},
                nodesHash='rig', zero=100, frames=[None]*115)
    motion = dict(movie='paired', nodesHash='rig', zero=100,
                  real=dict(cars=[[], [None]*115]), sim=dict(cars=[[], [None]*115]))
    for ms in (0, 94):
        def point(x, y, side):
            # The two halves yaw in opposite directions and have different origins.
            angle = (35 if side == 'real' else -25) if ms else 0
            motion[side]['cars'][1][ms+20] = dict(ms=ms, angle=angle)
            c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
            shift = 15 if ms and side == 'real' else 0
            return [x*c-y*s+shift, y*c+x*s]

        lip = -20 + (taper if ms else 0)
        # Cowl centre 8, engaged rear corner 6. The oncoming edge
        # moves inwards linearly from the nose to the struck side.
        source['keys'][str(ms)] = [point(x, y, 'real') for x, y in [
            (20,-10), (0,-10), (-20,-10), (-20,0), (lip,10),
            (10,10), (20,10), (20,5), (20,0), (20,-5)]]
        nodes = []
        for x, y in [(20,10), (20,0), (-20,0), (lip,10)]:
            u, v = point(x, y, 'sim')
            nodes.append([0.5+u/200, 0.5+v/100])
        view = dict(nodes=nodes, tape=[nodes[1]], ref=mod['tracks']['reference'](source, ms))
        hood['frames'][ms+20] = dict(ms=ms, step=100+2*ms, views={'009': view},
                                    triangles=[[0,1,2], [2,3,0]])
    return hood, motion


class SectionTests(unittest.TestCase):
    def test_yaw_and_translation_cancel_in_nonsquare_movie(self):
        result = measure(*fixture())
        for name in ('real', 'live'):
            self.assertEqual(result[name+'RangePct'], [100., 100.])
            (x0,y0),(x1,y1) = result[name+'Line']
            self.assertAlmostEqual(math.hypot((x1-x0)*200,(y1-y0)*100), 40., places=3)
            self.assertEqual(y1 > y0, name == 'real')

    def test_taper_and_retired_face(self):
        hood, motion = fixture(20)
        result = measure(hood, motion)
        for name in ('real', 'live'):
            self.assertEqual([r[name+'Pct'] for r in result['rows']], [80.,75.,70.])
            self.assertEqual(result[name+'Pct'], 75.)
            self.assertEqual(result[name+'RangePct'], [70.,80.])
        hood['frames'][114]['triangles'].pop()
        self.assertEqual(measure(hood, motion)['livePct'], 50.)
        hood['frames'][114]['triangles'].clear()
        with self.assertRaisesRegex(ValueError, 'No shoulder'):
            measure(hood, motion)

    def test_reject_stale_or_inferred_data(self):
        with self.assertRaisesRegex(ValueError, 'measured'):
            measure(*fixture(), ms=42)
        for mutate in [lambda h,m: m.update(movie='other'), lambda h,m: h.update(car=0),
                       lambda h,m: m['real']['cars'][1].pop(),
                       lambda h,m: m['sim']['cars'][1].__setitem__(114, None),
                       lambda h,m: h['frames'][114].update(step=1),
                       lambda h,m: m['sim']['cars'][1][114].update(ms=93),
                       lambda h,m: h['frames'][114]['views']['009']['ref'].update(key=False),
                       lambda h,m: h['frames'][114]['triangles'][0].append(-1)]:
            hood, motion = fixture()
            mutate(hood, motion)
            with self.assertRaises(ValueError):
                measure(hood, motion)


if __name__ == '__main__':
    unittest.main()
