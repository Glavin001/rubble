"""C009 disk controls. No local recordings or external assets required."""
import copy
import hashlib
import json
from pathlib import Path
import runpy
import tempfile
import unittest

import numpy as np

HERE = Path(__file__).parent
disk = runpy.run_path(str(HERE / 'offset_disk.py'))
locate = disk['locate']


def target(image, centre, sign, r=7):
    y,x = np.indices(image.shape)
    x,y = x-centre[0],y-centre[1]
    fit = np.deg2rad(18)
    a,b = x*np.cos(fit)+y*np.sin(fit), y*np.cos(fit)-x*np.sin(fit)
    bright = np.clip(a,-1,1) * np.clip(b,-1,1) * sign
    inside = x*x+y*y <= r*r
    image[inside] = (140+95*bright[inside]).astype(np.uint8)


def row(origin, angle, retreat=0, spacing=45):
    axis = disk['unit'](angle)
    roof = np.asarray(origin)
    rear = roof-axis*(200-retreat)
    return dict(roof=roof, angleDeg=angle, roofDiskDeg=angle+1, rear=rear,
                front=rear-axis*spacing, tape=[rear+axis*5,rear-axis*75], shoulderPx=87)


class Disks(unittest.TestCase):
    def test_rotated_quadrant_centres_with_reversed_polarity(self):
        for sign in [1, -1]:
            image = np.full((80,100), 94, np.uint8)
            centre = [43.3,39.1]
            target(image,centre,sign)
            found,score = locate(image,[38,45],6,sign)
            self.assertLess(np.linalg.norm(found-centre),0.5)
            self.assertGreater(score,35)
            with self.assertRaises(ValueError):
                locate(image,[38,45],6,-sign)

    def test_missing_ambiguous_or_offscreen_marker_fails_closed(self):
        image = np.full((80,100), 170, np.uint8)
        with self.assertRaisesRegex(ValueError,'Missing'):
            locate(image,[50,40],6,1)
        for x in (42,58):
            target(image,[x,40],1)
        with self.assertRaisesRegex(ValueError,'ambiguous'):
            locate(image,[50,40],6,1)
        with self.assertRaisesRegex(ValueError,'Offscreen'):
            locate(image,[6,40],6,1)

    def test_motion_and_shortening_are_distinct(self):
        start = row([600,350],12)
        end = row([755,360],25,retreat=40)
        end['shoulderPx'] /= 2
        result = disk['metrics'](end,start)
        self.assertEqual(result['rearRetreatPct'],20.)
        self.assertLess(result['rearRangePct'][0],20.)
        self.assertGreater(result['rearRangePct'][1],20.)
        self.assertEqual(result['markerSpanPct'],100.)
        self.assertEqual(result['tapeSpanPct'],100.)
        self.assertEqual(result['shoulderPct'],50.)
        shorter = disk['metrics'](row([720,310],30,spacing=36),start)
        self.assertEqual(shorter['rearRetreatPct'],0.)
        self.assertEqual(shorter['markerSpanPct'],80.)

    def test_reject_wrong_source_vehicle_pose_movie_or_clock(self):
        source = json.loads((HERE/'7371-target.json').read_bytes())
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            movies = {}
            for cam in ('009','010'):
                content = cam.encode()
                (folder/f'film-{cam}.mp4').write_bytes(content)
                movies[cam] = dict(source=source[cam]['source'],zero=source[cam]['zero'],
                                   hash=hashlib.sha256(content).hexdigest())
            frames = [None]*115
            for ms in disk['KEYS']:
                ref = disk['SECTION']['tracks']['reference'](source['009'],ms)
                frames[20+ms] = dict(ms=ms,step=742+ms*2,views={'009':dict(ref=ref)})
            film = dict(movies=movies,zero=742,cameras={},nodesHash='pose',
                        rigDigest='trial',count=len(frames))
            hood = dict(film,source=source,role='target',car=1,frames=frames)
            motion = dict(nodesHash='pose',zero=742,movie=movies['009']['hash'])
            verify = disk['verify']
            verify(folder,film,hood,motion)
            for key,value in [('car',0),('nodesHash','other'),('rigDigest','other'),('zero',741)]:
                with self.assertRaises(ValueError):
                    verify(folder,film,dict(hood,**{key:value}),motion)
            stale = copy.deepcopy(hood)
            stale['frames'][62]['views']['009']['ref']['key'] = False
            with self.assertRaisesRegex(ValueError,'trace'):
                verify(folder,film,stale,motion)
            (folder/'film-010.mp4').write_bytes(b'wrong')
            with self.assertRaisesRegex(ValueError,'C010'):
                verify(folder,film,hood,motion)


if __name__ == '__main__':
    unittest.main()
