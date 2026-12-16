"""Do not pair movies with another launch, time origin or roof symbol."""
import json
from pathlib import Path
import runpy
import tempfile
import unittest

import numpy as np

HERE = Path(__file__).parent
replay = runpy.run_path(str(HERE/'offset_replay.py'))
marker = runpy.run_path(str(HERE/'offset_motion.py'))['initial_marker']


class Replay(unittest.TestCase):
    def test_only_link_matching_rolling_movie(self):
        select = runpy.run_path(str(HERE/'offset_trials.py'))['matched_movie']
        with tempfile.TemporaryDirectory() as name:
            study = Path(name)
            for folder in ('road','brace','rim'):
                out = study/folder
                out.mkdir()
                (out/'match.json').write_text(json.dumps(dict(rigDigest=folder,zero=718)))
                self.assertIsNone(select(study,dict(rigDigest=folder,zero=718)))
                (out/'index.html').touch()
                self.assertEqual(select(study,dict(rigDigest=folder,zero=718)),folder)
                self.assertIsNone(select(study,dict(rigDigest=folder,zero=719)))

    def test_shifted_and_ambiguous_symbols(self):
        im = np.zeros((768,1152))
        y,x = np.mgrid[-16:17,-16:17]
        im[200:233,245:278] = 220*(x*y < 0)
        pos,_,_ = marker(im,[201,216],0,-1)
        np.testing.assert_allclose(pos, [261,216], atol=.5)
        im[200:233,185:218] = im[200:233,245:278]
        with self.assertRaisesRegex(ValueError, 'Ambiguous'):
            marker(im,[201,216],0,-1)

    def test_rolling_match(self):
        with tempfile.TemporaryDirectory() as name:
            run = Path(name)
            raw, dest = run/'film', run/'fast'
            raw.mkdir()
            dest.mkdir()
            (run/'offset.nodes.json').write_text('{}')
            meta = dict(rigDigest='kit', nodesHash=replay['digest'](run/'offset.nodes.json'),
                        zero=30, cameras=['004','009','010'])
            movies = {}
            for cam in meta['cameras']:
                path = dest/f'film-{cam}.mp4'
                path.write_text(cam)
                movies[cam] = dict(hash=replay['digest'](path))
            wheel = dict(firstTreadMm=0)
            budget = dict(meta, kickStep=30, launchKmh=115, approachKmh=112,
                          cars=[dict(spawnRims=dict.fromkeys('abcd',wheel))]*2)
            (raw/'film.json').write_text(json.dumps(dict(meta, clock='opposed-5Ns')))
            (dest/'film.json').write_text(json.dumps(dict(meta, count=321, movies=movies)))
            (dest/'motion.json').write_text(json.dumps(dict(meta, movie=movies['009']['hash'])))

            def check():
                (raw/'budget.json').write_text(json.dumps(budget))
                return replay['verify'](run,dest)['film']['approachKmh']

            self.assertEqual(check(),112)
            wheel['firstTreadMm'] = -1
            with self.assertRaisesRegex(ValueError,'height'):
                check()
            wheel['firstTreadMm'] = 0
            budget['kickStep'] += 1
            with self.assertRaisesRegex(ValueError,'Mismatched'):
                check()
            budget['kickStep'] -= 1
            path.write_text('old video')
            with self.assertRaisesRegex(ValueError,'Mismatched'):
                check()
