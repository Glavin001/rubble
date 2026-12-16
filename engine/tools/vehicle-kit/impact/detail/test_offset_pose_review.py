import hashlib
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

review = runpy.run_path(str(Path(__file__).with_name('offset_pose_review.py')))
times, zero = review['TIMES'], review['ZERO']


def image(on, cam, ms):
    return f'{on}/{cam}/{ms}'.encode()


def run(on):
    return dict(backend='cpu', renderer='Chrome WebGPU', rigDigest='abc', groundGuard=on,
                rimGuard=on, cameras=dict.fromkeys(zero, 1), query='pairTest=offset&cars=2&'
                'startKmh=115&continuous=1&surface=1&sheetFracture=1&car=kit_midsize',
                frames=[dict(ms=ms, views={cam: hashlib.sha256(image(on, cam, ms)).hexdigest()
                                           for cam in zero}) for ms in times])


class PoseReviewTests(unittest.TestCase):
    def setUp(self):
        self.film = dict(cameras=dict.fromkeys(zero, 1), count=321,
                         movies={cam: dict(zero=z, hash=cam) for cam, z in zero.items()})

    def test_rejects_mixed_runs_or_clock(self):
        for diff in [dict(groundGuard=False), dict(rimGuard=False), dict(rigDigest='another'),
                     dict(backend='gpu'), dict(cameras={}), dict(query=''), dict(frames=[])]:
            with self.subTest(fields=diff.keys()), self.assertRaises(ValueError):
                review['verify'](self.film, run(False), run(True) | diff)
        self.film['movies']['010']['zero'] = 22
        with self.assertRaisesRegex(ValueError, 'clock'):
            review['verify'](self.film, run(False), run(True))

    def test_pairs_by_view_and_millisecond_and_preserves_previous_page(self):
        original = review['trials']['publish_photo']

        def extract(movie, digest, path, cam, checkpoints):
            self.assertEqual(movie.name, f'film-{cam}.mp4')
            self.assertEqual(digest, cam)
            for i, ms in enumerate(checkpoints):
                (path/f'real-{cam}-{i}.jpg').write_bytes(image('film', cam, ms))

        def publish(path, src, digest, *, square=False):
            self.assertEqual(square, src.name.startswith('010-'))
            return original(path, src, digest)

        with TemporaryDirectory() as tmp, patch.dict(review['trials'], reference_frames=extract,
                                                       publish_photo=publish):
            study = Path(tmp)
            (study/'fast').mkdir()
            (study/'fast/film.json').write_text(json.dumps(self.film))
            base, joint, out = study/'base', study/'joint', study/'road-poses'
            for folder, on in [(base, False), (joint, True)]:
                folder.mkdir()
                (folder/'manifest.json').write_text(json.dumps(run(on)))
                for cam in zero:
                    for ms in times:
                        (folder/f'{cam}-{ms}.jpg').write_bytes(image(on, cam, ms))
            review['build'](study, base, joint, out)
            html = (out/'index.html').read_text()
            data, _ = json.JSONDecoder().raw_decode(html.split('const {times,photos,points}=')[1])
            for cam in zero:
                for ms, row in zip(data['times'], data['photos'][cam], strict=True):
                    self.assertEqual([(out/file).read_bytes() for file in row],
                                     [image(source, cam, ms) for source in ('film', False, True)])
            (joint/'010-94.jpg').write_bytes(b'wrong')
            with self.assertRaisesRegex(ValueError, 'Stale'):
                review['build'](study, base, joint, out)
            self.assertEqual(html, (out/'index.html').read_text())


if __name__ == '__main__':
    unittest.main()
