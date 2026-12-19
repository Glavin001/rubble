"""Rebuilding a comparison must leave open tabs showing their measured poses."""
import hashlib
import json
from pathlib import Path
import runpy
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest


trials = runpy.run_path(str(Path(__file__).with_name('offset_trials.py')))


class TrialPublicationTests(unittest.TestCase):
    def test_two_tabs_survive_reordered_and_replaced_poses(self):
        with TemporaryDirectory() as tmp:
            dest = Path(tmp)
            legacy = dest/'0-009-0.jpg'
            legacy.write_bytes(b'legacy')
            source = dest/'009-94.jpg'
            manifest = dest/'results.json'

            def pose(label, content):
                source.write_bytes(content)
                photo = trials['publish_photo'](dest, source, hashlib.sha256(content).hexdigest())
                return dict(label=label, photos=[{'009': photo}])

            a, b = pose('A', b'a'), pose('B', b'b')
            trials['publish_review'](dest, dict(runs=[a,b]))
            with manifest.open() as old:
                new_a = pose('A', b'new')
                self.assertEqual(pose('B', b'b'), b)
                trials['publish_review'](dest, dict(runs=[b,new_a]))
                tabs = [json.load(old), trials['read'](manifest)]

            for tab, expected in zip(tabs, [[b'a', b'b'], [b'b', b'new']], strict=True):
                images = [(dest/run['photos'][0]['009']).read_bytes() for run in tab['runs']]
                self.assertEqual(images, expected)
            self.assertEqual(legacy.read_bytes(), b'legacy')
            with self.assertRaisesRegex(ValueError, 'Stale'):
                trials['publish_photo'](dest, source, hashlib.sha256(b'wrong').hexdigest())
            with self.assertRaises(ValueError):
                trials['publish_review'](dest, dict(runs=[float('nan')]))
            self.assertEqual(trials['read'](manifest), tabs[1])

    @unittest.skipUnless(shutil.which('ffmpeg'), 'requires video tools')
    def test_close_up_names_the_actual_centre_crop(self):
        with TemporaryDirectory() as tmp:
            dest = Path(tmp)
            source = dest/'010-94.jpg'
            subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','testsrc2=s=96x48',
                            '-frames:v','1',str(source)],check=True)
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            uncropped = trials['publish_photo'](dest, source, digest)
            cropped = trials['publish_photo'](dest, source, digest, square=True)
            self.assertNotEqual(uncropped, cropped)
            expected = dest/'previous.jpg'
            subprocess.run(['ffmpeg','-v','error','-i',str(source),'-vf',
                            'crop=ih:ih','-q:v','2',str(expected)],check=True)
            self.assertEqual((dest/cropped).read_bytes(), expected.read_bytes())
            self.assertEqual(cropped, hashlib.sha256(expected.read_bytes()).hexdigest()+'.jpg')
