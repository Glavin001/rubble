"""Sparse views must use the same source and contain their own measurements."""
from pathlib import Path
import runpy
from unittest import TestCase
from unittest.mock import patch


lib = runpy.run_path(str(Path(__file__).with_name('offset_disk_trial.py')))


class Trial(TestCase):
    def setUp(self):
        self.film = dict(cameras={'009': 'fixed'}, movies={'009': dict(hash='original')})
        self.ref = dict(movie='original', speed=115, rows=[dict(ms=ms) for ms in (0,20,42,94)])
        self.trial = dict(cameras=self.film['cameras'])
        self.budget = dict(launchKmh=115)

    def check(self):
        lib['validate'](self.trial, self.budget, self.film, self.ref)

    def test_camera_launch_and_body(self):
        self.check()
        for target, change in [(self.trial,dict(cameras={})),
                               (self.budget,dict(launchKmh=50)),
                               (self.budget,dict(assembly='subcompact')),
                               (self.ref,dict(speed=50)), (self.ref,dict(movie='old')),
                               (self.ref,dict(rows=list(reversed(self.ref['rows']))))]:
            with self.subTest(change=change), patch.dict(target,change):
                with self.assertRaises(ValueError):
                    self.check()

    def test_touching_ranges_are_inconclusive(self):
        def check(lo, hi):
            return lib['review'](dict(rearRangePct=[19,26]),dict(rearRangePct=[lo,hi]))
        self.assertIsNone(check(15,19))
        self.assertIsNone(check(26,28))
        self.assertEqual(check(-2,3),'too little retreat')
        self.assertEqual(check(27,32),'too much retreat')
        with self.assertRaises(ValueError):
            check(27,26)

    def test_missing_disk_must_not_use_source_coordinates(self):
        frame = dict(ms=0,sim=dict(roof=[37.,47.],roofDiskDeg=13.))
        trial = dict(shots=[dict(ms=0)])
        with patch.object(lib['subprocess'],'check_output',return_value=bytes(1152*768*3)), \
                patch.dict(lib['TRIAL'],marker=lambda *args: None):
            with self.assertRaisesRegex(ValueError,'Missing target roof'):
                lib['sample'](Path('.'),trial,frame)

    def test_current_shot_target_not_striker(self):
        frame = dict(ms=42,sim=dict(roof=[37.,47.],roofDiskDeg=13.))
        trial = dict(shots=[dict(ms=42,tracks=[dict(role='A'),dict(role='B')])])
        def measure(img, track, disk, real, *, search):
            self.assertEqual(track,dict(role='B',ms=42))
            self.assertEqual(disk,dict(x=99.,ms=42))
            self.assertFalse(real)
            self.assertEqual(search,18)
            return 7
        with patch.object(lib['subprocess'],'check_output',return_value=bytes(1152*768*3)), \
                patch.dict(lib['TRIAL'],marker=lambda *args: dict(x=99.)), \
                patch.dict(lib['DISK'],read=measure):
            img, value = lib['sample'](Path('.'),trial,frame)
            self.assertEqual(value,7)
            self.assertEqual(img.shape,(768,1152,3))
