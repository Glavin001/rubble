"""Film checks run without GPU, FFmpeg or reference media."""
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest

impact = Path(__file__).with_name("impact")
film = runpy.run_path(str(impact / "detail/offset_film.py"))
interval = runpy.run_path(str(impact / "serve_study.py"))["interval"]


class OffsetFilm(unittest.TestCase):
    def test_scrub_ranges(self):
        self.assertEqual(interval("bytes=20-29", 100), (20, 30))
        self.assertEqual(interval("bytes=50-", 100), (50, 100))
        self.assertEqual(interval("bytes=-8", 100), (92, 100))
        self.assertEqual(interval("bytes=98-105", 100), (98, 100))
        self.assertEqual(interval("bytes=100-", 100), (100, 100))
        self.assertIsNone(interval("bytes=0-2,8-9", 100))

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.data = dict(cameras=film["ZERO"], frames=[], poses=[None]*23, zero=740)
        for camera in film["ZERO"]:
            (self.folder / camera).mkdir()
        for i in range(21):
            step = 700 + i*2
            frame = dict(ms=i-20, step=step, sample=(step*3+99)//100, views={})
            for camera in film["ZERO"]:
                path = self.folder / camera / f"{i}.jpg"
                path.write_text(f"{camera}-{i}")
                frame["views"][camera] = film["digest"](path)
            self.data["frames"].append(frame)

    def check(self):
        film["check_frames"](self.data, self.folder)

    def test_continuous_milliseconds(self):
        self.check()
        self.data["frames"][10]["step"] += 1
        self.assertRaises(ValueError, self.check)

    def test_wrong_world_sample(self):
        self.data["frames"][10]["sample"] += 1
        self.assertRaises(ValueError, self.check)

    def test_frozen_camera(self):
        a, b = self.data["frames"][:2]
        b["views"]["010"] = a["views"]["010"]
        (self.folder / "010/1.jpg").write_text("010-0")
        self.assertRaises(ValueError, self.check)
