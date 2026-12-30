import hashlib
import json
from pathlib import Path
import runpy
import tempfile
import unittest

try:
    from PIL import Image
    review = runpy.run_path(str(Path(__file__).with_name("paint_review.py")))
except ImportError:
    raise unittest.SkipTest("Paint comparisons need NumPy and Pillow")


class PaintReview(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.doc = dict(times=[1], views=[[0, 0, 4]], shots=[], variants=["page", "before", "closedBacks"])
        for name, pixels in zip(self.doc["variants"], [(80, 60), (0, 60), (255, 60)]):
            image = Image.new("L", (2, 1))
            image.putdata(pixels)
            path = self.root / f"view0-{name}.png"
            image.save(path)
            self.doc["shots"].append(dict(requested=1, t=1, view=0, eye=[0, 0, 4],
                                          at=[0, 0, 0], size=[2, 1], variant=name, file=path.name,
                                          sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                          sampleHash="a" * 64))

    def report(self):
        (self.root / "stats.json").write_text(json.dumps(self.doc))
        return review["inspect"](self.root)["frames"][0]

    def test_markers_are_relative_to_the_original_render(self):
        frame = self.report()
        self.assertEqual((frame["changedFromPage"]["before"], frame["marked"], frame["outsideMarked"]),
                         (1, 1, 0))
        # A second change outside the mask must be visible in the report.
        page = self.doc["shots"][0]
        path = self.root / page["file"]
        Image.new("L", (2, 1), 80).save(path)
        page["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        self.assertEqual(self.report()["outsideMarked"], 1)

    def test_replaced_images_and_missing_variants_fail(self):
        (self.root / self.doc["shots"][0]["file"]).write_bytes(b"stale")
        with self.assertRaisesRegex(ValueError, "original capture"):
            self.report()
        self.doc["shots"].pop()
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            self.report()

    def test_different_pose_or_camera_fails(self):
        shot = self.doc["shots"][0]
        for k, mismatch in [("t", 2), ("sampleHash", "c" * 64), ("eye", [0, 0, 5])]:
            original, shot[k] = shot[k], mismatch
            with self.assertRaisesRegex(ValueError, "mismatch"):
                self.report()
            shot[k] = original


if __name__ == "__main__":
    unittest.main()
