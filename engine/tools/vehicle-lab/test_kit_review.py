"""Small recording fixtures. No browser or real vehicle files required."""
import json
from pathlib import Path
import runpy
import tempfile
import unittest


build = runpy.run_path(str(Path(__file__).with_name("kit-review.py")))["build"]


class TestReview(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.retention = dict(outsideMainKg=3, fragments=[dict(kg=3)], sampledAtS=1/60, bridgingTriangles=0)
        self.frame = dict(frame=0, t=1/60, damage=dict(vertices=3, issues=[]), retention=self.retention)

    def write(self, name="a", digest="rig"):
        query = "crashKind=pole&kmh=50&offset=0.82"
        trace = dict(query=query, frames=[self.frame], rigDigest=digest)
        stats = dict(car=dict(nodes=3, nonFinite=False), edgeContact=True, seriesBar=True,
                     surfaceContact=True, t=1/60, arrivalKmh=50)
        (self.folder / (name+".trace.json")).write_text(json.dumps(trace))
        (self.folder / (name+".stats.json")).write_text(json.dumps(dict(stats=stats)))
        (self.folder / ("vehicle-lab-"+name+".mp4")).write_bytes(b"movie")

    def test_single_file_and_safe_title(self):
        self.write()
        build(self.folder, "</script><script>alert()", "")
        page = (self.folder / "index.html").read_text()
        self.assertNotIn("/*RECORDINGS*/", page)
        self.assertNotIn("</script><script>alert()", page)

    def test_different_exports(self):
        self.write()
        self.write("b", "changed")
        with self.assertRaisesRegex(ValueError, "different vehicle"):
            build(self.folder, "", "")

    def test_same_frame_across_cameras(self):
        self.write()
        self.write("b")
        path = self.folder / "b.trace.json"
        data = json.loads(path.read_text())
        data["query"] += "&view=side"
        path.write_text(json.dumps(data))
        build(self.folder, "", "")
        data["frames"][0]["kmh"] = 25
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "disagrees"):
            build(self.folder, "", "")

    def test_bad_fragment_evidence(self):
        for key, value, message in [("outsideMainKg", 4, "mass"), ("sampledAtS", 0, "stale"),
                                    ("bridgingTriangles", 1, "bridging")]:
            with self.subTest(key):
                self.frame["retention"] = {**self.retention, key: value}
                self.write()
                with self.assertRaisesRegex(ValueError, message):
                    build(self.folder, "", "")

    def test_missing_damage(self):
        del self.frame["damage"]
        self.write()
        with self.assertRaisesRegex(ValueError, "vertices"):
            build(self.folder, "", "")

    def test_film_contact_alignment(self):
        film = runpy.run_path(str(Path(__file__).with_name("kit-film.py")))
        for speed in film["SPEEDS"]:
            for view, _ in film["ANGLES"]:
                name = f"{view}{speed}"
                self.write(name)
                path = self.folder / (name+".trace.json")
                trace = json.loads(path.read_text())
                trace["query"] = f"crashKind=pole&kmh={speed}&offset=0.82&view={view}"
                trace["frames"] = [dict(self.frame, frame=i, t=(i+1)/60,
                                        retention=dict(self.retention, sampledAtS=(i+1)/60)) for i in range(7)]
                path.write_text(json.dumps(trace))
                stats = self.folder / (name+".stats.json")
                info = json.loads(stats.read_text())
                info["stats"].update(t=7/60, events=[dict(text="first contact at speed", t=(5 if speed == 50 else 3)/60)])
                stats.write_text(json.dumps(info))
        _, starts, count = film["collect"](self.folder)
        self.assertEqual(count, 5)
        self.assertEqual(starts["side", 50], 2)
        self.assertEqual(starts["high", 130], 0)
        info["stats"]["events"][0]["t"] = 2/60
        stats.write_text(json.dumps(info))
        with self.assertRaisesRegex(ValueError, "First contact differs"):
            film["collect"](self.folder)
