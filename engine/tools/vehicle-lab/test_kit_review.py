"""Small recording fixtures. No browser or real vehicle files required."""
import json
from pathlib import Path
import runpy
import tempfile
import unittest


review = runpy.run_path(str(Path(__file__).with_name("kit-review.py")))
build = review["build"]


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

    def test_requested_guard_must_be_active(self):
        self.write()
        path = self.folder / "a.trace.json"
        data = json.loads(path.read_text())
        data["query"] += "&wallContact=1"
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "wall contact"):
            build(self.folder, "", "")
        path = self.folder / "a.stats.json"
        data = json.loads(path.read_text())
        data["stats"]["wallContact"] = True
        path.write_text(json.dumps(data))
        build(self.folder, "", "")

    def test_request_alone_is_not_continuous_contact_evidence(self):
        self.write()
        trace = self.folder / "a.trace.json"
        run = json.loads(trace.read_text())
        run["query"] += "&continuous=1"
        trace.write_text(json.dumps(run))
        path = self.folder / "a.stats.json"
        data = json.loads(path.read_text())
        with self.assertRaisesRegex(ValueError, "continuous contact"):
            build(self.folder, "", "")
        for requested, scheduled in [(0, 0), (34, 0), (34, 33), (34, 34)]:
            data["stats"]["continuousSchedule"] = dict(
                requested=True, requestedSteps=requested, scheduledSteps=scheduled)
            path.write_text(json.dumps(data))
            if requested == scheduled == 34:
                build(self.folder, "", "")
            else:
                with self.assertRaisesRegex(ValueError, "continuous contact"):
                    build(self.folder, "", "")

    def test_fragment_map_uses_membership_and_matching_poses(self):
        part = dict(firstNode=0, nodes=2, nodeIds=[0, 2])
        self.retention["fragments"] = [part]
        data = dict(frames=[self.frame], query="same", rigDigest="rig")
        words = [0.] * 40
        words[24], words[37] = 1.5, -0.2
        poses = dict(data=[dict(t=0, n=words), dict(t=1/60, n=words)], query="same", rigDigest="rig")
        cloud = review["fragment_map"](data, poses, 3)
        self.assertEqual(cloud["mm"][0], [[0,-200,0],[0,-200,0],[1500,-200,0]])
        with self.assertRaisesRegex(ValueError, "Mismatched"):
            review["fragment_map"](data, dict(poses, rigDigest="other"), 3)
        for bad in ([0], [0, 0], [0, 3], [2, 0]):
            part["nodeIds"] = bad
            with self.assertRaisesRegex(ValueError, "membership"):
                review["fragment_map"](data, poses, 3)
        poses["data"][1]["t"] = 0
        with self.assertRaisesRegex(ValueError, "Stale"):
            review["fragment_map"](data, poses, 3)

    def test_panel_view_cannot_mix_timelines(self):
        run = dict(query="q", rigDigest="rig", frames=[self.frame])
        poses = dict(query="q", rigDigest="rig", data=[{}, {}])
        for mismatch in (dict(query="other"), dict(rigDigest="old"), dict(data=[{}])):
            with self.assertRaisesRegex(ValueError, "recording differ"):
                review["panel_frames"](run, {**poses, **mismatch}, self.folder, ["a", "b"])
        base = dict(run, name="left", movie="...", query="view=side", panels={"poses": []})
        other = dict(base, query="view=corner", panels={"poses": [{}]})
        with self.assertRaisesRegex(ValueError, "disagrees"):
            review["group_views"]([base, other])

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
