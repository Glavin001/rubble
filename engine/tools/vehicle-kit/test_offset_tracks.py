"""Compare hand keys and projected geometry without the local crash movies."""
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest

detail = Path(__file__).with_name("impact") / "detail"
tracks = runpy.run_path(str(detail / "offset_tracks.py"))
traces = json.loads((detail / "7371-target.json").read_text())


def sample(ms, real, visible, key=True):
    def line(width):
        return [[0, .5], [width/1152, .5]] if width else None
    return dict(ms=ms, section=dict(real=line(real), visible=line(visible)),
                views={"009": dict(ref=dict(key=key))})


class HoodTrack(unittest.TestCase):
    def test_trace_clock_and_crops(self):
        for cam in tracks["CAMS"]:
            view = traces[cam]
            for ms in range(-20, 301):
                ref = tracks["reference"](view, ms)
                if ref:
                    self.assertEqual(ref["key"], str(ms) in view["keys"])
                    self.assertTrue(all(0 <= x <= 1 for p in ref["pts"] for x in p))
        self.assertIsNone(tracks["reference"](traces["010"], 94))
        key = tracks["reference"](traces["009"], 94)
        self.assertTrue(key["key"])
        self.assertEqual(key["pts"][0], [round(780/1152, 6), round(213/768, 6)])

    def test_keep_visible_skin_and_contact_separate(self):
        view = dict(nodes=[[.1,.6],[.1,.2],[.5,.4]], tape=[[.3,.2]],
                    outline=[[.1,.2],[.6,.2],[.6,.6],[.1,.6]])
        rgb = bytearray(1152*768*3)
        row = int(.4*768)*1152
        rgb[3*(row+200):3*(row+300)] = bytes([0, 50, 200])*100
        results = tracks["sections"](dict(views={"009": view}, triangles=[[0,1,2]]), None, rgb)
        self.assertIsNone(results["real"])
        self.assertAlmostEqual(tracks["length"](results["visible"]), 100, places=2)
        self.assertAlmostEqual(tracks["length"](results["live"]), .4*1152)
        self.assertAlmostEqual(tracks["length"](results["skin"]), .5*1152)
        self.assertIsNone(tracks["segment"]([.6,1.1], .3))

    def test_persistence_braking_and_speed_controls(self):
        frames = [sample(0, 100, 200), sample(20, 30, 180), sample(25, 30, 180, False),
                  sample(30, 30, 180), sample(40, 30, 180)]
        measure = tracks["measure"]
        self.assertEqual(measure(frames, True, 180), [20, 30, 40])
        self.assertEqual(measure(frames, False, 180), [])
        self.assertEqual(measure(frames, True, 40), [])
        self.assertEqual(measure(frames[:3], True, 180), [])
        for value in [90, None, 73]:
            frames[3] = sample(30, value, 180)
            self.assertEqual(measure(frames, True, 180), [])

    def test_small_manual_span_cannot_survive_endpoint_uncertainty(self):
        frames = [sample(0, 35, 100)] + [sample(ms, 15, 80) for ms in (10,20,30)]
        self.assertEqual(tracks["measure"](frames, True, 180), [])

    def test_stale_recording_refused_before_decoding(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"track.json"
            path.write_text(json.dumps(dict(zero=740, rigDigest="old")))
            with self.assertRaisesRegex(ValueError, "Mismatched"):
                tracks["build"](path, dict(zero=740, rigDigest="new"), None, 115, None)

    def test_separate_car_keys_and_ownership(self):
        striker = json.loads((detail / "7371-striker.json").read_text())
        for cam in tracks["CAMS"]:
            self.assertEqual(striker[cam]["source"], traces[cam]["source"])
            for ms in range(-20, 301):
                ref = tracks["reference"](striker[cam], ms)
                if ref:
                    self.assertTrue(all(0 <= x <= 1 for p in ref["pts"] for x in p))
        for source in [striker, traces]:
            self.assertTrue(tracks["reference"](source["009"], 42)["key"])
        self.assertIsNone(tracks["reference"](striker["010"], -20))
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"track.json"
            path.write_text(json.dumps(dict(car=1)))
            with self.assertRaisesRegex(ValueError, "Mismatched"):
                tracks["build"](path, {}, None, 115, None, car=0)

    def test_opposite_mismatch_needs_its_own_streak(self):
        frames = [sample(0, 100, 100)] + [sample(t, 80, 30) for t in (30,40,50)]
        self.assertEqual(tracks["measure"](frames, True, 180), [30,40,50])
        frames[2] = sample(40, 30, 80)
        self.assertEqual(tracks["measure"](frames, True, 180), [])

    def test_timing_review_uses_opposite_scale_errors_and_skips_braked_milestones(self):
        def side(rate):
            path = [dict(ms=t, x=t*rate) for t in range(-20,181)]
            times = {str(cm): next((p["ms"] for p in path if p["x"] >= cm), None)
                     for cm in (5,10,25,50,100)}
            return dict(cars=[None,path], targetCm=times, pxPerM=100)
        report = tracks["motion_review"](dict(real=side(.5),sim=side(1),zero=740,method="test"))
        self.assertIn("| 10 cm | 20 ms | 10 ms | +10 ms | +7 ms |", report)
        self.assertNotIn("| 100 cm |", report)
