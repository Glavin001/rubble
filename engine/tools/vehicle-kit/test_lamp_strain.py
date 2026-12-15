"""Synthetic poses, trigger states and packed optics. No generated vehicle required."""
import json
from pathlib import Path
import runpy
from struct import pack
import tempfile
import unittest

probe = runpy.run_path(str(Path(__file__).with_name("lamp_strain.py")))


class LampStrain(unittest.TestCase):
    def test_recording_pairs_mounts_and_optics_by_run_and_time(self):
        run = dict(query="crashKind=pole", rigDigest="asset")
        mount = dict(name="headlamp_l_bolt_1", broken=2, total=6)
        lamp = dict(kind="lamp", name="headlamp_l", broken=False)
        capture = dict(frame=0, t=1/60, retention=dict(damaged=[mount]),
                       damage=dict(units=[lamp, dict(kind="tempered")]))
        poses = [dict(t=0), dict(t=1/60, lamps=[lamp])]
        read = probe["recording"]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "car.nodes.json"
            path.write_text(json.dumps(dict(run, data=poses)))
            self.assertEqual(read(path)["data"], poses)
            video = path.with_name("car.trace.json")
            valid = dict(run, frames=[capture])
            video.write_text(json.dumps(valid))
            rest, hit = read(path)["data"]
            self.assertEqual(rest, poses[0])
            self.assertEqual(hit["s"]["retention"]["damaged"], [mount])
            self.assertEqual(hit["s"]["parts"], [lamp])
            for bad in (dict(query="other"), dict(rigDigest="stale"), dict(frames=[]),
                        dict(frames=[dict(capture, t=2/60)]),
                        dict(frames=[dict(capture, damage=dict(units=[dict(lamp, broken=True)]))])):
                video.write_text(json.dumps(dict(valid, **bad)))
                with self.assertRaisesRegex(ValueError, "lamp"):
                    read(path)

    def test_peaks_across_frames_count_an_edge_once_and_separate_compression(self):
        rest = [(0, 0), (1, 0), (0, 1)]
        hit = [(2, 0), (2, 1.1), (1.2, 0)]
        r = probe["peaks"]([(0, 1), (0, 2)], rest, [rest, hit, hit, rest], .03)
        self.assertEqual(r["peak_sample"], 1)
        self.assertAlmostEqual(r["peak_tension"], .1)
        self.assertAlmostEqual(r["peak_compression"], .2)
        self.assertEqual(r["above_threshold"], 1)
        self.assertAlmostEqual(r["p95_compression"], .2)
        self.assertEqual(r["final_p95_abs"], 0)
        with self.assertRaisesRegex(ValueError, "degenerate"):
            probe["peaks"]([(0, 0)], rest, [rest], .03)
        with self.assertRaisesRegex(ValueError, "Invalid length"):
            probe["peaks"]([(0, 1)], rest, [[(0, 0), (float("nan"), 0)]], .03)

    def test_missing_record_is_unknown_and_unloaded_lamp_can_stay_broken(self):
        record = dict(name="test", threshold=.03, strain=.01, active=False,
                      triggers=[{}], broken=True, discarded=20, dark=8)
        observe = probe["observations"]
        self.assertEqual(observe([{}], "test", .03, 1), [])
        rows = [{}, dict(lamps=[record])]
        self.assertEqual(observe(rows, "test", .03, 1), [
            dict(sample=1, rest_change=.01, active=False, broken=True, discarded=20, dark=8)])
        for threshold, count in [(.04, 1), (.03, 2)]:
            with self.assertRaisesRegex(ValueError, "disagrees"):
                observe(rows, "test", threshold, count)

    def test_packed_lens_trigger_and_mount_are_independent(self):
        # A single triangle. Only one of the two internal beams is monitored.
        name = "headlamp_l"
        rest = [(0., 0., 0.), (.5, 0., 0.), (0., .5, 0.)]
        hit = [rest[0], (.55, 0., 0.), (0., .7, 0.)]
        index = {"a": 0, "b": 1, "c": 2}
        part = dict(nodes=[[], ["a"], ["b"], ["c"]], beams=[
            [], ["a", "b", dict(deformGroup=name, deformationTriggerRatio=.03)],
            ["a", "c", {}], ["b", "frame", dict(beamStrength=1500)]])

        part["flexbodies"] = [[], [name + "_lens", [], [], dict(deformGroup=name)],
                              [name + "_bezel", [], [], {}]]

        def string(s):
            return pack("<H", len(s)) + s.encode()

        data = pack("<4sII", b"RSKN", 2, 3) + b"".join(map(string, reversed(index)))
        data += pack("<I", 2) + string(name + "_lens") + pack("<II", 3, 3)
        data += pack("<B24x", 1) * 3 + b"".join(pack("<Hhhh", i, 8192, 0, 0) for i in [2, 1, 0])
        # The bezel's two material sections use separate sets of packed offsets.
        # A second section with reversed positions catches stale global indices.
        data += string(name + "_bezel") + pack("<II", 6, 6) + pack("<B24x", 1) * 6
        data += b"".join(pack("<Hhhh", i, 8192, 0, 0) for i in [2, 1, 0, 0, 1, 2])
        primitive = dict(attributes=dict(POSITION=0), indices=1)
        mesh = dict(name=name + "_lens", primitives=[primitive])
        bezel = dict(name=name + "_bezel", primitives=[dict(primitive, material=0),
                     dict(primitive, material=1, attributes=dict(POSITION=2))])
        doc = json.dumps(dict(meshes=[mesh, bezel],
            materials=[dict(name="chrome"), dict(name="black")], accessors=[
            dict(bufferView=0, componentType=5126, type="VEC3", count=3),
            dict(bufferView=1, componentType=5125, type="SCALAR", count=3),
            dict(bufferView=2, componentType=5126, type="VEC3", count=3)],
            bufferViews=[dict(buffer=0), dict(buffer=0, byteOffset=36), dict(buffer=0, byteOffset=48)])).encode()
        doc += b" " * (-len(doc) % 4)
        glb = pack("<4sIII4s", b"glTF", 2, len(doc) + 112, len(doc), b"JSON") + doc
        glb += pack("<I4s", 84, b"BIN\0") + b"".join(pack("<fff", *p) for p in rest) + pack("<III", 0, 1, 2)
        glb += b"".join(pack("<fff", *p) for p in reversed(rest))
        with tempfile.TemporaryDirectory() as tmp:
            binding, drawing = Path(tmp) / "test.rskin", Path(tmp) / "test.glb"
            binding.write_bytes(data)
            drawing.write_bytes(glb)
            mounts = [dict(name=name + "_bolt", broken=2), dict(name="other", broken=1)]
            car = dict(retention=dict(damaged=mounts))
            r = probe["lamp"](name, part, index, rest, [rest, hit], [{}, dict(s=dict(car=car))],
                              drawing, binding, 2.)
        self.assertEqual(r["failed_mount_links"], mounts[:1])
        self.assertEqual(r["breakable_internal"], 0)
        self.assertEqual(r["housing"]["peak_edge"], ["a", "b"])
        self.assertAlmostEqual(r["housing"]["peak_tension"], .1)
        self.assertAlmostEqual(r["lens"]["peak_tension"], .4)
        self.assertEqual(r["snapshots"], [])
        bezel = r["layers"][name + "_bezel"]
        self.assertIsNone(bezel["group"])
        self.assertEqual([s["material"] for s in bezel["sections"]], ["chrome", "black"])
        for section in bezel["sections"]:
            self.assertEqual(section["edges"], 3)
            self.assertAlmostEqual(section["peak_tension"], .4)
            self.assertNotIn("above_threshold", section)

    def test_v9_catches_one_bezel_spike_in_a_secondary_material(self):
        section = dict(material="chrome", edges=2, peak_tension=.6, peak_sample=3, peak_edge=[1, 2])
        part = dict(sections=[section, dict(section, material="black")])
        data = dict(samples=4, min_lens_edge_mm=.1, lamps=[dict(layers=dict(bezel=part))])
        check = probe["check_v9"]
        check(data)
        part["sections"][1]["peak_tension"] = .7
        with self.assertRaisesRegex(ValueError, "bezel black, sample 3"):
            check(data)
        with self.assertRaisesRegex(ValueError, "0.1 mm"):
            check(dict(data, min_lens_edge_mm=2))
