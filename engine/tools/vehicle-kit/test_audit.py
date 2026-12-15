"""Synthetic Vehicle Kit exports. Run from engine/ with python3 -m unittest tools/vehicle-kit/test_audit.py"""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit


def node(name, x):
    return [name, x, 0, 0, {"collision": True}]


def beam(a, b, group="", strength="FLT_MAX", kind="|NORMAL"):
    return [a, b, {"breakGroup": group, "beamStrength": strength, "beamType": kind}]


class KitAudit(unittest.TestCase):
    def setUp(self):
        self.model = dict(name="demo", parts=[
            dict(id=i, name=name, material={"model": "test"}, thickness_m=0.001)
            for i, name in enumerate(["plate", "bracket", "clip"])],
            joins=[dict(a=0, b=1, count=2, kind="rigid_body")])
        self.report = dict(car="demo", mass={}, sites=[dict(name="clips")], decisions=[
            dict(id=p["id"], name=p["name"], host=host, reason="test", kg=1, **{"class": "trim"})
            for p, host in zip(self.model["parts"], ["shell", "shell", "cap"])])
        self.rig = {"demo": {}, "demo_shell": {
            "nodes": [[], node("L", .8), node("R", -.8), node("C", 0)],
            "beams": [[], beam("L", "R")],
            "triangles": [[], ["L", "R", "C"]],
            "flexbodies": [[], ["plate", ["demo_shell"]]]},
            "demo_cap": {"nodes": [[], node("l", .9), node("r", -.9)],
                         "beams": [[], beam("l", "L", "clips", 40), beam("r", "R", "clips", 40),
                                   beam("l", "r", strength=7), beam("l", "C", kind="|SUPPORT")]}}
    def inspect(self):
        return audit.inspect(self.model, self.report, self.rig)

    def codes(self):
        return {r["code"] for r in self.inspect()["findings"]}

    def test_expansion_is_an_independent_failure_mode(self):
        link = self.rig["demo_shell"]["beams"][1][2]
        link.update(deformLimitExpansion=0.32)
        self.assertEqual(self.inspect()["hosts"]["shell"]["internal_breakable"], 0)
        link.update(rubbleBreakAtExpansion=True)
        for strength in ("FLT_MAX", 100):
            link.update(beamStrength=strength)
            h = self.inspect()["hosts"]["shell"]
            self.assertEqual(h["internal_breakable"], 1)
            self.assertEqual(h["internal_expansion_breaks"], 1)
            self.assertEqual(h["expansion_limits"], [0.32])
        for invalid in (0, -1, True, "0.32", float("inf")):
            link.update(deformLimitExpansion=invalid)
            with self.assertRaisesRegex(ValueError, "expansion failure"):
                self.inspect()

    def test_sheet_supports_are_independent_of_mounts(self):
        rows = self.rig["demo_shell"]["beams"]
        rows[1:] = [beam("L", "C", "left"), beam("C", "R", "right"),
                    beam("L", "R", ["left", "right"])]
        for _, _, props in rows[1:]:
            props.update(rubbleBreakAtExpansion=True, deformLimitExpansion=.3)
        tie = rows[-1][2]
        tie["breakGroupType"] = 1
        data = self.inspect()
        self.assertEqual(set(data["mounts"]), {"clips"})
        host = data["hosts"]["shell"]
        self.assertEqual(host["sheet_sites"]["left"], ["L", "C"])
        self.assertEqual(host["sheet_ties"][0]["follows"], ["left", "right"])
        for name in ("top", "bottom"):
            row = beam("L", "C", name)
            row[2].update(rubbleBreakAtExpansion=True, deformLimitExpansion=.3)
            rows.append(row)
        tie["breakGroup"] = ["left", "right", "top", "bottom"]
        self.assertEqual(self.inspect()["hosts"]["shell"]["sheet_ties"][0]["follows"], tie["breakGroup"])
        for bad in (["left", "left"], ["left", "right", "a", "b"], ["clips"]):
            tie["breakGroup"] = bad
            with self.assertRaisesRegex(ValueError, "sheet site"):
                self.inspect()

    def test_mount_locality(self):
        self.assertEqual(self.codes(), {"shared_host", "node_contact", "opposite_sides"})
        self.rig["demo_cap"]["beams"][1][2]["breakGroup"] = "other"
        self.assertNotIn("opposite_sides", self.codes())

    def test_contact_is_required_even_without_recognised_mounts(self):
        part = self.rig["demo_cap"]
        part["beams"] = [[]]
        part["flexbodies"] = [[], ["clip", ["demo_cap"]]]
        part["triangles"] = [[], ["l", "r", "C"]]  # shared faces provide no independent skin
        self.assertEqual(self.inspect()["hosts"]["cap"]["contact_model"], "missing")
        part["pressureWheels"] = [[], ["FL", "", "", "l", "r"]]
        self.assertEqual(self.inspect()["hosts"]["cap"]["contact_model"], "wheel")
        part["pressureWheels"][1][4] = "R"
        self.assertEqual(self.inspect()["hosts"]["cap"]["contact_model"], "missing")

    def test_support_is_not_a_tether(self):
        data = self.inspect()
        self.assertEqual(data["hosts"]["cap"]["supports"], 1)
        self.assertEqual(data["hosts"]["cap"]["internal_breakable"], 1)
        self.assertFalse(data["hosts"]["cap"]["fixed_links"])
        self.rig["demo_cap"]["beams"].append(beam("r", "C"))
        self.assertIn("fixed_link", self.codes())

    def test_visual_and_collision_checks(self):
        self.rig["demo_shell"]["flexbodies"][1][1] = ["demo_cap"]
        self.rig["demo_shell"]["triangles"].append(["L", "C", "l"])
        self.report["sites"].append(dict(name="missing"))
        self.assertTrue({"visual_owner", "shared_triangle", "missing_site"} <= self.codes())

    def test_housing_faces_keep_colliding_across_section_defaults(self):
        self.rig["demo_cap"]["nodes"].append(node("tip", .5))
        self.rig["demo_cap"]["triangles"] = [
            [], {"breakGroup": "ring"}, ["l", "r", "tip"],
            {"dragCoef": 0, "liftCoef": 0, "breakGroup": ""}, ["r", "l", "tip"],
            ["r", "l", "C"]]
        hosts = self.inspect()["hosts"]
        self.assertEqual(hosts["cap"]["triangles"], 2)
        self.assertEqual(hosts["cap"]["airless_triangles"], 1)
        self.assertEqual(hosts["shell"]["airless_triangles"], 0)
        self.assertNotIn("node_contact", self.codes())
        self.assertIn("shared_triangle", self.codes())

    def test_reject_unsupported_triangle_defaults(self):
        self.rig["demo_shell"]["triangles"].insert(1, {"collision": False})
        with self.assertRaisesRegex(ValueError, "Unexpected triangle defaults"):
            self.inspect()

    def test_reject_inconsistent_input(self):
        self.report["decisions"][0]["name"] = "other"
        with self.assertRaisesRegex(ValueError, "mismatched"):
            self.inspect()

    def test_cli_contracts(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "audit"
            folder.mkdir()
            def write(name, value):
                (Path(tmp) / name).write_text(json.dumps(value))
            def run(*args, expected=0):
                result = subprocess.run([sys.executable, "-I", audit.__file__, tmp, *args],
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode, expected, result.stderr)
                return result.stdout
            write("files.json", ["demo.jbeam"])
            write("demo.jbeam", self.rig)
            write("audit/model.json", self.model)
            write("audit/reduce_report.json", self.report)
            run(expected=1)
            self.rig["demo_cap"]["nodes"].append(node("tip", .5))
            self.rig["demo_cap"]["triangles"] = [[], ["l", "r", "tip"]]
            write("demo.jbeam", self.rig)
            result = run("--part", "plate", "--separate", "plate", "clip")
            self.assertEqual(json.loads(result)["source"]["host"], "shell")
            self.assertTrue((folder / "index.html").is_file())
            run("--separate", "plate", "bracket", expected=1)
            write("prior.json", audit.read(folder / "audit.json"))
            run("--baseline", str(Path(tmp) / "prior.json"))
            self.rig["demo_cap"]["beams"].append(beam("r", "C"))
            write("demo.jbeam", self.rig)
            run("--baseline", str(Path(tmp) / "prior.json"), expected=1)
            run("--part", "unknown", expected=2)


class TireEnvelope(unittest.TestCase):
    def gap(self, *face):
        return audit.radial_gap(face, (0, 0, 0), 2, 1)

    def test_chord_and_projected_interior(self):
        # All vertices are outside but a long diagonal clips the tire.
        self.assertAlmostEqual(self.gap((0, -1, .75), (0, 1, .75), (0, 0, 2)), -.25)
        a, b, c = (0, -3, -2), (0, 3, -2), (0, 0, 4)
        self.assertEqual(self.gap(a, b, c), -1)
        self.assertEqual(self.gap(b, a, c), -1)

    def test_clip_before_projection(self):
        self.assertIsNone(self.gap((2, 0, 0), (3, 0, 1), (3, 1, 0)))
        self.assertAlmostEqual(self.gap((2, 0, 0), (0, 3, 0), (0, 3, 1)), .5)
        self.assertAlmostEqual(self.gap((1, 2, 0), (2, 0, 0), (3, 1, 1)), 1.)
        self.assertAlmostEqual(self.gap((0, 2, 0), (1, 2, 0), (0, 3, 0)), 1.)

    def test_wheel_defaults_and_axle(self):
        rig = dict(body=dict(pressureWheels=[
            [], dict(radius=.1, tireWidth=2), dict(radius=1),
            ["FR", "", "", "a", "b"]]))
        nodes = {k: dict(xyz=p) for k, p in zip("abijk", [
            (-3, 1, 2), (-1, 1, 2), (-2, 0, 2.75), (-2, 2, 2.75), (-2, 1, 4)])}
        hosts, faces, issues = dict(fender_R={}), dict(fender_R=[("i", "j", "k")]), []
        def review(*args):
            issues.append(args)
        audit.inspect_arch(rig, nodes, hosts, faces, review)
        self.assertEqual(issues[0][:2], ("wheel_envelope", "fender_R"))
        self.assertEqual(hosts["fender_R"]["wheel_envelope"]["radial_margin_mm"], -250)
        nodes["a"]["xyz"] = (-3, 1, 3)
        audit.inspect_arch(rig, nodes, hosts, faces, review)
        self.assertEqual(issues[-1][0], "wheel_axis")
