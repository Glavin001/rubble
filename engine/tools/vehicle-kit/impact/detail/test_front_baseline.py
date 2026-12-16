"""Offline baseline guards, independent of a vehicle export or GPU."""
import json
from pathlib import Path
import runpy
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

try:
    import numpy
except ImportError:
    raise unittest.SkipTest("Front baseline checks need NumPy")

tool = runpy.run_path(str(Path(__file__).with_name("front_baseline.py")))


class FrontBaseline(unittest.TestCase):
    def setUp(self):
        front = tool["front"]
        self.rows = [dict(scenario=s, mode=m, count=8, failedRuns=0, exitCode=0, failures=[],
                          ccdRemovedJMax=1 if m == "continuous" else None,
                          datKineticRemovedJMax=3 if m == "continuous" else None)
                     for s in front["SCENARIOS"] for m in front["MODES"]]
        self.cpu = dict(contactSettings=front["contact_settings"](True, {}),
                        physicsSha256="rig", results=self.rows)

    def test_reject_wrong_export_contact_or_partial_matrix(self):
        check = tool["check_matrix"]
        self.assertEqual(check(self.cpu, True, "rig"), [])
        with self.assertRaises(ValueError):
            check(self.cpu, False, "rig")
        with self.assertRaises(ValueError):
            check(self.cpu, True, "other")
        for row, change in [(self.cpu, dict(results=self.rows[:-1] + self.rows[:1])),
                            (self.rows[0], dict(count=1)), (self.rows[0], dict(ccdRemovedJMax=None))]:
            with patch.dict(row, change), self.assertRaises(ValueError):
                check(self.cpu, True, "rig")

    def test_report_failed_assertions_and_nonzero_exit_codes(self):
        self.rows[0]["failedRuns"] = 1
        self.rows[-1]["exitCode"] = 1
        self.assertEqual(tool["check_matrix"](self.cpu, True, "rig"), ["S11 continuous", "S13 edge"])

    def test_clip_side_speed_and_panel_flags_are_significant(self):
        check = tool["check_case"]
        query = "mode=crash&crashKind=pole&kmh=50&offset=1.12&panelDetail=folds&sheetFracture=1"
        stats = dict(targetKmh=50)
        check("clip50", query, stats)
        for scene, q in [("clipR50", query), ("corner50", query), ("clip50", query.replace("50", "90")),
                         ("clip50", query.replace("folds", "off")), ("clip50", query.split("&sheet")[0])]:
            with self.assertRaises(ValueError):
                check(scene, q, stats)

    def test_recording_groups_match_checks_and_support_partial_recapture(self):
        def listing(group):
            cmd = ["bash", str(tool["KIT"].parent / "vehicle-lab/kit-review.sh"), "--list", group]
            return subprocess.check_output(cmd, text=True).splitlines()

        all_cases = listing("mirrors")
        self.assertEqual(all_cases, listing("all") + listing("clips"))
        self.assertEqual(len(all_cases), len(tool["SCENES"]))
        for item in all_cases:
            scene, query = item.split(":", 1)
            self.assertEqual(listing(scene), [item])
            query += "&mode=crash&panelDetail=folds&sheetFracture=1"
            tool["check_case"](scene, query, dict(targetKmh=tool["SCENES"][scene][1]))

    def test_ambiguous_and_missing_recordings(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            find = tool["folder_for"]
            with self.assertRaises(ValueError):
                find("clip50", [root])
            (root / "clip50.trace.json").touch()
            self.assertEqual(find("clip50", [root]), root)
            with self.assertRaises(ValueError):
                find("clip50", [root, root])

    def test_export_paths_cannot_escape_bundle(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "files.json").write_text(json.dumps(["kit_midsize/crash.json", "../other"]))
            with self.assertRaises(ValueError):
                tool["copy_rig"](root, root / "copy")
            self.assertFalse((root / "copy").exists())


if __name__ == "__main__":
    unittest.main()
