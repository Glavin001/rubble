"""Contact energy has overlapping counters and optional sampling."""
from pathlib import Path
import runpy
import unittest

front = runpy.run_path(str(Path(__file__).with_name("front_check.py")))
summary = front["summary"]


class ContactSummary(unittest.TestCase):
    def test_controls_record_the_same_switches_they_run(self):
        env = {"RUBBLE_STATIC_GUARD": "1", "DAT_RESPONSE": "vel", "DAT_ENERGY": "0", "OTHER": "skip"}
        original = front["contact_settings"](False, env)
        self.assertEqual([original[k] for k in front["WALL_SWITCHES"]], ["1", "0", "0"])
        enabled = front["contact_settings"](True, env)
        self.assertEqual([enabled[k] for k in front["WALL_SWITCHES"]], ["1"] * 3)
        self.assertEqual(enabled["DAT_RESPONSE"], "vel")
        self.assertEqual(enabled["DAT_ENERGY"], "1")
        self.assertNotIn("OTHER", enabled)

    def test_separate_maxima_and_signed_work(self):
        def row(ccd, total, change, work):
            return dict(id="S01", contact="continuous", results=[], metrics={
                "all.dat_wall_removed_j": ccd / 4, "all.contact_removed_j": ccd, "all.dat_kinetic_removed_j": total,
                "all.dat_impulse_work_j": work, "all.dat_mechanical_change_j": change, "all.ccd_unresolved": 0,
            })

        s = summary([row(1, 20, -3, -9), row(4, 10, -7, 2)])
        self.assertEqual(s["datWallRemovedJMax"], 1)
        self.assertEqual(s["ccdRemovedJMax"], 4)
        self.assertEqual(s["datKineticRemovedJMax"], 20)
        self.assertEqual(s["datImpulseWorkJMin"], -9)
        self.assertEqual(s["datImpulseWorkJMax"], 2)
        self.assertEqual(s["datMechanicalChangeJMax"], -3)
        self.assertEqual(s["unresolvedMax"], 0)

    def test_wall_budget_is_a_subset_and_can_peak_in_a_different_run(self):
        rows = [dict(id="S01", contact="continuous", results=[], metrics={
            "all.ccd_unresolved": total, "all.dat_wall_limit": wall,
        }) for total, wall in [(12, 2), (9, 9)]]
        s = summary(rows)
        self.assertEqual(s["unresolvedMax"], 12)
        self.assertEqual(s["wallLimitMax"], 9)

    def test_absent_counters_stay_unavailable(self):
        s = summary([dict(id="S11", contact="edge", results=[], metrics={})])
        for key in ("datWallRemovedJMax", "datKineticRemovedJMax", "datImpulseWorkJMin", "datImpulseWorkJMax",
                    "datMechanicalChangeJMax", "unresolvedMax", "wallLimitMax"):
            self.assertIsNone(s[key])
