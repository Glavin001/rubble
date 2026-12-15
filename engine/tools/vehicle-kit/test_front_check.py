"""Contact energy has overlapping counters and optional sampling."""
from pathlib import Path
import runpy
import unittest

summary = runpy.run_path(str(Path(__file__).with_name("front_check.py")))["summary"]


class ContactSummary(unittest.TestCase):
    def test_separate_maxima_and_signed_work(self):
        def row(ccd, total, change):
            return dict(id="S01", contact="continuous", results=[], metrics={
                "all.contact_removed_j": ccd, "all.dat_kinetic_removed_j": total,
                "all.dat_mechanical_change_j": change, "all.ccd_unresolved": 0,
            })

        s = summary([row(1, 20, -3), row(4, 10, -7)])
        self.assertEqual(s["ccdRemovedJMax"], 4)
        self.assertEqual(s["datKineticRemovedJMax"], 20)
        self.assertEqual(s["datMechanicalChangeJMax"], -3)
        self.assertEqual(s["unresolvedMax"], 0)

    def test_absent_counters_stay_unavailable(self):
        s = summary([dict(id="S11", contact="edge", results=[], metrics={})])
        for key in ("datKineticRemovedJMax", "datMechanicalChangeJMax", "unresolvedMax"):
            self.assertIsNone(s[key])
