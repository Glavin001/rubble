"""A net contact budget cannot catch work returned in a later step."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from impact_work import check
from roadmap import crash_budget


class WorkTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)
        # A 1 kg point arriving at 2 m/s and stopping at a fixed plane.
        self.frames = [dict(step=i, contact=-2., ledger=-2., rows=-2. if i==1 else 0.,
                            zones=0., zone_count=0, zone_spin=0, beam=0., stored=0., unresolved=0, largest=None)
                       for i in range(1,1201)]
        self.frames[0]["largest"] = dict(pre=-2., post=0., prior=0., impulse=2., work=-2.)

    def review(self):
        data = dict(steps=self.frames, kmh=60, offset=.9, incident=100.)
        (self.folder / "impact-60.json").write_text(json.dumps(data))
        return check(self.folder, "backs_apart_offset_velocity_contact", 100., -2.)

    def test_gain_hidden_by_later_dissipation(self):
        self.assertEqual([], self.review())
        self.frames[300].update(contact=-1., ledger=-1., rows=1.)
        self.frames[301].update(rows=-1.)
        self.assertEqual([],crash_budget("crash before reverse · incident_j=100 signed_contact_j=-2"))
        self.assertIn("step 301",self.review()[0])

    def test_skipped_zone_even_if_unresolved_count_is_zero(self):
        self.frames[200].update(zone_count=1, zone_spin=1)
        self.assertIn("rotation skipped at step 201", self.review()[0])
        for bad in [2, -1, False, 0.1]:
            self.frames[200]["zone_spin"] = bad
            with self.assertRaises(ValueError):
                self.review()

    def test_incomplete_or_inconsistent(self):
        for patch in (dict(step=100),dict(contact=-1.),dict(zones=float("nan"))):
            original = self.frames[100]
            self.frames[100] = {**original, **patch}
            with self.assertRaises(ValueError):
                self.review()
            self.frames[100] = original
        self.frames[0]["largest"]["prior"] = .1
        with self.assertRaises(ValueError):
            self.review()
        self.frames[0]["largest"]["post"] = -.1
        self.frames[-1]["unresolved"] = 1
        self.assertIn("unresolved", self.review()[0])
        self.frames.pop()
        with self.assertRaises(ValueError):
            self.review()
