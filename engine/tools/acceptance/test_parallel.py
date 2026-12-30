"""Counterexamples for independent work assignments and moving passage."""
from graphlib import CycleError
import unittest

from cpu import ENGINE
from dependencies import graph
from lanes import crossing, margin, walk
from route import AXES


class DependencyTests(unittest.TestCase):
    text = (ENGINE.parent / "ROADMAP.md").read_text()

    def test_independent_starts_and_join(self):
        incoming, outgoing = graph(self.text)
        for key in ("V1","V2","V3","B1","B2","B3"):
            self.assertFalse(incoming[key])
        self.assertEqual(set(incoming["B7"]), {"B1","B3"})
        self.assertIn("B8", outgoing["B7"])

    def test_cycle_cannot_be_scheduled(self):
        with self.assertRaises(CycleError):
            graph(self.text.replace("flowchart TD\n", "flowchart TD\n  G2 --> V1\n"))

    def test_wrong_rank_or_orphan_rejected(self):
        for text in (self.text.replace('V1["1 ·', 'V1["2 ·'),
                     self.text.replace("B6 & B8", "B8")):
            with self.assertRaises(ValueError):
                graph(text)


class PassageTests(unittest.TestCase):
    def test_endpoints_are_insufficient(self):
        a = dict(center=(-1,0,0), half=(.1,.1,.1), rotation=AXES)
        b = dict(a, center=(1,0,0))
        for box in (a,b):
            self.assertGreater(margin(box,(0,0,0),(.3,.3,.9)),0)
        self.assertFalse(crossing(a,b,(0,0,0)))
        self.assertTrue(crossing(a,b,(0,0,2)))

    def test_turning_bar_and_grazing(self):
        a = dict(center=(0,1.5,0), half=(2,.1,.1), rotation=AXES)
        b = dict(a, rotation=((-1,0,0),(0,-1,0),(0,0,1)))
        self.assertTrue(crossing(a,a,(0,0,0)))
        self.assertFalse(crossing(a,b,(0,0,0)))
        touch = dict(a, center=(0,.5,0), half=(.125,.25,.25))
        self.assertEqual(margin(touch,(0,0,0),(.25,.25,.25)),0)

    def test_missing_taller_wall_rejected(self):
        with self.assertRaisesRegex(ValueError, "walk controls"):
            walk([dict(height=.4,lane=l,speed=24,braced=True) for l in [-1,1]])


class ReplayTests(unittest.TestCase):
    def test_control_cannot_hide_failed_row(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from replays import write

        with TemporaryDirectory() as temp:
            root = Path(temp)
            run = root / "a run"
            page = run / "V2-2" / "index.html"
            page.parent.mkdir(parents=True)
            page.write_text("test recording")
            (run / "results.json").write_text(json.dumps({"V2": [
                dict(log="V2-2.log", test="crush_rails", status="PASS", details=[]),
                dict(test="sedan", status="FAIL", details=["disagreement"]),
            ]}))
            write(root / "index.html", [run])
            index = (root / "index.html").read_text()
            self.assertIn('a%20run/V2-2/index.html', index)
            self.assertIn('V2</a> FAIL', index)
            self.assertIn('>PASS</b>', index)

            page.parent.rename(run / "V1-5")
            (run / "results.json").write_text(json.dumps({"V1": [
                dict(log="V1-5.log", test="powered_withdrawal_beats_coast", status="PASS", details=[]),
                dict(test="V1 / offset surface intersections", status="FAIL", details=["crossing"]),
            ]}))
            write(root / "withdrawal.html", [run])
            withdrawal = (root / "withdrawal.html").read_text()
            self.assertIn('>FAIL</b>', withdrawal)
            self.assertIn('crossing', withdrawal)
            self.assertNotIn('>PASS</b>', withdrawal)
