"""Counterexamples for the graders. These are invented measurements, never solver evidence."""
from pathlib import Path
import re
import unittest

from contracts import CHECKS, validate
from cpu import LIMITS, TESTS, exact_pass


def trials():
    # One admissible observation and changes that each invalidate it alone.
    yield "V1", dict(touch_impulse=2, powered=[1, .4, .6, 1200, 1500], coast=[.1, .05, .05],
                     crossings=[]), [dict(touch_impulse=0), dict(crossings=[39]),
                                     dict(powered=[1, .4, .6, 1200, 0])]
    offsets = [[2, 7], [8, 3]]
    yield "V2", dict(wall=[.5, .42, 1], pair=[[.51, .41, .98], [.49, .42, 1.04]],
                     offsets=offsets), [dict(offsets=[offsets[0]] * 2),
                                        dict(pair=[[.5, .42, 1], [.5, .05, 1]])]
    path = [["cover", "backup"], ["backup", "body"]]
    yield "V3", dict(reactions=[[200, 200], [0, 800], [0, 0]], area=[.15] * 4,
                     links=[path + [["cover", "body"]], path, []]), [
        dict(links=[path, path, [["cover", "trim"], ["trim", "body"]]]),
        dict(area=[.15, .15, .14, .14]), dict(reactions=[[200, 200], [0, 0], [0, 0]])]
    yield "V4", dict(depth_mm=[70] * 400 + [0] * 600, live_crossings=[], unbound_faces=[]), [
        dict(depth_mm=[11] * 401 + [0] * 599), dict(depth_mm=[0] * 600 + [31] + [0] * 399),
        dict(depth_mm=[]), dict(live_crossings=[102]), dict(unbound_faces=[3])]
    yield "V5", dict(tap=[4, 4], strike=[0, 2], severed=[0], braking=[0, -4]), [
        dict(strike=[1, 2]), dict(severed=[]), dict(braking=[0, 0])]
    yield "V6", dict(bare_z=[-.1]*5, backed_z=[.1]*5, bare_work=-.06, backed_work=-.3), [
        dict(backed_work=-.48005), dict(bare_z=[.12]*5), dict(backed_z=[])]
    yield "V7", dict(rest_area=.12, lost_area=.0008, bridges=[], probe_z=[.1, -.3, .15],
                     later_work=-.06), [dict(lost_area=.04), dict(bridges=[4]),
                                         dict(probe_z=[.1, -.3, -.3]), dict(later_work=-2.03421)]
    hits = [[i+1, i, i+1, 400] for i in range(7)]
    yield "V8", dict(hits=hits, isolated=[[0], [1]], opening=[[0], [1]],
                     damage=[1, 2, .05, .08]), [dict(hits=hits[::2]), dict(opening=[[0], [2]]),
                                                dict(damage=[1, 2, .05, .05])]
    quiet = [[0, 400]] * 3
    yield "B1", dict(intact=quiet, infill=quiet, critical=[[0, 400], [.03, 400], [.2, 0]],
                     neighbor=quiet), [dict(critical=[[0, 400], [0, 0], [.3, 0]]),
                                       dict(neighbor=quiet[:-1] + [[.2, 0]])]
    yield "B2", dict(weak=[-.4, -.1, -.2, 400], left=[.2, .02, -.3, 310],
                     right=[.3, -.4, .04, 310]), [dict(right=[.3, .02, -.3, 310]),
                                                  dict(left=[.2, .02, .02, 0])]
    yield "B3", dict(fall=1, weak=[3, 4, 200, 80], strong=[3, None, 250, 80],
                     simultaneous=[[0, 5, 30], [1, 5, 40]]), [
        dict(weak=[3, 2, 200, 80]), dict(simultaneous=[[0, 5, 30], [0, 5, 40]])]
    yield "B4", dict(glass=2, infill=4, frame=None, near=[0], shifted=[1], far=[]), [
        dict(shifted=[0]), dict(far=[1]), dict(frame=5), dict(glass=4)]
    settled = [[0, 0, 0]] * 301
    yield "B5", dict(xyz=settled, wake_steps=[301], breaks=[], strike=301,
                     impulse=3, velocity=.2), [dict(wake_steps=[120, 301]), dict(velocity=0),
                                              dict(xyz=settled[:1]+[[0,.02,0]]+settled[2:])]
    states = [[1, 0], [2, 0], [3, 1], [4, 1], [5, 1]]
    yield "B6", dict(on=states, off=states, contacts={"joint": 3}, chips=[["joint", 4]]), [
        dict(chips=[["joint", 1]]), dict(off=states[:2]), dict(chips=[])]
    yield "B7", dict(chain=[[3,1,1,3], [2,3,4,5], [1,6,7,9]], transfers=[[3,2,3,10],[2,1,5,8]],
                     survivors=[5,3,0], lean=[-.02,.03]), [dict(transfers=[]), dict(lean=[.02,.03])]
    ids = list(range(10000))
    quiet = [[i,[],[]] for i in range(4,10)]
    yield "B8", dict(storeys=[5,6], strike_a=4, hit_b=["beam", 10, 100], failed_b=["beam", 12],
                     distant_hits=[], distant_failures=[], routes=[-.5,.2],
                     end=12, active=quiet+[[10,ids[:5000],ids[5000:]], [11,[],[]], [12,[],[]]]), [
        dict(active=quiet+[[10,ids[:5000],ids[5000:6000]], [11,ids[:5000],ids[6000:]], [12,[],[]]]),
        dict(active=quiet+[[10, [1]*5000, [2]*5000], [11,[],[]], [12,[],[]]]), dict(distant_failures=["beam"]),
        dict(failed_b=["beam", 8]), dict(routes=[-.5,-.2])]
    yield "X1", dict(crush=.3, contact=[1, 9], failure=[2, 9, 14], landing=[12, 14, 2800],
                     dent=[0, .06], stronger_failures=[]), [dict(landing=[12, 33, 2800]),
                                                           dict(stronger_failures=[9])]
    yield "G1", dict(cpu=states, gpu=states), [dict(gpu=[]), dict(cpu=[], gpu=[]),
                                              dict(gpu=[[1, 0], [2, 1], [3, 1]])]
    samples = [[i, 6, 2] for i in range(60)]
    run = ["a", 1000, samples]
    yield "G2", dict(runs=[run, ["b", 992, samples]]), [dict(runs=[run, run]),
        dict(runs=[run, ["b", 1000, samples[:59]]]), dict(runs=[run, ["b", 1010, samples]]),
        dict(runs=[run, ["b", 1000, samples[:59]+[[59,8.01,1]]]])]


class GraderTests(unittest.TestCase):
    def test_only_the_named_control_counts(self):
        log = "test lab::probe ... ok\ntest result: ok. 1 passed; 0 failed; 0 ignored;\n"
        self.assertTrue(exact_pass(log, "lab::probe"))
        for changed in (log.replace("probe", "other"), log.replace("1 passed", "0 passed"),
                        log.replace("0 ignored", "1 ignored"), log + log, log.splitlines()[1]):
            self.assertFalse(exact_pass(changed, "lab::probe"))

    def test_each_required_row_has_one_grader_and_a_challenge(self):
        roadmap = (Path(__file__).resolve().parents[3] / "ROADMAP.md").read_text()
        required = roadmap.split("## Above the line")[1].split("✂️ V1 CUT LINE")[0]
        rows = re.findall(r"^\| \d+ · ([A-Z]\d+) \|", required, re.M)
        self.assertCountEqual(rows, list(CHECKS))
        self.assertCountEqual(rows, [row for row, _, _ in trials()])
        self.assertCountEqual(rows, [*TESTS, "V8", "B6", "X1", "G1", "G2"])
        self.assertEqual(set(LIMITS), {"V6", "V7"})

    def test_control_and_single_faults(self):
        for row, good, challenges in trials():
            with self.subTest(row=row):
                validate(row, good)
                self.assertTrue(challenges)
                for edit in challenges:
                    with self.subTest(field=next(iter(edit))):
                        with self.assertRaises(ValueError):
                            validate(row, {**good, **edit})
                with self.assertRaises((TypeError, ValueError)):
                    validate(row, {})

    def test_no_boolean_or_nonfinite_observations(self):
        for value in [float("nan"), float("inf"), True]:
            with self.assertRaises(ValueError):
                validate("V1", {"touch_impulse": value})
