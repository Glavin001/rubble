"""Counterexamples found by auditing the meaning of each measurement."""
from copy import deepcopy
from math import nextafter, inf
import unittest

from contracts import validate
from test_contracts import trials


def faults():
    data = {row: good for row, good, _ in trials()}
    # The control is a literal two-link hanger plus one direct clip.
    links = data["V3"]["links"]
    yield "V3", dict(links=[links[0], links[1]+[["cover","trim"],["trim","body"]], []])
    yield "V3", dict(links=[links[0]*2, links[1], []])
    yield "V4", dict(depth_mm=[0]*600 + [nextafter(30., inf)] + [0]*399)
    yield "V5", dict(severed=[0.0])
    yield "V6", dict(bare_work=nextafter(-.3125, -inf))
    yield "V7", dict(later_work=nextafter(.0001, inf))
    yield "V8", dict(damage=[1., 2, .05, .08])
    yield "B1", dict(critical=[[.3,400],[.03,400],[.2,0]])
    yield "B2", dict(weak=[-.4,-.1,-.2,400,999])
    yield "B3", dict(simultaneous=[[0,0,30],[1,0,40]])
    yield "B4", dict(near=[0.])
    yield "B5", dict(strike=900, wake_steps=[900])  # unobserved interval
    yield "B6", dict(chips=[["joint", 999]])
    yield "B7", dict(transfers=[[3,2,3.,10],[2,1,5,8]])
    yield "B7", dict(survivors=[5,2.5,0])
    quiet = [[i,[],[]] for i in range(4,10)]
    ids = list(range(10000))
    yield "B8", dict(active=quiet+[[10,ids[:5000],ids[5000:]], [11,[2],[2]], [12,[],[]]])
    yield "B8", dict(active=quiet+[[10,ids[:5000],ids[5000:]], [10,[2],[3]], [12,[],[]]])
    yield "B8", dict(active=quiet+[[999,ids[:5000],ids[5000:]], [11,[],[]], [12,[],[]]])
    yield "X1", dict(failure=[2,9.,14])
    yield "G2", dict(runs=[[i,1,[[s,8,2] for s in range(60)]] for i in (0,1)])


class IntegrityTests(unittest.TestCase):
    def test_semantic_faults(self):
        controls = {row: good for row, good, _ in trials()}
        for row, change in faults():
            with self.subTest(row=row, field=next(iter(change))):
                with self.assertRaises(ValueError):
                    validate(row, {**controls[row], **change})

    def test_equivalent_representations(self):
        controls = {row: good for row, good, _ in trials()}
        links = controls["V3"]["links"]
        validate("V3", {**controls["V3"], "links":
                        [[edge[::-1] for edge in reversed(stage)] for stage in links]})
        rest = controls["B5"]
        validate("B5", {**rest, "xyz": rest["xyz"]*2, "strike":602, "wake_steps":[602]})
        validate("B6", {**controls["B6"], "chips":[["joint",3]]})

    def test_evidence_is_finite_and_complete(self):
        for row, good, _ in trials():
            for key in good:
                with self.subTest(row=row, field=key):
                    broken = deepcopy(good)
                    del broken[key]
                    with self.assertRaises(ValueError):
                        validate(row, broken)
                    for bad in (True, inf, float("nan"), {}, "yes"):
                        with self.assertRaises(ValueError):
                            validate(row, {**good, key:bad})
