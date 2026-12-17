"""Known-answer exercises for the second observation required for every assignment."""
import json
import unittest

import assignment

from contracts import CHECKS
from evidence import COMPANIONS, grade
from test_contracts import trials


def companions():
    # lawful companion, a second lawful recording and targeted invalid edits.
    yield "V1", dict(fork_words=[[3,1],[3,1]], start_gaps=[0,0], resolution_m=.001), dict(
        start_gaps=[.0001,.0001]), [dict(fork_words=[[3,1],[1,3]]), dict(start_gaps=[2,2]),
                                  dict(resolution_m=.5)]
    yield "V2", dict(light_peak=.012,light_set=0,resolution_m=.0001), dict(light_set=-.0001), [
        dict(light_peak=0), dict(light_set=.004)]
    yield "V3", dict(extension_mm=[2,8,0],release_n=[600,1200]), dict(release_n=[601,1199]), [
        dict(extension_mm=[2,4,0]), dict(extension_mm=[2,8,.3]), dict(release_n=[590,1200])]
    patch = {"bar":[[7,1],[9,2]]}
    yield "V4", dict(required=["bar"],faces=patch,binding=patch), dict(binding={"bar":[[9,2],[7,1]]}), [
        dict(binding={"bar":[[7,2],[9,1]]}),dict(required=["bar","can"]),dict(faces={"bar":[]})]
    yield "V5", dict(before=[["drive",0],["drive",1]],after=[["drive",1]]), dict(
        after=[["drive","shaft"],["shaft",1]]), [
        dict(after=[]),dict(after=[["drive",1],[1,0]])]
    yield "V6", dict(incoming_z=[[.2]*5,[.2]*5],backed_turning_z=.02),dict(backed_turning_z=-.01), [
        dict(incoming_z=[[.2]*5,[.3]*5]),dict(backed_turning_z=.1)]
    yield "V7", dict(rest_areas=[.1184,.0008,.0008],painted=[0,1],live=[0,1]),dict(live=[1,0]), [
        dict(live=[0,2]),dict(live=[0,0,1]),dict(live=[0],painted=[0])]
    yield "V8", dict(prefix_steps=[0,1],participants=list(range(8)),crossings=[]),dict(
        participants=list(reversed(range(8)))), [dict(prefix_steps=[0]),dict(participants=[0,1]),
                                               dict(crossings=[4])]
    direct = [["floor","base"]]
    yield "B1", dict(supported=direct,failed=[],adjacent=direct),dict(
        supported=[["floor","beam"],["beam","base"]]), [dict(failed=direct),dict(adjacent=[])]
    yield "B2", dict(collapsed_mass=0,adjacent_clearance=.2),dict(adjacent_clearance=.1), [
        dict(collapsed_mass=50),dict(adjacent_clearance=-.2)]
    yield "B3", dict(weak_delta_p=[-200,200],strong_delta_p=[-250,250],error_ns=.1),dict(
        weak_delta_p=[-200.03,200.01]), [dict(weak_delta_p=[0,200]), dict(strong_delta_p=[-200,200])]
    member = ["post",80000,["a"],[1,2],[3,4]]
    yield "B4", dict(authored=[member],imported=[member]),dict(
        imported=[["post",80000,["a"],[2,1],[4,3]]]), [
        dict(imported=[["post",80000,[],[1,2],[3,4]]]),dict(imported=[member,member]),
        dict(imported=[["post",80000,["a"],[1,2],[]]])]
    yield "B5", dict(clearance=[.1,.2], load_n=900,reaction_n=900,error_n=1),dict(reaction_n=899), [
        dict(reaction_n=0),dict(clearance=[.1,-.1])]
    yield "B6", dict(off_contacts={"joint":3},off_chips=[]),dict(), [
        dict(off_contacts={"joint":2}),dict(off_chips=[["joint",4]])]
    yield "B7", dict(cut_storeys=[3],impacted=[[3,3],[2,5],[1,9]]),dict(), [
        dict(cut_storeys=[3,2,1]),dict(impacted=[[3,3],[2,5]])]
    yield "B8", dict(fragments=["slab"],hit=["slab","beam",10,100],member_ids=["beam"]),dict(
        fragments=["slab","wall"]), [dict(fragments=["wall"]),dict(hit=["slab","beam",8,100])]
    yield "X1", dict(first=[1,9,400,-400],second=[12,14,2800,-2800],error_ns=.1),dict(
        first=[1,9,-400,400]), [dict(first=[1,9,400,400]),dict(second=[12,14,5600,-5600])]
    yield "G1", dict(last=4,width=2,cpu_steps=list(range(5)),gpu_steps=list(range(5))),dict(), [
        dict(last=3),dict(width=3),dict(gpu_steps=[0,2,2,3,4])]
    a,b = [[k,20,80,29,list(range(20,80))] for k in ("a","b")]
    yield "G2", dict(windows=[a,b]),dict(windows=[b,a]), [
        dict(windows=[a,a]),dict(windows=[a,["b",20,80,80,b[-1]]]),
        dict(windows=[a,["b",20,80,29,b[-1][1:]]])]


class EvidenceTests(unittest.TestCase):
    def test_coverage(self):
        self.assertCountEqual(COMPANIONS, CHECKS)
        self.assertCountEqual((row for row,*_ in companions()), CHECKS)

    def test_all_briefs_and_examples(self):
        for row in CHECKS:
            with self.subTest(row=row):
                text = assignment.brief(row)
                self.assertIn(f"roadmap.py {row}", text)
                self.assertIn(COMPANIONS[row].__name__, text)
                record = json.loads(json.dumps(assignment.example(row)))
                grade(row, **record)

    def test_companions(self):
        controls = {row: data for row,data,_ in trials()}
        for row, example, variation, edits in companions():
            with self.subTest(row=row):
                grade(row, controls[row], example)
                grade(row, controls[row], {**example, **variation})
                for key in example:
                    with self.assertRaises(ValueError):
                        grade(row, controls[row], {k:v for k,v in example.items() if k != key})
                for edit in edits:
                    with self.assertRaises(ValueError, msg=str(edit)):
                        grade(row, controls[row], {**example, **edit})
