"""A passing component or downstream scene cannot hide an upstream failure."""
from contextlib import redirect_stdout
from html import unescape
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from cpu import controls, ENGINE
from dependencies import current_task, graph
from queue_graph import diagram
import re
from queue_cpu import observations, plan
from queue_page import write
from roadmap import scene_name


class ParallelQueueTests(unittest.TestCase):
    def test_independent_task_visible_even_when_full_scene_waits(self):
        from assignment import brief
        row, task = current_task()
        self.assertTrue(brief(row).startswith(task))
        self.assertIn("python3 -B", task)
        incoming, _ = graph((ENGINE.parent / "ROADMAP.md").read_text())
        groups = plan(incoming, {})
        if incoming[row]:
            self.assertIn(row, [r for _,r,*_ in groups["Waiting on evidence"]])
        with TemporaryDirectory() as temp:
            board = Path(temp) / "index.html"
            write(board, [], groups)
            self.assertIn(task, unescape(board.read_text().split("<svg")[0]))

    def test_board_links_all_published_prerequisites_and_only_those(self):
        text = (ENGINE.parent / "ROADMAP.md").read_text()
        parents, _ = graph(text)
        html = diagram(text, plan(parents, {"V1": "FAIL", "B1": "PASS"}))
        self.assertCountEqual(re.findall(r'data-key="(\w+)"', html), parents.keys())
        self.assertCountEqual(re.findall(r'data-from="(\w+)" data-to="(\w+)"', html),
                              [(src,dst) for dst,inputs in parents.items() for src in inputs])
        self.assertIn('href="#V1" data-key="V1" class="FAIL"', html)
        self.assertIn('href="#B1" data-key="B1" class="PASS"', html)
        self.assertIn('href="#G1" data-key="G1" class="UNRUN"', html)

    def test_failed_parent_survives_a_local_pass_and_a_diamond(self):
        incoming = {"A": [], "B": [], "C": ["A","B"], "D": ["A","C"]}
        states = dict(A="FAIL", B="MISSING", C="PASS", D="PASS")
        result = plan(incoming, states)
        self.assertEqual([r for _,r,*_ in result["Parallel CPU work"]], ["A","B"])
        self.assertEqual(result["Waiting on evidence"][-1], (4,"D","PASS","A, B"))
        self.assertEqual(result["CPU scene passed"], [])
        states.update(A="PASS", B="PASS", D="MISSING")
        self.assertEqual(plan(incoming,states)["Parallel CPU work"][0][1], "D")

    def test_never_treat_an_unmeasured_input_as_passed(self):
        result = plan({"V1": [],"V8": ["V1"]}, {"V8":"PASS"})
        self.assertEqual(result["Parallel CPU work"][0][2], "UNRUN")
        self.assertEqual(result["Waiting on evidence"][0][-1], "V1")

    def test_old_green_scene_needs_new_work_evidence(self):
        with TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            folder = Path(temp)
            (folder/"revision.txt").write_text("old\nV5\n")
            checks = [dict(log=label+".log", test=name, status="PASS")
                      for _,name,label,_ in controls("V5")]
            checks.append(dict(test=scene_name("V5"), status="PASS"))
            for expected in ("RERUN", "UNVERIFIED"):
                (folder/"results.json").write_text(json.dumps({"V5":checks}))
                self.assertEqual(observations([folder], ["V5"])["V5"], expected)
                checks.append(dict(test="V5 / physical work balance", status="UNVERIFIED"))

    def test_disjoint_selections_and_current_controls(self):
        with TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            folder = Path(temp)
            (folder/"revision.txt").write_text("revision\nB5\n")
            checks = [dict(log=label+".log", test=name, status="PASS")
                      for _,name,label,_ in controls("B5")]
            def read(rows):
                (folder/"results.json").write_text(json.dumps({"B5":rows}))
                return observations([folder],["B5"])["B5"]
            self.assertEqual(read(checks), "RERUN")
            checks.append(dict(test=scene_name("B5"),status="PASS"))
            self.assertEqual(read(checks[1:]), "RERUN")
            self.assertEqual(read(checks), "PASS")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                observations([folder,folder],["B5"])
            (folder/"revision.txt").write_text("revision\nB1 B5\n")
            with self.assertRaisesRegex(ValueError, "incomplete"):
                read(checks)

    def test_refresh_replaces_the_entire_row_even_when_it_regresses(self):
        with TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            root = Path(temp)
            base, fresh = root/"base", root/"fresh"
            base.mkdir()
            fresh.mkdir()
            def good(row):
                cases = [dict(log=label+".log", test=name, status="PASS")
                         for _,name,label,_ in controls(row)]
                return cases + [dict(test=scene_name(row),status="PASS")]
            rows = ["B1", "B5"]
            (base/"revision.txt").write_text("old\nB1 B5\n")
            (base/"results.json").write_text(json.dumps({row:good(row) for row in rows}))
            (fresh/"revision.txt").write_text("new\nB5\n")
            current = good("B5")
            current[0].update(status="FAIL", details=["new failure"])
            for cases, expected in ((current, "FAIL"), (current[1:], "RERUN")):
                (fresh/"results.json").write_text(json.dumps({"B5": cases}))
                actual = observations([fresh], rows, base)
                self.assertEqual(actual, {"B1": "PASS", "B5": expected})
            with self.assertRaisesRegex(ValueError, "duplicate"):
                observations([fresh, fresh], rows, base)

    def test_board_links_original_evidence_without_overwriting(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            folder = root/"first run"
            page = folder/"V2-3"/"index.html"
            page.parent.mkdir(parents=True)
            page.write_text("replay")
            (folder/"revision.txt").write_text("revision\nV2\nmodified\n")
            case = dict(test="sedan_crush", status="FAIL", log="V2-3.log",
                        details=["<unsafe>"])
            (folder/"results.json").write_text(json.dumps({"V2":[case]}))
            groups = plan({"V2": [], "V8": ["V2"]}, {"V2":"FAIL"})
            board = root/"queue.html"
            write(board,[folder],groups)
            text = board.read_text()
            for item in ("first%20run/V2-3/index.html", "dirty", "&lt;unsafe&gt;",
                         'href="#V2"', "roadmap.py V2"):
                self.assertIn(item, text)
            with self.assertRaises(FileExistsError):
                write(board,[folder],groups)
