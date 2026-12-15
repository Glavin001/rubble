"""Synthetic section and export controls, no recorded vehicles required."""
import io
import json
import math
import runpy
import struct
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

tool = runpy.run_path(str(Path(__file__).with_name("floor_sections.py")))


class FloorSections(unittest.TestCase):
    def test_weld_trial_requires_both_sides_and_every_tunnel_site(self):
        rows = [dict(name="floor_cross_member_" + n, spotConnected=True,
                     tunnel=dict(spotCount=2, spotsInReach=2)) for n in ("l", "r", "l_2", "r_2")]
        check = tool["require_midsize_paths"]
        check(dict(members=rows))
        for last in [[], [rows[0]], [dict(rows[3], spotConnected=False)],
                     [dict(rows[3], tunnel=dict(spotCount=2, spotsInReach=1))]]:
            with self.assertRaises(ValueError):
                check(dict(members=rows[:3] + last))

    def test_strip_capacity_and_bends(self):
        # Geometry and gauge comparable to an open stamped channel.
        lengths = [.087, .0664, .0625, .0172]
        points = np.array([[0, 0, 0], [0, .087, 0], [0, .087, .0664],
                           [0, .0245, .0664], [0, .0245, .0836]])
        seg = np.stack([points[:-1], points[1:]], axis=1)[[1, 3, 0, 2]]
        strips = list(tool["runs"](seg))
        if strips[0][0] < strips[-1][0]:
            strips.reverse()
        np.testing.assert_allclose([w for w, _ in strips], lengths)
        self.assertEqual([free for _, free in strips], [True, False, False, True])
        capacity = lambda w, free: tool["winter"](w, free, .0013368, 210e9, 360e6)
        self.assertAlmostEqual(sum(capacity(*s) for s in strips), 63500, delta=100)
        self.assertAlmostEqual(sum(capacity(w, False) for w in lengths), 79900, delta=100)
        closed = np.concatenate([seg, [points[[-1, 0]]]])
        with self.assertRaisesRegex(ValueError, "Closed"):
            list(tool["runs"](closed))

    def test_cut_through_vertex_avoids_double_count(self):
        edges = np.array([[[0., 0, 0], [0, 1, 0], [1, 0, 0]],
                          [[0., 0, 0], [0, 1, 0], [-1, 0, 0]]])
        self.assertEqual(len(tool["section"](edges, 0.)), 1)

    def test_normal_projection_and_actual_segment_distance(self):
        seg = np.array([[[0., 0., 0.], [0., .5, .5]]])
        pos = dict(a=np.array([-1., 0., 0.]), b=np.array([1., .5, .5]),
                   c=np.array([1., 1., 0.]))
        links = tool["crossings"](seg, 0., pos, [('a','b',300.), ('a','c',1000.)])
        # The second link crosses the bounding box, far from the line.
        self.assertEqual(len(links), 1)
        self.assertAlmostEqual(links[0]["projectedN"], 300.*2/math.sqrt(4.5), places=2)

    def test_overlapping_but_disconnected_beams(self):
        pos = {n: np.array([x, 0., 0.]) for n, x in zip("abcd", [0., .3, .2, .55])}
        rows = [dict(xMm=100, links=[dict(nodes=['a','b'])]),
                dict(xMm=250, links=[dict(nodes=['a','b']), dict(nodes=['c','d'])]),
                dict(xMm=400, links=[dict(nodes=['c','d'])])]
        check = lambda: tool["continuity"](rows, pos, [pos['a'], pos['d']])[1]
        self.assertFalse(check())
        rows[1]['links'].append(dict(nodes=['b','c']))
        self.assertTrue(check())
        # A missing sample in the middle invalidates a spanning link.
        rows[1]['links'].pop(0)
        self.assertFalse(check())

    def test_spot_path_does_not_waive_missing_centroid(self):
        with tempfile.TemporaryDirectory() as tmp:
            rig = Path(tmp)
            export(rig, 100000.)
            file = rig / 'audit/model.json'
            model = json.loads(file.read_bytes())
            model['joins'][1]['points_m'].append([.4, .32, -.6])
            # A redundant source record must not overweight a reachable spot.
            model['joins'].append(dict(a=3, b=1, kind="spotweld", points_m=[[.4, .12, -.6]]))
            file.write_text(json.dumps(model))
            member = tool["audit"](rig)["members"][0]
            self.assertFalse(member["connected"])
            self.assertTrue(member["spotConnected"])
            self.assertEqual(member["spotPath"], ["a", "b"])
            self.assertEqual(member["sill"]["spotsInReach"], 1)
            self.assertEqual(member["sill"]["spotCount"], 2)
            self.assertEqual(member["sill"]["spotFraction"], .5)
            self.assertEqual(member["sill"]["missMm"], 100.)
            self.assertEqual(member["sill"]["spotMissMm"], 0.)
            with redirect_stdout(io.StringIO()):
                self.assertEqual(tool["main"]([tmp, "--strict"]), 1)

    def test_centroid_does_not_imply_spot_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            rig = Path(tmp)
            export(rig, 100000.)
            file = rig / 'audit/model.json'
            model = json.loads(file.read_bytes())
            model['joins'][1]['points_m'] = [[.4, .02, -.6], [.4, .22, -.6]]
            file.write_text(json.dumps(model))
            report = tool["audit"](rig)
            self.assertTrue(report["passed"])
            member = report["members"][0]
            self.assertTrue(member["connected"])
            self.assertFalse(member["spotConnected"])
            self.assertEqual(member["spotPath"], [])
            self.assertEqual(member["sill"]["spotFraction"], 0.)

    def test_strict_only_on_request_and_invalid_data_always_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            rig = Path(tmp)
            export(rig, 100000.)
            self.assertTrue(tool["audit"](rig)["passed"])
            export(rig, 1000.)
            report = io.StringIO()
            with redirect_stdout(report):
                self.assertEqual(tool["main"]([tmp, "--json"]), 0)
                self.assertEqual(tool["main"]([tmp, "--strict"]), 1)
            row = json.loads(report.getvalue().splitlines()[0])[0]["members"][0]
            self.assertTrue(row['connected'])
            self.assertTrue(row['issues'])
            self.assertEqual(row['sections'][0]['coarseN'], 1000.)
            export(rig, 1000., area=3.)
            with self.assertRaisesRegex(ValueError, "area"):
                tool['audit'](rig)


def export(rig, force, area=.012):
    """Single transverse sheet with one body link and two attachment sites."""
    name = 'floor_cross_member_l'
    part = dict(id=1, name=name, area_m2=area, thickness_m=.001,
                material=dict(e_pa=210e9, yield_pa=360e6),
                box_lo_m=[.1, .1, -.6], box_hi_m=[.4, .14, -.6])
    joins = [dict(a=1, b=i, kind="spotweld", points_m=[[x, .12, -.6]])
             for i, x in enumerate([.1, .4], start=2)]
    parts = [part, dict(id=2, name='tunnel_c'), dict(id=3, name='sill_l')]
    (rig / 'audit').mkdir(exist_ok=True)
    (rig / 'audit/model.json').write_text(json.dumps(dict(name="car", parts=parts, joins=joins)))
    body = dict(nodes=[[], ['a', .1, .6, .12], ['b', .4, .6, .12]],
                beams=[[], ['a','b',dict(beamType='|NORMAL', beamSpring=1e6,
                                         beamDeform=1e5, beamStrength=force)]])
    (rig / 'car').mkdir(exist_ok=True)
    (rig / 'car/car_body.jbeam').write_text(json.dumps(dict(car_body=body)))
    payload = struct.pack("<12f6H", .1,.1,-.6, .1,.14,-.6, .4,.14,-.6, .4,.1,-.6, 0,1,2, 2,3,0)
    doc = dict(nodes=[dict(mesh=0)], meshes=[dict(name=name, primitives=[
        dict(attributes=dict(POSITION=0), indices=1)])],
        accessors=[dict(type="VEC3", componentType=5126, count=4, bufferView=0),
                   dict(type="SCALAR", componentType=5123, count=6, bufferView=1)],
        bufferViews=[dict(buffer=0,byteLength=48),dict(buffer=0,byteOffset=48,byteLength=12)])
    header = json.dumps(doc).encode()
    header += b' '*(-len(header) % 4)
    file = struct.pack('<4sIII4s', b'glTF', 2, 28+len(header)+len(payload), len(header), b'JSON')
    (rig / 'car/car.glb').write_bytes(file + header + struct.pack('<I4s', len(payload), b'BIN\0') + payload)


if __name__ == "__main__":
    unittest.main()
