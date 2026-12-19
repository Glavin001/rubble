"""Adversarial traces for the intact contact-skin observer."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from struct import pack

import bumper_sweep as sweep
from test_withdrawal import example


A = [(-1.,0.,0.),(1.,0.,0.),(0.,-1.,0.)]
Z = 1 / 2048
B = [(0.,-1.,Z),(0.,1.,Z),(0.,0.,1.)]
FACES = [[[0,1,2]],[[0,1,2]]]


class BumperSweepTests(unittest.TestCase):
    def test_skew_edges_satisfy_the_bound_without_a_near_node(self):
        # The horizontal spans meet only in projection. The nearest
        # points are both strictly inside the segments.
        a = [A[0], A[1], (0.,0.,-1.)]
        gap, pair = sweep.witness([a,B],FACES)
        self.assertEqual(gap, Z)
        self.assertEqual(pair, [[1,0],[1,0]])
        # Two infinite lines at the same distance with disjoint segments.
        self.assertGreater(sweep.witness([a,[(x+2,y,z) for x,y,z in B]],FACES)[0],.001)

    def test_endpoints_may_be_clear_after_swapping_sides(self):
        high = [(x,y,Z) for x,y,_ in A]
        low = [(x,y,-Z) for x,y,_ in A]
        self.assertTrue(sweep.separated(A,high,A,high))
        self.assertTrue(sweep.separated(A,low,A,low))
        self.assertFalse(sweep.separated(A,high,A,low))
        self.assertFalse(sweep.separated(A,high,A,A))
        self.assertEqual(len(list(sweep.candidates([A,high],[A,low], FACES))),1)

    def test_first_contiguous_loaded_window(self):
        good = [(0.,0.,1.)]*200
        self.assertEqual(sweep.settle([(0.,0.,0.)]+good),201)
        for bad in (good+[good[-1]], good[:-1], good[:-1]+[(.005,0.,1.)],
                    good[:-1]+[(0.,-.005,1.)], good[:-1]+[(0.,0.,0.)]):
            with self.assertRaises(ValueError):
                sweep.settle(bad)

    def test_a_single_bad_step_between_replay_frames_blocks_the_run(self):
        data = example()
        data.update(faces=FACES,outer=[[0],[0]],live=[[0],[0]],hold=[(0.,0.,.01)]*200)
        # Keep the mass and first moment in the independent drive fixture.
        data["mass"] = [[1,1,2]]*2
        for name in ("powered","coast"):
            for frame in data[name]:
                for car in frame["cars"]:
                    car.append(car[-1])
                frame["surface"] = [A,[(x,y,Z) for x,y,_ in B]]
        def record(z):
            return b"".join(pack("<fff",x,y,h) for x,y,h in A+[(x,y,z) for x,y,_ in B])
        normal = record(Z)
        with TemporaryDirectory() as folder:
            path = Path(folder)/"skin.f32"
            path.write_bytes(normal*2203)
            self.assertEqual(sweep.verify(data,path)["steps"],2200)
            with path.open("r+b") as stream:
                stream.seek(len(normal)*215)
                stream.write(record(-Z))
            with self.assertRaisesRegex(ValueError,"uncertified powered step 14"):
                sweep.verify(data,path)
            path.write_bytes(normal*2202)
            with self.assertRaisesRegex(ValueError,"truncated skin"):
                sweep.verify(data,path)
