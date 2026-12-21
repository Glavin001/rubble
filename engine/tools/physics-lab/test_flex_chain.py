"""Challenge the link between audit, pose stream and painted mesh."""
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest

from flex_chain import frames


class FlexChain(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.header = dict(design='kit_midsize', edges=[[0, 1]], faces=[[0, 1, 2]], hz=2000, end=0)
        self.meta = dict(self.header, nodeCount=3)
        self.mesh = dict(xyz=[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]], broken=[0])
        self.row = dict(step=0, work=0., delta=0., new=[], cars=[dict(mesh=self.mesh, broken=1)]*2)
        self.pose = struct.pack('<4I', 2, 3, 1, 0)
        self.node = b''.join(struct.pack('<6f', *p, 0, 0, 0) for p in self.mesh['xyz'])

    def read(self, rest=-0., tail=b'', *, overlay=False):
        (self.folder/'sedan.json').write_text(json.dumps(self.meta))
        (self.folder/'chain.jsonl').write_text(json.dumps(self.header)+'\n'+json.dumps(self.row)+'\n')
        (self.folder/'poses.bin').write_bytes(self.pose+(self.node+struct.pack('<f', rest))*2+tail)
        return frames(self.folder, None, self.folder, overlay=overlay)

    def test_overlay_tracks_retirement_per_car(self):
        self.row['cars'] = [dict(mesh=dict(self.mesh, retired=dead), broken=1) for dead in ([], [0])]
        overlay = self.read(overlay=True)[0]['overlay']
        self.assertEqual(overlay['triangles'], self.header['faces'])
        self.assertEqual(overlay['dead'], {0: [[], [0]]})
        for bad in (None, [-1], [1], [0, 0]):
            self.row['cars'][1]['mesh']['retired'] = bad
            with self.assertRaisesRegex(ValueError, 'retired collision faces'):
                self.read(overlay=True)

    def test_zero_length_failure_is_distinct(self):
        self.assertEqual(self.read()[0]['cars'], 2)
        with self.assertRaisesRegex(ValueError, 'beam failures'):
            self.read(0.)
        with self.assertRaisesRegex(ValueError, 'extra poses'):
            self.read(tail=b'0')

    def test_wrong_vehicle_and_equal_size_wrong_order(self):
        self.meta['design'] = 'sedan'
        with self.assertRaisesRegex(ValueError, 'matched'):
            self.read()
        self.meta['design'] = 'kit_midsize'
        self.meta['faces'] = [[0, 2, 1]]
        with self.assertRaisesRegex(ValueError, 'topology'):
            self.read()

    def test_pileup_needs_independent_recording(self):
        self.pose = struct.pack('<4I', 8, 3, 1, 0)
        with self.assertRaisesRegex(ValueError, 'separate repeat'):
            self.read()
        with self.assertRaisesRegex(ValueError, 'separate repeat'):
            frames(self.folder, self.folder/'chain.jsonl', self.folder)

    def test_pose_drift(self):
        self.mesh['xyz'][1][0] += .00001
        with self.assertRaisesRegex(ValueError, 'node differs'):
            self.read()
