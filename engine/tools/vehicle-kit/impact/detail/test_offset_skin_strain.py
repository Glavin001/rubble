from pathlib import Path
import runpy
import unittest

import numpy as np

edges = runpy.run_path(str(Path(__file__).with_name('offset_skin_strain.py')))['edges']


class EdgeRatios(unittest.TestCase):
    def test_shared_edges_only_count_once(self):
        p = np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[1.,1.,0.]])
        t = np.array([[0,1,2],[1,3,2]])
        q = p[:,[1,0,2]]*[-1,1,1]+[4.,3.,1.]
        r = edges(np.array([p,q,3*p]),t)
        self.assertEqual(r.shape,(2,5))
        np.testing.assert_allclose(r[0],1.)
        np.testing.assert_allclose(r[1],3.)

    def test_invalid_rest_length_is_not_discarded(self):
        with self.assertRaisesRegex(ValueError,'rest edges'):
            edges(np.zeros((2,3,3)),np.array([[0,1,2]]))
