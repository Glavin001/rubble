"""A screen-space stripe can be a drawing crossing even on ordered contact faces."""
from pathlib import Path
import runpy
import unittest

import numpy as np

nose = runpy.run_path(str(Path(__file__).with_name('nose_clearance.py')))


class NoseClearance(unittest.TestCase):
    def test_ray_reports_nearest_layer_independent_of_winding_and_coplanar_faces(self):
        camera = dict(eye=[0,0,0], at=[0,0,-2], up=[0,1,0], fov=.52)
        def layer(z):
            return (np.array([[-1.,-1,z], [0.,1,z], [1.,-1,z]]),
                    np.array([[1,1,2], [0,1,2], [2,1,0]]))
        physical = nose['layers']([layer(-1.04),layer(-1.)],camera,768,512)
        self.assertEqual(physical['beamLeadMm'], -40.)
        drawing = nose['layers']([layer(-.99),layer(-1.02)],camera,768,512)
        self.assertEqual(drawing['beamLeadMm'], 30.)
        missing = nose['layers']([layer(1.),layer(-1.02)],camera,768,512)
        self.assertIsNone(missing['beamLeadMm'])
        front = nose['projection'](camera,[layer(-1.),layer(-1.1)])
        back = nose['projection'](camera,[layer(-1.1),layer(-1.)])
        self.assertGreater(front['shared'], 0)
        self.assertEqual(front['shared'], front['beamInFront'])
        self.assertEqual(back['beamInFront'], 0)
        missing = (layer(-1.)[0],np.empty((0,3),dtype=int))
        counted = nose['projection'](camera,[layer(-1.),layer(-1.1)], dict(
            surviving=[layer(-1.1),missing], includingRetired=[layer(-1.1),layer(-1.)]))
        self.assertEqual(counted['surviving']['missingCover'], front['beamInFront'])
        self.assertEqual(counted['includingRetired']['missingCover'], 0)
        self.assertEqual(counted['includingRetired']['coverAhead'], front['beamInFront'])
        self.assertEqual(front['shared'], back['shared'])
        _, d = nose['ray'](camera,0,0)
        self.assertAlmostEqual(d[0]/d[2], 1.5*np.tan(.26))
        self.assertAlmostEqual(d[1]/d[2], -np.tan(.26))

    def test_material_offset_follows_barycentric_point_across_rotation_and_stretch(self):
        src = np.array([[0.,0.,1.], [1.,0.,1.], [0.,1.,1.1]])
        current = np.array([[2.,1.,7.], [2.,3.,7.], [2.,1.,11.]])
        def check(z):
            web = np.array([[0.,0.,z], [1.,0.,z], [0.,1.,z]])
            return nose['rest_offset'](current,src,np.array([0.,1.5,9.]),np.array([1.,0.,0.]),
                                       web,np.array([[0,1,2]]))
        self.assertEqual(check(1.), dict(restXyzMm=[250.,500.,1050.], restLeadMm=50.))
        self.assertEqual(check(1.06)['restLeadMm'], -10.)
        src[:,0] += 1.
        self.assertIsNone(check(1.)['restLeadMm'])

    def test_rest_gap_and_drawing_lead_are_independent_on_tilted_sheets(self):
        def sheet(z):
            return (np.array([[-1.,0.,z], [1.,0.,z+.5], [0.,1.,z+.25]]), np.array([[0,1,2]]))
        r = nose['rest_grid']([sheet(.82),sheet(.88)], [sheet(.84),sheet(.87)])
        self.assertEqual(r['drawingLeadMm']['bumper_beam_F']['min'], 20.)
        self.assertEqual(r['drawingLeadMm']['bumper_F']['max'], -10.)
        self.assertEqual(r['physicalGapMm']['median'], 60.)
        self.assertEqual(r['drawingGapMm']['p95'], 30.)
        off = sheet(.82)
        off[0][:,0] += 2.
        with self.assertRaises(ValueError):
            nose['rest_grid']([off,sheet(.88)], [sheet(.84),sheet(.87)])

    def test_face_loss_between_snapshots_is_bracketed(self):
        live = {0: {1,2}, 33: {2}}
        self.assertEqual(nose['bounds'](live,15), ({2},{1,2}))
        self.assertEqual(nose['bounds'](live,33), ({2},{2}))
        self.assertEqual(nose['bounds'](live,0), ({1,2},{1,2}))
        with self.assertRaises(ValueError):
            nose['bounds'](live,34)
