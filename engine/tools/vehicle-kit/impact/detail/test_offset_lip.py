"""Geometric controls for shoulder fit and local packed-paint witnesses."""
from pathlib import Path
import runpy
import unittest

import numpy as np

P = runpy.run_path(str(Path(__file__).with_name('offset_lip.py')))


class Lip(unittest.TestCase):
    def test_earliest_incident_break_stops_only_the_affected_pairs(self):
        outer = ['corner','flank','middle']
        inner = ['corner','nose','middle']
        times = [[P['failure'](triangle,links) for triangle in (outer,inner)] for links in (
            [('nose','flank',10), ('flank','middle',26), ('corner','flank',25)],
            [('flank','middle',28)])]
        limits = {k:P['until'](times,pair) for k,pair in P['PAIRS'].items()}
        self.assertEqual(limits,dict(outerInner=25,innerInner=None,innerOuter=28))
        self.assertEqual(times[0][0]['brokenEdges'],[['corner','flank']])
        self.assertTrue(P['active'](limits['outerInner'],24.5))
        self.assertFalse(P['active'](limits['outerInner'],25))
        self.assertTrue(P['active'](limits['innerInner'],42))

    def test_shared_break_stops_both_faces_even_at_zero(self):
        links = [('shared','corner',0)]
        face = P['failure'](['corner','side','shared'],links)
        other = P['failure'](['corner','shared','front'],links)
        times = [[face,other],[face,other]]
        for pair in P['PAIRS'].values():
            self.assertFalse(P['active'](P['until'](times,pair),0))

    def test_well_fitted_nodes_can_miss_a_bowed_edge(self):
        tri = np.array([[[0.,0.,0.],[.5,0.,.08],[1.,0.,0.]]])
        fit = P['rim'](tri,tri[0,[0,2]])
        self.assertEqual(fit['start']['missMm'],0.)
        self.assertEqual(fit['end']['missMm'],0.)
        self.assertEqual(fit['worstMiss']['forwardMm'],-80.)

    def test_nearest_points_are_on_segments_not_extended_lines(self):
        a = np.array([[0.,0.,0.],[1.,0.,0.]])
        b = np.array([[2.,.1,-1.],[2.,.1,1.]])
        points, fractions = P['closest'](a,b)
        np.testing.assert_allclose(fractions,[1.,.5])
        np.testing.assert_allclose(points,[[1.,0.,0.],[2.,.1,0.]])
        with self.assertRaisesRegex(ValueError,'Collapsed'):
            P['closest'](a,a*0)

    def test_a_fold_has_no_unique_height(self):
        tri = np.array([[0.,0.,0.],[1.,0.,0.],[0.,0.,1.]])
        pt = np.array([.2,0.,.2])
        self.assertIsNone(P['height'](np.array([tri,tri+[0.,.1,0.]]),pt))
        self.assertIsNone(P['height'](tri[None],pt+1))

    def test_paint_can_cross_without_the_physical_edges_touching(self):
        a = np.array([[-.1,0,0],[.1,0,0]])
        b = np.array([[0,.005,-.1],[0,.005,.1]])
        flat = np.array([[-.1,0,-.1],[0,0,.1],[.1,0,-.1]])
        slope = np.array([[-.02,.01,-.02],[0,-.01,.03],[.02,.01,-.02]])
        row = P['contact']([a,b],np.array([flat,slope]),np.array([[0,1,2]]))
        self.assertEqual(row['gapMm'],5.)
        self.assertEqual(row['directionAtoB'],[0,1,0])
        self.assertIsNotNone(row['nearestPaintPierceMm'])
        self.assertEqual(row['nearestPaintPierceMm'][1],0.)
        self.assertEqual(P['normal'](flat[::-1]),[0,1,0])


class BindingControl(unittest.TestCase):
    def test_only_skin_may_change(self):
        import tempfile
        import json
        with tempfile.TemporaryDirectory() as root:
            a,b = [Path(root,name) for name in ['a','b']]
            files = ['kit_midsize/kit_midsize'+ext for ext in ['.rskin','.glb','_hood.jbeam']]
            for path in [a,b]:
                (path/'kit_midsize').mkdir(parents=True)
                (path/'files.json').write_text(json.dumps(files))
                for f in files:
                    (path/f).write_bytes(b'control')
            validate = P['binding_control']
            with self.assertRaisesRegex(ValueError,'changed skin'):
                validate(a,b)
            (b/files[0]).write_bytes(b'candidate')
            audit = validate(a,b)
            self.assertNotEqual(audit['originalSha256'],audit['replaySha256'])
            for f in files[1:]:
                (b/f).write_bytes(b'different')
                with self.assertRaisesRegex(ValueError,'non-skin'):
                    validate(a,b)
                (b/f).write_bytes(b'control')
            (b/'files.json').write_text(json.dumps(files+['../outside']))
            with self.assertRaisesRegex(ValueError,'Unsafe'):
                validate(a,b)
