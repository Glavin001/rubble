"""The cover can split between two saved images and may keep real strips."""
from pathlib import Path
import runpy
import unittest

B = runpy.run_path(str(Path(__file__).with_name('offset_braces.py')))


class BraceAudit(unittest.TestCase):
    faces = ['abc','cde','efg']
    anchors = dict(a='a', b='b', d='d', g='g', h='a')

    def history(self, *events):
        return B['timeline']({'breaks': events}, self.faces, self.anchors, ['hg','bd'])

    def test_shared_vertex_is_a_load_path(self):
        self.assertEqual(B['components'](['abc','efg','cde']), [set('abcdefg')])
        self.assertEqual(self.history()[0]['crossing'], [])

    def test_one_half_step_matters(self):
        events = self.history(('e','d',16.5), ('h','g',17))
        self.assertEqual(B['at'](events,16)['crossing'], [])
        self.assertEqual(B['at'](events,16.5)['crossing'], [['h','g']])
        self.assertEqual(B['at'](events,17)['crossing'], [])
        self.assertEqual(len(events[1]['live']), 2)

    def test_simultaneous_release_and_unrelated_failures(self):
        events = self.history(('h','g',16.5), ('c','d',16.5), ('x','y',22))
        self.assertEqual(len(events), 2)
        self.assertEqual(events[-1]['crossing'], [])

    def test_anchor_without_surviving_surface(self):
        for edge in ('ab','fg'):
            events = self.history(('c','d',3), (*edge,5))
            self.assertEqual(events[-1]['crossing'], [])
            self.assertEqual(len(events[-1]['live']), 1)

    def test_multiple_cuts_and_reversed_tie(self):
        faces = ['abc','cde','efg','ghi','ijk']
        live, ties = B['partition'](faces, {n:n for n in 'afj'}, ['af','fj','ja'],
                                    {frozenset(s) for s in ('dc','ih','aj')})
        self.assertEqual(len(set(f['group'] for f in live)), 3)
        self.assertEqual(ties, [['a','f'],['f','j']])

    def test_independent_face_check(self):
        frames = {766:{'cars':[{'after':[1,2,3]}]}}
        car = {'n':[1,2,3]+[0]*13, 'collisionFaces':[2,1,0,4,5,6,6,5,4]}
        trace = {'data':[{'t':23/60, 'cars':[car]}]}
        def verify():
            return B['verify_faces'](trace, frames, list('abcdefg'), set('abcdefg'),
                                     [self.history(('d','c',4))], 750)
        with self.assertRaisesRegex(ValueError, 'disagree'):
            verify()
        car['collisionFaces'] = car['collisionFaces'][:6]
        self.assertEqual(verify(),1)
        car['n'][0] = 2
        with self.assertRaisesRegex(ValueError, 'unique'):
            verify()
