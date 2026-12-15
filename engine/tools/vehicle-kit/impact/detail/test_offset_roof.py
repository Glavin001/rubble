from pathlib import Path
import runpy
import unittest

mod = runpy.run_path(str(Path(__file__).with_name('offset_roof.py')))


class Roof(unittest.TestCase):
    def test_different_sampling_labels_same_stations(self):
        names = [prefix+side for prefix in ('bs11','b63','bs20','bs18') for side in 'lr']
        rows = [[n,x,-z,y] for n,(x,y,z) in zip(names,mod['STATIONS'])][::-1]
        rows.append(['bs19l',.3146,.3076,1.0151])
        self.assertEqual(mod['from_rows'](rows),names)
        with self.assertRaisesRegex(ValueError,'ambiguous'):
            mod['from_rows'](rows[1:])
        with self.assertRaisesRegex(ValueError,'ambiguous'):
            mod['from_rows'](rows+[['bs2r',*rows[0][1:]]])
