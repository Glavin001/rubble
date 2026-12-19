"""Run with python3 tools/scenario-matrix/test_kit.py. No GPU or build required."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

with patch.dict(os.environ, clear=True):
    import matrix


class KitSelection(unittest.TestCase):
    def test_all_fixture_rows(self):
        self.assertEqual(Path(matrix.CAR), Path(matrix.ENGINE, 'out/gen/kit_midsize_new'))
        self.assertEqual(Path(matrix.STATES), Path(matrix.ENGINE, 'out/scenario-matrix/kit_midsize'))
        with tempfile.TemporaryDirectory() as root, patch.object(matrix, 'STATES', root):
            for row in matrix.ROWS_ALL:
                with self.subTest(row=row[0]):
                    args = matrix.lab_args(row)
                    self.assertEqual(args.count('--car'), 1)
                    self.assertNotIn('--vehicles', args)
                    car = args[args.index('--car') + 1]
                    if row[0] == 'truss':
                        self.assertTrue(car.endswith('/truss.truck'))
                    else:
                        self.assertEqual(car, matrix.CAR)
                    for path in (matrix.state_file, matrix.portable_file, matrix.world_file):
                        self.assertTrue(Path(path(row)).is_relative_to(root))

    def test_no_stale_export(self):
        row = matrix.pick(['drive'])[0]
        with tempfile.TemporaryDirectory() as root, patch.object(matrix, 'CAR', root):
            Path(root, 'files.json').write_text('["sedan/sedan.pc"]')
            with self.assertRaisesRegex(SystemExit, 'kit_midsize.pc'):
                matrix.check_vehicle(row)
            folder = Path(root, 'kit_midsize')
            folder.mkdir()
            for name in ('kit_midsize.pc', 'kit_midsize.jbeam'):
                (folder / name).write_text('{}')
            with self.assertRaisesRegex(SystemExit, 'kit_midsize.pc'):
                matrix.check_vehicle(row)
            Path(root, 'files.json').write_text('["kit_midsize/kit_midsize.pc", "kit_midsize/kit_midsize.jbeam"]')
            with self.assertRaisesRegex(SystemExit, 'mismatched'):
                matrix.check_vehicle(row)
            (folder / 'kit_midsize.pc').write_text('{"model":"kit_midsize","mainPartName":"kit_midsize","parts":{"kit_midsize_body":"kit_midsize_body"}}')
            files = ['kit_midsize/kit_midsize.' + ext for ext in ('pc','jbeam','glb','rskin')]
            files.append('kit_midsize/kit_midsize_body.jbeam')
            import json
            Path(root, 'files.json').write_text(json.dumps(files))
            for name in files[2:]:
                Path(root, name).write_text('fixture')
            matrix.check_vehicle(row)
            matrix.check_vehicle(matrix.pick(['truss'])[0])


if __name__ == '__main__':
    unittest.main()
