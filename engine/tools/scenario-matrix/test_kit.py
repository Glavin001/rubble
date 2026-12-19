"""Run with python3 tools/scenario-matrix/test_kit.py. No GPU or build required."""
from contextlib import redirect_stdout
from io import StringIO
import json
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
                    for path in (matrix.state_file, matrix.portable_file, matrix.world_file):
                        self.assertTrue(Path(path(row)).is_relative_to(root))
                    output = StringIO()
                    with redirect_stdout(output):
                        selected = matrix.skip_ring([row], '--make')
                    if row[0] in ('ring_impact', 'ring_impact_411'):
                        step = 405 if row[0] == 'ring_impact' else 411
                        self.assertEqual(selected, [])
                        with self.assertRaisesRegex(SystemExit, 'brick_ring_drive_probe'):
                            matrix.lab_args(row)
                        for token in ('brick_ring_drive_probe', 'BR_CAR=kit_midsize ',
                                      f'BR_SAVE={step} ', matrix.portable_file(row), matrix.world_file(row)):
                            self.assertIn(str(token), output.getvalue())
                        continue
                    self.assertEqual(selected, [row])
                    args = matrix.lab_args(row)
                    self.assertEqual(args.count('--car'), 1)
                    self.assertNotIn('--vehicles', args)
                    car = args[args.index('--car') + 1]
                    if row[0] == 'truss':
                        self.assertTrue(car.endswith('/truss.truck'))
                    else:
                        self.assertEqual(car, matrix.CAR)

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
            Path(root, 'files.json').write_text(json.dumps(files))
            for name in files[2:]:
                Path(root, name).write_text('fixture')
            with self.assertRaisesRegex(SystemExit, 'kit_midsize_mirror_l'):
                matrix.check_vehicle(row)
            pc = folder / 'kit_midsize.pc'
            config = json.loads(pc.read_text())
            for side in ('l', 'r'):
                part = 'kit_midsize_mirror_' + side
                config['parts'][part] = part
                pc.write_text(json.dumps(config))
                files.append(f'kit_midsize/{part}.jbeam')
                Path(root, 'files.json').write_text(json.dumps(files))
                Path(root, files[-1]).write_text('fixture')
                if side == 'l':
                    with self.assertRaisesRegex(SystemExit, 'kit_midsize_mirror_r'):
                        matrix.check_vehicle(row)
            matrix.check_vehicle(row)
            (folder / 'kit_midsize_mirror_l.jbeam').unlink()
            with self.assertRaisesRegex(SystemExit, 'incomplete vehicle export'):
                matrix.check_vehicle(row)
            matrix.check_vehicle(matrix.pick(['truss'])[0])


if __name__ == '__main__':
    unittest.main()
