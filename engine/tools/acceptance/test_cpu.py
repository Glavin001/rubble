"""Selection must execute the same registered controls as the full row."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from unittest import TestCase
from unittest.mock import call, patch

import cpu


class SelectedControls(TestCase):
    def test_subset_keeps_order_settings_and_failures(self):
        folder = object()
        controls = list(cpu.controls("B2"))
        with patch("sys.argv", ["cpu.py", "B2", "--only", "B2-24", "B2-2"]), \
                patch.object(cpu, "output", return_value=folder), \
                patch.object(cpu, "run", side_effect=[False, True]) as run, redirect_stdout(StringIO()):
            self.assertEqual(cpu.main(), 1)
            self.assertEqual(run.call_args_list, [call(folder, *controls[i]) for i in (2, 24)])

    def test_never_silently_skip_a_control(self):
        for args in (["B2", "--only", "B2-24", "B2-999"], ["B2", "--only", "B1-0"],
                     ["B2", "B1", "--only", "B2-24"]):
            with self.subTest(args=args), patch("sys.argv", ["cpu.py", *args]), \
                    patch.object(cpu, "output") as out, redirect_stderr(StringIO()), \
                    self.assertRaises(SystemExit) as error:
                cpu.main()
            self.assertEqual(error.exception.code, 2)
            out.assert_not_called()
