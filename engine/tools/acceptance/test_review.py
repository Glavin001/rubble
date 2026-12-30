"""Exercise the scope check against real, disposable Git trees."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from review import check


class ScopeTests(unittest.TestCase):
    def test_only_the_assigned_source_is_in_scope(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            # Ignore inherited Git repository and hook settings, including in CI.
            env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
            env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull)

            def git(*args):
                return subprocess.check_output(
                    ["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
                     "-c", "core.hooksPath=" + os.devnull, *args],
                    cwd=root, env=env).decode().strip()

            name = "engine/crates/example/src/contact.rs"
            source = root / name
            source.parent.mkdir(parents=True)
            grader = root / "grader.py"
            git("init", "-q")
            source.write_text("original")
            grader.write_text("approved")
            git("add", ".")
            git("commit", "-qm", "approved")
            base = git("rev-parse", "HEAD")
            with self.assertRaisesRegex(ValueError, "empty"):
                check(root, base, [name])
            source.write_text("candidate")
            with self.assertRaisesRegex(ValueError, "clean"):
                check(root, base, [name])
            git("commit", "-qam", "solver")
            self.assertEqual(check(root, base, [name]), [name])
            with self.assertRaisesRegex(ValueError, "outside"):
                check(root, base, [name.replace("contact", "different")])
            grader.write_text("weakened")
            git("commit", "-qam", "tampered")
            with self.assertRaisesRegex(ValueError, "grader.py"):
                check(root, base, [name])
            with self.assertRaisesRegex(ValueError, "implementation path"):
                check(root, base, [name, "grader.py"])
