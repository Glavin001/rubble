"""Reviewer preflight for a CPU implementation patch. Run the approved copy.

Use a clean checkout of the candidate and the maintainer's full base commit
and exact source paths. This checks scope only. Read the diff before testing.
"""
import argparse
from pathlib import Path
import re
import subprocess


def check(root, base, allowed):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=root).decode()

    if not re.fullmatch(r"[0-9a-f]{40}", base) or git("cat-file", "-t", base).strip() != "commit":
        raise ValueError("expected the full approved commit ID")
    if git("status", "--porcelain", "-z", "--untracked-files=normal", "--ignore-submodules=none"):
        raise ValueError("review a clean checkout of the committed candidate")
    for name in allowed:
        path = Path(name)
        if (".." in path.parts or not name.endswith(".rs") or "tests" in path.parts
                or not re.fullmatch(r"engine/(?:stress-oracle/)?crates/[^/]+/src/.+", name)):
            raise ValueError(f"expected one exact Rust implementation path per argument: {name}")
    # Compare trees directly. A merge-base diff would hide intervening changes
    # to the trusted tests. Refuse deletes, permission changes and symlinks.
    raw = git("diff", "--raw", "--no-renames", "--no-ext-diff", "-z", base, "HEAD", "--")
    if not raw:
        raise ValueError("empty implementation patch")
    entries = iter(raw.rstrip("\0").split("\0"))
    changed = []
    for meta in entries:
        name = next(entries)
        old, new, _, _, status = meta.split()
        if name not in allowed or new != "100644" or (old, status) not in (
                (":100644", "M"), (":000000", "A")):
            raise ValueError(f"outside approved patch scope: {status} {name}")
        changed.append(name)
    return changed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base")
    parser.add_argument("paths", nargs="+")
    args = parser.parse_args()
    try:
        files = check(Path.cwd(), args.base, args.paths)
    except (ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Scope check failed · {error}\n")
    print("Scope only · review the diff and rerun the approved tests", *files, sep="\n")
