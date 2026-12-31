"""One kernel list and one implementation for every platform: the rules check.py runs.

- What names a platform outside a platform's own crate is in docs/platform-differences.md:
  its table lists each file with how many such lines it has at most, and why. A file that is
  not listed, or has more lines than listed, fails; so does a row that nothing matches.
- A shader is Slang, built for every platform from one list. WGSL written by hand in Rust
  only runs where WGSL compiles, so it counts as naming a platform.
- Every file of engine-world's tests that runs a World is in tests/platforms.rs (the set every
  platform runs), or is listed there with why it is not.
- Shared code waits for the GPU through engine-gpu-wait, never by turning its own thread: in a
  page the answer only comes once the code returns to the browser, so such a loop never ends.
"""
import os
import re
import subprocess

RUST = re.compile(
    r"\bBackends?::[A-Z]\w+|cudarc|objc2|as_hal\b|hal::api|\btarget_os\b|\btarget_vendor\b|feature\s*=\s*\"cuda|"
    r"PASSTHROUGH|_passthrough\(|@(?:compute|vertex|fragment)\b|\bengine_(?:cuda|metal|cuda_device)::"
)
SLANG = re.compile(r"__target_switch|__targetHandler|__intrinsic_asm|__requirePrelude|\bENGINE_(?:WGSL|CUDA|METAL)\b|__CUDA|\bCUDA_|\bcase\s+(?:cuda|metal|wgsl|spirv|hlsl|glsl)\s*:")
DOC = "docs/platform-differences.md"
ROW = re.compile(r"^\| `([^`]+)` \| (\d+|all) \| (.+) \|$")


def tracked(engine):
    out = subprocess.run(["git", "ls-files", "crates", "slang", "stress-oracle/crates"], cwd=engine, check=True, capture_output=True, text=True).stdout
    for f in out.splitlines():
        parts = f.split("/")
        if f.endswith((".rs", ".slang", ".slangh")) and not {"tests", "examples", "generated", "benches"} & set(parts[:-1]) and os.path.exists(os.path.join(engine, f)):
            yield f


def code(line):
    """The line without its `//` comment."""
    return re.sub(r"(^|\s)//.*", "", line)


def named(engine):
    found = {}
    for f in tracked(engine):
        pattern = RUST if f.endswith(".rs") else SLANG
        n = sum(1 for line in open(os.path.join(engine, f), errors="replace") if pattern.search(code(line)))
        if n:
            found[f] = n
    return found


def rows(engine):
    out = {}
    for line in open(os.path.join(engine, DOC)):
        m = ROW.match(line.rstrip("\n"))
        if m:
            out[m.group(1)] = m.group(2)
    return out


TURNS = re.compile(r"\bthread::(?:yield_now|sleep|park)\b|\bspin_loop\b")
IN_PAGES = ("crates/engine-world/src/", "crates/engine-gpu/src/", "crates/engine-webgpu/src/", "crates/engine-exec/src/", "stress-oracle/crates/stress-gpu/src/", "stress-oracle/crates/stress-layout/src/")


def waits(engine, problems):
    for f in tracked(engine):
        if f.startswith(IN_PAGES) and "/bin/" not in f:
            for i, line in enumerate(open(os.path.join(engine, f), errors="replace"), 1):
                if TURNS.search(code(line)):
                    problems.append(f"{f}:{i} waits by turning its own thread, which never ends in a page: engine_gpu_wait::pause, until or recv")


def check(engine, problems):
    found, listed = named(engine), rows(engine)
    used = set()
    for f, n in sorted(found.items()):
        row = next((r for r in listed if r == f or (r.endswith("/") and f.startswith(r))), None)
        used.add(row)
        if row is None:
            problems.append(f"{f} names a platform ({n} lines) and is not in {DOC}: write it for every platform, or list it there with the reason")
        elif listed[row] != "all" and n > int(listed[row]):
            problems.append(f"{f} names a platform on {n} lines, {DOC} lists {listed[row]}: write it for every platform, or give the reason there")
    for r in listed:
        if r not in used:
            problems.append(f"{DOC} lists {r}, where nothing names a platform any more: remove the row")
    shared_tests(engine, problems)
    waits(engine, problems)


def shared_tests(engine, problems):
    tests = os.path.join(engine, "crates", "engine-world", "tests")
    text = open(os.path.join(tests, "platforms.rs")).read()
    here = set(re.findall(r"^mod (\w+);", text, re.M))
    elsewhere = dict(re.findall(r'^\s*\("(\w+)", "([^"]+)"\)', text, re.M))
    files = {f[:-3] for f in os.listdir(tests) if f.endswith(".rs")} - {"platforms"}
    for f in sorted(files - here - set(elsewhere)):
        problems.append(f"crates/engine-world/tests/{f}.rs is not in platforms.rs: add it to the tests every platform runs, or to ELSEWHERE with the reason")
    for f in sorted((here | set(elsewhere)) - files):
        problems.append(f"crates/engine-world/tests/platforms.rs names {f}, which is no test file")
    for f in sorted(here & set(elsewhere)):
        problems.append(f"crates/engine-world/tests/platforms.rs has {f} both ways")
