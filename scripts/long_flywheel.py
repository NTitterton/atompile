"""Rebuild only in a temporary directory for the three-turn duration checks."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]


def extend(source, old, new, expected):
    text = source.read_text()
    if text.count(old) != expected or new in text:
        raise RuntimeError("Review the bounds again before building the longer experiment")
    source.write_text(text.replace(old, new))


def prepare(folder, *, convergence=False):
    src = folder / "src"
    shutil.copytree(
        ROOT / "src" / "nanollm",
        src / "nanollm",
        ignore=shutil.ignore_patterns("*.so", "__pycache__"),
    )
    motion = src / "nanollm" / "transmission"
    limit = 5_760_000 if convergence else 2_880_000
    extend(motion / "coupled.c", "n>2000000", f"n>{limit}", 1)
    extend(motion / "coupled.py", "2_000_000", f"{limit:_}", 2)
    scripts = folder / "scripts"
    scripts.mkdir()
    build = scripts / "build-contacts.sh"
    shutil.copyfile(ROOT / "scripts" / build.name, build)
    subprocess.run(["sh", str(build)], cwd=folder, check=True)
    return src


def main():
    with TemporaryDirectory(prefix="flywheel-") as work:
        convergence = "--convergence" in sys.argv[1:]
        src = prepare(Path(work), convergence=convergence)
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join([str(src), str(ROOT / "src")])
        driver = (
            ROOT / "scripts" / ("flywheel_convergence.py" if convergence else "flywheel_refine.py")
        )
        args = (
            [x for x in sys.argv[1:] if x != "--convergence"]
            if convergence
            else ["--long", *sys.argv[1:]]
        )
        subprocess.run([sys.executable, "-u", str(driver), *args], env=env, check=True)


if __name__ == "__main__":
    main()
