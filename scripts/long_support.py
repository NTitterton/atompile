"""Run the 96-pitch support comparison with the same temporary build as the flywheel study."""

import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from long_flywheel import ROOT, prepare


def main():
    with TemporaryDirectory(prefix="support-") as work:
        src = prepare(Path(work), convergence=True)
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join([str(src), str(ROOT / "src")])
        subprocess.run(
            [
                sys.executable,
                "-u",
                str(ROOT / "scripts/drive_support.py"),
                "duration",
                *sys.argv[1:],
            ],
            env=env,
            check=True,
        )


if __name__ == "__main__":
    main()
