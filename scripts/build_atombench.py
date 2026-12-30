"""Build a portable, reproducible AtomBench zipapp using only Python 3.11+."""

from __future__ import annotations

import argparse
import hashlib
import io
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULES = (
    "atompile/__init__.py",
    "atompile/version.py",
    "atompile/practice.py",
    "atompile/practice_scores.py",
    "atombench/__init__.py",
    "atombench/__main__.py",
    "atombench/cli.py",
    "atombench/files.py",
    "atombench/pins.py",
    "atombench/practice.py",
    "atombench/runner.py",
    "atombench/transfer.py",
    "atombench/interiors.py",
    "atombench/launch.py",
    "atombench/edits.py",
    "atombench/transfer_cli.py",
)
ENTRY = b"from atombench.cli import main\nmain()\n"


def build():
    """Package only reviewed inputs, never an entire working directory."""
    from atombench import edits, files, practice

    if Path(files.__file__).resolve() != ROOT / "src/atombench/files.py":
        raise ValueError("Build from the same source tree as the benchmark files")
    files.check_assets()
    practice.verify()
    for name in edits.NAMES:
        edits.track(name).verify()
    entries = {
        "__main__.py": ENTRY,
        **{name: (ROOT / "src" / name).read_bytes() for name in MODULES},
    }
    for key in files.SHA256:
        if key.startswith("src/"):
            if entries[key[4:]] != files.read(key):
                raise ValueError("Unexpected bundled scorer")
        else:
            entries[f"atombench/_data/{key}"] = files.read(key)
    for notice in (
        "NOTICE.md",
        "LICENSE",
        files.CREDIT,
        "third_party/Apache-2.0.txt",
        "weights/NOTICE.md",
    ):
        entries[notice] = (ROOT / notice).read_bytes()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for name, raw in sorted(entries.items()):
            info = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            zf.writestr(info, raw, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    return buf.getvalue()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path, help="New .pyz file")
    args = p.parse_args()
    if args.output.suffix != ".pyz":
        p.error("Choose a .pyz output")
    sys.path.insert(0, str(ROOT / "src"))
    blob = build()
    with args.output.open("xb") as f:
        f.write(blob)
    print(f"{hashlib.sha256(blob).hexdigest()}  {args.output}")


if __name__ == "__main__":
    main()
