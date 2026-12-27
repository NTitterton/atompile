"""Build or independently reconstruct the comparison of control policies."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from atompile.fetch import atomic_json
from nanollm.rival import league
from nanollm.workshop import control_archive as data
from nanollm.workshop import designer_control as study


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("build", "audit"))
    p.add_argument("--folder", type=Path, default=data.DEST)
    p.add_argument("--root", type=Path, default=study.ROOT)
    p.add_argument("--reference", type=Path, default=study.REFERENCE)
    p.add_argument("--selection-sha256")
    p.add_argument("--sha256")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if a.action == "build":
        if not a.selection_sha256 or a.sha256 or a.verify:
            p.error("Supply the selection digest when building")
        if a.folder.exists() or a.folder.is_symlink() or data.REPORT.exists():
            p.error("Choose an unused release folder and receipt")
        a.folder.parent.mkdir(exist_ok=True, parents=True)
        with TemporaryDirectory(dir=a.folder.parent) as parent:
            stage = Path(parent) / data.NAME
            record = data.prepare(stage, a.root, a.reference, a.selection_sha256)
            stage.rename(a.folder)
        atomic_json(data.REPORT, record)
        print(record["sha256"])
    else:
        if a.selection_sha256 or not a.sha256:
            p.error("Supply the dataset manifest digest")
        with TemporaryDirectory() as parent:
            record = data.audit(a.folder, a.sha256, Path(parent) / "reconstructed")
        league.ensure(data.AUDIT, record, verify=a.verify)
        print(record["counts"])


if __name__ == "__main__":
    main()
