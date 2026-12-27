"""Publish the fixed-machine comparison or replay all of it without a model."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from atompile.fetch import atomic_json
from nanollm.rival import league
from nanollm.workshop import fixed_gears as files
from nanollm.workshop import permanent as study


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("build", "audit"))
    p.add_argument("--folder", type=Path, default=files.FOLDER)
    p.add_argument("--root", type=Path, default=study.ROOT)
    p.add_argument("--receipt", type=Path, default=files.RECEIPT)
    p.add_argument("--report", type=Path, default=files.PROOF)
    p.add_argument("--selection-sha256")
    p.add_argument("--sha256")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if a.action == "build":
        if a.verify or a.sha256 or not a.selection_sha256:
            p.error("Supply the published selection digest")
        if any(p.exists() or p.is_symlink() for p in (a.folder, a.receipt)):
            p.error("Choose an unused folder and receipt")
        a.folder.parent.mkdir(exist_ok=True, parents=True)
        with TemporaryDirectory(dir=a.folder.parent) as tmp:
            stage = Path(tmp) / files.NAME
            record = files.prepare(stage, a.root, a.selection_sha256)
            stage.rename(a.folder)
        atomic_json(a.receipt, record)
        print(record["sha256"])
    else:
        if a.selection_sha256 or not a.sha256:
            p.error("Supply --sha256 with the dataset digest")
        with TemporaryDirectory() as tmp:
            report = files.audit(a.folder, a.sha256, Path(tmp) / "recovered")
        league.ensure(a.report, report, verify=a.verify)
        print(report["counts"])


if __name__ == "__main__":
    main()
