"""Publish or independently replay the steady torque experiment from AtomPile tables."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from atompile.fetch import atomic_json
from nanollm.rival import league
from nanollm.workshop import motor_archive as bundle
from nanollm.workshop import motor_game


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("build", "audit"))
    p.add_argument("--root", type=Path, default=motor_game.ROOT)
    p.add_argument("--folder", type=Path, default=bundle.FOLDER)
    p.add_argument("--receipt", type=Path, default=bundle.RECEIPT)
    p.add_argument("--report", type=Path, default=bundle.PROOF)
    p.add_argument("--selection-sha256")
    p.add_argument("--edits-sha256")
    p.add_argument("--sha256")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if a.stage == "build":
        if a.sha256 or a.verify or not a.selection_sha256 or not a.edits_sha256:
            p.error("Building requires the published hardware and editor digests")
        if any(p.exists() or p.is_symlink() for p in (a.folder, a.receipt)):
            p.error("Use a fresh dataset folder and receipt")
        a.folder.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=a.folder.parent) as tmp:
            dest = Path(tmp) / bundle.NAME
            report = bundle.prepare(dest, a.root, a.selection_sha256, a.edits_sha256)
            dest.rename(a.folder)
        atomic_json(a.receipt, report)
        print(report["sha256"])
    else:
        if not a.sha256 or a.selection_sha256 or a.edits_sha256:
            p.error("Replay requires only the Motor League dataset digest")
        with TemporaryDirectory() as tmp:
            result = bundle.audit(a.folder, a.sha256, Path(tmp) / "motor")
        league.ensure(a.report, result, verify=a.verify)
        print(result["counts"])


if __name__ == "__main__":
    main()
