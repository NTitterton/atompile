"""Reconstruct the exploration diagnostic or publish the short-episode experiment."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from atompile.fetch import atomic_json
from nanollm.rival import league
from nanollm.workshop import dataset, episodes
from nanollm.workshop import episode_archive as files


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("contrast", "build", "audit"))
    p.add_argument("--repairs", type=Path, default=dataset.FOLDER)
    p.add_argument("--folder", type=Path, default=files.FOLDER)
    p.add_argument("--receipt", type=Path, default=files.RECEIPT)
    p.add_argument("--report", type=Path, default=files.PROOF)
    p.add_argument("--repairs-sha256")
    p.add_argument("--selection-sha256")
    p.add_argument("--sha256")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    pins = (a.repairs_sha256, a.selection_sha256)
    if a.action == "contrast":
        if any(pins) or a.sha256:
            p.error("The training diagnostic uses no evaluation data")
        with league.lock(episodes.ROOT / "league", verify=True):
            _, report = files.training(episodes.ROOT / "league")
        league.ensure(files.COUNTS, report, verify=a.verify)
        print(report["total"])
    elif a.action == "build":
        if not all(pins) or a.verify or a.sha256:
            p.error("Supply the Repairs dataset and new selection digests")
        if any(v.exists() or v.is_symlink() for v in (a.folder, a.receipt)):
            p.error("Use a fresh folder and receipt")
        a.folder.parent.mkdir(exist_ok=True, parents=True)
        with TemporaryDirectory(dir=a.folder.parent) as temp:
            stage = Path(temp) / files.NAME
            note = files.prepare(stage, a.repairs, *pins)
            stage.rename(a.folder)
        atomic_json(a.receipt, note)
        print(note["dataset"]["sha256"])
    else:
        if any(pins) or not a.sha256:
            p.error("Use --sha256 with the new dataset digest")
        with TemporaryDirectory() as temp:
            audit = files.audit(a.folder, a.sha256, a.repairs, Path(temp))
        league.ensure(a.report, audit, verify=a.verify)
        print(audit["counts"])


if __name__ == "__main__":
    main()
