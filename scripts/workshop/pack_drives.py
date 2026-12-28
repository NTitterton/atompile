"""Create the Two Drives data release or reconstruct every table from its receipts."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from atompile.fetch import atomic_json
from nanollm.rival import league
from nanollm.workshop import two_archive as data
from nanollm.workshop import two_drives as study


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("build", "audit"))
    p.add_argument("--folder", type=Path, default=data.FOLDER)
    p.add_argument("--root", type=Path, default=study.ROOT)
    p.add_argument("--selection-sha256")
    p.add_argument("--sha256")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--reserve-gb", type=float, default=10)
    a = p.parse_args()
    if a.action == "build":
        if not a.selection_sha256 or a.sha256 or a.verify:
            p.error("Supply only the published selection digest when building")
        if any(x.exists() or x.is_symlink() for x in (a.folder, data.RECEIPT)):
            p.error("Use a fresh dataset folder and receipt")
        a.folder.parent.mkdir(exist_ok=True, parents=True)
        with TemporaryDirectory(dir=a.folder.parent) as tmp:
            study.cache.budget(Path(tmp), a.reserve_gb, 220_000_000)
            target = Path(tmp) / data.NAME
            report = data.prepare(target, a.root, a.selection_sha256)
            target.rename(a.folder)
        atomic_json(data.RECEIPT, report)
        print(report["sha256"])
    else:
        if a.selection_sha256 or not a.sha256:
            p.error("Supply the dataset manifest digest for replay")
        with TemporaryDirectory() as tmp:
            study.cache.budget(Path(tmp), a.reserve_gb, 90_000_000)
            result = data.audit(a.folder, a.sha256, Path(tmp) / "recovered")
        league.ensure(data.PROOF, result, verify=a.verify)
        print(result["counts"])


if __name__ == "__main__":
    main()
