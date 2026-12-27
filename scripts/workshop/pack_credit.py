"""Pack the edit comparisons or replay them against both pinned parent snapshots."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from atompile.fetch import atomic_json
from nanollm.rival import league
from nanollm.workshop import credit_archive as files


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("build", "audit"))
    p.add_argument("--experiments", type=Path, default=files.HOME)
    p.add_argument("--folder", type=Path)
    p.add_argument("--receipt", type=Path, default=files.RECEIPT)
    p.add_argument("--report", type=Path, default=files.PROOF)
    p.add_argument("--rivals-sha256")
    p.add_argument("--repairs-sha256")
    p.add_argument("--selection-sha256")
    p.add_argument("--blind-sha256")
    p.add_argument("--sha256")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    dest = a.folder or a.experiments / files.NAME
    pins = dict(rivals=a.rivals_sha256, repairs=a.repairs_sha256)
    sources = (*pins.values(), a.selection_sha256, a.blind_sha256)
    if a.action == "build":
        if a.verify or a.sha256 or not all(sources):
            p.error("Supply the two parent and two selection hashes")
        if any(path.exists() or path.is_symlink() for path in (dest, a.receipt)):
            p.error("Choose an unused folder and receipt")
        dest.parent.mkdir(exist_ok=True, parents=True)
        with TemporaryDirectory(dir=dest.parent) as tmp:
            staged = Path(tmp) / files.NAME
            record = files.prepare(staged, a.experiments, pins, a.selection_sha256, a.blind_sha256)
            staged.rename(dest)
        atomic_json(a.receipt, record)
        print(record["dataset"]["sha256"])
        return
    if not a.sha256 or any(sources):
        p.error("Use just --sha256 with the new dataset digest")
    with TemporaryDirectory() as tmp:
        proof = files.audit(dest, a.sha256, a.experiments, Path(tmp))
    league.ensure(a.report, proof, verify=a.verify)
    print(proof["counts"], proof["eligible"], "preference pairs")


if __name__ == "__main__":
    main()
