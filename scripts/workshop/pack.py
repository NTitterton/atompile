"""Build or check the AtomPile Repairs dataset using both published selection hashes."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from atompile.fetch import atomic_json, digest
from nanollm.rival import league, repair
from nanollm.workshop import dataset, study


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "audit", "recover"))
    parser.add_argument("--root", type=Path, default=study.ROOT)
    parser.add_argument("--controls", type=Path, default=repair.ROOT)
    parser.add_argument("--folder", type=Path, default=dataset.FOLDER)
    parser.add_argument("--receipt", type=Path, default=dataset.RECEIPT)
    parser.add_argument("--report", type=Path, default=dataset.PROOF)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--sha256")
    parser.add_argument("--selection-sha256")
    parser.add_argument("--control-sha256")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.action == "build":
        if (
            not args.control_sha256
            or not args.selection_sha256
            or args.sha256
            or args.verify
            or args.out
        ):
            parser.error("Supply just the two selection hashes when building")
        if any(p.is_symlink() or p.exists() for p in (args.folder, args.receipt)):
            parser.error("Choose a fresh folder and receipt")
        args.folder.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.folder.parent) as tmp:
            dest = Path(tmp) / dataset.NAME
            record = dataset.prepare(
                dest, args.root, args.controls, args.selection_sha256, args.control_sha256
            )
            dest.rename(args.folder)
        atomic_json(args.receipt, record)
        print(record["dataset"]["sha256"])
        return
    if args.control_sha256 or args.selection_sha256 or not args.sha256:
        parser.error("Use --sha256 with the dataset digest")
    if args.action == "recover":
        if args.verify or not args.out or args.out.is_symlink() or args.out.exists():
            parser.error("Use a new --out folder for recovery")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.out.parent) as tmp:
            dest = Path(tmp) / "receipts"
            result = dataset.recover(args.folder, dest, args.sha256)
            dest.rename(args.out)
        print(result["counts"])
        return
    if args.out:
        parser.error("--out only applies to recover")
    with TemporaryDirectory() as tmp:
        result = dataset.recover(args.folder, Path(tmp) / "check", args.sha256)
    league.ensure(args.report, result, verify=args.verify)
    print(digest(args.report), result["counts"])


if __name__ == "__main__":
    main()
