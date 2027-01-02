"""Build or verify Released Shapes, including atom positions and forces."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from atompile.fetch import atomic_json
from nanollm.rival import league
from nanollm.workshop import released_archive as data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("build", "audit"))
    p.add_argument("--folder", type=Path, default=data.FOLDER)
    p.add_argument("--reserve-gb", type=float, default=10)
    p.add_argument("--sha256", help="Trusted manifest digest")
    p.add_argument("--tables", action="store_true")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--held", type=Path, default=Path("artifacts/experiments/held-shapes"))
    p.add_argument("--loaded", type=Path, default=Path("artifacts/experiments/loaded-mesh"))
    args = p.parse_args()
    if args.action == "build":
        if (
            args.sha256
            or args.tables
            or args.verify
            or any(q.exists() or q.is_symlink() for q in (args.folder, data.RECEIPT))
        ):
            p.error("Choose a fresh archive location and receipt")
        args.folder.parent.mkdir(exist_ok=True, parents=True)
        with TemporaryDirectory(dir=args.folder.parent) as tmp:
            data.base.runs.budget(Path(tmp), args.reserve_gb, 78_000_000)
            target = Path(tmp) / data.NAME
            doc = data.prepare(target, args.held, args.loaded)
            target.rename(args.folder)
        atomic_json(data.RECEIPT, doc)
        print(doc["sha256"])
        return
    if not args.sha256 or args.tables and not args.verify:
        p.error("Supply --sha256. Use --verify when comparing public tables")
    doc = data.check(args.folder, args.sha256, public=args.tables)
    league.ensure(data.PROOF, doc, verify=args.verify)
    print(doc["released"], doc["usable"], doc["outcomes"])


if __name__ == "__main__":
    main()
