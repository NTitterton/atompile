"""Build or audit the Pair Trial archive. The companion angle tables are needed only to build."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from atompile.fetch import atomic_json
from nanollm.rival import league
from nanollm.workshop import pair_archive as data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("build", "audit"))
    p.add_argument("--folder", type=Path, default=data.FOLDER)
    p.add_argument("--root", type=Path, help="Companion Tooth Combinations snapshot")
    p.add_argument("--companion", help="Trusted Tooth Combinations manifest digest")
    p.add_argument("--reserve-gb", type=float, default=10)
    p.add_argument("--sha256", help="Trusted manifest digest")
    p.add_argument("--tables", action="store_true")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if args.action == "build":
        if (
            not args.root
            or not args.companion
            or args.sha256
            or args.tables
            or args.verify
            or any(q.exists() or q.is_symlink() for q in (args.folder, data.RECEIPT))
        ):
            p.error("Set --root and --companion. Choose a fresh archive location and receipt")
        args.folder.parent.mkdir(exist_ok=True, parents=True)
        with TemporaryDirectory(dir=args.folder.parent) as tmp:
            data.a.m.f.budget(Path(tmp), args.reserve_gb, 260_000_000)
            target = Path(tmp) / data.NAME
            doc = data.prepare(target, args.root, args.companion)
            target.rename(args.folder)
        atomic_json(data.RECEIPT, doc)
        print(doc["sha256"])
        return
    if not args.sha256 or args.root or args.companion or args.tables and not args.verify:
        p.error("Supply --sha256. Use --verify when comparing public tables")
    doc = data.check(args.folder, args.sha256, public=args.tables)
    league.ensure(data.PROOF, doc, verify=args.verify)
    print(doc["logits"], doc["comparisons"], doc["verified"])


if __name__ == "__main__":
    main()
