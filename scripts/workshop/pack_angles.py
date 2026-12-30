"""Build and replay Rim Angles including all signed torque errors."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from atompile.fetch import atomic_json
from nanollm.rival import league
from nanollm.workshop import angle_archive as data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("build", "audit"))
    p.add_argument("--folder", type=Path, default=data.FOLDER)
    p.add_argument("--root", type=Path, help="Angle Transfer grid and repeat receipts")
    p.add_argument("--parent", type=Path, help="Original Whole Pattern training tables")
    p.add_argument("--cross", type=Path, help="Crossed endpoint measurements")
    p.add_argument("--reserve-gb", type=float, default=10)
    p.add_argument("--sha256", help="Trusted manifest digest")
    p.add_argument("--tables", action="store_true")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if args.action == "build":
        if (
            not args.root
            or not args.parent
            or not args.cross
            or args.sha256
            or args.tables
            or args.verify
            or any(q.exists() or q.is_symlink() for q in (args.folder, data.RECEIPT))
        ):
            p.error("Set --root, --cross and --parent. Choose a fresh archive location and receipt")
        args.folder.parent.mkdir(exist_ok=True, parents=True)
        with TemporaryDirectory(dir=args.folder.parent) as tmp:
            data.a.m.f.budget(Path(tmp), args.reserve_gb, 1_250_000_000)
            target = Path(tmp) / data.NAME
            doc = data.prepare(target, args.root, args.parent, args.cross)
            target.rename(args.folder)
        atomic_json(data.RECEIPT, doc)
        print(doc["sha256"])
        return
    if not args.sha256 or args.root or args.parent or args.cross or args.tables and not args.verify:
        p.error("Supply --sha256. Use --verify when comparing public tables")
    doc = data.check(args.folder, args.sha256, public=args.tables)
    league.ensure(data.PROOF, doc, verify=args.verify)
    print(doc["verified_choices"], doc["readings"], doc["paired_ticks"])


if __name__ == "__main__":
    main()
