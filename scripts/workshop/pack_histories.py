"""Build or audit the Rim Histories snapshot. Raw state files are needed only to build."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from atompile.fetch import atomic_json
from nanollm.rival import league
from nanollm.workshop import history_archive as data

if __package__:
    from . import shape_change as sampler
else:
    import shape_change as sampler


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("build", "audit"))
    p.add_argument("--folder", type=Path, default=data.FOLDER)
    p.add_argument("--root", type=Path, help="Directory containing the original state directories")
    p.add_argument("--responses", type=Path, help="Public Rim Responses tables")
    p.add_argument("--library", type=Path, help="Original serial LAMMPS library")
    p.add_argument("--reserve-gb", type=float, default=10)
    p.add_argument("--sha256", help="Trusted manifest digest")
    p.add_argument("--tables", action="store_true")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if args.action == "build":
        if (
            not args.root
            or not args.responses
            or not args.library
            or args.sha256
            or args.tables
            or args.verify
            or any(q.exists() or q.is_symlink() for q in (args.folder, data.RECEIPT))
        ):
            p.error(
                "Set --root, --library and --responses. Choose a fresh archive location and receipt"
            )
        args.folder.parent.mkdir(exist_ok=True, parents=True)
        with TemporaryDirectory(dir=args.folder.parent) as tmp:
            data.archive.runs.budget(Path(tmp), args.reserve_gb, 1_500_000_000)
            target = Path(tmp) / data.NAME
            doc = data.prepare(target, args.root, args.responses, sampler, args.library)
            target.rename(args.folder)
        atomic_json(data.RECEIPT, doc)
        print(doc["sha256"])
        return
    if (
        not args.sha256
        or args.root
        or args.responses
        or args.library
        or args.tables
        and not args.verify
    ):
        p.error("Supply --sha256. Use --verify when comparing public tables")
    doc = data.check(args.folder, args.sha256, public=args.tables)
    league.ensure(data.PROOF, doc, verify=args.verify)
    print(doc["states"], doc["atom_records"], doc["panels"])


if __name__ == "__main__":
    main()
