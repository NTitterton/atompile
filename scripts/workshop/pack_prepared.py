"""Package prepared contacts. The first audit recomputes all forces from the stored coordinates."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from atompile.fetch import atomic_json
from nanollm.rival import league
from nanollm.workshop import prepared_archive as data

if __package__:
    from . import contact_preparation as runner
else:
    import contact_preparation as runner


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("build", "audit"))
    p.add_argument("--folder", type=Path, default=data.FOLDER)
    p.add_argument(
        "--root", type=Path, help="Root with the states/ folder from contact_preparation.py holds"
    )
    p.add_argument(
        "--previous", type=Path, default=data.api.held.ROOT, help="Local Peak Contacts tables"
    )
    p.add_argument("--reserve-gb", type=float, default=10)
    p.add_argument("--sha256", help="Trusted manifest digest")
    p.add_argument("--tables", action="store_true")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--library", type=Path, default=data.sim.engine.SHARED)
    p.add_argument(
        "--forces",
        action="store_true",
        help="Also rerun the static force measurements when verifying an existing audit",
    )
    args = p.parse_args()
    if args.action == "build":
        if (
            not args.root
            or args.sha256
            or args.tables
            or args.forces
            or args.folder.exists()
            or args.folder.is_symlink()
            or data.RECEIPT.is_symlink()
            or data.RECEIPT.exists() != args.verify
        ):
            p.error(
                "Set --root, choose a fresh output folder and add --verify for an existing receipt"
            )
        args.folder.parent.mkdir(exist_ok=True, parents=True)
        with TemporaryDirectory(dir=args.folder.parent) as tmp:
            data.mesh.base.runs.budget(Path(tmp), args.reserve_gb, 286_000_000)
            target = Path(tmp) / data.NAME
            doc = data.prepare(target, args.root, runner, args.library, args.previous)
            if args.verify and json.loads(data.RECEIPT.read_bytes()) != doc:
                raise ValueError("Rebuilt data differs from the published receipt")
            target.rename(args.folder)
        if not args.verify:
            atomic_json(data.RECEIPT, doc)
        print(doc["sha256"])
        return
    if not args.sha256 or args.root or args.tables and not args.verify:
        p.error("Supply --sha256. Use --verify when comparing public tables")
    library = args.library if args.forces or not args.verify else None
    doc = data.check(
        args.folder,
        args.sha256,
        runner,
        public=args.tables,
        library=library,
        previous=args.previous,
    )
    league.ensure(data.PROOF, doc, verify=args.verify)
    print(doc["states"], doc["atom_records"], doc["verified"])


if __name__ == "__main__":
    main()
