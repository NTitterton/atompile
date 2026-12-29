"""Build the Gear Bodies practice tables and audit them without native code."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from atompile.fetch import atomic_json
from nanollm.rival import league
from nanollm.workshop import body_archive as data
from nanollm.workshop import cache


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("build", "audit"))
    p.add_argument("--states", type=Path, help="Binary output from the two-cycle experiment")
    p.add_argument("--folder", type=Path, default=data.FOLDER)
    p.add_argument("--reserve-gb", type=float, default=10)
    p.add_argument("--sha256", help="Trusted manifest digest for audit")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--tables", action="store_true", help="Check a download of all public tables")
    args = p.parse_args()
    if args.action == "build":
        if (
            args.sha256
            or args.verify
            or args.tables
            or not args.states
            or any(p.exists() or p.is_symlink() for p in (data.RECEIPT, args.folder))
        ):
            p.error("Choose a fresh folder, supply --states and omit audit options")
        args.folder.parent.mkdir(exist_ok=True, parents=True)
        with TemporaryDirectory(dir=args.folder.parent) as tmp:
            cache.budget(Path(tmp), args.reserve_gb, 85_000_000)
            path = Path(tmp) / data.NAME
            info = data.prepare(path, args.states)
            path.rename(args.folder)
        atomic_json(data.RECEIPT, info)
        print(info["sha256"])
        return
    if not args.sha256 or args.states or (args.tables and not args.verify):
        p.error("Audits need --sha256 and no local state folder. Use --verify for downloads.")
    proof = data.check(args.folder, args.sha256, public=args.tables)
    league.ensure(data.PROOF, proof, verify=args.verify)
    print(proof["counts"], proof["atom_records"])


if __name__ == "__main__":
    main()
